#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Check a revision-pinned framework patch series without changing its tree."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import tempfile
import tomllib
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from tools._common import find_repo_root  # noqa: E402


REPOSITORY_ROOT = find_repo_root(__file__)
DEFAULT_MANIFEST = REPOSITORY_ROOT / "patches" / "manifest.toml"


class PatchCheckError(RuntimeError):
    """A fail-closed manifest or source-tree mismatch."""


def _run_git(
    source: Path,
    *args: str,
    env: dict[str, str] | None = None,
) -> str:
    result = subprocess.run(
        ["git", "-C", str(source), *args],
        check=False,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        env=env,
    )
    if result.returncode != 0:
        detail = result.stderr.strip() or result.stdout.strip()
        raise PatchCheckError(f"git {' '.join(args)} failed: {detail}")
    return result.stdout.strip()


def _load_series(manifest: Path, name: str) -> dict[str, Any]:
    try:
        data = tomllib.loads(manifest.read_text(encoding="utf-8"))
    except (OSError, tomllib.TOMLDecodeError) as error:
        raise PatchCheckError(f"cannot read manifest {manifest}: {error}") from error

    matches = [item for item in data.get("series", ()) if item.get("name") == name]
    if len(matches) != 1:
        raise PatchCheckError(
            f"manifest must contain exactly one series named {name!r}; "
            f"found {len(matches)}"
        )
    return matches[0]


def _validate_revision(revision: object) -> str:
    value = str(revision)
    if len(value) != 40 or any(character not in "0123456789abcdef" for character in value):
        raise PatchCheckError(
            f"manifest revision must be a full lowercase 40-hex commit, got {value!r}"
        )
    return value


def check_series(manifest: Path, name: str, source: Path) -> tuple[str, int]:
    series = _load_series(manifest, name)
    revision = _validate_revision(series.get("revision"))
    source = source.resolve()
    if not source.is_dir():
        raise PatchCheckError(f"source checkout is not a directory: {source}")

    top_level = Path(_run_git(source, "rev-parse", "--show-toplevel")).resolve()
    if top_level != source:
        raise PatchCheckError(
            f"--source must name the checkout root ({top_level}), got {source}"
        )

    actual = _run_git(source, "rev-parse", "HEAD")
    if actual != revision:
        raise PatchCheckError(
            f"{name}: HEAD mismatch: expected {revision}, found {actual}"
        )

    dirty = _run_git(source, "status", "--porcelain=v1", "--untracked-files=all")
    if dirty:
        first = dirty.splitlines()[0]
        raise PatchCheckError(f"{name}: source checkout is not clean (first entry: {first})")

    patch_root = manifest.resolve().parent
    directory = patch_root / str(series.get("directory", ""))
    try:
        directory.resolve().relative_to(patch_root)
    except ValueError as error:
        raise PatchCheckError(f"{name}: patch directory escapes patches/: {directory}") from error
    if not directory.is_dir():
        raise PatchCheckError(f"{name}: patch directory does not exist: {directory}")

    patches = sorted(directory.glob("*.patch"))
    if patches:
        # Later patches may intentionally be based on earlier patches.  Check
        # them in order against a disposable index so the promised read-only
        # source worktree remains untouched.
        with tempfile.TemporaryDirectory(prefix="patch-series-index-") as temporary:
            env = dict(os.environ)
            env["GIT_INDEX_FILE"] = str(Path(temporary) / "index")
            _run_git(source, "read-tree", "HEAD", env=env)
            for patch in patches:
                resolved = str(patch.resolve())
                _run_git(
                    source,
                    "apply",
                    "--cached",
                    "--check",
                    "--whitespace=error-all",
                    resolved,
                    env=env,
                )
                _run_git(
                    source,
                    "apply",
                    "--cached",
                    "--whitespace=error-all",
                    resolved,
                    env=env,
                )
    return revision, len(patches)


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Verify that an ordered patch series applies to a clean checkout "
            "at its exact manifest revision."
        )
    )
    parser.add_argument("--series", required=True, help="series name in the manifest")
    parser.add_argument("--source", required=True, type=Path, help="clean upstream checkout root")
    parser.add_argument(
        "--manifest",
        type=Path,
        default=DEFAULT_MANIFEST,
        help=f"patch manifest (default: {DEFAULT_MANIFEST})",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        revision, count = check_series(args.manifest.resolve(), args.series, args.source)
    except PatchCheckError as error:
        print(f"patch check failed: {error}", file=sys.stderr)
        return 2

    noun = "patch" if count == 1 else "patches"
    print(f"{args.series}: {count} {noun} apply cleanly at {revision}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
