#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Apply the project's license headers to source files.

New files authored here get the ByteDance MIT header. Files carrying an upstream
copyright get the modified-file header, built from what the file and its package
already declare: this tool never infers a license that the repository does not
record. A file whose upstream is named but whose license is not recorded
anywhere is reported and left untouched.

Run with ``--check`` in CI or before a commit; run without it to add missing
headers. Modified third-party files require ``--modified-date YYYY-MM-DD``.
Conflicting or unknown notices are reported and left untouched in both modes.
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
from dataclasses import dataclass
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
SOURCE_DIRS = ("src", "tools", "tests", "experiments", "entry", "configs", "provenance", ".agents")
SUFFIX_COMMENT = {
    ".py": "#",
    ".sh": "#",
    ".toml": "#",
    ".yaml": "#",
    ".yml": "#",
    ".cu": "//",
    ".cuh": "//",
    ".cpp": "//",
    ".cc": "//",
    ".c": "//",
    ".h": "//",
    ".hpp": "//",
    ".js": "//",
    ".jsx": "//",
    ".ts": "//",
    ".tsx": "//",
    ".rs": "//",
    ".md": "<!--",
}
# Markdown has no line comment, so each header line is its own HTML comment.
# JSON has none either and is deliberately absent: a `$comment` member is the
# only place a notice can go there, and only some schemas allow one.
SUFFIX_CLOSE = {".md": " -->"}
OURS = "Copyright (c) 2026 ByteDance Ltd. and/or its affiliates"
NEW_SPDX = "MIT"
APACHE_URL = "https://www.apache.org/licenses/LICENSE-2.0"


@dataclass(frozen=True)
class Upstream:
    """One recorded upstream: how to attribute it and where its text lives."""

    name: str
    spdx: str
    license_name: str
    # Either an absolute URL or a repository-relative path to the full text.
    license_at: str
    # Copyright lines to restate above ours, verbatim as upstream wrote them.
    copyrights: tuple[str, ...]


VLLM = Upstream(
    "vllm", "Apache-2.0", "the Apache License 2.0", APACHE_URL,
    ("Copyright contributors to the vLLM project",),
)
VLLM_FLA = Upstream(
    "vllm+flash-linear-attention", "Apache-2.0", "the Apache License 2.0", APACHE_URL,
    ("Copyright contributors to the vLLM project",
     "Copyright (c) 2023-2025, Songlin Yang, Yu Zhang"),
)
NVIDIA_CUTLASS = Upstream(
    "nvidia-cutlass", "BSD-3-Clause", "the BSD 3-Clause License",
    "src/invariant_kernel/kernels/qwen38/gr/virtual/LICENSE.nvidia",
    ("Copyright (c) 2025 - 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",),
)
QUACK = Upstream(
    "quack", "Apache-2.0", "the Apache License 2.0",
    "src/invariant_kernel/kernels/qwen38/gr/virtual/LICENSE.quack",
    ("Copyright (c) 2026, QuACK team.",),
)
QUACK_2025 = Upstream(
    "quack", "Apache-2.0", "the Apache License 2.0",
    "src/invariant_kernel/kernels/qwen38/gr/virtual/LICENSE.quack",
    ("Copyright (c) 2025-2026, QuACK team.",),
)
BYTEDANCE_APACHE = Upstream(
    "bytedance-apache", "Apache-2.0", "the Apache License 2.0", APACHE_URL, (),
)

NVIDIA_CUDNN = Upstream(
    "nvidia-cudnn", "Apache-2.0", "the Apache License 2.0",
    "src/invariant_kernel/kernels/qwen38/qsa/backward/LICENSE.nvidia",
    ("Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.",),
)
LIGER = Upstream(
    "liger-unsloth", "BSD-2-Clause AND Apache-2.0",
    "the BSD 2-Clause License and the Apache License 2.0",
    "LICENSES/BSD-2-Clause-Liger.txt and LICENSES/Apache-2.0.txt",
    ("Copyright 2024 LinkedIn Corporation",
     "Copyright 2023-present Daniel Han-Chen & the Unsloth team. All rights reserved."),
)
VLLM_QSA = Upstream(
    "vllm-qsa", "Apache-2.0", "the Apache License 2.0",
    "LICENSES/Apache-2.0.txt", VLLM.copyrights,
)
FLA_MIT = Upstream(
    "flash-linear-attention", "MIT", "the MIT License",
    "LICENSES/MIT-FLA.txt",
    ("Copyright (c) 2023-2026, Songlin Yang, Yu Zhang, Zhiyuan Li",),
)
QWEN_HF_MEGATRON = Upstream(
    "qwen-hf-megatron", "Apache-2.0", "the Apache License 2.0",
    "LICENSES/Apache-2.0.txt",
    ("Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team. All rights reserved.",
     "Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES. All rights reserved."),
)

# These are source-specific decisions, not vendor-name heuristics. In
# particular, cuDNN frontend and CUTLASS have different licenses.
SOURCE_UPSTREAM = {
    "src/invariant_kernel/kernels/qwen38/qsa/backward/_qsa_d256.py": NVIDIA_CUDNN,
    "src/invariant_kernel/integrations/transformers/gemma4/liger_rms_norm.py": LIGER,
    "src/invariant_kernel/kernels/common/training_vision.py": VLLM_QSA,
    "src/invariant_kernel/integrations/vllm/qwen3_8/qsa_selection.py": VLLM_QSA,
    "src/invariant_kernel/kernels/qwen38/qsa/contiguous.py": VLLM_QSA,
    "src/invariant_kernel/kernels/qwen38/qsa/qsa.py": VLLM_QSA,
    "src/invariant_kernel/kernels/qwen38/qsa/backward/_forward_lse.py": VLLM_QSA,
    "src/invariant_kernel/kernels/gdn/_torch_chunk_ref.py": QWEN_HF_MEGATRON,
    "src/invariant_kernel/kernels/gdn/gated_norm_stats.py": FLA_MIT,
    "src/invariant_kernel/kernels/common/linear/virtual_sm100.py": QUACK_2025,
}


# Upstream copyright lines that identify flash-attention derived files. Each
# names the contributors of one kernel family; one package license covers all
# of them, so the marker only has to tell us which upstream to look up.
FLASH_ATTENTION_AUTHORS = ("Jay Shah", "Siyu Wang")


def flash_attention(path: Path, *, include_fa4_subdir: bool = False) -> Upstream | None:
    """Flash-attention derived packages ship their own license text."""
    dirs = [path.parent]
    if include_fa4_subdir:
        dirs.append(path.parent / "fa4")
    dirs.extend(path.parent.parents)
    for parent in dirs:
        candidate = parent / "LICENSE.flash-attention"
        if candidate.is_file():
            return Upstream(
                "flash-attention", "BSD-3-Clause", "the BSD 3-Clause License",
                str(candidate.relative_to(ROOT)),
                ("Copyright (c) 2022, the respective contributors, as shown by the "
                 "flash-attention AUTHORS file",),
            )
    return None


def derived_package(path: Path) -> Upstream | None:
    """A package that ships an upstream license text is a derived work.

    Files inside it keep that upstream license even when the individual file
    carries no notice, which is the conservative direction: it never relicenses
    upstream-derived code as MIT.

    Documentation is excluded. A README or report we wrote about a derived
    package is our own prose; sitting next to an upstream licence text does not
    make it a modified upstream file.
    """
    if path.suffix == ".md":
        return None
    return flash_attention(path)


def header_region(text: str, comment: str) -> str:
    """Return the leading comment block, which is the only licence-bearing part.

    Reading further would misclassify files that merely name an upstream or a
    licence in their code, this tool included.
    """
    collected: list[str] = []
    for line in text.splitlines():
        stripped = line.strip()
        if stripped.startswith("#!") or not stripped or stripped.startswith(comment):
            collected.append(line)
            continue
        break
    return "\n".join(collected)


def known_upstream(path: Path, head: str) -> Upstream | None:
    source = SOURCE_UPSTREAM.get(path.relative_to(ROOT).as_posix())
    if source is not None:
        return source
    if "vLLM project" in head:
        return VLLM_FLA if "Songlin Yang" in head else VLLM
    if "2025-2026, QuACK team" in head:
        return QUACK_2025
    if "QuACK team" in head:
        return QUACK
    # Only an upstream copyright line means derivation; naming the flash-attn
    # package in a dependency pin does not.
    if any(author in head for author in FLASH_ATTENTION_AUTHORS):
        return flash_attention(path, include_fa4_subdir=True)
    if ("Bytedance Ltd" in head or "ByteDance Ltd" in head) and (
            "Licensed under the Apache License" in head
            or "apache.org/licenses" in head):
        return BYTEDANCE_APACHE
    if "flash-attention" in head:
        return flash_attention(path, include_fa4_subdir=True)
    return None


def header_errors(path: Path, text: str) -> list[str]:
    """Validate existing notices even when our copyright is already present."""
    comment = SUFFIX_COMMENT[path.suffix]
    head = header_region(split_preamble(text, comment)[1], comment)
    identifiers = set(re.findall(r"SPDX-License-Identifier:\s*([^\n]+)", head))
    identifiers = {value.removesuffix(" -->").strip() for value in identifiers}
    errors = []
    if len(identifiers) > 1:
        errors.append("conflicting SPDX identifiers: " + ", ".join(sorted(identifiers)))
    if OURS in head and not identifiers:
        errors.append("copyright present but SPDX identifier missing")
    upstream = known_upstream(path, head)
    if upstream is None and OURS in head and identifiers and identifiers != {"MIT"}:
        errors.append("non-MIT notice requires a recorded upstream source")
    if upstream is not None and identifiers and identifiers != {upstream.spdx}:
        errors.append(f"expected {upstream.spdx} for {upstream.name}")
    if upstream is not None and OURS in head:
        if "This modified file is released under the same license." not in head:
            errors.append("third-party modification notice missing")
        if upstream.license_at not in head:
            errors.append(f"expected license reference: {upstream.license_at}")
        locations = upstream.license_at.split(" and ")
        licenses = upstream.spdx.split(" AND ")
        for location, license_id in zip(locations, licenses, strict=True):
            if location.startswith("https://"):
                continue
            license_path = ROOT / location
            if not license_path.is_file():
                errors.append(f"license text missing: {location}")
                continue
            license_text = license_path.read_text().lower()
            markers = {
                "Apache-2.0": ("apache license", "version 2.0"),
                "BSD-2-Clause": ("bsd 2-clause", "redistribution"),
                "BSD-3-Clause": ("redistribution", "neither the name"),
                "MIT": ("permission is hereby granted",),
            }[license_id]
            if not all(marker in license_text for marker in markers):
                errors.append(f"license text does not match {license_id}: {location}")
        for copyright_line in upstream.copyrights:
            if copyright_line not in head:
                errors.append(f"upstream copyright missing: {copyright_line}")
    return errors


def classify(path: Path, text: str) -> tuple[str, Upstream | None]:
    """Invalid or unrecognized third-party notices are never rewritten."""
    comment = SUFFIX_COMMENT[path.suffix]
    head = header_region(split_preamble(text, comment)[1], comment)
    upstream = known_upstream(path, head)
    if header_errors(path, text):
        return "invalid", upstream
    if upstream is not None:
        return ("done" if OURS in head else "modified"), upstream
    # Unknown vendor notices must not be silently classified as original work.
    foreign = [line for line in head.splitlines()
               if "Copyright" in line and OURS not in line]
    if foreign:
        return "unknown", None
    if OURS in head:
        return "done", None
    package = derived_package(path)
    if package is not None:
        return "modified", package
    return "new", None


def build_header(kind: str, upstream: Upstream | None, comment: str, suffix: str = "",
                 *, modified_date: str | None = None) -> str:
    if kind == "new":
        lines = [OURS, f"SPDX-License-Identifier: {NEW_SPDX}"]
    else:
        assert upstream is not None
        if modified_date is None:
            raise ValueError("modified files require an explicit --modified-date YYYY-MM-DD")
        date.fromisoformat(modified_date)
        at = upstream.license_at
        lines = [
            *upstream.copyrights,
            OURS,
            f"SPDX-License-Identifier: {upstream.spdx}",
            "",
            f"This file has been modified by ByteDance Ltd. and/or its affiliates on {modified_date}.",
            "",
            f"Original file was released under {upstream.license_name}, with the full",
            f"license text available at {at}.",
            "",
            "This modified file is released under the same license.",
        ]
    close = SUFFIX_CLOSE.get(suffix, "")
    return "".join((f"{comment} {line}".rstrip() + close).rstrip() + "\n" for line in lines)


def split_preamble(text: str, comment: str) -> tuple[str, str]:
    """Keep a shebang, an encoding line, or YAML front matter above the header."""
    lines = text.splitlines(keepends=True)
    index = 0
    if lines and lines[0].startswith("#!"):
        index = 1
    if len(lines) > index and "coding" in lines[index] and lines[index].lstrip().startswith(comment):
        index += 1
    # A Markdown skill's front matter must stay the first thing in the file for
    # its loader to parse it, so the notice goes underneath.
    if comment == "<!--" and len(lines) > index and lines[index].rstrip("\n") == "---":
        for offset in range(index + 1, len(lines)):
            if lines[offset].rstrip("\n") == "---":
                index = offset + 1
                while index < len(lines) and not lines[index].strip():
                    index += 1
                break
    return "".join(lines[:index]), "".join(lines[index:])


_FALLBACK_SKIP_DIRS = frozenset({
    ".git",
    ".hg",
    ".svn",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    ".tox",
    ".nox",
    ".eggs",
    "build",
    "dist",
    "results",
    "profiles",
    "outputs",
    "logs",
    "wandb",
    "node_modules",
    ".vscode",
    ".idea",
    ".claude",
})


def _walk_sources_without_git(root: Path) -> list[str]:
    names: list[str] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [
            d for d in dirnames
            if d not in _FALLBACK_SKIP_DIRS and not d.endswith(".egg-info")
        ]
        rel_dir = Path(dirpath).relative_to(root)
        for filename in filenames:
            names.append(
                filename if rel_dir == Path(".") else (rel_dir / filename).as_posix()
            )
    return names


def iter_sources() -> list[Path]:
    # Include tracked files even when ignored, plus new non-ignored files.
    # This covers root scripts, docker/ and scripts/ without walking
    # generated environments or caches. Keep existing doc/config checks only
    # in the historical scope; the source-header policy does not require them.
    # Fall back to a filtered directory walk on release tarballs / sdists without .git.
    if (ROOT / ".git").exists():
        try:
            names = subprocess.check_output(
                ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
                cwd=ROOT,
                stderr=subprocess.DEVNULL,
            ).decode().split("\0")
        except (subprocess.CalledProcessError, FileNotFoundError):
            names = _walk_sources_without_git(ROOT)
    else:
        names = _walk_sources_without_git(ROOT)
    found = set()
    for name in names:
        path = ROOT / name
        if not name or not path.is_file() or path.is_symlink() or path.suffix not in SUFFIX_COMMENT:
            continue
        if path.suffix in {".md", ".yaml", ".yml"} and Path(name).parts[0] not in SOURCE_DIRS:
            continue
        found.add(path)
    return sorted(found)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true",
                        help="report files without a header instead of writing")
    parser.add_argument("--strip", action="store_true",
                        help="remove this tool's own header block, for re-stamping")
    parser.add_argument("--modified-date", type=date.fromisoformat,
                        help="actual modification date for new third-party notices (YYYY-MM-DD)")
    args = parser.parse_args()
    if args.check and args.strip:
        parser.error("--check cannot be combined with --strip")

    if args.strip:
        stripped = 0
        for path in iter_sources():
            comment = SUFFIX_COMMENT[path.suffix]
            text = path.read_text()
            preamble, body = split_preamble(text, comment)
            lines = body.splitlines(keepends=True)
            if not lines or OURS not in lines[0]:
                continue
            # Our block ends at the SPDX line (new form) or at the closing
            # sentence (modified form); anything after that is the file's own.
            end = None
            for index, line in enumerate(lines[:12]):
                if "This modified file is released under the same license." in line:
                    end = index + 1
                    break
                if "SPDX-License-Identifier:" in line:
                    end = index + 1
            if end is None:
                continue
            rest = lines[end:]
            while rest and not rest[0].strip():
                rest = rest[1:]
            path.write_text(preamble + "".join(rest))
            stripped += 1
        print(f"stripped {stripped} header block(s)")
        return 0

    counts = {"new": 0, "modified": 0, "done": 0, "unknown": 0, "invalid": 0}
    unknown: list[Path] = []
    missing: list[Path] = []
    invalid: list[tuple[Path, list[str]]] = []
    for path in iter_sources():
        comment = SUFFIX_COMMENT[path.suffix]
        text = path.read_text()
        kind, upstream = classify(path, text)
        counts[kind] += 1
        if kind == "done":
            continue
        if kind == "invalid":
            invalid.append((path, header_errors(path, text)))
            continue
        if kind == "unknown":
            unknown.append(path)
            continue
        if args.check:
            missing.append(path)
            continue
        if kind == "modified" and args.modified_date is None:
            invalid.append((path, ["requires --modified-date YYYY-MM-DD"]))
            continue
        preamble, body = split_preamble(text, comment)
        header = build_header(kind, upstream, comment, path.suffix,
                              modified_date=str(args.modified_date) if args.modified_date else None)
        separator = "" if body.startswith("\n") else "\n"
        path.write_text(preamble + header + separator + body)

    relative = lambda p: str(p.relative_to(ROOT))  # noqa: E731
    print(f"scanned {sum(counts.values())} files: {counts}")
    for path, errors in invalid:
        print(f"invalid header: {relative(path)}: {'; '.join(errors)}")
    if unknown:
        print("\nupstream named but license not recorded in this repository; "
              "left untouched for a human decision:")
        for path in unknown:
            print(f"  {relative(path)}")
    if args.check and missing:
        print(f"\n{len(missing)} file(s) missing a header:")
        for path in missing[:20]:
            print(f"  {relative(path)}")
        return 1
    return 1 if (invalid or unknown) else 0


if __name__ == "__main__":
    sys.exit(main())
