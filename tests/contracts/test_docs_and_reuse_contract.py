# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Fast CPU contract tests locking in docs currency and cross-stack code reuse.

Runs strictly on CPU in < 1 second with zero skips under ``pytest --contract``:
1. ``docs/**/*.md``, ``src/**/README.md``, and core root/entrypoint docs have valid relative
   links, heading anchors, and ``#Lstart-Lend`` line ranges.
2. Backticked ``tests/test_*.py`` and ``src/invariant_kernel/*.py`` paths in active docs exist.
3. Retired non-I/O environment knobs never reappear as live/active instructions.
4. Directory-to-index 1:1 parity across ``runbooks/``, ``benchmarks/``, ``optimizations/``,
   ``implementation/``, and tracked ``experiments/``, plus Disk-to-README parity across
   ``tools/``, ``configs/rl/``, ``patches/``, and ``tests/``.
5. Code-to-doc version currency between ``pyproject.toml`` / ``provenance/sources.toml`` /
   ``uv.lock`` and ``README.md`` / ``docs/environment.md``.
6. Import-backed frozen-constant parity between code and ``docs/implementation/`` / ``ARCHITECTURE.md``.
7. CuTe inline-PTX math helpers live solely in ``kernels/common/cute_ptx_math.py``.
8. Cross-model private (``_``-prefixed) symbol import ban across all
   ``integrations/{transformers,verl,vllm,veomni}/`` model pairs.
9. ``tools/kernel_benchmark/`` uses ``_input_cache.py`` (``KBENCH_CELL_INPUT_CACHE_DIR``) with
   zero bespoke per-family ``KBENCH_*_INPUT_CACHE_DIR`` environment variables.
10. Complete acyclic layer DAG across ``kernels/``, ``src/``, and
    ``integrations/{transformers,vllm,verl,veomni}/``.
11. Every module listed in ``tests/expected_skips.txt`` exists on disk.
"""

from __future__ import annotations

import ast
import functools
import hashlib
import os
import re
import subprocess
import tomllib
from pathlib import Path

from _shared.repo_ast_cache import (
    REPO_ROOT,
    iter_repo_files as _rglob_sorted,
    parse_ast_cached as _parse_ast,
    read_lines_cached as _read_lines,
    read_text_cached as _read_text,
)

DOCS_ROOT = REPO_ROOT / "docs"
SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
KERNELS_ROOT = SRC_ROOT / "kernels"
INTEGRATIONS_ROOT = SRC_ROOT / "integrations"
VERL_ROOT = INTEGRATIONS_ROOT / "verl"
VLLM_ROOT = INTEGRATIONS_ROOT / "vllm"
VERL_Q38_ROOT = VERL_ROOT / "qwen3_8"
TRANSFORMERS_ROOT = INTEGRATIONS_ROOT / "transformers"
TRANSFORMERS_Q38_ROOT = TRANSFORMERS_ROOT / "qwen3_8"
KBENCH_ROOT = REPO_ROOT / "tools" / "kernel_benchmark"

ACTIVE_ENTRYPOINT_DOCS: tuple[Path, ...] = (
    REPO_ROOT / "README.md",
    REPO_ROOT / "ARCHITECTURE.md",
    REPO_ROOT / "CONTRIBUTING.md",
    REPO_ROOT / "SECURITY.md",
    REPO_ROOT / "experiments" / "README.md",
    REPO_ROOT / "configs" / "rl" / "README.md",
    REPO_ROOT / "tools" / "README.md",
    REPO_ROOT / "patches" / "README.md",
)

# Inline-PTX math helpers whose single source of truth is kernels/common/cute_ptx_math.py.
CUTE_PTX_MATH_HELPERS: frozenset[str] = frozenset(
    {
        "_add_rn",
        "_sub_rn",
        "_mul_rn",
        "_fma_rn",
        "_div_full",
        "_div_approx",
        "_ex2_ftz",
        "_ex2_noftz",
        "_lg2_ftz",
        "_cvt_bf16_rn",
        "_rcp_rn",
        "_nv_log2f",
        "_nv_logf",
    }
)

# Exact retired non-I/O env knobs from docs/implementation/knobs.md.
RETIRED_ENV_KNOBS: frozenset[str] = frozenset(
    {
        # Attention & workspace
        "BATCH_INVARIANT_QWEN35_ATTENTION_BACKEND",
        "BATCH_INVARIANT_QWEN35_ATTENTION_REGION",
        "BATCH_INVARIANT_QWEN35_ATTENTION_WORKSPACE_BYTES",
        "BATCH_INVARIANT_GEMMA4_FULL_ATTENTION_REGION_SIZE",
        "BATCH_INVARIANT_GEMMA4_POSTPROMPT_GRAPH_GUARD",
        # GDN
        "BATCH_INVARIANT_QWEN35",
        "BATCH_INVARIANT_QWEN35_GDN",
        "BATCH_INVARIANT_QWEN35_GDN_KERNEL",
        "BATCH_INVARIANT_QWEN35_GDN_TRAINER_KERNEL",
        "BATCH_INVARIANT_QWEN35_GDN_NATIVE_KERNELS",
        "BATCH_INVARIANT_QWEN35_GDN_PREFILL_STATE",
        "BATCH_INVARIANT_QWEN35_GDN_PC_CLUSTER_SIZE",
        "BATCH_INVARIANT_QWEN35_GDN_PC_MIN_BLOCKS",
        "BATCH_INVARIANT_QWEN35_GDN_PIN_CONFIGS",
        "BATCH_INVARIANT_QWEN35_GDN_CUTE_RECURRENT",
        "BATCH_INVARIANT_QWEN35_GDN_CUTE_PREFILL_BV",
        "BATCH_INVARIANT_QWEN35_GDN_CUTE_PREFILL_THREADS",
        "BATCH_INVARIANT_QWEN35_GDN_CUTE_DECODE_BV",
        "BATCH_INVARIANT_QWEN35_GDN_FLA_BACKWARD",
        "BATCH_INVARIANT_QWEN35_GDN_MATERIALIZED_PREFILL",
        "BATCH_INVARIANT_GDN_FUSED_SPLIT_APPEND",
        "BATCH_INVARIANT_QWEN35_NATIVE_RESYNC_ROWS",
        # MoE, Qwen3.8 QSA/GR, Output, Training & Cache
        "BATCH_INVARIANT_QWEN35_MOE_MAX_TOKENS",
        "BATCH_INVARIANT_QWEN38_MOE_MAX_TOKENS",
        "BATCH_INVARIANT_QWEN35_CHUNKED_OUTPUT",
        "BATCH_INVARIANT_QWEN35_OUTPUT_CHUNK_SIZE",
        "BATCH_INVARIANT_GEMMA4_CHUNKED_OUTPUT",
        "BATCH_INVARIANT_GEMMA4_OUTPUT_CHUNK_SIZE",
        "BATCH_INVARIANT_GEMMA4_TRAINING_OPTIMIZATIONS",
        "BATCH_INVARIANT_QWEN38_QSA_BACKWARD",
        "BATCH_INVARIANT_QWEN38_QSA_SELECTIVE_CHECKPOINT",
        "BATCH_INVARIANT_QWEN38_QSA_CHECKPOINT_MIN_SEQ",
        "BATCH_INVARIANT_QWEN38_GR_FUSED",
        "BATCH_INVARIANT_QWEN38_GR_PDL",
        "BATCH_INVARIANT_QWEN38",
        "BATCH_INVARIANT_QWEN38_TBIK_NVSHMEM_MANIFEST",
        "BATCH_INVARIANT_RL_GATE1_ARTIFACT",
        "BATCH_INVARIANT_RL_GATE1_REQUIRED",
        "BATCH_INVARIANT_RL_OLD_LOGPROB_EVERY",
        "INVARIANT_RL_CUTE_AOT_DIR",
        "INVARIANT_RL_DISABLE_CUTE_AOT",
    }
)

# Forbidden non-I/O legacy env prefixes (outside explicit pure-I/O allowlist).
FORBIDDEN_NON_IO_ENV_PREFIXES: tuple[str, ...] = (
    "TRAINING_DISABLE_",
    "VERL_",
    "GEMMA4_",
)
ALLOWED_PREFIXED_IO_ENV_VARS: frozenset[str] = frozenset(
    {
        # Active upstream VeRL 0.10.0 runtime plugin/module hooks & pure-I/O logger root (not retired knobs).
        "VERL_USE_EXTERNAL_MODULES",
        "VERL_USE_EXTERNAL_PLUGINS",
        "VERL_FILE_LOGGER_ROOT",
    }
)

# Only the unified cell-scoped _input_cache.py env var is permitted in tools/kernel_benchmark/.
ALLOWED_KBENCH_INPUT_CACHE_DIR_VARS: frozenset[str] = frozenset(
    {
        "KBENCH_CELL_INPUT_CACHE_DIR",
    }
)

_LINK_RE = re.compile(r"!?\[[^\]]*\]\(([^)]+)\)")
_LINE_FRAG_RE = re.compile(r"^L(\d+)(?:-L?(\d+))?$")
_INLINE_CODE_RE = re.compile(r"`([^`\n]+)`")
_DOC_PATH_RE = re.compile(
    r"(?<![A-Za-z0-9_./-])"
    r"((?:tests/(?:[A-Za-z0-9_.-]+/)*test_[A-Za-z0-9_./-]+\.py"
    r"|src/invariant_kernel/[A-Za-z0-9_./-]+\.py"
    r"|tools/[A-Za-z0-9_./-]+\.(?:py|sh)))"
)
_ENV_TOKEN_RE = re.compile(
    r"\b((?:BATCH_INVARIANT|INVARIANT_RL|TRAINING_DISABLE|VERL|GEMMA4)_[A-Z0-9_]+)\b"
)
_KBENCH_CACHE_DIR_RE = re.compile(r"\b(KBENCH_[A-Z0-9_]*INPUT_CACHE_DIR)\b")
_HISTORICAL_LINE_RE = re.compile(
    r"\b(pre-deletion|deleted|removed|retired|superseded|historical)\b",
    re.IGNORECASE,
)
_RETIRED_CONTEXT_RE = re.compile(r"\b(retired|no longer read)\b", re.IGNORECASE)
_HEADING_RE = re.compile(r"^#{1,6}\s+(.+)$")
_HEADING_INLINE_CODE_RE = re.compile(r"(`+)(.+?)\1")
_PTX_DEF_PREFILTER_RE = re.compile(
    r"\bdef\s+(?:" + "|".join(sorted(CUTE_PTX_MATH_HELPERS)) + r")\b"
)


@functools.lru_cache(maxsize=None)
def _markdown_heading_slugs(path: Path) -> frozenset[str]:
    """Return GitHub-flavored heading anchor slugs (with duplicate suffixes) for a markdown file."""
    counts: dict[str, int] = {}
    slugs: set[str] = set()
    in_fence = False
    for line in _read_lines(path):
        stripped = line.strip()
        if stripped.startswith(("```", "~~~")):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        match = _HEADING_RE.match(line)
        if not match:
            continue
        raw = match.group(1).strip().rstrip("#").strip()
        code_spans: list[str] = []

        def _stash_code(code_match: re.Match[str]) -> str:
            idx = len(code_spans)
            span = code_match.group(2)
            if len(span) >= 2 and span[0] == " " and span[-1] == " " and span.strip():
                span = span[1:-1]
            code_spans.append(span)
            return f"\x00CODE{idx}\x00"

        raw = _HEADING_INLINE_CODE_RE.sub(_stash_code, raw)
        raw = re.sub(r"!?\[([^\]]*)\]\([^)]+\)", r"\1", raw)
        raw = re.sub(r"[*~]", "", raw)
        raw = re.sub(r"(?<![\w\x00])_+(?=\S)|(?<=\S)_+(?![\w\x00])", "", raw)
        for idx, content in enumerate(code_spans):
            raw = raw.replace(f"\x00CODE{idx}\x00", content)
        raw = re.sub(r"[^\w\s-]", "", raw.lower())
        # GitHub-flavored heading slugs convert each space individually to '-' (preserving '--').
        base = raw.replace(" ", "-")
        seen = counts.get(base, 0)
        slugs.add(base if seen == 0 else f"{base}-{seen}")
        counts[base] = seen + 1
    return frozenset(slugs)


def _knobs_doc_retired_vars() -> frozenset[str]:
    knobs_path = DOCS_ROOT / "implementation" / "knobs.md"
    text = _read_text(knobs_path)
    marker = "## Retired environment knobs"
    assert marker in text, f"Missing '{marker}' section in {knobs_path.relative_to(REPO_ROOT)}"
    retired_section = text.split(marker, 1)[1]
    return frozenset(re.findall(r"`([A-Z][A-Z0-9_]+)`", retired_section))


def _paragraph_around(lines: tuple[str, ...], index: int) -> str:
    """Return the enclosing table row or contiguous markdown paragraph for 0-based ``index``."""
    line = lines[index]
    if line.lstrip().startswith("|"):
        return line
    start = index
    while start > 0 and lines[start - 1].strip() and not lines[start - 1].lstrip().startswith(("#", "|", "```", "~~~")):
        start -= 1
    end = index
    while end + 1 < len(lines) and lines[end + 1].strip() and not lines[end + 1].lstrip().startswith(("#", "|", "```", "~~~")):
        end += 1
    return " ".join(part.strip() for part in lines[start : end + 1])


def _resolve_import_from(py_path: Path, node: ast.ImportFrom) -> str:
    """Resolve an ``ast.ImportFrom`` (absolute or relative) to its dotted module path."""
    if node.level == 0:
        return node.module or ""
    pkg_parts = list(py_path.relative_to(REPO_ROOT / "src").parent.parts)
    ascend = node.level - 1
    if ascend > len(pkg_parts):
        return node.module or ""
    base = pkg_parts[: len(pkg_parts) - ascend]
    if node.module:
        base.extend(node.module.split("."))
    return ".".join(base)


def _matches_module_prefix(target: str, forbidden_prefixes: tuple[str, ...]) -> bool:
    return any(
        target == prefix or target.startswith(prefix + ".")
        for prefix in forbidden_prefixes
    )


def _find_forbidden_imports(
    root: Path,
    forbidden_prefixes: tuple[str, ...],
) -> list[str]:
    """Return AST violations for absolute or relative imports matching ``forbidden_prefixes``."""
    violations: list[str] = []
    for py_path in _rglob_sorted(root, "*.py"):
        rel = py_path.relative_to(REPO_ROOT).as_posix()
        tree = _parse_ast(py_path)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    if _matches_module_prefix(alias.name, forbidden_prefixes):
                        violations.append(f"{rel}:{node.lineno}: `import {alias.name}`")
            elif isinstance(node, ast.ImportFrom):
                resolved = _resolve_import_from(py_path, node)
                if _matches_module_prefix(resolved, forbidden_prefixes):
                    names = ", ".join(a.name for a in node.names)
                    violations.append(
                        f"{rel}:{node.lineno}: `from {resolved} import {names}`"
                    )
                    continue
                for alias in node.names:
                    if alias.name == "*":
                        continue
                    target = f"{resolved}.{alias.name}" if resolved else alias.name
                    if _matches_module_prefix(target, forbidden_prefixes):
                        violations.append(
                            f"{rel}:{node.lineno}: `from {resolved} import {alias.name}` "
                            f"(resolves to `{target}`)"
                        )
    return violations


@functools.lru_cache(maxsize=1)
def _git_tracked_files() -> tuple[str, ...]:
    """Return sorted repo-relative POSIX paths from ``git ls-files`` (with scandir fallback)."""
    if (REPO_ROOT / ".git").exists():
        try:
            listed = subprocess.run(
                ["git", "-C", str(REPO_ROOT), "ls-files", "-z"],
                check=True,
                capture_output=True,
                env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
            )
            return tuple(
                sorted(
                    raw.decode("utf-8", errors="replace")
                    for raw in listed.stdout.split(b"\0")
                    if raw
                )
            )
        except (OSError, subprocess.CalledProcessError):
            pass
    top_skip = {"build", "dist", "outputs", "results", "models", "data"}
    rels: list[str] = []
    for p in _rglob_sorted(
        REPO_ROOT,
        "*",
        skip_dirs=frozenset(
            {
                ".git",
                "__pycache__",
                ".pytest_cache",
                ".mypy_cache",
                ".ruff_cache",
                ".venv",
                "venv",
            }
        ),
    ):
        rel = p.relative_to(REPO_ROOT).as_posix()
        top = rel.split("/", 1)[0]
        if top in top_skip or top.endswith(".egg-info"):
            continue
        rels.append(rel)
    return tuple(sorted(rels))


class TestDocsIntegrityContract:
    def test_docs_relative_links_and_line_ranges_valid(self) -> None:
        """Every relative markdown link and #Lstart-Lend range across docs, src READMEs, and root/entrypoint docs must resolve."""
        errors: list[str] = []
        md_files = (
            *_rglob_sorted(DOCS_ROOT, "*.md"),
            *_rglob_sorted(SRC_ROOT, "README.md"),
            *(p for p in ACTIVE_ENTRYPOINT_DOCS if p.is_file()),
        )
        for doc_path in md_files:
            rel_doc = doc_path.relative_to(REPO_ROOT).as_posix()
            in_fence = False
            for lineno, line in enumerate(_read_lines(doc_path), 1):
                if line.strip().startswith(("```", "~~~")):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                # Strip inline backtick spans so prose examples are not mistaken for markdown links.
                clean_line = _INLINE_CODE_RE.sub("", line)
                for match in _LINK_RE.finditer(clean_line):
                    raw_target = match.group(1).strip().split()[0].strip("<>")
                    if not raw_target or raw_target.startswith(("http://", "https://", "mailto:")):
                        continue
                    path_part, _, fragment = raw_target.partition("#")
                    if not path_part:
                        target = doc_path
                    else:
                        target = Path(os.path.normpath(str(doc_path.parent / path_part)))
                    if not target.exists():
                        errors.append(
                            f"{rel_doc}:{lineno}: broken link ({raw_target}) -> missing {target.relative_to(REPO_ROOT) if target.is_relative_to(REPO_ROOT) else target}"
                        )
                        continue
                    if not fragment:
                        continue
                    line_match = _LINE_FRAG_RE.match(fragment)
                    if line_match:
                        if not target.is_file():
                            errors.append(
                                f"{rel_doc}:{lineno}: line range #{fragment} on non-file target {raw_target}"
                            )
                            continue
                        start_line = int(line_match.group(1))
                        end_line = int(line_match.group(2)) if line_match.group(2) else start_line
                        nlines = len(_read_lines(target))
                        if start_line < 1 or end_line < start_line or end_line > nlines:
                            errors.append(
                                f"{rel_doc}:{lineno}: out-of-bounds line range ({raw_target}); "
                                f"requested L{start_line}-L{end_line}, target has {nlines} lines"
                            )
                    elif target.is_file() and target.suffix == ".md":
                        if fragment not in _markdown_heading_slugs(target):
                            errors.append(
                                f"{rel_doc}:{lineno}: missing heading anchor #{fragment} in {raw_target}"
                            )

        assert not errors, "Broken docs/README links or line ranges:\n" + "\n".join(f"  - {e}" for e in errors)

    def test_src_readmes_backticked_repo_paths_exist(self) -> None:
        """Backticked repo paths (docs/, results/, tools/, tests/, src/) in src/**/README.md must exist."""
        readme_path_re = re.compile(
            r"(?<![A-Za-z0-9_./-])"
            r"((?:docs|results|tools|tests|src)/[A-Za-z0-9_./-]+\.(?:md|py|toml|json|yaml|yml|sh))"
        )
        missing: list[str] = []
        for readme_path in _rglob_sorted(SRC_ROOT, "README.md"):
            rel_doc = readme_path.relative_to(REPO_ROOT).as_posix()
            in_fence = False
            for lineno, line in enumerate(_read_lines(readme_path), 1):
                if line.strip().startswith(("```", "~~~")):
                    in_fence = not in_fence
                    continue
                if in_fence or _HISTORICAL_LINE_RE.search(line):
                    continue
                for code_match in _INLINE_CODE_RE.finditer(line):
                    span = code_match.group(1)
                    for path_match in readme_path_re.finditer(span):
                        cand = path_match.group(1)
                        if any(ch in cand for ch in ("*", "{", "<")):
                            continue
                        if not (REPO_ROOT / cand).exists():
                            missing.append(f"{rel_doc}:{lineno}: `{cand}` does not exist on disk")

        assert not missing, (
            "Dead backticked repo paths referenced in src/**/README.md:\n"
            + "\n".join(f"  - {m}" for m in missing)
        )

    def test_docs_moe_quack_cutoffs_match_sm100_swiglu_constants(self) -> None:
        """Import-backed constant parity: documented quack_cutoff values match sm100_swiglu.py."""
        from invariant_kernel.kernels.common.moe.sm100_swiglu import (
            QWEN35_SM100_MOE,
            QWEN38_COMPLETE_SM100_MOE,
            QWEN38_LOCAL_SM100_MOE,
        )

        q35 = QWEN35_SM100_MOE.quack_cutoff
        q38_local = QWEN38_LOCAL_SM100_MOE.quack_cutoff
        q38_complete = QWEN38_COMPLETE_SM100_MOE.quack_cutoff

        moe_doc = _read_text(DOCS_ROOT / "implementation" / "moe.md")
        expected_summary = (
            f"(`quack_cutoff={q35}` on Q35, `{q38_local}` on Q38 128E local, "
            f"`{q38_complete}` on Q38 512E complete)"
        )
        assert expected_summary in moe_doc, (
            f"docs/implementation/moe.md quack_cutoff summary drifted from sm100_swiglu.py; "
            f"expected {expected_summary!r}"
        )
        expected_below_re = re.compile(
            rf"Below `quack_cutoff` \(`M < {q35}` on Qwen3\.5; `M < {q38_local}` on Qwen3\.8 128E local "
            rf"and `M < {q38_complete}` on\s+Qwen3\.8 512E complete\)"
        )
        assert expected_below_re.search(moe_doc), (
            "docs/implementation/moe.md 'Below quack_cutoff' clause drifted from sm100_swiglu.py "
            f"(expected Q35={q35}, Q38 local={q38_local}, Q38 complete={q38_complete})"
        )

    def test_docs_backticked_tests_and_src_paths_exist(self) -> None:
        """Backticked tests/test_*.py and src/invariant_kernel/*.py paths in active docs must exist."""
        missing: list[str] = []
        md_files = (
            *_rglob_sorted(DOCS_ROOT, "*.md"),
            *(p for p in ACTIVE_ENTRYPOINT_DOCS if p.is_file()),
        )
        for doc_path in md_files:
            rel_doc = doc_path.relative_to(REPO_ROOT).as_posix()
            is_history_tolerant = rel_doc.startswith("docs/optimizations/")
            in_fence = False
            for lineno, line in enumerate(_read_lines(doc_path), 1):
                if line.strip().startswith(("```", "~~~")):
                    in_fence = not in_fence
                    continue
                if in_fence:
                    continue
                if _HISTORICAL_LINE_RE.search(line) and (
                    is_history_tolerant or "pre-deletion" in line.lower() or "historical" in line.lower()
                ):
                    continue
                for code_match in _INLINE_CODE_RE.finditer(line):
                    span = code_match.group(1)
                    for path_match in _DOC_PATH_RE.finditer(span):
                        cand = path_match.group(1)
                        if any(ch in cand for ch in ("*", "{", "<")):
                            continue
                        if not (REPO_ROOT / cand).exists():
                            missing.append(f"{rel_doc}:{lineno}: `{cand}` does not exist on disk")

        assert not missing, "Dead test/src paths referenced in active docs:\n" + "\n".join(f"  - {m}" for m in missing)

    def test_docs_no_active_retired_env_knobs(self) -> None:
        """Retired docs/implementation/knobs.md knobs must not appear as active/live instructions in active docs."""
        knobs_retired = _knobs_doc_retired_vars()
        assert RETIRED_ENV_KNOBS <= knobs_retired, (
            f"RETIRED_ENV_KNOBS out of sync with docs/implementation/knobs.md; "
            f"missing from knobs.md: {sorted(RETIRED_ENV_KNOBS - knobs_retired)}"
        )
        all_retired = RETIRED_ENV_KNOBS | knobs_retired

        violations: list[str] = []
        md_files = (
            *_rglob_sorted(DOCS_ROOT, "*.md"),
            *(p for p in ACTIVE_ENTRYPOINT_DOCS if p.is_file()),
        )
        for doc_path in md_files:
            rel_doc = doc_path.relative_to(REPO_ROOT).as_posix()
            if rel_doc.startswith("docs/optimizations/"):
                continue
            lines = _read_lines(doc_path)
            in_retired_section = False
            in_fence = False
            for idx, line in enumerate(lines):
                lineno = idx + 1
                stripped = line.strip()
                if stripped.startswith(("```", "~~~")):
                    in_fence = not in_fence
                    continue
                if not in_fence and stripped.startswith("#"):
                    in_retired_section = "retired" in stripped.lower()
                if in_retired_section:
                    continue
                for match in _ENV_TOKEN_RE.finditer(line):
                    var = match.group(1)
                    is_retired = var in all_retired or (
                        var.startswith(FORBIDDEN_NON_IO_ENV_PREFIXES)
                        and var not in ALLOWED_PREFIXED_IO_ENV_VARS
                    )
                    if not is_retired:
                        continue
                    if in_fence:
                        violations.append(
                            f"{rel_doc}:{lineno}: retired knob `{var}` in code block: {stripped}"
                        )
                        continue
                    # Active assignment (`VAR=1`, `export VAR=...`) is always disallowed outside Retired sections.
                    if re.search(rf"\b(?:export\s+)?{re.escape(var)}\s*=", line):
                        violations.append(
                            f"{rel_doc}:{lineno}: active assignment to retired knob `{var}`: {stripped}"
                        )
                        continue
                    paragraph = _paragraph_around(lines, idx)
                    if not _RETIRED_CONTEXT_RE.search(paragraph):
                        violations.append(
                            f"{rel_doc}:{lineno}: retired knob `{var}` mentioned as active (no explicit retirement notice): {stripped}"
                        )

        assert not violations, (
            "Retired environment knobs (docs/implementation/knobs.md) referenced as active in docs/:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_directory_to_index_parity(self) -> None:
        """Every runbook, benchmark, optimization, implementation doc, and tracked experiment must appear in its index."""
        errors: list[str] = []

        docs_index = _read_text(DOCS_ROOT / "README.md")
        for p in sorted((DOCS_ROOT / "runbooks").glob("*.md")):
            if f"runbooks/{p.name}" not in docs_index:
                errors.append(f"docs/runbooks/{p.name} missing from docs/README.md")

        bench_index = _read_text(DOCS_ROOT / "benchmarks" / "README.md")
        public_bench_models = frozenset(
            {"gemma4", "qwen35", "qwen38", "qwen4_35b", "glm5", "inkling2", "deepseek_v41"}
        )
        for p in sorted((DOCS_ROOT / "benchmarks").glob("*/*.md")):
            if p.parent.name not in public_bench_models:
                continue
            rel_b = p.relative_to(DOCS_ROOT / "benchmarks").as_posix()
            if rel_b not in bench_index:
                errors.append(f"docs/benchmarks/{rel_b} missing from docs/benchmarks/README.md")

        opts_index = _read_text(DOCS_ROOT / "optimizations" / "README.md")
        for p in sorted((DOCS_ROOT / "optimizations").glob("*.md")):
            if p.name != "README.md" and p.name not in opts_index:
                errors.append(f"docs/optimizations/{p.name} missing from docs/optimizations/README.md")

        arch_doc = _read_text(REPO_ROOT / "ARCHITECTURE.md")
        for p in sorted((DOCS_ROOT / "implementation").glob("*.md")):
            if f"docs/implementation/{p.name}" not in arch_doc:
                errors.append(f"docs/implementation/{p.name} missing from ARCHITECTURE.md")
            if f"implementation/{p.name}" not in docs_index:
                errors.append(f"docs/implementation/{p.name} missing from docs/README.md")

        exp_index = _read_text(REPO_ROOT / "experiments" / "README.md")
        tracked_exp = [rel for rel in _git_tracked_files() if rel.startswith("experiments/")]
        exp_dirs = sorted(
            {
                part.split("/", 2)[1]
                for part in tracked_exp
                if part.startswith("experiments/2026-") and "/" in part[len("experiments/") :]
            }
        )
        for d in exp_dirs:
            if d not in exp_index:
                errors.append(f"experiments/{d} missing from experiments/README.md")

        assert not errors, "Directory-to-index parity violation(s):\n" + "\n".join(f"  - {e}" for e in errors)

    def test_docs_frozen_constants_match_code(self) -> None:
        """Import-backed parity for core frozen arithmetic and staging constants."""
        from invariant_kernel.integrations.verl._output_policy_base import DEFAULT_OUTPUT_CHUNK_SIZE
        from invariant_kernel.kernels.common.dist_p2p import DEFAULT_SYMM_MAX_BYTES
        from invariant_kernel.kernels.qwen35.attention_config import QWEN35_ATTENTION_REGION

        assert QWEN35_ATTENTION_REGION == 512
        assert DEFAULT_OUTPUT_CHUNK_SIZE == 1024
        assert DEFAULT_SYMM_MAX_BYTES == 40 * 1024 * 1024

        knobs_doc = _read_text(DOCS_ROOT / "implementation" / "knobs.md")
        arch_doc = _read_text(REPO_ROOT / "ARCHITECTURE.md")
        moe_doc = _read_text(DOCS_ROOT / "implementation" / "moe.md")

        assert f"QWEN35_ATTENTION_REGION = {QWEN35_ATTENTION_REGION}" in knobs_doc
        assert f"DEFAULT_OUTPUT_CHUNK_SIZE = {DEFAULT_OUTPUT_CHUNK_SIZE}" in knobs_doc
        assert f"R = {QWEN35_ATTENTION_REGION}" in arch_doc
        assert f"DEFAULT_SYMM_MAX_BYTES = {DEFAULT_SYMM_MAX_BYTES // (1024 * 1024)} MiB" in moe_doc

    def test_disk_to_readme_parity(self) -> None:
        """Tracked tools/, configs/rl/, patches/, and tests/ boundaries must match their owning README/docs."""
        tracked_files = _git_tracked_files()
        errors: list[str] = []

        # 1. tools/*.{py,sh} (excluding package __init__.py) and tools/<subdir>/ in tools/README.md
        tools_readme = _read_text(REPO_ROOT / "tools" / "README.md")
        top_tool_scripts = sorted(
            rel
            for rel in tracked_files
            if rel.startswith("tools/")
            and rel.count("/") == 1
            and rel.endswith((".py", ".sh"))
            and Path(rel).name != "__init__.py"
        )
        assert top_tool_scripts, "Expected top-level scripts under tools/"
        for rel in top_tool_scripts:
            fname = Path(rel).name
            if fname not in tools_readme:
                errors.append(f"{rel} missing from tools/README.md")

        tool_subdirs = sorted(
            {
                rel.split("/", 2)[1]
                for rel in tracked_files
                if rel.startswith("tools/") and rel.count("/") >= 2
            }
        )
        assert tool_subdirs, "Expected subdirectories under tools/"
        for subdir in tool_subdirs:
            if f"{subdir}/" not in tools_readme:
                errors.append(f"tools/{subdir}/ missing from tools/README.md")

        # 2. configs/rl/{models,datasets,arms,recipes}/*.yaml in configs/rl/README.md
        configs_readme = _read_text(REPO_ROOT / "configs" / "rl" / "README.md")
        rl_yamls = sorted(
            rel
            for rel in tracked_files
            if rel.startswith(
                (
                    "configs/rl/models/",
                    "configs/rl/datasets/",
                    "configs/rl/arms/",
                    "configs/rl/recipes/",
                )
            )
            and rel.endswith(".yaml")
        )
        assert rl_yamls, "Expected tracked YAML files under configs/rl/{models,datasets,arms,recipes}/"
        for rel in rl_yamls:
            stem = Path(rel).stem
            if not re.search(
                rf"(?<![A-Za-z0-9_]){re.escape(stem)}(?:\.yaml)?(?![A-Za-z0-9_])",
                configs_readme,
            ):
                errors.append(f"{rel} missing from configs/rl/README.md")

        # 3. patches/<subdir>/ in patches/README.md
        patches_readme = _read_text(REPO_ROOT / "patches" / "README.md")
        patch_subdirs = sorted(
            {
                rel.split("/", 2)[1]
                for rel in tracked_files
                if rel.startswith("patches/") and rel.count("/") >= 2
            }
        )
        assert patch_subdirs, "Expected patch subdirectories under patches/"
        for subdir in patch_subdirs:
            if f"{subdir}/" not in patches_readme:
                errors.append(f"patches/{subdir}/ missing from patches/README.md")

        # 4. tests/{contracts,kernels,trainer,verl,vllm}/ in docs/testing.md
        testing_doc = _read_text(DOCS_ROOT / "testing.md")
        test_boundary_subdirs = sorted(
            {
                rel.split("/", 2)[1]
                for rel in tracked_files
                if rel.startswith("tests/")
                and rel.count("/") >= 2
                and not rel.split("/", 2)[1].startswith("_")
            }
        )
        assert set(test_boundary_subdirs) >= {"contracts", "kernels", "trainer", "verl", "vllm"}, (
            f"Unexpected tests/ boundary subdirs: {test_boundary_subdirs}"
        )
        for subdir in test_boundary_subdirs:
            if f"{subdir}/" not in testing_doc:
                errors.append(f"tests/{subdir}/ missing from docs/testing.md")

        assert not errors, "Disk-to-README parity violation(s):\n" + "\n".join(
            f"  - {e}" for e in errors
        )

    def test_code_to_doc_version_currency(self) -> None:
        """Pinned versions in pyproject.toml / provenance/sources.toml / uv.lock must match core docs."""
        pyproject = tomllib.loads(_read_text(REPO_ROOT / "pyproject.toml"))
        sources = tomllib.loads(_read_text(REPO_ROOT / "provenance" / "sources.toml"))
        uv_lock_sha_prefix = hashlib.sha256(
            (REPO_ROOT / "uv.lock").read_bytes()
        ).hexdigest()[:16]

        pins: dict[str, str] = {}
        for deps in pyproject["project"]["optional-dependencies"].values():
            for dep in deps:
                m = re.match(r"^([A-Za-z0-9_.-]+)(?:\[[^\]]+\])?==([^\s;]+)$", dep.strip())
                if m:
                    pins[m.group(1).lower()] = m.group(2)

        upstream = sources["upstream"]
        env_pins = sources["environment"]
        vllm_ver = pins["vllm"]
        verl_ver = pins["verl"]
        veomni_ver = upstream["veomni"]["version"]
        transformers_ver = pins["transformers"]
        torch_ver = pins["torch"]
        triton_ver = pins["triton"]
        fa4_ver = pins["flash-attn-4"]
        cutlass_ver = pins["nvidia-cutlass-dsl"]
        quack_ver = pins["quack-kernels"]
        flashinfer_ver = pins["flashinfer-python"]
        vllm_rev = upstream["vllm"]["revision"]
        verl_rev = upstream["verl"]["revision"]
        veomni_rev = upstream["veomni"]["revision"]
        deep_gemm_rev = upstream["deep_gemm"]["revision"]

        errors: list[str] = []

        # Sanity cross-check between pyproject.toml and provenance/sources.toml
        for label, a, b in (
            ("vllm", vllm_ver, upstream["vllm"]["version"]),
            ("verl", verl_ver, upstream["verl"]["version"]),
            ("transformers", transformers_ver, upstream["transformers"]["version"]),
            ("torch", torch_ver, env_pins["torch"]),
            ("triton", triton_ver, env_pins["triton"]),
            ("flash-attn-4", fa4_ver, env_pins["flash_attn_4"]),
            ("nvidia-cutlass-dsl", cutlass_ver, env_pins["cutlass_dsl"]),
            ("quack-kernels", quack_ver, env_pins["quack_kernels"]),
            ("flashinfer-python", flashinfer_ver, env_pins["flashinfer"]),
        ):
            if a != b:
                errors.append(
                    f"pyproject.toml vs provenance/sources.toml mismatch for {label}: {a!r} != {b!r}"
                )

        # 1. README.md core stack versions
        readme_text = _read_text(REPO_ROOT / "README.md")
        readme_checks = (
            ("vllm", vllm_ver, rf"vLLM\s*\(`?{re.escape(vllm_ver)}`?\)"),
            ("verl", verl_ver, rf"VeRL\s*\(`?{re.escape(verl_ver)}`?\)"),
            ("veomni", veomni_ver, rf"VeOmni\s*\(`?{re.escape(veomni_ver)}`?\)"),
            ("flash-attn-4", fa4_ver, rf"FlashAttention-4\s*\(`?{re.escape(fa4_ver)}`?\)"),
            ("nvidia-cutlass-dsl", cutlass_ver, rf"CUTLASS DSL\s*\(`?{re.escape(cutlass_ver)}`?\)"),
            ("deep-gemm rev", deep_gemm_rev[:8], rf"DeepGEMM\s*\(`?{re.escape(deep_gemm_rev[:8])}`?\)"),
        )
        for label, expected, pattern in readme_checks:
            if not re.search(pattern, readme_text):
                errors.append(f"README.md missing or drifted {label} pin `{expected}`")

        # 2. docs/environment.md full lock table + uv.lock SHA-256 prefix
        env_text = _read_text(DOCS_ROOT / "environment.md")
        env_checks = (
            (
                "torch/triton/transformers",
                f"{torch_ver}/{triton_ver}/{transformers_ver}",
                rf"torch\s*/\s*triton\s*/\s*transformers\s*\|\s*{re.escape(torch_ver)}\s*/\s*{re.escape(triton_ver)}\s*/\s*{re.escape(transformers_ver)}",
            ),
            (
                "vllm",
                f"{vllm_ver} ({vllm_rev[:7]})",
                rf"vLLM\s*\|\s*[^|\n]*\b{re.escape(vllm_ver)}\b[^|\n]*`?{re.escape(vllm_rev[:7])}`?",
            ),
            (
                "flashinfer-python",
                flashinfer_ver,
                rf"`flashinfer-python(?:\[[^\]]+\])?`\s+{re.escape(flashinfer_ver)}\b",
            ),
            (
                "deep-gemm",
                deep_gemm_rev[:8],
                rf"DeepGEMM\s*\|\s*`?{re.escape(deep_gemm_rev[:8])}`?",
            ),
            (
                "verl",
                f"{verl_ver} ({verl_rev[:7]})",
                rf"`verl`\s+{re.escape(verl_ver)}\b[^|\n]*`?{re.escape(verl_rev[:7])}`?",
            ),
            (
                "veomni",
                f"{veomni_ver} ({veomni_rev[:7]})",
                rf"`veomni`\s+{re.escape(veomni_ver)}\b[^|\n]*`?{re.escape(veomni_rev[:7])}`?",
            ),
            (
                "flash-attn-4",
                fa4_ver,
                rf"`flash-attn-4(?:\[[^\]]+\])?`\s+{re.escape(fa4_ver)}\b",
            ),
            (
                "nvidia-cutlass-dsl",
                cutlass_ver,
                rf"`nvidia-cutlass-dsl(?:\[[^\]]+\])?`\s+{re.escape(cutlass_ver)}\b",
            ),
            (
                "quack-kernels",
                quack_ver,
                rf"`quack-kernels`\s+{re.escape(quack_ver)}\b",
            ),
            (
                "uv.lock SHA-256 prefix",
                uv_lock_sha_prefix,
                rf"SHA-256\s+`{re.escape(uv_lock_sha_prefix)}",
            ),
        )
        for label, expected, pattern in env_checks:
            if not re.search(pattern, env_text):
                errors.append(f"docs/environment.md missing or drifted {label} pin `{expected}`")

        assert not errors, "Code-to-doc version currency violation(s):\n" + "\n".join(
            f"  - {e}" for e in errors
        )

    def test_optimizations_docs_retained_and_rejected_section_schema(self) -> None:
        """docs/optimizations/*.md must keep Retained vs Rejected entries in their matching sections."""
        opt_dir = DOCS_ROOT / "optimizations"
        assert opt_dir.is_dir(), "Missing docs/optimizations/"
        errors: list[str] = []
        for md_path in sorted(opt_dir.glob("*.md")):
            if md_path.name == "README.md":
                continue
            rel = md_path.relative_to(REPO_ROOT).as_posix()
            section: str | None = None
            for lineno, line in enumerate(_read_lines(md_path), 1):
                if line.startswith("## "):
                    section = line[3:].strip()
                elif section and "Rejected" in section and (
                    line.startswith("- **Impact & Tradeoffs**")
                    or line.startswith("- **Technique & Mechanism**")
                ):
                    errors.append(
                        f"{rel}:{lineno}: Retained field `{line.split(' —', 1)[0]}` misplaced under `## {section}`"
                    )
                elif section and "Retained" in section and (
                    line.startswith("- **Why Rejected**")
                    or line.startswith("- **Reopen Condition**")
                ):
                    errors.append(
                        f"{rel}:{lineno}: Rejected field `{line.split(' —', 1)[0]}` misplaced under `## {section}`"
                    )

        assert not errors, (
            "Misplaced Retained/Rejected entries found in docs/optimizations/:\n"
            + "\n".join(f"  - {e}" for e in errors)
        )


class TestReuseAntiRegressionContract:
    def test_cute_ptx_math_helpers_defined_only_in_shared_module(self) -> None:
        """Inline-PTX math helpers must be defined solely in kernels/common/cute_ptx_math.py."""
        canonical = KERNELS_ROOT / "common" / "cute_ptx_math.py"
        assert canonical.is_file(), f"Missing canonical shared module: {canonical.relative_to(REPO_ROOT)}"

        canonical_defs = {
            node.name
            for node in ast.walk(_parse_ast(canonical))
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
        }
        missing_canonical = sorted(CUTE_PTX_MATH_HELPERS - canonical_defs)
        assert not missing_canonical, (
            f"Canonical kernels/common/cute_ptx_math.py missing helpers: {missing_canonical}"
        )

        duplicates: list[str] = []
        for py_path in _rglob_sorted(KERNELS_ROOT, "*.py"):
            rel = py_path.relative_to(KERNELS_ROOT).as_posix()
            if rel == "common/cute_ptx_math.py" or rel.startswith("gdn/fla/"):
                continue
            if not _PTX_DEF_PREFILTER_RE.search(_read_text(py_path)):
                continue
            tree = _parse_ast(py_path)
            for node in ast.walk(tree):
                if (
                    isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
                    and node.name in CUTE_PTX_MATH_HELPERS
                ):
                    duplicates.append(
                        f"src/invariant_kernel/kernels/{rel}:{node.lineno}: duplicate def `{node.name}` "
                        "(import from invariant_kernel.kernels.common.cute_ptx_math instead)"
                    )

        assert not duplicates, (
            "Duplicate CuTe inline-PTX math helper definitions found outside common/cute_ptx_math.py:\n"
            + "\n".join(f"  - {d}" for d in duplicates)
        )

    def test_verl_qwen38_does_not_import_private_qwen35_symbols(self) -> None:
        """All integrations/{transformers,verl,vllm,veomni}/ model packages must not import private (_) symbols from another model."""
        models = ("deepseek_v41", "gemma4", "glm5", "inkling2", "qwen3_5", "qwen3_8")
        backends = ("transformers", "verl", "vllm", "veomni")
        violations: list[str] = []

        for backend in backends:
            backend_root = INTEGRATIONS_ROOT / backend
            if not backend_root.is_dir():
                continue
            for src_model in models:
                model_files: list[Path] = []
                model_dir = backend_root / src_model
                if model_dir.is_dir():
                    model_files.extend(_rglob_sorted(model_dir, "*.py"))
                model_mod = backend_root / f"{src_model}.py"
                if model_mod.is_file():
                    model_files.append(model_mod)
                if backend == "veomni":
                    model_files.extend(sorted(backend_root.glob(f"verl_{src_model}*.py")))
                if not model_files:
                    continue

                other_models = tuple(m for m in models if m != src_model)
                other_prefixes = tuple(
                    prefix
                    for ob in backends
                    for om in other_models
                    for prefix in (
                        (
                            f"invariant_kernel.integrations.{ob}.{om}",
                            f"invariant_kernel.integrations.{ob}.verl_{om}",
                            f"invariant_kernel.integrations.{ob}.verl_{om}_fp8",
                        )
                        if ob == "veomni"
                        else (f"invariant_kernel.integrations.{ob}.{om}",)
                    )
                )

                for py_path in model_files:
                    text = _read_text(py_path)
                    if not any(om in text for om in other_models):
                        continue
                    rel = py_path.relative_to(REPO_ROOT).as_posix()
                    tree = _parse_ast(py_path)
                    for node in ast.walk(tree):
                        if isinstance(node, ast.Import):
                            for alias in node.names:
                                for prefix in other_prefixes:
                                    if alias.name.startswith(prefix + "."):
                                        tail_segs = alias.name[len(prefix) + 1 :].split(".")
                                        if any(seg.startswith("_") for seg in tail_segs):
                                            violations.append(
                                                f"{rel}:{node.lineno}: private cross-model import `{alias.name}` "
                                                "(promote to a public helper or shared _*_base.py module)"
                                            )
                            continue
                        if not isinstance(node, ast.ImportFrom):
                            continue
                        resolved = _resolve_import_from(py_path, node)
                        matched_prefix = next(
                            (p for p in other_prefixes if resolved == p or resolved.startswith(p + ".")),
                            None,
                        )
                        if matched_prefix is None:
                            continue
                        if resolved.startswith(matched_prefix + "."):
                            tail_segs = resolved[len(matched_prefix) + 1 :].split(".")
                            if any(seg.startswith("_") for seg in tail_segs):
                                violations.append(
                                    f"{rel}:{node.lineno}: cross-model import from private submodule `{resolved}` "
                                    "(promote to a public helper or shared _*_base.py module)"
                                )
                        for alias in node.names:
                            if alias.name.startswith("_"):
                                violations.append(
                                    f"{rel}:{node.lineno}: private cross-model import `{alias.name}` from `{resolved}` "
                                    "(promote to a public helper or shared _*_base.py module)"
                                )

        assert not violations, (
            "Private cross-model imports found across integrations/{transformers,verl,vllm,veomni}/:\n"
            + "\n".join(f"  - {v}" for v in sorted(set(violations)))
        )

    def test_kernels_never_imports_integrations_or_models(self) -> None:
        """src/invariant_kernel/kernels/ must remain strictly below integrations/ and models/."""
        assert KERNELS_ROOT.is_dir(), f"Missing {KERNELS_ROOT.relative_to(REPO_ROOT)}"
        forbidden = (
            "invariant_kernel.integrations",
            "invariant_kernel.models",
        )
        violations = _find_forbidden_imports(KERNELS_ROOT, forbidden)
        assert not violations, (
            "Acyclic layer DAG violation: kernels/ must not import integrations/ or models/:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_src_never_imports_tools_entry_or_tests(self) -> None:
        """src/invariant_kernel/ runtime package must never import tools/, entry/, or tests/."""
        assert SRC_ROOT.is_dir(), f"Missing {SRC_ROOT.relative_to(REPO_ROOT)}"
        violations = _find_forbidden_imports(SRC_ROOT, ("tools", "entry", "tests"))
        assert not violations, (
            "Acyclic layer DAG violation: src/invariant_kernel/ must not import tools/, entry/, or tests/:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_integrations_vllm_never_imports_verl_or_veomni(self) -> None:
        """src/invariant_kernel/integrations/vllm/ must not import integrations/{verl,veomni}/."""
        assert VLLM_ROOT.is_dir(), f"Missing {VLLM_ROOT.relative_to(REPO_ROOT)}"
        forbidden = (
            "invariant_kernel.integrations.verl",
            "invariant_kernel.integrations.veomni",
        )
        violations = _find_forbidden_imports(VLLM_ROOT, forbidden)
        assert not violations, (
            "Acyclic layer DAG violation: integrations/vllm/ must not import integrations.{verl,veomni}:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_integrations_verl_never_imports_veomni(self) -> None:
        """src/invariant_kernel/integrations/verl/ must not import integrations/veomni/."""
        assert VERL_ROOT.is_dir(), f"Missing {VERL_ROOT.relative_to(REPO_ROOT)}"
        violations = _find_forbidden_imports(
            VERL_ROOT, ("invariant_kernel.integrations.veomni",)
        )
        assert not violations, (
            "Acyclic layer DAG violation: integrations/verl/ must not import integrations.veomni:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_integrations_transformers_never_imports_verl_veomni_or_vllm(self) -> None:
        """src/invariant_kernel/integrations/transformers/ must remain strictly acyclic."""
        assert TRANSFORMERS_ROOT.is_dir(), f"Missing {TRANSFORMERS_ROOT.relative_to(REPO_ROOT)}"
        assert _rglob_sorted(TRANSFORMERS_ROOT, "*.py"), (
            f"No Python modules under {TRANSFORMERS_ROOT.relative_to(REPO_ROOT)}"
        )
        forbidden = (
            "invariant_kernel.integrations.verl",
            "invariant_kernel.integrations.veomni",
            "invariant_kernel.integrations.vllm",
        )
        violations = _find_forbidden_imports(TRANSFORMERS_ROOT, forbidden)
        assert not violations, (
            "Acyclic architecture violation: integrations/transformers/ must not import "
            "integrations.{verl,veomni,vllm}:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_kbench_no_bespoke_input_cache_dir_env_vars(self) -> None:
        """tools/kernel_benchmark/ adapters must use _input_cache.py with zero bespoke KBENCH_*_INPUT_CACHE_DIR vars."""
        assert (KBENCH_ROOT / "_bases.py").is_file(), "Missing tools/kernel_benchmark/_bases.py"
        assert (KBENCH_ROOT / "_input_cache.py").is_file(), "Missing tools/kernel_benchmark/_input_cache.py"

        violations: list[str] = []
        for py_path in _rglob_sorted(KBENCH_ROOT, "*.py"):
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            for lineno, line in enumerate(_read_lines(py_path), 1):
                for match in _KBENCH_CACHE_DIR_RE.finditer(line):
                    var = match.group(1)
                    if var not in ALLOWED_KBENCH_INPUT_CACHE_DIR_VARS:
                        violations.append(
                            f"{rel}:{lineno}: bespoke `{var}` (migrate to tools/kernel_benchmark/_input_cache.py)"
                        )

        assert not violations, (
            "Bespoke KBENCH_*_INPUT_CACHE_DIR environment variables found in tools/kernel_benchmark/:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_kernels_common_never_imports_model_packages(self) -> None:
        """src/invariant_kernel/kernels/common/ must remain acyclic and never import model packages."""
        common_root = KERNELS_ROOT / "common"
        assert common_root.is_dir(), f"Missing {common_root.relative_to(REPO_ROOT)}"
        assert _rglob_sorted(common_root, "*.py"), f"No Python modules under {common_root.relative_to(REPO_ROOT)}"

        forbidden = tuple(
            f"invariant_kernel.kernels.{pkg}"
            for pkg in ("deepseek_v41", "gdn", "gemma4", "glm5", "inkling2", "qwen35", "qwen38")
        )
        violations = _find_forbidden_imports(common_root, forbidden)
        assert not violations, (
            "Acyclic architecture violation: kernels/common/ must not import from "
            "kernels.{deepseek_v41,gdn,gemma4,glm5,inkling2,qwen35,qwen38}:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_kernels_qwen38_never_imports_qwen35(self) -> None:
        """src/invariant_kernel/kernels/qwen38/ must not import from kernels/qwen35/."""
        q38_root = KERNELS_ROOT / "qwen38"
        assert q38_root.is_dir(), f"Missing {q38_root.relative_to(REPO_ROOT)}"
        assert _rglob_sorted(q38_root, "*.py"), f"No Python modules under {q38_root.relative_to(REPO_ROOT)}"

        violations = _find_forbidden_imports(q38_root, ("invariant_kernel.kernels.qwen35",))
        assert not violations, (
            "Acyclic architecture violation: kernels/qwen38/ must not import from kernels/qwen35/ "
            "(promote shared arithmetic to kernels/common/ or kernels/gdn/ instead):\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_expected_skips_modules_exist(self) -> None:
        """Every (module, reason) entry in tests/expected_skips.txt must point to an existing test file."""
        skips_path = REPO_ROOT / "tests" / "expected_skips.txt"
        assert skips_path.is_file(), "Missing tests/expected_skips.txt"

        missing: list[str] = []
        for lineno, line in enumerate(_read_lines(skips_path), 1):
            stripped = line.strip()
            if not stripped or stripped.startswith("#"):
                continue
            assert "\t" in line, f"tests/expected_skips.txt:{lineno}: missing tab delimiter: {line!r}"
            module, reason = line.split("\t", 1)
            module = module.strip()
            if not (REPO_ROOT / module).is_file():
                missing.append(f"tests/expected_skips.txt:{lineno}: missing `{module}` ({reason.strip()})")

        assert not missing, (
            "Stale deleted test module(s) recorded in tests/expected_skips.txt:\n"
            + "\n".join(f"  - {m}" for m in missing)
        )
