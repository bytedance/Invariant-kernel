# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Every source file carries a licence header, and derived files keep theirs."""
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
OURS = "Copyright (c) 2026 ByteDance Ltd. and/or its affiliates"
# Files whose upstream is named but whose licence is recorded nowhere in this
# repository: the tool refuses to guess and a human has to decide. Empty means
# every upstream currently in the tree has been decided.
DEFERRED: set[str] = set()


def _sources():
    sys.path.insert(0, str(ROOT / "tools"))
    import apply_license_headers as tool

    return tool, tool.iter_sources()


def test_every_source_file_has_our_notice():
    _, paths = _sources()
    missing = [str(p.relative_to(ROOT)) for p in paths
               if OURS not in "\n".join(p.read_text().splitlines()[:14])]
    assert sorted(missing) == sorted(DEFERRED), missing


def test_derived_files_keep_their_upstream_licence():
    tool, paths = _sources()
    for path in paths:
        text = path.read_text()
        comment = tool.SUFFIX_COMMENT[path.suffix]
        head = tool.header_region(text, comment)
        if OURS not in head:
            continue
        # A file whose header names an upstream must not be relicensed to MIT.
        upstream = [marker for marker in
                    ("vLLM project", "NVIDIA CORPORATION", "QuACK team", "flash-attention",
                     "LinkedIn Corporation", "Unsloth", "Google Inc.", "HuggingFace Inc.")
                    if marker in head]
        if upstream:
            assert "SPDX-License-Identifier: MIT" not in head, (path, upstream)
            assert "released under the same license" in head, path


def test_existing_headers_have_consistent_licenses_and_references():
    tool, paths = _sources()
    errors = {str(p.relative_to(ROOT)): problems for p in paths
              if (problems := tool.header_errors(p, p.read_text()))}
    assert not errors, errors


@pytest.mark.parametrize("name", ["_qsa_d256.py"])
def test_cudnn_cannot_be_misclassified_as_cutlass(name):
    tool, _ = _sources()
    path = ROOT / "src/invariant_kernel/kernels/qwen38/qsa/backward" / name
    text = path.read_text()
    # Replacing Apache-2.0 with BSD-3-Clause must be caught by SOURCE_UPSTREAM,
    # and a second upstream SPDX in the header must trigger conflicting SPDX.
    wrong_spdx = text.replace("SPDX-License-Identifier: Apache-2.0",
                              "SPDX-License-Identifier: BSD-3-Clause", 1)
    assert any("expected Apache-2.0 for nvidia-cudnn" in e
               for e in tool.header_errors(path, wrong_spdx))
    assert tool.classify(path, wrong_spdx)[0] == "invalid"
    conflicting = wrong_spdx.replace(
        "# This modified file is released under the same license.",
        "# This modified file is released under the same license.\n"
        "# SPDX-License-Identifier: Apache-2.0",
        1,
    )
    assert any("conflicting SPDX" in e for e in tool.header_errors(path, conflicting))
    assert tool.classify(path, conflicting)[0] == "invalid"
    original = "# SPDX-License-Identifier: Apache-2.0\n# Copyright (c) 2026 NVIDIA CORPORATION\n"
    kind, upstream = tool.classify(path, original)
    assert kind == "modified"
    assert upstream is tool.NVIDIA_CUDNN
    assert tool.classify(path, original.replace("Apache-2.0", "BSD-3-Clause"))[0] == "invalid"


def test_unknown_nvidia_source_requires_a_decision():
    tool, _ = _sources()
    path = ROOT / "unreviewed_nvidia.py"
    original = "# Copyright (c) 2026 NVIDIA CORPORATION\n# SPDX-License-Identifier: Apache-2.0\n"
    assert tool.classify(path, original)[0] == "unknown"
    assert tool.classify(path, f"# {OURS}\n" + original)[0] != "done"


@pytest.mark.parametrize("relative", [
    "src/invariant_kernel/integrations/transformers/gemma4/liger_rms_norm.py",
    "src/invariant_kernel/kernels/common/training_vision.py",
    "src/invariant_kernel/integrations/vllm/qwen3_8/qsa_selection.py",
    "src/invariant_kernel/kernels/qwen38/qsa/contiguous.py",
    "src/invariant_kernel/kernels/qwen38/qsa/qsa.py",
    "src/invariant_kernel/kernels/qwen38/qsa/backward/_forward_lse.py",
    "src/invariant_kernel/kernels/gdn/_torch_chunk_ref.py",
    "src/invariant_kernel/kernels/common/linear/virtual_sm100.py",
])
def test_known_derived_source_cannot_pass_with_only_our_mit_header(relative):
    tool, _ = _sources()
    broken = f"# {OURS}\n# SPDX-License-Identifier: MIT\n\npass\n"
    assert tool.classify(ROOT / relative, broken)[0] == "invalid"


def test_existing_copyright_does_not_hide_a_missing_spdx():
    tool, _ = _sources()
    assert tool.classify(ROOT / "new.py", f"# {OURS}\npass\n")[0] == "invalid"


def test_wrong_license_reference_is_rejected():
    tool, _ = _sources()
    path = ROOT / "src/invariant_kernel/kernels/qwen38/qsa/backward/_qsa_d256.py"
    broken = path.read_text().replace("qwen38/qsa/backward/LICENSE.nvidia",
                                    "qwen38/gr/virtual/LICENSE.nvidia")
    assert any("expected license reference" in e for e in tool.header_errors(path, broken))


def test_wrong_license_text_is_rejected(tmp_path, monkeypatch):
    tool, _ = _sources()
    relative = "src/invariant_kernel/kernels/qwen38/qsa/backward/_qsa_d256.py"
    text = (ROOT / relative).read_text()
    license_path = tmp_path / "src/invariant_kernel/kernels/qwen38/qsa/backward/LICENSE.nvidia"
    license_path.parent.mkdir(parents=True)
    license_path.write_text("BSD 3-Clause License\nRedistribution ...\n")
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    assert any("does not match Apache-2.0" in e
               for e in tool.header_errors(tmp_path / relative, text))


def test_source_discovery_covers_all_directories_and_respects_gitignore(tmp_path, monkeypatch):
    tool, _ = _sources()
    subprocess.run(["git", "init", "-q", str(tmp_path)], check=True)
    (tmp_path / ".gitignore").write_text("generated/\n")
    names = ["root.py", "docker/entrypoint.sh", "scripts/figures/plot.py",
             "native/kernel.h", "generated/tracked.py", "generated/untracked.py"]
    for name in names:
        path = tmp_path / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("")
    subprocess.run(["git", "add", "-f", "generated/tracked.py"], cwd=tmp_path, check=True)
    monkeypatch.setattr(tool, "ROOT", tmp_path)
    assert {str(p.relative_to(tmp_path)) for p in tool.iter_sources()} == set(names[:-1])


def test_modified_header_requires_explicit_date():
    tool, _ = _sources()
    with pytest.raises(ValueError, match="modified-date"):
        tool.build_header("modified", tool.NVIDIA_CUDNN, "#")
    header = tool.build_header("modified", tool.NVIDIA_CUDNN, "#", modified_date="2026-09-21")
    assert "affiliates on 2026-09-21." in header


def test_check_and_strip_cannot_write():
    result = subprocess.run([sys.executable, str(ROOT / "tools/apply_license_headers.py"),
                             "--check", "--strip"], capture_output=True, text=True)
    assert result.returncode == 2
    assert "cannot be combined" in result.stderr


def test_headers_are_idempotent_and_check_mode_is_clean():
    result = subprocess.run([sys.executable, str(ROOT / "tools/apply_license_headers.py"), "--check"],
                            capture_output=True, text=True)
    # --check exits non-zero only for missing headers or undecided upstreams.
    assert "file(s) missing a header" not in result.stdout, result.stdout
    assert "left untouched for a human decision" not in result.stdout, result.stdout
    for name in DEFERRED:
        assert name in result.stdout, result.stdout
    assert result.returncode == 0, result.stdout


@pytest.mark.parametrize("suffix,comment", [(".py", "#"), (".cu", "//"), (".sh", "#"),
                                            (".toml", "#"), (".yaml", "#"), (".md", "<!--")])
def test_comment_style_matches_the_language(suffix, comment):
    _, paths = _sources()
    for path in paths:
        if path.suffix != suffix or str(path.relative_to(ROOT)) in DEFERRED:
            continue
        for line in path.read_text().splitlines()[:14]:
            if OURS in line:
                assert line.strip().startswith(comment), path
                break


def test_markdown_front_matter_stays_above_the_notice():
    """A skill's loader reads the front matter first; the notice cannot precede it."""
    _, paths = _sources()
    for path in paths:
        if path.suffix != ".md":
            continue
        lines = path.read_text().splitlines()
        if not lines or lines[0].strip() != "---":
            continue
        close = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
        assert close is not None, path
        assert not any(OURS in line for line in lines[:close]), path
        assert any(OURS in line for line in lines[close:close + 6]), path
