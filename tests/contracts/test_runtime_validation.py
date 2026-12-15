# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

import json
from types import SimpleNamespace

import pytest

from invariant_kernel import runtime_validation as validation


def fixture_manifest(monkeypatch, tmp_path):
    root = tmp_path / "site-packages"
    root.mkdir()
    module = root / "critical.py"
    module.write_text("candidate = 1\n")
    dist = SimpleNamespace(version="1", locate_file=lambda value: root / value)
    monkeypatch.setattr(validation.metadata, "distribution", lambda name: dist)
    monkeypatch.setattr(validation.sys, "prefix", str(tmp_path))
    manifest = tmp_path / "manifest.json"
    manifest.write_text(json.dumps(dict(
        distributions={"candidate": dict(version="1", files=[
            dict(path="critical.py", sha256=validation.sha256(module))])},
        modules={"candidate.critical": dict(distribution="candidate", path="critical.py")})))
    return manifest, module


def test_runtime_accepts_exact_installed_bytes(monkeypatch, tmp_path):
    manifest, _ = fixture_manifest(monkeypatch, tmp_path)
    assert validation.verify_runtime(manifest)["files"] == 1


def test_runtime_rejects_same_version_changed_bytes(monkeypatch, tmp_path):
    manifest, module = fixture_manifest(monkeypatch, tmp_path)
    module.write_text("candidate = 2\n")
    with pytest.raises(RuntimeError, match="installed-byte mismatch"):
        validation.verify_runtime(manifest)


def test_runtime_rejects_source_overlay(monkeypatch, tmp_path):
    manifest, _ = fixture_manifest(monkeypatch, tmp_path)
    monkeypatch.setitem(validation.sys.modules, "candidate.critical",
                        SimpleNamespace(__file__=str(tmp_path / "overlay/critical.py")))
    with pytest.raises(RuntimeError, match="loaded-module path mismatch"):
        validation.verify_runtime(manifest)
