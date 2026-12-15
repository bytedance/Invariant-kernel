# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU unit tests for FA4 phase_host XDG cache defaults, tilde expansion, flock locking, and atomic .so publish."""

from __future__ import annotations

import ctypes
import fcntl
import os
from pathlib import Path
import subprocess
import tempfile
from types import SimpleNamespace

import pytest

from invariant_kernel.kernels.common.fa4 import phase_host


class _FakeCDLL:
    def __init__(self, path: str) -> None:
        self.loaded_path = path
        self.path: Path | None = None

    def configure_phase_decode(self) -> int:
        return 0


def test_load_phase_decode_library_defaults_to_xdg_cache_never_tmp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Unset/empty build_dir uses $XDG_CACHE_HOME/invariant_kernel/<subdir> or ~/.cache/..., never /tmp."""
    fake_home = tmp_path / "home_dir"
    fake_xdg = tmp_path / "xdg_cache_dir"
    fake_home.mkdir()
    fake_xdg.mkdir()
    source = tmp_path / "decode.cu"
    source.write_text("__global__ void k() {}\n", encoding="utf-8")

    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    monkeypatch.setattr(phase_host.shutil, "which", lambda _cmd: "/usr/local/cuda/bin/nvcc")
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setattr(ctypes, "CDLL", _FakeCDLL)

    def _fake_nvcc(command: list[str], **_kwargs):
        out_idx = command.index("-o") + 1
        Path(command[out_idx]).write_bytes(b"\x7fELFfake")
        return SimpleNamespace(returncode=0, stdout="ok\n", stderr="")

    monkeypatch.setattr(subprocess, "run", _fake_nvcc)

    # 1. With XDG_CACHE_HOME set: uses $XDG_CACHE_HOME/invariant_kernel/<default_subdir>.
    monkeypatch.setenv("XDG_CACHE_HOME", str(fake_xdg))
    lib_xdg = phase_host.load_phase_decode_library(
        source,
        build_dir=None,
        default_subdir="qwen35_fa4_phase",
        configure_bindings=lambda _lib: None,
    )
    assert lib_xdg.path is not None and lib_xdg.path.is_file()
    assert lib_xdg.path.is_relative_to(
        (fake_xdg / "invariant_kernel" / "qwen35_fa4_phase").resolve()
    )
    assert not str(lib_xdg.path).startswith(str(Path(tempfile.gettempdir()).resolve() / "invariant_kernel"))

    # 2. With XDG_CACHE_HOME unset and build_dir="" (empty env string): falls back to ~/.cache/invariant_kernel/<subdir>.
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    lib_home = phase_host.load_phase_decode_library(
        source,
        build_dir="",
        default_subdir="gemma4_fa4_phase",
        configure_bindings=lambda _lib: None,
    )
    assert lib_home.path is not None and lib_home.path.is_file()
    assert lib_home.path.is_relative_to(
        (fake_home / ".cache" / "invariant_kernel" / "gemma4_fa4_phase").resolve()
    )


def test_load_phase_decode_library_expands_tilde_in_build_dir_and_xdg(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Explicit build_dir='~/...' and XDG_CACHE_HOME='~/...' expand '~' instead of creating literal './~/'."""
    fake_home = tmp_path / "user_home"
    fake_home.mkdir()
    monkeypatch.setenv("HOME", str(fake_home))
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    resolved_explicit = phase_host._resolve_phase_build_base("~/custom_phase_cache", "qwen35")
    assert resolved_explicit == (fake_home / "custom_phase_cache").resolve()
    assert "~" not in resolved_explicit.parts

    monkeypatch.setenv("XDG_CACHE_HOME", "~/my_xdg")
    resolved_xdg = phase_host._resolve_phase_build_base(None, "gemma4")
    assert resolved_xdg == (fake_home / "my_xdg" / "invariant_kernel" / "gemma4").resolve()
    assert "~" not in resolved_xdg.parts


def test_load_phase_decode_library_flock_atomic_replace_and_error_cleanup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Compilation locks .build.lock, writes a PID-unique temp .so, atomically replaces decode.so, and cleans up on error."""
    source = tmp_path / "decode.cu"
    source.write_text("__global__ void phase_decode() {}\n", encoding="utf-8")
    build_dir = tmp_path / "build_cache"

    events: list[str] = []
    seen_tmp_outputs: list[Path] = []
    real_flock = fcntl.flock
    real_replace = os.replace

    def _spy_flock(fd: int, op: int) -> None:
        if op == fcntl.LOCK_EX:
            events.append("flock_ex")
        elif op == fcntl.LOCK_UN:
            events.append("flock_un")
        real_flock(fd, op)

    def _spy_replace(src: str | os.PathLike[str], dst: str | os.PathLike[str]) -> None:
        src_p, dst_p = Path(src), Path(dst)
        assert src_p.parent == dst_p.parent
        assert src_p.name.startswith(f"decode.{os.getpid()}.") and src_p.name.endswith(".so")
        assert dst_p.name == "decode.so"
        events.append("os_replace")
        real_replace(src_p, dst_p)

    monkeypatch.setattr(phase_host.fcntl, "flock", _spy_flock)
    monkeypatch.setattr(phase_host.os, "replace", _spy_replace)
    monkeypatch.setattr(phase_host.shutil, "which", lambda _cmd: "/usr/local/cuda/bin/nvcc")
    monkeypatch.delenv("CUDA_HOME", raising=False)
    monkeypatch.setattr(ctypes, "CDLL", _FakeCDLL)

    # 1. Error path: nvcc fails after creating temp .so -> temp .so is unlinked and decode.so is absent.
    def _failing_nvcc(command: list[str], **_kwargs):
        tmp_so = Path(command[command.index("-o") + 1])
        seen_tmp_outputs.append(tmp_so)
        tmp_so.write_bytes(b"partial")
        events.append("nvcc_fail")
        return SimpleNamespace(returncode=1, stdout="", stderr="nvcc compile failed")

    monkeypatch.setattr(subprocess, "run", _failing_nvcc)
    with pytest.raises(RuntimeError, match="nvcc compile failed"):
        phase_host.load_phase_decode_library(
            source,
            build_dir=build_dir,
            default_subdir="qwen35",
            configure_bindings=lambda _lib: None,
        )
    assert len(seen_tmp_outputs) == 1
    assert not seen_tmp_outputs[0].exists(), "failed build must clean up PID temp .so"
    root = seen_tmp_outputs[0].parent
    assert (root / ".build.lock").is_file()
    assert not (root / "decode.so").exists()
    assert events == ["flock_ex", "nvcc_fail", "flock_un"]

    # 2. Success path: acquires flock, compiles to PID-unique temp .so, atomically os.replace -> decode.so, unlocks.
    events.clear()
    seen_tmp_outputs.clear()

    def _ok_nvcc(command: list[str], **_kwargs):
        tmp_so = Path(command[command.index("-o") + 1])
        assert tmp_so.name != "decode.so"
        seen_tmp_outputs.append(tmp_so)
        tmp_so.write_bytes(b"\x7fELFcomplete")
        events.append("nvcc_ok")
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(subprocess, "run", _ok_nvcc)
    lib = phase_host.load_phase_decode_library(
        source,
        build_dir=build_dir,
        default_subdir="qwen35",
        configure_bindings=lambda _lib: events.append("configure_bindings"),
    )
    assert events == ["flock_ex", "nvcc_ok", "os_replace", "flock_un", "configure_bindings"]
    assert lib.path == root / "decode.so"
    assert (root / "decode.so").read_bytes() == b"\x7fELFcomplete"
    assert not seen_tmp_outputs[0].exists()

    # 3. Double-check inside flock when another rank finishes building while waiting for LOCK_EX.
    (root / "decode.so").unlink()
    events.clear()

    def _peer_populated_on_lock(fd: int, op: int) -> None:
        real_flock(fd, op)
        if op == fcntl.LOCK_EX:
            events.append("flock_ex_after_peer")
            (root / "decode.so").write_bytes(b"\x7fELFfrom_peer")
        elif op == fcntl.LOCK_UN:
            events.append("flock_un_after_peer")

    monkeypatch.setattr(phase_host.fcntl, "flock", _peer_populated_on_lock)
    monkeypatch.setattr(
        subprocess,
        "run",
        lambda *_a, **_k: (_ for _ in ()).throw(AssertionError("nvcc should not run after peer populated decode.so")),
    )
    lib2 = phase_host.load_phase_decode_library(
        source,
        build_dir=build_dir,
        default_subdir="qwen35",
        configure_bindings=lambda _lib: None,
    )
    assert lib2.path == root / "decode.so"
    assert events == ["flock_ex_after_peer", "flock_un_after_peer"]
