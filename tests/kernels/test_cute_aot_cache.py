# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU unit tests (and full-tier SM100 roundtrip test) for _cute_aot_cache."""

from __future__ import annotations

import importlib
import importlib.util
import os
from pathlib import Path
import sys
import threading
import time
import types

import pytest

from invariant_kernel.kernels.common import cute_aot_cache as aot_cache


@pytest.fixture(autouse=True)
def _clean_aot_in_memory_cache(monkeypatch):
    aot_cache._LOADED_MODULES.clear()
    aot_cache.set_default_cute_aot_dir(None)
    yield
    aot_cache._LOADED_MODULES.clear()
    aot_cache.set_default_cute_aot_dir(None)


def test_resolve_cache_dir_defaults_and_xdg_fallbacks(monkeypatch, tmp_path):
    xdg_root = tmp_path / "xdg_cache"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_root))
    assert aot_cache._resolve_cache_dir(None) == (xdg_root / "invariant_kernel" / "cute_aot").resolve()

    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    fake_home = tmp_path / "fake_home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))
    assert aot_cache._resolve_cache_dir(None) == (fake_home / ".cache" / "invariant_kernel" / "cute_aot").resolve()

    explicit_dir = tmp_path / "explicit_aot"
    aot_cache.set_default_cute_aot_dir(explicit_dir)
    assert aot_cache._resolve_cache_dir(None) == explicit_dir.resolve()
    assert aot_cache.get_default_cute_aot_dir() == explicit_dir.resolve()


def test_fla_backward_default_source_uses_xdg_and_home_fallbacks(monkeypatch, tmp_path):
    from invariant_kernel.kernels.gdn import fla_backward

    # Non-git site-packages with installed fla must never be mistaken for a git checkout.
    non_git_site = tmp_path / "venv_site_packages"
    (non_git_site / "fla" / "ops" / "gated_delta_rule").mkdir(parents=True)
    (non_git_site / "fla" / "ops" / "gated_delta_rule" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "path", [str(non_git_site)])

    fake_home = tmp_path / "fake_home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: fake_home))

    # 1. XDG_CACHE_HOME=<root> with <root>/invariant_kernel/fla-source.
    xdg_root = tmp_path / "xdg_cache"
    xdg_fla = xdg_root / "invariant_kernel" / "fla-source"
    (xdg_fla / "fla").mkdir(parents=True)
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_root))
    assert fla_backward._default_fla_source() == str(xdg_fla)

    # 2. CACHE_ROOT layout: XDG_CACHE_HOME=<cache_root> with <cache_root>/fla-source.
    cache_root = tmp_path / "custom_cache_root"
    cache_root_fla = cache_root / "fla-source"
    (cache_root_fla / "fla").mkdir(parents=True)
    monkeypatch.setenv("XDG_CACHE_HOME", str(cache_root))
    assert fla_backward._default_fla_source() == str(cache_root_fla)

    # 3. Default init_rl_node.sh layout: XDG_CACHE_HOME=~/.cache/invariant_kernel/rl_cache while
    # git clone lives at ~/.cache/invariant_kernel/fla-source and non-git site-packages is on sys.path.
    rl_cache = fake_home / ".cache" / "invariant_kernel" / "rl_cache"
    rl_cache.mkdir(parents=True)
    home_fla = fake_home / ".cache" / "invariant_kernel" / "fla-source"
    (home_fla / "fla").mkdir(parents=True)
    monkeypatch.setenv("XDG_CACHE_HOME", str(rl_cache))
    assert fla_backward._default_fla_source() == str(home_fla)

    # 4. Unset XDG_CACHE_HOME falls back to ~/.cache/invariant_kernel/fla-source.
    monkeypatch.delenv("XDG_CACHE_HOME", raising=False)
    assert fla_backward._default_fla_source() == str(home_fla)

    # 5. Empty home + non-git site-packages on sys.path returns "" (ignores non-git site-packages),
    # whereas an actual git checkout on sys.path is accepted.
    empty_home = tmp_path / "empty_home"
    monkeypatch.setattr(Path, "home", classmethod(lambda cls: empty_home))
    assert fla_backward._default_fla_source() == ""

    git_sys_fla = tmp_path / "git_sys_fla"
    (git_sys_fla / ".git").mkdir(parents=True)
    (git_sys_fla / "fla" / "ops" / "gated_delta_rule").mkdir(parents=True)
    (git_sys_fla / "fla" / "ops" / "gated_delta_rule" / "__init__.py").write_text("", encoding="utf-8")
    monkeypatch.setattr(sys, "path", [str(non_git_site), str(git_sys_fla)])
    assert fla_backward._default_fla_source() == str(git_sys_fla)


def _ensure_cutlass_runtime(monkeypatch, load_module_fn):
    if importlib.util.find_spec("cutlass") is not None:
        cutlass = importlib.import_module("cutlass")
        cute_runtime = importlib.import_module("cutlass.cute.runtime")
        monkeypatch.setattr(cute_runtime, "load_module", load_module_fn)
        return cutlass
    cutlass_mod = types.ModuleType("cutlass")
    cutlass_mod.__version__ = "4.6.2-stub"
    cute_mod = types.ModuleType("cutlass.cute")
    runtime_mod = types.ModuleType("cutlass.cute.runtime")
    runtime_mod.load_module = load_module_fn
    cute_mod.runtime = runtime_mod
    cutlass_mod.cute = cute_mod
    monkeypatch.setitem(sys.modules, "cutlass", cutlass_mod)
    monkeypatch.setitem(sys.modules, "cutlass.cute", cute_mod)
    monkeypatch.setitem(sys.modules, "cutlass.cute.runtime", runtime_mod)
    return cutlass_mod


class _FakeCompiled:
    def __init__(self, payload: bytes = b"ELF_FAKE_OBJ", *, fail_export: bool = False):
        self.payload = payload
        self.fail_export = fail_export
        self.export_calls: list[tuple[str, str, str]] = []

    def export_to_c(self, dir_path: str, file_name: str, function_prefix: str = "") -> None:
        self.export_calls.append((dir_path, file_name, function_prefix))
        if self.fail_export:
            raise RuntimeError("unsupported kernel signature")
        out_dir = Path(dir_path)
        (out_dir / f"{file_name}.h").write_text(f"// header for {function_prefix}\n")
        (out_dir / f"{file_name}.o").write_bytes(self.payload)


class _FakeTvmFfiCompiled:
    def __init__(self, payload: bytes = b"ELF_TVM_OBJ"):
        self.payload = payload
        self.export_calls: list[tuple[str, str | None]] = []

    def export_to_c(
        self,
        object_file_path: str,
        function_name: str | None = None,
        *,
        enable_pic: bool = True,
        export_only_tvm_ffi_symbols: bool = False,
    ) -> None:
        self.export_calls.append((object_file_path, function_name))
        Path(object_file_path).write_bytes(self.payload)


class _FakeExternalModule:
    def __init__(self, obj_path: str, enable_tvm_ffi: bool, loaded_fn):
        self.obj_path = obj_path
        self.enable_tvm_ffi = enable_tvm_ffi
        self.loaded_fn = loaded_fn
        self.looked_up: list[str] = []

    def __getitem__(self, prefix: str):
        self.looked_up.append(prefix)
        return self.loaded_fn


def test_cache_miss_exports_and_hits_in_memory_and_from_disk(monkeypatch, tmp_path):
    cache_dir = tmp_path / "aot"
    src_file = tmp_path / "kernel.py"
    src_file.write_text("def k(): return 1\n")

    build_calls = 0
    load_calls: list[tuple[str, bool]] = []
    loaded_sentinel = object()
    fake_compiled = _FakeCompiled(b"VALID_ELF_BYTES")

    def fake_load_module(obj_path: str, *, enable_tvm_ffi: bool = False):
        load_calls.append((obj_path, enable_tvm_ffi))
        assert Path(obj_path).read_bytes() == b"VALID_ELF_BYTES"
        return _FakeExternalModule(obj_path, enable_tvm_ffi, loaded_sentinel)

    _ensure_cutlass_runtime(monkeypatch, fake_load_module)

    def build_fn():
        nonlocal build_calls
        build_calls += 1
        return fake_compiled

    # 1. Cache miss: builds, exports .o, loads via load_module.
    res1 = aot_cache.load_or_compile_cute_aot(
        key_parts=("linear", 128, 64),
        source_files=[src_file],
        compile_options="--opt-level 3",
        cuda_arch="sm_100a",
        enable_tvm_ffi=False,
        cache_dir=cache_dir,
        build_fn=build_fn,
    )
    assert res1 is loaded_sentinel
    assert build_calls == 1
    assert len(load_calls) == 1 and load_calls[0][1] is False
    assert len(fake_compiled.export_calls) == 1
    _, fname, fprefix = fake_compiled.export_calls[0]
    assert fname == fprefix and fname.startswith("cute_aot_") and fname.isidentifier()
    assert len(fname) == len("cute_aot_") + 24

    o_files = list(cache_dir.glob("*.o"))
    assert len(o_files) == 1 and o_files[0].name == f"{fname}.o"
    assert not list(cache_dir.glob("*.h"))  # header stays in TemporaryDirectory and is cleaned up

    mem_key = (str(cache_dir.resolve()), fname, False)
    assert mem_key in aot_cache._LOADED_MODULES
    assert aot_cache._LOADED_MODULES[mem_key][1] is loaded_sentinel

    # 2. In-memory cache hit: neither build_fn nor load_module called.
    res2 = aot_cache.load_or_compile_cute_aot(
        key_parts=("linear", 128, 64),
        source_files=[src_file],
        compile_options="--opt-level 3",
        cuda_arch="sm_100a",
        enable_tvm_ffi=False,
        cache_dir=cache_dir,
        build_fn=build_fn,
    )
    assert res2 is loaded_sentinel
    assert build_calls == 1 and len(load_calls) == 1

    # 3. Simulated new process (clear in-memory dict): loads from .o without calling build_fn.
    aot_cache._LOADED_MODULES.clear()
    res3 = aot_cache.load_or_compile_cute_aot(
        key_parts=("linear", 128, 64),
        source_files=[src_file],
        compile_options="--opt-level 3",
        cuda_arch="sm_100a",
        enable_tvm_ffi=False,
        cache_dir=cache_dir,
        build_fn=build_fn,
    )
    assert res3 is loaded_sentinel
    assert build_calls == 1 and len(load_calls) == 2


def test_kill_switch_bypasses_disk_and_in_memory_cache(monkeypatch, tmp_path):
    cache_dir = tmp_path / "never_created"
    load_calls = 0

    def fail_if_loaded(*args, **kwargs):
        nonlocal load_calls
        load_calls += 1
        raise AssertionError("load_module should not be called when disabled")

    _ensure_cutlass_runtime(monkeypatch, fail_if_loaded)

    built = []

    def build_fn():
        obj = _FakeCompiled()
        built.append(obj)
        return obj

    r1 = aot_cache.load_or_compile_cute_aot(
        key_parts=("k",), cache_dir=cache_dir, build_fn=build_fn, enabled=False
    )
    r2 = aot_cache.load_or_compile_cute_aot(
        key_parts=("k",), cache_dir=cache_dir, build_fn=build_fn, enabled=False
    )
    assert len(built) == 2 and r1 is built[0] and r2 is built[1]
    assert load_calls == 0
    assert not cache_dir.exists()
    assert aot_cache._LOADED_MODULES == {}


def test_env_cache_dir_and_key_invalidation_axes(monkeypatch, tmp_path):
    xdg_dir = tmp_path / "xdg_cache"
    cache_dir = xdg_dir / "invariant_kernel" / "cute_aot"
    monkeypatch.setenv("XDG_CACHE_HOME", str(xdg_dir))

    src_a = tmp_path / "a.py"
    src_b = tmp_path / "b.py"
    src_a.write_text("x = 1\n")
    src_b.write_text("y = 2\n")

    seen_tvm_flags: list[bool] = []

    def fake_load_module(obj_path: str, *, enable_tvm_ffi: bool = False):
        seen_tvm_flags.append(enable_tvm_ffi)
        return _FakeExternalModule(obj_path, enable_tvm_ffi, object())

    cutlass_mod = _ensure_cutlass_runtime(monkeypatch, fake_load_module)

    build_count = 0

    def build_fn():
        nonlocal build_count
        build_count += 1
        return _FakeCompiled(f"OBJ_{build_count}".encode())

    base = dict(
        key_parts=("op", 1),
        source_files=[src_a, src_b],
        compile_options="--opt-level 3",
        cuda_arch="sm_100a",
        enable_tvm_ffi=False,
        cache_dir=None,
        build_fn=build_fn,
    )
    aot_cache.load_or_compile_cute_aot(**base)
    # Reordered source_files with identical content produces the same digest (hit).
    aot_cache.load_or_compile_cute_aot(**{**base, "source_files": [src_b, src_a]})
    assert build_count == 1

    # Changing source file content invalidates digest.
    src_a.write_text("x = 999\n")
    aot_cache.load_or_compile_cute_aot(**base)
    assert build_count == 2

    # Changing compile_options, cuda_arch, enable_tvm_ffi, key_parts, or cutlass.__version__ each invalidates.
    aot_cache.load_or_compile_cute_aot(**{**base, "compile_options": "--generate-line-info"})
    aot_cache.load_or_compile_cute_aot(**{**base, "cuda_arch": "sm_90a"})
    aot_cache.load_or_compile_cute_aot(**{**base, "enable_tvm_ffi": True})
    aot_cache.load_or_compile_cute_aot(**{**base, "key_parts": ("op", 2)})
    monkeypatch.setattr(cutlass_mod, "__version__", "9.9.9-other")
    aot_cache.load_or_compile_cute_aot(**base)

    assert build_count == 7
    assert len(list(cache_dir.glob("*.o"))) == 7
    assert True in seen_tvm_flags and False in seen_tvm_flags


def test_canonical_source_path_cross_worktree_hit_and_content_invalidation(monkeypatch, tmp_path):
    """Identical kernel files in distinct versioned tarballs/worktrees must hit the same AOT cache."""
    cache_dir = tmp_path / "shared_aot"
    src_tree_a = tmp_path / "code_dsv41_aaa11111" / "src" / "invariant_kernel" / "kernels" / "deepseek_v41" / "indexer.py"
    src_tree_b = tmp_path / "code_dsv41_bbb22222" / "src" / "invariant_kernel" / "kernels" / "deepseek_v41" / "indexer.py"
    src_tree_a.parent.mkdir(parents=True, exist_ok=True)
    src_tree_b.parent.mkdir(parents=True, exist_ok=True)
    src_tree_a.write_text("KERNEL_BODY = 1\n", encoding="utf-8")
    src_tree_b.write_text("KERNEL_BODY = 1\n", encoding="utf-8")

    digest_a = aot_cache._compute_key_digest(
        key_parts=("dsv41_indexer_score_contig_sm100_v1", 32, 4, 0, 0),
        source_files=[src_tree_a],
        compile_options="--opt-level 3",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
    )
    digest_b = aot_cache._compute_key_digest(
        key_parts=("dsv41_indexer_score_contig_sm100_v1", 32, 4, 0, 0),
        source_files=[src_tree_b],
        compile_options="--opt-level 3",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
    )
    assert digest_a == digest_b

    build_calls = 0
    loaded_sentinel = object()

    def fake_load_module(obj_path: str, *, enable_tvm_ffi: bool = False):
        return _FakeExternalModule(obj_path, enable_tvm_ffi, loaded_sentinel)

    _ensure_cutlass_runtime(monkeypatch, fake_load_module)

    def build_fn():
        nonlocal build_calls
        build_calls += 1
        return _FakeTvmFfiCompiled(f"ELF_{build_calls}".encode())

    r1 = aot_cache.load_or_compile_cute_aot(
        key_parts=("dsv41_indexer_score_contig_sm100_v1", 32, 4, 0, 0),
        source_files=[src_tree_a],
        compile_options="--opt-level 3",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        cache_dir=cache_dir,
        build_fn=build_fn,
    )
    assert r1 is loaded_sentinel and build_calls == 1

    # Simulate a brand-new process launched from code_dsv41_bbb22222: disk hit with 0 recompiles!
    aot_cache._LOADED_MODULES.clear()
    r2 = aot_cache.load_or_compile_cute_aot(
        key_parts=("dsv41_indexer_score_contig_sm100_v1", 32, 4, 0, 0),
        source_files=[src_tree_b],
        compile_options="--opt-level 3",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        cache_dir=cache_dir,
        build_fn=build_fn,
    )
    assert r2 is loaded_sentinel and build_calls == 1

    # Any 1-byte source change invalidates the digest immediately.
    src_tree_b.write_text("KERNEL_BODY = 2\n", encoding="utf-8")
    aot_cache._LOADED_MODULES.clear()
    r3 = aot_cache.load_or_compile_cute_aot(
        key_parts=("dsv41_indexer_score_contig_sm100_v1", 32, 4, 0, 0),
        source_files=[src_tree_b],
        compile_options="--opt-level 3",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        cache_dir=cache_dir,
        build_fn=build_fn,
    )
    assert r3 is loaded_sentinel and build_calls == 2


def test_fuse_enosys_flock_fallback_preserves_disk_and_memory_cache(monkeypatch, tmp_path):
    """FUSE blocking flock ENOSYS must fall back to LOCK_NB or lockless atomic replace without disabling cache."""
    import errno
    import fcntl

    loaded_sentinel = object()
    _ensure_cutlass_runtime(
        monkeypatch, lambda obj_path, *, enable_tvm_ffi=False: _FakeExternalModule(obj_path, enable_tvm_ffi, loaded_sentinel)
    )

    # Case 1: Blocking LOCK_EX raises ENOSYS, non-blocking LOCK_EX|LOCK_NB succeeds.
    orig_flock = fcntl.flock
    seen_flags: list[int] = []

    def _enosys_blocking_only(fd: int, op: int) -> None:
        seen_flags.append(op)
        if op == fcntl.LOCK_EX:
            raise OSError(errno.ENOSYS, "Function not implemented")
        return orig_flock(fd, op)

    monkeypatch.setattr(fcntl, "flock", _enosys_blocking_only)
    c1 = tmp_path / "fuse_nb"
    builds = 0

    def _build():
        nonlocal builds
        builds += 1
        return _FakeCompiled(b"FUSE_ELF")

    r1 = aot_cache.load_or_compile_cute_aot(key_parts=("fuse1",), cache_dir=c1, build_fn=_build)
    assert r1 is loaded_sentinel and builds == 1
    assert len(list(c1.glob("*.o"))) == 1
    assert (fcntl.LOCK_EX | fcntl.LOCK_NB) in seen_flags
    # Re-call in same process hits in-memory _LOADED_MODULES.
    r1_mem = aot_cache.load_or_compile_cute_aot(key_parts=("fuse1",), cache_dir=c1, build_fn=_build)
    assert r1_mem is loaded_sentinel and builds == 1

    # Case 2: Both blocking and non-blocking flock raise ENOSYS -> lockless atomic replace still caches.
    monkeypatch.setattr(
        fcntl,
        "flock",
        lambda _fd, _op: (_ for _ in ()).throw(OSError(errno.ENOSYS, "Function not implemented")),
    )
    c2 = tmp_path / "fuse_lockless"
    aot_cache._LOADED_MODULES.clear()
    r2 = aot_cache.load_or_compile_cute_aot(key_parts=("fuse2",), cache_dir=c2, build_fn=_build)
    assert r2 is loaded_sentinel and builds == 2
    assert len(list(c2.glob("*.o"))) == 1
    # Simulated fresh process hits disk .o without rebuilding.
    aot_cache._LOADED_MODULES.clear()
    r2_disk = aot_cache.load_or_compile_cute_aot(key_parts=("fuse2",), cache_dir=c2, build_fn=_build)
    assert r2_disk is loaded_sentinel and builds == 2


def test_fallback_when_no_export_to_c_or_export_raises(monkeypatch, tmp_path, capsys):
    _ensure_cutlass_runtime(monkeypatch, lambda *a, **k: pytest.fail("unexpected load_module"))

    plain_fn = lambda x: x  # noqa: E731
    res_plain = aot_cache.load_or_compile_cute_aot(
        key_parts=("plain",),
        cache_dir=tmp_path / "c1",
        build_fn=lambda: plain_fn,
    )
    assert res_plain is plain_fn
    assert not list((tmp_path / "c1").glob("*.o"))

    failing = _FakeCompiled(fail_export=True)
    calls = 0

    def build_failing():
        nonlocal calls
        calls += 1
        return failing

    res_fail = aot_cache.load_or_compile_cute_aot(
        key_parts=("fail_export",),
        cache_dir=tmp_path / "c2",
        build_fn=build_failing,
    )
    assert res_fail is failing
    assert calls == 1  # already-built compiled object returned without re-running build_fn
    assert not list((tmp_path / "c2").glob("*.o"))
    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_corrupt_object_on_disk_and_failed_load_module_fallback(monkeypatch, tmp_path, capsys):
    cache_dir = tmp_path / "corrupt"
    build_calls = 0
    loaded_sentinel = object()

    def build_fn():
        nonlocal build_calls
        build_calls += 1
        return _FakeCompiled(b"GOOD_ELF")

    def fake_load_module(obj_path: str, *, enable_tvm_ffi: bool = False):
        data = Path(obj_path).read_bytes()
        if data != b"GOOD_ELF":
            raise RuntimeError("corrupt ELF object")
        return _FakeExternalModule(obj_path, enable_tvm_ffi, loaded_sentinel)

    _ensure_cutlass_runtime(monkeypatch, fake_load_module)

    # First call populates a valid .o.
    res1 = aot_cache.load_or_compile_cute_aot(
        key_parts=("corrupt_case",), cache_dir=cache_dir, build_fn=build_fn
    )
    assert res1 is loaded_sentinel and build_calls == 1
    obj_path = next(cache_dir.glob("*.o"))

    # Simulate fresh process with a corrupted .o on disk.
    aot_cache._LOADED_MODULES.clear()
    obj_path.write_bytes(b"CORRUPT_GARBAGE")
    res2 = aot_cache.load_or_compile_cute_aot(
        key_parts=("corrupt_case",), cache_dir=cache_dir, build_fn=build_fn
    )
    assert isinstance(res2, _FakeCompiled) and res2.payload == b"GOOD_ELF"
    assert build_calls == 2
    assert not obj_path.exists()  # corrupt .o was removed

    # Subsequent call rebuilds the on-disk .o cleanly.
    res3 = aot_cache.load_or_compile_cute_aot(
        key_parts=("corrupt_case",), cache_dir=cache_dir, build_fn=build_fn
    )
    assert res3 is loaded_sentinel and build_calls == 3
    assert obj_path.is_file() and obj_path.read_bytes() == b"GOOD_ELF"

    # If load_module fails immediately after export on a miss, clean up broken .o and return compiled.
    miss_dir = tmp_path / "broken_load"
    monkeypatch.setattr(
        importlib.import_module("cutlass.cute.runtime"),
        "load_module",
        lambda *a, **k: (_ for _ in ()).throw(RuntimeError("jitlink failed")),
    )
    miss_calls = 0

    def build_miss():
        nonlocal miss_calls
        miss_calls += 1
        return _FakeCompiled(b"BAD_AFTER_EXPORT")

    res4 = aot_cache.load_or_compile_cute_aot(
        key_parts=("broken_after_export",), cache_dir=miss_dir, build_fn=build_miss
    )
    assert isinstance(res4, _FakeCompiled) and res4.payload == b"BAD_AFTER_EXPORT"
    assert miss_calls == 1
    assert not list(miss_dir.glob("*.o"))

    captured = capsys.readouterr()
    assert captured.out == "" and captured.err == ""


def test_corrupt_cleanup_preserves_parallel_writer_replacement(monkeypatch, tmp_path):
    cache_dir = tmp_path / "race"
    digest = aot_cache._compute_key_digest(
        key_parts=("race",),
        source_files=(),
        compile_options="",
        cuda_arch=aot_cache.cute_arch_tag(),
        enable_tvm_ffi=False,
    )
    prefix = f"cute_aot_{digest[:24]}"
    cache_dir.mkdir(parents=True)
    obj_path = cache_dir / f"{prefix}.o"
    obj_path.write_bytes(b"STALE_CORRUPT")

    def race_load_module(path_str: str, *, enable_tvm_ffi: bool = False):
        # Simulate another writer atomically replacing obj_path while we were inspecting it.
        tmp_rep = cache_dir / "parallel.tmp"
        tmp_rep.write_bytes(b"FRESH_PARALLEL_ELF")
        os.replace(tmp_rep, obj_path)
        raise RuntimeError("read saw stale file")

    _ensure_cutlass_runtime(monkeypatch, race_load_module)
    fallback_obj = _FakeCompiled(b"FALLBACK")
    res = aot_cache.load_or_compile_cute_aot(
        key_parts=("race",), cache_dir=cache_dir, build_fn=lambda: fallback_obj
    )
    assert res is fallback_obj
    assert obj_path.is_file() and obj_path.read_bytes() == b"FRESH_PARALLEL_ELF"


def test_tvm_ffi_export_signature_dispatch(monkeypatch, tmp_path):
    loaded_sentinel = object()
    seen: list[tuple[str, bool]] = []

    def fake_load_module(obj_path: str, *, enable_tvm_ffi: bool = False):
        seen.append((obj_path, enable_tvm_ffi))
        return _FakeExternalModule(obj_path, enable_tvm_ffi, loaded_sentinel)

    _ensure_cutlass_runtime(monkeypatch, fake_load_module)
    tvm_compiled = _FakeTvmFfiCompiled(b"TVM_FFI_ELF")
    res = aot_cache.load_or_compile_cute_aot(
        key_parts=("tvm",),
        enable_tvm_ffi=True,
        cache_dir=tmp_path,
        build_fn=lambda: tvm_compiled,
    )
    assert res is loaded_sentinel
    assert len(tvm_compiled.export_calls) == 1
    obj_arg, fn_name = tvm_compiled.export_calls[0]
    assert obj_arg.endswith(f"{fn_name}.o")
    assert seen == [(str((tmp_path / f"{fn_name}.o").resolve()), True)]


def test_concurrent_threads_compile_once_under_lock(monkeypatch, tmp_path):
    loaded_sentinel = object()
    build_calls = 0
    counter_lock = threading.Lock()

    def fake_load_module(obj_path: str, *, enable_tvm_ffi: bool = False):
        return _FakeExternalModule(obj_path, enable_tvm_ffi, loaded_sentinel)

    _ensure_cutlass_runtime(monkeypatch, fake_load_module)

    def build_fn():
        nonlocal build_calls
        time.sleep(0.05)
        with counter_lock:
            build_calls += 1
        return _FakeCompiled(b"CONCURRENT_ELF")

    results: list[object] = []
    errors: list[BaseException] = []
    barrier = threading.Barrier(4)

    def worker():
        try:
            barrier.wait()
            results.append(
                aot_cache.load_or_compile_cute_aot(
                    key_parts=("concurrent",),
                    cache_dir=tmp_path,
                    build_fn=build_fn,
                )
            )
        except BaseException as exc:  # pragma: no cover - surfaced by assert below
            errors.append(exc)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert not errors
    assert build_calls == 1
    assert len(results) == 4 and all(r is loaded_sentinel for r in results)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_cute_dsl_export_load_0ulp_roundtrip(tmp_path):
    """Real SM100 CuTe DSL @cute.kernel / @cute.jit export_to_c + load_module 0-ULP roundtrip."""
    import torch
    import cutlass
    import cutlass.cute as cute
    import cutlass.cute.runtime as cr

    if not torch.cuda.is_available():
        pytest.skip("CUDA device required")
    if torch.cuda.get_device_capability(0)[0] < 10:
        pytest.skip("SM100 device required")

    # PEP 563 (from __future__ import annotations) makes cutlass.cute's eval_str=True inspect module globals.
    globals()["cute"] = cute

    @cute.kernel
    def affine_kernel(gX: cute.Tensor, gY: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        bidx, _, _ = cute.arch.block_idx()
        bdim, _, _ = cute.arch.block_dim()
        idx = bidx * bdim + tidx
        if idx < gX.shape[0]:
            gY[idx] = gX[idx] * 1.5 + 0.25

    @cute.jit
    def affine_launch(mX: cute.Tensor, mY: cute.Tensor):
        n = mX.shape[0]
        affine_kernel(mX, mY).launch(grid=((n + 127) // 128, 1, 1), block=(128, 1, 1))

    x = torch.linspace(-4.0, 4.0, 1024, device="cuda", dtype=torch.float32)
    ref = torch.addcmul(torch.full_like(x, 0.25), x, torch.full_like(x, 1.5))

    from invariant_kernel.kernels.common.arch import cute_arch_tag

    arch_tag = cute_arch_tag()
    for enable_tvm_ffi in (False, True):
        aot_cache._LOADED_MODULES.clear()
        compile_opts = f"--gpu-arch {arch_tag}" + (" --enable-tvm-ffi" if enable_tvm_ffi else "")
        n_sym = cute.sym_int()
        fx = cr.make_fake_compact_tensor(cutlass.Float32, (n_sym,), stride_order=(0,))
        fy = cr.make_fake_compact_tensor(cutlass.Float32, (n_sym,), stride_order=(0,))

        fn_miss = aot_cache.load_or_compile_cute_aot(
            key_parts=("sm100_affine_test", enable_tvm_ffi),
            source_files=[Path(__file__)],
            compile_options=compile_opts,
            cuda_arch=arch_tag,
            enable_tvm_ffi=enable_tvm_ffi,
            cache_dir=tmp_path,
            build_fn=lambda opts=compile_opts: cute.compile(affine_launch, fx, fy, options=opts),
        )
        y_miss = torch.empty_like(x)
        if enable_tvm_ffi:
            fn_miss(x, y_miss)
        else:
            tx = cr.from_dlpack(x).mark_compact_shape_dynamic(mode=0, stride_order=(0,))
            ty = cr.from_dlpack(y_miss).mark_compact_shape_dynamic(mode=0, stride_order=(0,))
            fn_miss(tx, ty)
        torch.cuda.synchronize()
        assert torch.equal(y_miss.view(torch.int32), ref.view(torch.int32))

        # Force cold disk load without recompiling.
        aot_cache._LOADED_MODULES.clear()
        fn_hit = aot_cache.load_or_compile_cute_aot(
            key_parts=("sm100_affine_test", enable_tvm_ffi),
            source_files=[Path(__file__)],
            compile_options=compile_opts,
            cuda_arch=arch_tag,
            enable_tvm_ffi=enable_tvm_ffi,
            cache_dir=tmp_path,
            build_fn=lambda: (_ for _ in ()).throw(AssertionError("expected AOT disk cache hit")),
        )
        y_hit = torch.empty_like(x)
        if enable_tvm_ffi:
            fn_hit(x, y_hit)
        else:
            tx_hit = cr.from_dlpack(x).mark_compact_shape_dynamic(mode=0, stride_order=(0,))
            ty_hit = cr.from_dlpack(y_hit).mark_compact_shape_dynamic(mode=0, stride_order=(0,))
            fn_hit(tx_hit, ty_hit)
        torch.cuda.synchronize()
        assert torch.equal(y_miss.view(torch.int32), y_hit.view(torch.int32))
