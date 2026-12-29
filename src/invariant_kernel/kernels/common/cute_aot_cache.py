# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Persistent local-NVMe AOT object cache for compiled CuTe DSL kernels."""

from __future__ import annotations

import errno
import fcntl
import hashlib
import inspect
import json
import os
from pathlib import Path
import tempfile
import threading
import time
from typing import Any, Callable, Sequence

from .arch import cute_arch_tag

DEFAULT_CUTE_AOT_DIR = "~/.cache/invariant_kernel/cute_aot"

_CACHE_LOCK = threading.Lock()
_DEFAULT_CACHE_DIR_OVERRIDE: Path | None = None
_KEY_LOCKS: dict[tuple[str, str, bool], threading.Lock] = {}
_LOADED_MODULES: dict[tuple[str, str, bool], tuple[Any, Any]] = {}


def _cutlass_version() -> str:
    try:
        import cutlass

        return str(getattr(cutlass, "__version__", "unknown"))
    except ImportError:
        return "unknown"


def _sha256_bytes(path: str | os.PathLike[str]) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as stream:
        while True:
            chunk = stream.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
    return h.hexdigest()


def _default_cute_aot_dir() -> str:
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    base = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return str(base / "invariant_kernel" / "cute_aot")


def set_default_cute_aot_dir(cache_dir: str | os.PathLike[str] | None) -> None:
    """Set or clear an explicit process-local override for the CuTe AOT cache directory."""
    global _DEFAULT_CACHE_DIR_OVERRIDE
    _DEFAULT_CACHE_DIR_OVERRIDE = (
        None if cache_dir is None else Path(cache_dir).expanduser().resolve()
    )


def get_default_cute_aot_dir() -> Path:
    """Return the active default CuTe AOT cache directory."""
    return _resolve_cache_dir(None)


def _resolve_cache_dir(cache_dir: str | os.PathLike[str] | None) -> Path:
    if cache_dir is not None:
        return Path(cache_dir).expanduser().resolve()
    if _DEFAULT_CACHE_DIR_OVERRIDE is not None:
        return _DEFAULT_CACHE_DIR_OVERRIDE
    return Path(_default_cute_aot_dir()).expanduser().resolve()


def _canonicalize_source_path(path: str | os.PathLike[str]) -> str:
    """Normalize source file path to a worktree/tarball-invariant relative key.

    Because versioned code tarballs (e.g. ``code_dsv41_<sha8>``) and git worktrees
    place identical source files under different absolute prefixes, hashing raw
    ``str(p)`` invalidated 100% of the NVMe CuTe AOT cache on every commit even when
    kernel sources were byte-for-byte unchanged. Canonicalizing to package-relative
    POSIX paths while still hashing full file SHA256 bytes preserves cryptographic
    invalidation on any 1-byte source edit while achieving 100% cross-worktree hits.
    """
    p = Path(path).resolve()
    parts = p.parts
    for marker in ("invariant_kernel", "tools", "flash_attn"):
        if marker in parts:
            idx = len(parts) - 1 - parts[::-1].index(marker)
            return "/".join(parts[idx:])
    return p.name


def _compute_key_digest(
    *,
    key_parts: Any,
    source_files: Sequence[str | os.PathLike[str]],
    compile_options: str,
    cuda_arch: str,
    enable_tvm_ffi: bool,
) -> str:
    payload = {
        "cutlass_version": _cutlass_version(),
        "cuda_arch": str(cuda_arch),
        "compile_options": str(compile_options),
        "enable_tvm_ffi": bool(enable_tvm_ffi),
        "source_files": sorted(
            (_canonicalize_source_path(p), _sha256_bytes(p)) for p in source_files
        ),
        "key_parts": repr(key_parts),
    }
    encoded = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _get_key_lock(mem_key: tuple[str, str, bool]) -> threading.Lock:
    with _CACHE_LOCK:
        lock = _KEY_LOCKS.get(mem_key)
        if lock is None:
            lock = threading.Lock()
            _KEY_LOCKS[mem_key] = lock
        return lock


def _safe_stat(path: Path) -> tuple[int, int, int, int] | None:
    try:
        st = path.stat()
    except OSError:
        return None
    return (st.st_dev, st.st_ino, st.st_mtime_ns, st.st_size)


def _remove_if_unchanged(
    path: Path, expected_stat: tuple[int, int, int, int] | None
) -> None:
    if expected_stat is None or _safe_stat(path) != expected_stat:
        return
    try:
        path.unlink()
    except OSError:
        pass


def _export_compiled_to_object(compiled: Any, tmp_dir: Path, prefix: str) -> Path:
    export_fn = compiled.export_to_c
    tmp_obj = tmp_dir / f"{prefix}.o"
    try:
        params = list(inspect.signature(export_fn).parameters)
    except (TypeError, ValueError):
        params = []
    # TVMFFIJitCompiledFunctionBase.export_to_c expects (object_file_path, function_name),
    # whereas JitCompiledFunction.export_to_c expects (dir_path, file_name, function_prefix).
    if params and params[0] == "object_file_path":
        export_fn(str(tmp_obj), prefix)
    else:
        export_fn(str(tmp_dir), prefix, prefix)
    if not tmp_obj.is_file() or tmp_obj.stat().st_size == 0:
        raise RuntimeError(f"export_to_c did not produce non-empty {tmp_obj}")
    return tmp_obj


def _load_aot_symbol(
    obj_path: Path, prefix: str, *, enable_tvm_ffi: bool
) -> tuple[Any, Any]:
    import cutlass.cute.runtime as cute_runtime

    module_obj = cute_runtime.load_module(
        str(obj_path), enable_tvm_ffi=bool(enable_tvm_ffi)
    )
    fn = module_obj[prefix]
    if fn is None:
        raise RuntimeError(f"Symbol {prefix!r} resolved to None in {obj_path}")
    return module_obj, fn


def _acquire_flock_fuse_safe(lock_fd: int, *, timeout_s: float = 120.0) -> bool:
    """Acquire an advisory exclusive lock, falling back to non-blocking polling on FUSE ``ENOSYS``.

    Returns True when a file lock was acquired (caller must unlock), or False when the
    filesystem does not support ``flock`` at all (caller may proceed lockless because
    export + ``os.replace`` is atomic and preserves both disk and in-memory caching).
    """
    try:
        fcntl.flock(lock_fd, fcntl.LOCK_EX)
        return True
    except OSError as exc:
        if exc.errno not in (errno.ENOSYS, errno.EOPNOTSUPP):
            raise
    deadline = time.monotonic() + float(timeout_s)
    while True:
        try:
            fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return True
        except BlockingIOError:
            if time.monotonic() >= deadline:
                return False
            time.sleep(0.05)
        except OSError as exc:
            if exc.errno in (errno.EAGAIN, errno.EWOULDBLOCK):
                if time.monotonic() >= deadline:
                    return False
                time.sleep(0.05)
                continue
            if exc.errno in (errno.ENOSYS, errno.EOPNOTSUPP):
                return False
            raise


def load_or_compile_cute_aot(
    *,
    key_parts: Any,
    source_files: Sequence[str | os.PathLike[str]] = (),
    compile_options: str = "",
    cuda_arch: str | None = None,
    enable_tvm_ffi: bool = False,
    cache_dir: str | os.PathLike[str] | None = None,
    enabled: bool = True,
    build_fn: Callable[[], Any],
) -> Any:
    """Return a cached AOT-loaded CuTe kernel or build, export, and cache it."""
    if not enabled:
        return build_fn()

    # Resolve SM100-family target arch dynamically so SM100 (B200) and SM103 (GB300)
    # never collide in the local AOT cache while preserving exact SM100 key digests.
    resolved_cuda_arch = cute_arch_tag() if cuda_arch is None else str(cuda_arch)
    tvm_ffi_flag = bool(enable_tvm_ffi)
    resolved_cache_dir = _resolve_cache_dir(cache_dir)
    digest = _compute_key_digest(
        key_parts=key_parts,
        source_files=source_files,
        compile_options=compile_options,
        cuda_arch=resolved_cuda_arch,
        enable_tvm_ffi=tvm_ffi_flag,
    )
    prefix = f"cute_aot_{digest[:24]}"
    mem_key = (str(resolved_cache_dir), prefix, tvm_ffi_flag)

    with _CACHE_LOCK:
        cached = _LOADED_MODULES.get(mem_key)
        if cached is not None:
            return cached[1]

    with _get_key_lock(mem_key):
        with _CACHE_LOCK:
            cached = _LOADED_MODULES.get(mem_key)
            if cached is not None:
                return cached[1]

        try:
            resolved_cache_dir.mkdir(parents=True, exist_ok=True)
            lock_fd = os.open(
                resolved_cache_dir / f"{prefix}.lock", os.O_CREAT | os.O_RDWR, 0o666
            )
        except OSError:
            return build_fn()

        obj_path = resolved_cache_dir / f"{prefix}.o"
        try:
            locked = False
            try:
                locked = _acquire_flock_fuse_safe(lock_fd)
            except OSError:
                return build_fn()

            try:
                if obj_path.is_file():
                    pre_stat = _safe_stat(obj_path)
                    try:
                        module_obj, fn = _load_aot_symbol(
                            obj_path, prefix, enable_tvm_ffi=tvm_ffi_flag
                        )
                    except Exception:
                        _remove_if_unchanged(obj_path, pre_stat)
                        return build_fn()
                    with _CACHE_LOCK:
                        _LOADED_MODULES[mem_key] = (module_obj, fn)
                    return fn

                compiled = build_fn()
                if not callable(getattr(compiled, "export_to_c", None)):
                    return compiled

                placed_stat: tuple[int, int, int, int] | None = None
                try:
                    with tempfile.TemporaryDirectory(
                        dir=resolved_cache_dir, prefix=f".tmp_{prefix}_"
                    ) as tmp_dir_str:
                        tmp_obj = _export_compiled_to_object(
                            compiled, Path(tmp_dir_str), prefix
                        )
                        placed_stat = _safe_stat(tmp_obj)
                        os.replace(tmp_obj, obj_path)
                    module_obj, fn = _load_aot_symbol(
                        obj_path, prefix, enable_tvm_ffi=tvm_ffi_flag
                    )
                except Exception:
                    _remove_if_unchanged(obj_path, placed_stat)
                    return compiled

                with _CACHE_LOCK:
                    _LOADED_MODULES[mem_key] = (module_obj, fn)
                return fn
            finally:
                if locked:
                    try:
                        fcntl.flock(lock_fd, fcntl.LOCK_UN)
                    except OSError:
                        pass
        finally:
            os.close(lock_fd)


def is_aligned_16b(tensor: Any) -> bool:
    """Return True when ``tensor`` has unit last-dim stride, 16B base ptr, and 16B-aligned outer strides."""
    if tensor.stride(-1) != 1 or (tensor.data_ptr() % 16) != 0:
        return False
    elem_bytes = int(tensor.element_size())
    if elem_bytes <= 0 or 16 % elem_bytes != 0:
        return False
    align_elems = 16 // elem_bytes
    return all((int(tensor.stride(dim)) % align_elems) == 0 for dim in range(tensor.ndim - 1))


def make_fake_3d_bf16(
    d2: int,
    *,
    align_d0: int = 8,
    align_d1: int = 8,
    assumed_align: int = 16,
) -> Any:
    """Build a dynamic-shape 3D BF16 CuTe fake tensor for offline AOT compilation."""
    from cutlass import BFloat16
    import cutlass.cute as cute

    return cute.runtime.make_fake_tensor(
        BFloat16,
        (cute.sym_int32(), cute.sym_int32(), d2),
        stride=(
            cute.sym_int64(divisibility=align_d0),
            cute.sym_int64(divisibility=align_d1),
            1,
        ),
        assumed_align=assumed_align,
    )


def make_fake_4d_bf16(
    d1: int,
    d3: int,
    *,
    align: int = 8,
    assumed_align: int = 16,
) -> Any:
    """Build a dynamic-shape 4D paged-KV BF16 CuTe fake tensor for offline AOT compilation."""
    from cutlass import BFloat16
    import cutlass.cute as cute

    return cute.runtime.make_fake_tensor(
        BFloat16,
        (cute.sym_int32(), d1, cute.sym_int32(), d3),
        stride=(
            cute.sym_int64(divisibility=align),
            cute.sym_int64(divisibility=align),
            cute.sym_int64(divisibility=align),
            1,
        ),
        assumed_align=assumed_align,
    )


def make_fake_2d(dtype: Any, *, assumed_align: int = 4) -> Any:
    """Build a dynamic-shape 2D row-major CuTe fake tensor for offline AOT compilation."""
    import cutlass.cute as cute

    return cute.runtime.make_fake_tensor(
        dtype,
        (cute.sym_int32(), cute.sym_int32()),
        stride=(cute.sym_int64(), 1),
        assumed_align=assumed_align,
    )


def make_fake_2d_fixed(
    dtype: Any,
    d0: int,
    d1: int,
    *,
    align_d0: int | None = None,
    assumed_align: int = 4,
) -> Any:
    """Build a fixed-shape 2D row-major CuTe fake tensor for offline AOT compilation."""
    import cutlass.cute as cute

    s0 = cute.sym_int64() if align_d0 is None else cute.sym_int64(divisibility=align_d0)
    return cute.runtime.make_fake_tensor(
        dtype,
        (d0, d1),
        stride=(s0, 1),
        assumed_align=assumed_align,
    )


def make_fake_3d_f32(d1: int, d2: int, *, assumed_align: int = 16) -> Any:
    """Build a 3D contiguous FP32 CuTe fake tensor with dynamic dim-0 for offline AOT compilation."""
    from cutlass import Float32
    import cutlass.cute as cute

    return cute.runtime.make_fake_tensor(
        Float32,
        (cute.sym_int32(), d1, d2),
        stride=(d1 * d2, d2, 1),
        assumed_align=assumed_align,
    )


def make_fake_1d(dtype: Any, *, assumed_align: int = 4, compact: bool = False) -> Any:
    """Build a dynamic-shape 1D CuTe fake tensor for offline AOT compilation."""
    import cutlass.cute as cute

    if compact:
        return cute.runtime.make_fake_compact_tensor(
            dtype, (cute.sym_int32(),), assumed_align=assumed_align
        )
    return cute.runtime.make_fake_tensor(
        dtype,
        (cute.sym_int32(),),
        stride=(1,),
        assumed_align=assumed_align,
    )


__all__ = [
    "DEFAULT_CUTE_AOT_DIR",
    "ENV_CUTE_AOT_DIR",
    "is_aligned_16b",
    "load_or_compile_cute_aot",
    "make_fake_1d",
    "make_fake_2d",
    "make_fake_2d_fixed",
    "make_fake_3d_bf16",
    "make_fake_3d_f32",
    "make_fake_4d_bf16",
]
