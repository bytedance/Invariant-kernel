# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Host-side AOT build/cache and fast ctypes launch for ``reduce_pdl.cu``."""

from __future__ import annotations

import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import sys
import threading
import uuid

from ....common.arch import cute_arch_tag

_SOURCE = Path(__file__).with_name("reduce_pdl.cu")
_BASE_NVCC_FLAGS = ("--fmad=false", "-std=c++17", "-O3", "--shared", "-Xcompiler=-fPIC")
_LIB_CACHE: dict[str, ctypes.CDLL | None] = {}
_LAUNCH_FN_BY_DEV: dict[int, object | None] = {}
_BUILD_LOCK = threading.Lock()


def _cache_base() -> Path:
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    root = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return (root / "invariant_kernel" / "qwen38_gr_reduce_pdl").resolve()


def _find_nvcc() -> Path | None:
    cuda_home = os.environ.get("CUDA_HOME", "").strip()
    candidates = [
        Path(cuda_home).expanduser() / "bin" / "nvcc" if cuda_home else None,
        Path(which) if (which := shutil.which("nvcc")) else None,
        Path(sys.executable).parent / "nvcc",
        Path("/usr/local/cuda/bin/nvcc"),
    ]
    for path in candidates:
        if path is not None and path.is_file():
            return path
    return None


def _load_or_build(arch_tag: str) -> ctypes.CDLL | None:
    if arch_tag in _LIB_CACHE:
        return _LIB_CACHE[arch_tag]
    with _BUILD_LOCK:
        if arch_tag in _LIB_CACHE:
            return _LIB_CACHE[arch_tag]
        flags = (f"-arch={arch_tag}", *_BASE_NVCC_FLAGS)
        try:
            key = hashlib.sha256(_SOURCE.read_bytes() + repr(flags).encode()).hexdigest()
            root = _cache_base() / key
            root.mkdir(parents=True, exist_ok=True)
            output = root / "reduce_pdl.so"
            if not output.exists():
                lock_path = root / ".build.lock"
                with open(lock_path, "a+", encoding="utf-8") as lock_file:
                    fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
                    try:
                        if not output.exists():
                            nvcc = _find_nvcc()
                            if nvcc is None:
                                _LIB_CACHE[arch_tag] = None
                                return None
                            tmp = root / f"reduce_pdl.{os.getpid()}.{uuid.uuid4().hex}.so"
                            try:
                                run = subprocess.run(
                                    [str(nvcc), *flags, str(_SOURCE), "-o", str(tmp)],
                                    text=True,
                                    capture_output=True,
                                )
                                (root / "build.log").write_text(
                                    run.stdout + run.stderr, encoding="utf-8"
                                )
                                if run.returncode:
                                    _LIB_CACHE[arch_tag] = None
                                    return None
                                os.replace(tmp, output)
                            except BaseException:
                                tmp.unlink(missing_ok=True)
                                raise
                    finally:
                        fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
            lib = ctypes.CDLL(str(output))
            fn = lib.launch_gr_split_k_reduce_pdl
            fn.argtypes = (
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int,
                ctypes.c_int64,
            )
            fn.restype = ctypes.c_int
            _LIB_CACHE[arch_tag] = lib
            return lib
        except (AttributeError, OSError, RuntimeError, subprocess.SubprocessError):
            _LIB_CACHE[arch_tag] = None
            return None


def get_reduce_pdl_launcher(dev_idx: int):
    """Return bound ``launch_gr_split_k_reduce_pdl`` ctypes callable or ``None``."""
    if dev_idx in _LAUNCH_FN_BY_DEV:
        return _LAUNCH_FN_BY_DEV[dev_idx]
    import torch

    if torch.cuda.is_current_stream_capturing():
        return None
    lib = _load_or_build(cute_arch_tag(dev_idx))
    fn = None if lib is None else lib.launch_gr_split_k_reduce_pdl
    if not torch.cuda.is_current_stream_capturing():
        _LAUNCH_FN_BY_DEV[dev_idx] = fn
    return fn


def launch_reduce_pdl_fast(ws, out, m: int, n: int, split_k: int, dev_idx: int) -> int | None:
    """Launch CUDA PDL split-K reducer on current raw stream; returns status or ``None``."""
    fn = get_reduce_pdl_launcher(dev_idx)
    if fn is None:
        return None
    import torch

    stream_ptr = torch._C._cuda_getCurrentRawStream(dev_idx)
    return int(fn(ws.data_ptr(), out.data_ptr(), m, n, out.stride(0), split_k, stream_ptr))
