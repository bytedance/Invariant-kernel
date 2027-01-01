# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-20.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/common/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Shared host-side build, cache, and SM100 decode scaffolding for FA4 phase runtimes."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Sequence
import ctypes
import fcntl
import hashlib
import os
from pathlib import Path
import shutil
import subprocess
import threading
from typing import Any
import uuid

import torch

from ..arch import is_sm100
from ..cute_aot_cache import load_or_compile_cute_aot
from .source_contract import verify_fa4_source

_PHASE_NVCC_FLAGS = (
    "-std=c++17",
    "-O3",
    "-lineinfo",
    "-arch=sm_100a",
    "--fmad=false",
    "--shared",
    "-Xcompiler=-fPIC",
    "-Xptxas=-v",
)


def _resolve_phase_build_base(
    build_dir: str | Path | None,
    default_subdir: str,
) -> Path:
    """Resolve the phase extension cache directory (expanding ``~`` and honoring XDG)."""
    if build_dir is not None:
        raw = str(build_dir).strip()
        if raw:
            return Path(raw).expanduser().resolve()
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    cache_root = Path(xdg_cache).expanduser() if xdg_cache else Path.home() / ".cache"
    return (cache_root / "invariant_kernel" / default_subdir).resolve()


def load_phase_decode_library(
    source: Path,
    *,
    build_dir: str | Path | None,
    default_subdir: str,
    configure_bindings: Callable[[ctypes.CDLL], None],
) -> ctypes.CDLL:
    """Compile (if needed) and load a phase ``decode.cu`` shared library."""
    flags = list(_PHASE_NVCC_FLAGS)
    key = hashlib.sha256(source.read_bytes() + repr(flags).encode()).hexdigest()
    base = _resolve_phase_build_base(build_dir, default_subdir)
    root = base / key
    root.mkdir(parents=True, exist_ok=True)
    output = root / "decode.so"
    if not output.exists():
        lock_path = root / ".build.lock"
        with open(lock_path, "a+", encoding="utf-8") as lock_file:
            fcntl.flock(lock_file.fileno(), fcntl.LOCK_EX)
            try:
                if not output.exists():
                    cuda_home = os.environ.get("CUDA_HOME", "").strip()
                    nvcc = (
                        Path(cuda_home).expanduser() / "bin/nvcc"
                        if cuda_home
                        else shutil.which("nvcc")
                    )
                    if nvcc is None:
                        raise RuntimeError(
                            "nvcc was not found; set CUDA_HOME to the declared toolkit"
                        )
                    tmp_output = root / f"decode.{os.getpid()}.{uuid.uuid4().hex}.so"
                    try:
                        command = [str(nvcc), *flags, str(source), "-o", str(tmp_output)]
                        run = subprocess.run(command, text=True, capture_output=True)
                        (root / "build.log").write_text(
                            run.stdout + run.stderr, encoding="utf-8"
                        )
                        if run.returncode:
                            raise RuntimeError(run.stderr)
                        os.replace(tmp_output, output)
                    except BaseException:
                        tmp_output.unlink(missing_ok=True)
                        raise
            finally:
                fcntl.flock(lock_file.fileno(), fcntl.LOCK_UN)
    lib = ctypes.CDLL(str(output))
    configure_bindings(lib)
    status = lib.configure_phase_decode()
    if status:
        raise RuntimeError(f"CUDA shared memory configuration failed: {status}")
    lib.path = output
    return lib


def tensor_signature(value: Any) -> tuple[str, tuple[int, ...], tuple[int, ...], str] | None:
    """Exact layout signature for FA4 plan rebinding."""
    if isinstance(value, torch.Tensor):
        return (str(value.dtype), tuple(value.shape), tuple(value.stride()), str(value.device))
    return None


def compile_signature(value: Any) -> tuple[str, int, Any, str] | None:
    """Match dynamic layouts emitted by ``to_cute_tensor`` (sizes/outer strides runtime)."""
    if isinstance(value, torch.Tensor):
        from flash_attn.cute.cute_dsl_utils import get_broadcast_dims

        return (str(value.dtype), value.ndim, get_broadcast_dims(value), str(value.device))
    return None


def cached_compile(
    cache: OrderedDict,
    *,
    cache_tag: str,
    key: Any,
    source_files: Sequence[Path],
    build: Callable[[], Any],
    maxsize: int,
) -> Any:
    """LRU + disk AOT cache lookup shared by FA4 phase runtimes."""
    if key in cache:
        cache.move_to_end(key)
        return cache[key]
    result = load_or_compile_cute_aot(
        key_parts=(cache_tag, key),
        source_files=tuple(source_files),
        compile_options="--enable-tvm-ffi",
        cuda_arch="sm_100a",
        enable_tvm_ffi=True,
        build_fn=build,
    )
    cache[key] = result
    if len(cache) > maxsize:
        cache.popitem(last=False)
    return result


def select_decode_nc(batch: int, splits: int, sm_count: int) -> int:
    """Choose wave-balanced CTA-per-request count fitting ``sm_count``."""
    nc_cap = min(splits, max(1, sm_count // (batch * 2)))
    min_iters = (splits + nc_cap - 1) // nc_cap
    return (splits + min_iters - 1) // min_iters


def validate_fold_k0(fold_k0: int, variant: int, nc: int, splits: int) -> bool:
    """Validate optional CTA-0 contiguous prefix split count and return ``fold_prefix``."""
    if fold_k0 != 0 and (variant != 3 or nc < 2 or not (2 <= fold_k0 < splits)):
        raise ValueError(
            f"Invalid fold_k0={fold_k0} for variant={variant}, nc={nc}, splits={splits}"
        )
    return fold_k0 >= 2


def get_decode_dummies(
    cache: dict[torch.device, dict[str, torch.Tensor]],
    device: torch.device,
    *,
    head_dim: int,
    with_gate: bool = False,
    skip_store_on_capture: bool = False,
) -> dict[str, torch.Tensor]:
    """Return per-device dummy tensors for optional SM100 decode kernel operands."""
    d = cache.get(device)
    if d is None:
        d = {
            "p0": torch.empty((1, 1, head_dim), dtype=torch.float32, device=device),
            "l0": torch.empty((1, 1), dtype=torch.float32, device=device),
            "idx": torch.empty((2,), dtype=torch.int32, device=device),
        }
        if with_gate:
            d["gate"] = torch.empty((1, 16, head_dim), dtype=torch.bfloat16, device=device)
        if not (skip_store_on_capture and torch.cuda.is_current_stream_capturing()):
            cache[device] = d
    return d


class Sm100DecodeBase:
    """Shared host lifecycle for SM100 tcgen05 decode + PDL ``--fmad=false`` merge."""

    _merge_error_prefix: str = "CUDA fast phase merge launch failed"

    def _init_host_state(
        self,
        *,
        lib: ctypes.CDLL,
        batch: int,
        capacity: int,
        splits: int,
        variant: int,
        nc: int,
        pdl: bool,
        merge_mode: int,
        fold_k0: int,
        has_uk: bool,
        has_uq: bool,
        dummies: dict[str, torch.Tensor],
    ) -> None:
        self._lib = lib
        self._launch_merge_raw = lib.launch_phase_merge_fast
        self.batch = batch
        self.capacity = capacity
        self.splits = splits
        self.variant = variant
        self.nc = nc
        self.pdl = pdl
        self.merge_mode = merge_mode
        self.fold_k0 = fold_k0
        self.fold_prefix = validate_fold_k0(fold_k0, variant, nc, splits)
        self.needs_workspace = variant == 3
        self._needs_merge = variant == 3
        self._has_uk = has_uk
        self._has_uq = has_uq
        self._dummies = dummies
        self._bound_args = None
        self._merge_args = None
        self._device = None

    @staticmethod
    def _device_index(device: torch.device) -> int:
        return device.index if device.index is not None else torch.cuda.current_device()

    def release_bindings(self) -> None:
        self._bound_args = None
        self._merge_args = None
        self._device = None

    def run(self) -> None:
        torch.cuda.set_device(self._device)
        self._fn(*self._bound_args)
        if self._needs_merge:
            stream = torch.cuda.current_stream(self._device).cuda_stream
            status = self._launch_merge_raw(*self._merge_args, stream)
            if status:
                raise RuntimeError(f"{self._merge_error_prefix}: {status}")


def is_sm100_decode_eligible_common(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, output: torch.Tensor,
    page_table: torch.Tensor | None, *, head_dim: int, allowed_page_sizes: tuple[int, ...],
    debug: bool, require_q_contiguous: bool = True, gate: torch.Tensor | None = None,
    is_sm100_fn: Callable[[torch.device], bool] | None = None,
    head_pairs: tuple[tuple[int, int], ...] = ((16, 2),),
) -> bool:
    """Shared tensor/layout/device eligibility check for SM100 tcgen05 decode of ``(Hq, Hkv)`` in ``head_pairs``."""
    if debug or page_table is None:
        return False
    if q.ndim != 4 or k.ndim != 4 or q.shape[1] != 1 or (q.shape[2], k.shape[2]) not in head_pairs or q.shape[3] != head_dim:
        return False
    if q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or v.dtype != torch.bfloat16:
        return False
    if k.shape != v.shape or k.shape[1] not in allowed_page_sizes or k.shape[3] != head_dim:
        return False
    if (q.data_ptr() % 16) or (k.data_ptr() % 16) or (v.data_ptr() % 16) or (output.data_ptr() % 16):
        return False
    if (require_q_contiguous and not q.is_contiguous()) or not output.is_contiguous():
        return False
    for tensor in (k, v):
        if tensor.stride(-1) != 1 or any(s <= 0 or s % 8 for s in tensor.stride()[:-1]):
            return False
    if gate is not None and (
        gate.shape != q.shape or gate.dtype != q.dtype or gate.device != q.device
        or not gate.is_contiguous() or gate.data_ptr() % 16
    ):
        return False
    return bool((is_sm100 if is_sm100_fn is None else is_sm100_fn)(q.device))


def allocate_sm100_decode_workspace(
    workspace: torch.Tensor | None, *, rows: int, splits: int, head_dim: int,
    device: torch.device, validate: bool = False,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Allocate or carve ``(p0[rows, splits, head_dim], l0[rows, splits])`` FP32 partials."""
    if workspace is None:
        return (
            torch.empty((rows, splits, head_dim), dtype=torch.float32, device=device),
            torch.empty((rows, splits), dtype=torch.float32, device=device),
        )
    p_bytes = rows * splits * head_dim * 4
    needed = p_bytes + rows * splits * 4
    if validate and (
        workspace.dtype != torch.uint8 or workspace.device != device
        or not workspace.is_contiguous() or workspace.data_ptr() % 16 or workspace.numel() < needed
    ):
        raise ValueError("External decode workspace is misaligned or too small")
    return (
        workspace[:p_bytes].view(torch.float32).view(rows, splits, head_dim),
        workspace[p_bytes:needed].view(torch.float32).view(rows, splits),
    )


def prepare_sm100_decode_views(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, output: torch.Tensor, lse: torch.Tensor,
    page_table: torch.Tensor, seqused_q: torch.Tensor | None, seqused_k: torch.Tensor | None,
    *, batch: int, head_dim: int, needs_workspace: bool, has_uk: bool, has_uq: bool,
    dummies: dict[str, torch.Tensor], p0: torch.Tensor | None = None, l0: torch.Tensor | None = None,
    gate: torch.Tensor | None = None, with_gate: bool = False, has_gate: bool = False,
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Build SM100 tcgen05 decode kernel tensor views and dummy fallbacks."""
    query_heads, kv_heads = q.shape[-2], k.shape[2]
    qv = (q[:, 0, :, :] if q.ndim == 4 else q).view(batch, kv_heads, query_heads // kv_heads, head_dim).permute(2, 3, 1, 0)
    kv, vv = k.permute(1, 3, 2, 0), v.permute(3, 1, 2, 0)
    ov, lv = output.view(batch, query_heads, head_dim), lse.view(batch, query_heads)
    if needs_workspace:
        assert p0 is not None and l0 is not None
        p0_t, l0_t = p0, l0
    else:
        p0_t, l0_t = dummies["p0"], dummies["l0"]
    uk = seqused_k if has_uk else dummies["idx"]
    uq = seqused_q if has_uq else dummies["idx"]
    if with_gate:
        gv = dummies["gate"] if not has_gate else (gate[:, 0, :, :] if gate.ndim == 4 else gate).view(batch, query_heads, head_dim)
        return (qv, kv, vv, gv, ov, lv, p0_t, l0_t, page_table, uk, uq), p0_t, l0_t, ov, lv, gv
    return (qv, kv, vv, ov, lv, p0_t, l0_t, page_table, uk, uq), p0_t, l0_t, ov, lv, None


def virtual_cute_arg(t: Any, index: int, *, align_out_arg3: bool = False) -> Any:
    """Convert virtual-split producer arguments into CuTe tensors with fixed alignments."""
    if not isinstance(t, torch.Tensor):
        return t
    from flash_attn.cute.cute_dsl_utils import to_cute_tensor

    if index in (6, 7, 8, 9, 10):
        return to_cute_tensor(t, assumed_align=4, leading_dim=1 if index == 10 else 0)
    if index == 17 or (align_out_arg3 and index == 3):
        return to_cute_tensor(t, assumed_align=16)
    if index < (3 if align_out_arg3 else 5):
        return to_cute_tensor(t)
    return to_cute_tensor(t, assumed_align=4)


def validate_varlen_paged_virtual_inputs(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor, page_table: torch.Tensor, *, output: torch.Tensor, lse: torch.Tensor,
    head_dim: int, allowed_page_sizes: tuple[int, ...], family_name: str,
    seqused_q: torch.Tensor | None = None, gate: torch.Tensor | None = None, ungated: torch.Tensor | None = None,
    query_heads: int = 16, kv_heads: int = 2,
) -> int:
    """Validate ragged varlen+paged virtual-split inputs and return ``batch``."""
    if not q.is_cuda or not is_sm100(q.device):
        raise ValueError(f"{family_name} requires SM100")
    if q.ndim != 3 or tuple(q.shape[1:]) != (query_heads, head_dim) or q.shape[0] < 1:
        raise ValueError(f"Expected Q[total_q,{query_heads},{head_dim}] with total_q >= 1")
    if any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v, output)):
        raise ValueError("Q/K/V/output must be BF16 on one device")
    if k.shape != v.shape or k.ndim != 4 or k.shape[1] not in allowed_page_sizes or tuple(k.shape[2:]) != (kv_heads, head_dim):
        raise ValueError(f"Expected paged K/V[P,{'|'.join(map(str, allowed_page_sizes))},{kv_heads},{head_dim}]")
    if not q.is_contiguous() or not output.is_contiguous() or q.data_ptr() % 16 or output.data_ptr() % 16 or output.shape != q.shape:
        raise ValueError("Q/output must be aligned contiguous BF16 with matching shape")
    for tensor in (k, v):
        if tensor.data_ptr() % 16 or tensor.stride(-1) != 1 or any(s <= 0 or s % 8 for s in tensor.stride()[:-1]):
            raise ValueError("K/V require aligned positive outer strides and unit D stride")
    for label, optional in (("Gate", gate), ("Ungated output", ungated)):
        if optional is not None and (optional.shape != q.shape or optional.dtype != q.dtype or optional.device != q.device or not optional.is_contiguous() or optional.data_ptr() % 16):
            raise ValueError(f"{label} must be aligned contiguous BF16 with Q shape")
    if lse.shape != (q.shape[0], query_heads) or lse.dtype != torch.float32 or lse.device != q.device or not lse.is_contiguous() or lse.data_ptr() % 4:
        raise ValueError(f"lse must be aligned contiguous FP32 [total_q,{query_heads}] on Q device")
    if cu_seqlens_q.ndim != 1 or cu_seqlens_q.dtype != torch.int32 or cu_seqlens_q.device != q.device or not cu_seqlens_q.is_contiguous() or cu_seqlens_q.shape[0] < 2:
        raise ValueError("cu_seqlens_q must be contiguous device int32 [B+1]")
    batch = cu_seqlens_q.shape[0] - 1
    if seqused_k.ndim != 1 or seqused_k.shape[0] != batch or seqused_k.dtype != torch.int32 or seqused_k.device != q.device or not seqused_k.is_contiguous():
        raise ValueError("seqused_k must be contiguous device int32 [B]")
    if page_table.ndim != 2 or page_table.shape[0] != batch or page_table.shape[1] < 1 or page_table.dtype != torch.int32 or page_table.device != q.device or not page_table.is_contiguous():
        raise ValueError("page_table must be contiguous device int32 [B, pages]")
    if seqused_q is not None and (seqused_q.ndim != 1 or seqused_q.shape[0] != batch or seqused_q.dtype != torch.int32 or seqused_q.device != q.device or not seqused_q.is_contiguous()):
        raise ValueError("seqused_q must be contiguous device int32 [B]")
    return batch


def get_or_compile_varlen_producer(
    fast_cache: dict[tuple, Any], *, fast_key: tuple | None, slice_args: tuple[Any, ...],
    compile_key_prefix: tuple[Any, ...], cached_compile_fn: Callable[[Any, Callable[[], Any]], Any],
    build_producer: Callable[[], Any], align_out_arg3: bool = False,
) -> Any:
    """Fast-cache lookup + verified AOT compilation for ragged varlen+paged virtual split."""
    fn = fast_cache.get(fast_key) if fast_key is not None else None
    if fn is not None:
        return fn
    verify_fa4_source()
    key = (*compile_key_prefix, tuple(compile_signature(t) for t in slice_args))

    def _build():
        import cutlass.cute as cute

        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        cargs = tuple(virtual_cute_arg(t, i, align_out_arg3=align_out_arg3) for i, t in enumerate(slice_args))
        return cute.compile(build_producer(), *cargs, stream, options="--enable-tvm-ffi")

    fn = cached_compile_fn(key, _build)
    if fast_key is not None:
        fast_cache[fast_key] = fn
    return fn


__all__ = [
    "Sm100DecodeBase",
    "allocate_sm100_decode_workspace",
    "cached_compile",
    "compile_signature",
    "get_decode_dummies",
    "get_or_compile_varlen_producer",
    "is_sm100_decode_eligible_common",
    "load_phase_decode_library",
    "prepare_sm100_decode_views",
    "select_decode_nc",
    "tensor_signature",
    "validate_fold_k0",
    "validate_varlen_paged_virtual_inputs",
    "virtual_cute_arg",
]
