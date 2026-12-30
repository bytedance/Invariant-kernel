# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unified SM compute-capability query helper without import-time CUDA state."""

from __future__ import annotations

import importlib
import importlib.util
from types import ModuleType
from typing import Any

from .arch_profiles import (
    ArchProfile,
    UnsupportedArchitectureError,
    discover_arch_profiles,
    fallback_chain,
    get_arch_profile,
    register_arch_profile,
    registered_sms,
    unregister_arch_profile,
)

SM90: tuple[int, int] = (9, 0)
SM100: tuple[int, int] = (10, 0)
SM103: tuple[int, int] = (10, 3)
BLACKWELL_SM100_FAMILY: frozenset[tuple[int, int]] = frozenset({SM100, SM103})
DEFAULT_BLACKWELL_SM_COUNT: int = 148
SUPPORTED_CUTE_DSL_VERSIONS: frozenset[str] = frozenset({"4.6.2", "4.7.1", "4.8.0"})

_SM_COUNTS: dict[int, int] = {}
_SM_CAPABILITIES: dict[int, tuple[Any, tuple[int, int]]] = {}
_BACKEND_CACHE: dict[tuple[str, str, int], ModuleType] = {}
_TORCH_CUDA: Any = None
_TORCH_DEVICE_TYPE: type | None = None
_SM100_FAST_KEY: tuple[Any, Any, Any] | None = None
_SM100_FAST_CACHE: dict[int, bool] = {}
_SM103_FAST_KEY: tuple[Any, Any, Any] | None = None
_SM103_FAST_CACHE: dict[int, bool] = {}


def sm_capability(device: Any = None) -> tuple[int, int]:
    """Return cached ``(major, minor)`` SM capability, or ``(0, 0)`` on CPU/unavailable CUDA."""
    global _TORCH_CUDA, _TORCH_DEVICE_TYPE
    import torch

    if _TORCH_CUDA is None:
        _TORCH_CUDA = torch.cuda
        _TORCH_DEVICE_TYPE = torch.device

    if isinstance(device, torch.Tensor):
        device = device.device
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return (0, 0)
        idx: int | None = device.index
        target: Any = device
    elif isinstance(device, str):
        dev = torch.device(device)
        if dev.type != "cuda":
            return (0, 0)
        idx = dev.index
        target = dev
    elif isinstance(device, int):
        idx = device
        target = device
    elif device is None:
        idx = None
        target = None
    else:
        return (0, 0)

    if not torch.cuda.is_available():
        return (0, 0)

    cap_fn = torch.cuda.get_device_capability
    is_real_cap_fn = (
        getattr(cap_fn, "__module__", None) == "torch.cuda"
        and getattr(cap_fn, "__name__", None) == "get_device_capability"
    )
    if idx is None and is_real_cap_fn:
        idx = int(torch.cuda.current_device())
        target = idx
    if idx is not None:
        cached = _SM_CAPABILITIES.get(idx)
        if cached is not None and cached[0] is cap_fn:
            return cached[1]
        major, minor = cap_fn(target)
        cap = (int(major), int(minor))
        _SM_CAPABILITIES[idx] = (cap_fn, cap)
        return cap
    major, minor = cap_fn(target)
    return (int(major), int(minor))


def sm_count(device: Any = None) -> int:
    """Return cached SM (multiprocessor) count for a CUDA device, or ``0`` on CPU/unavailable CUDA."""
    import torch

    if isinstance(device, torch.Tensor):
        device = device.device
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return 0
        idx: int | None = device.index
    elif isinstance(device, str):
        dev = torch.device(device)
        if dev.type != "cuda":
            return 0
        idx = dev.index
    elif isinstance(device, int):
        idx = device
    elif device is None:
        idx = None
    else:
        return 0

    if not torch.cuda.is_available():
        return 0
    if idx is None:
        idx = int(torch.cuda.current_device())
    count = _SM_COUNTS.get(idx)
    if count is None:
        count = int(torch.cuda.get_device_properties(idx).multi_processor_count)
        _SM_COUNTS[idx] = count
    return count


def is_sm100(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an SM100-family Blackwell GPU (B200 ``(10, 0)`` or GB300 ``(10, 3)``)."""
    global _SM100_FAST_KEY
    tc = _TORCH_CUDA
    if tc is not None and type(device) is _TORCH_DEVICE_TYPE:
        if device.type != "cuda":
            return False
        idx = device.index
        if idx is not None:
            key = (tc.get_device_capability, tc.is_available, sm_capability)
            if key == _SM100_FAST_KEY:
                cached = _SM100_FAST_CACHE.get(idx)
                if cached is not None:
                    return cached
            else:
                _SM100_FAST_KEY = key
                _SM100_FAST_CACHE.clear()
            ok = sm_capability(device) in BLACKWELL_SM100_FAMILY
            _SM100_FAST_CACHE[idx] = ok
            return ok
    return sm_capability(device) in BLACKWELL_SM100_FAMILY


def is_sm103(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an NVIDIA SM103 (GB300, ``(10, 3)``) GPU."""
    global _SM103_FAST_KEY
    tc = _TORCH_CUDA
    if tc is not None and type(device) is _TORCH_DEVICE_TYPE:
        if device.type != "cuda":
            return False
        idx = device.index
        if idx is not None:
            key = (tc.get_device_capability, tc.is_available, sm_capability)
            if key == _SM103_FAST_KEY:
                cached = _SM103_FAST_CACHE.get(idx)
                if cached is not None:
                    return cached
            else:
                _SM103_FAST_KEY = key
                _SM103_FAST_CACHE.clear()
            ok = sm_capability(device) == SM103
            _SM103_FAST_CACHE[idx] = ok
            return ok
    return sm_capability(device) == SM103


def cute_arch_tag(device: Any = None) -> str:
    """Return the active architecture-accelerated PTX/CuTe arch tag (``sm_90a``/``sm_100a``/``sm_103a``)."""
    cap = sm_capability(device)
    prof = get_arch_profile(cap)
    if prof is not None:
        return prof.arch_tag
    if cap == SM90:
        return "sm_90a"
    return "sm_100a"


def cute_compile_options(
    base_options: str | None = None,
    device: Any = None,
) -> str:
    """Build CuTe DSL compile options with ``--gpu-arch <cute_arch_tag(device)>`` lazily at compile time."""
    arch = cute_arch_tag(device)
    if base_options is None:
        return f"--opt-level 3 --gpu-arch {arch} --enable-tvm-ffi"
    base = base_options.strip()
    return f"{base} --gpu-arch {arch}" if base else f"--gpu-arch {arch}"


def is_sm90(device: Any = None) -> bool:
    """Return True iff ``device`` resolves to an NVIDIA SM90 (H20/H100/H800, ``(9, 0)``) GPU."""
    return sm_capability(device) == SM90


def _device_name_lower(device: Any = None) -> str:
    try:
        import torch

        if not torch.cuda.is_available():
            return ""
        idx = device.index if isinstance(device, torch.device) else device
        if idx is None:
            idx = int(torch.cuda.current_device())
        return str(torch.cuda.get_device_name(idx)).lower()
    except Exception:
        return ""


def gpu_profile(device: Any = None) -> str:
    """Return hardware SKU profile via capability + device name + SM count (MIG-safe).

    Delegates registered SMs to ``arch_profiles``; falls back to MIG-safe SM90
    classification so H100 MIG instances are never misclassified as H20.
    """
    cap = sm_capability(device)
    prof = get_arch_profile(cap)
    if prof is not None:
        return prof.sku_resolver(_device_name_lower(device), sm_count(device))
    if cap == SM90:
        name = _device_name_lower(device)
        sms = sm_count(device)
        is_h20_name = "h20" in name and "h200" not in name
        if is_h20_name and 0 < sms <= 96:
            return "h20"
        if "h800" in name and sms >= 114:
            return "h800"
        if sms >= 114:
            return "h100"
        return "sm90"
    return "unknown"


def _backend_module_candidates(package: str, op: str, sm: int) -> tuple[str, str]:
    """Preferred suffix ``<op>_sm<XX>`` first, then legacy prefix ``sm<XX>_<op>``."""
    return (f"{package}.{op}_sm{sm}", f"{package}.sm{sm}_{op}")


def probe_backend_sms(package: str, op: str) -> frozenset[int]:
    """Statically probe which registered SMs have a convention-routed backend for ``package.op``.

    Uses ``importlib.util.find_spec`` only (zero CUDA, zero module import side effects).
    """
    supported: set[int] = set()
    for sm in discover_arch_profiles():
        for cand in fallback_chain(sm):
            if any(
                importlib.util.find_spec(mod_name) is not None
                for mod_name in _backend_module_candidates(package, op, cand)
            ):
                supported.add(sm)
                break
    return frozenset(supported)


def resolve_backend(
    package: str,
    op: str,
    device: Any = None,
    *,
    sm: int | None = None,
) -> ModuleType:
    """Resolve ``<package>.<op>_sm<XX>`` (or legacy ``sm<XX>_<op>``) along ``fallback_sm``.

    Allows shared ``<op>.py`` entrypoints to dispatch across architectures with
    zero architecture-specific ``if`` branches; fails closed with
    :class:`UnsupportedArchitectureError` when no matching backend exists.
    """
    if sm is None:
        cap = sm_capability(device)
        resolved_sm = cap[0] * 10 + cap[1]
    else:
        resolved_sm = int(sm)

    cache_key = (package, op, resolved_sm)
    cached = _BACKEND_CACHE.get(cache_key)
    if cached is not None:
        return cached

    for cand in fallback_chain(resolved_sm):
        for mod_name in _backend_module_candidates(package, op, cand):
            if importlib.util.find_spec(mod_name) is not None:
                mod = importlib.import_module(mod_name)
                _BACKEND_CACHE[cache_key] = mod
                return mod

    avail = tuple(sorted(probe_backend_sms(package, op)))
    raise UnsupportedArchitectureError(
        op=f"{package}.{op}",
        current_sm=resolved_sm,
        supported_sms=avail,
        missing_ops=(f"{package}.{op}",),
    )


_SM103_4ELEM_SUM_MODE_CACHE: dict[int, str] = {}
_SM103_4ELEM_SUM_PROBE_KERNEL: Any = None


def _classify_triton_4elem_sum_ptx(ptx: str) -> str:
    """Classify Triton's 4-elem/thread ``tl.sum`` PTX before warp butterfly shuffles.

    Returns ``"f32x2"`` when Triton lowers the 4-element thread-local reduction
    to packed ``add[.rn].f32x2`` (pairwise ``(e0+e2)+(e1+e3)``), ``"scalar"``
    for scalar ``add[.rn].f32`` left-to-right ``(((e0+e1)+e2)+e3)``, or
    ``"triton"`` (fail closed) for any unrecognized lowering.
    """
    shfl_idx = ptx.find("shfl.sync.bfly")
    if shfl_idx < 0:
        return "triton"
    pre = ptx[:shfl_idx]
    if "add.f32x2" in pre or "add.rn.f32x2" in pre:
        return "f32x2"
    if "add.f32" in pre or "add.rn.f32" in pre:
        return "scalar"
    return "triton"


def resolve_sm103_triton_4elem_sum_mode(device: Any = None) -> str:
    """Resolve SM103 Triton 4-elem/thread ``tl.sum`` reduction order via host-only PTX probe.

    Returns ``"scalar"`` immediately on B200/SM100 (zero overhead, zero behavior change).
    On GB300/SM103, compiles a tiny private 128-elem/1-warp Triton kernel via ``.warmup``
    (zero GPU launch, zero host sync) and caches the lowering per device. Fails closed to
    ``"triton"`` on unknown lowering or cold CUDA Graph capture.
    """
    if not is_sm103(device):
        return "scalar"
    import torch

    if isinstance(device, torch.Tensor):
        device = device.device
    if isinstance(device, torch.device):
        if device.type != "cuda":
            return "triton"
        dev_idx = int(torch.cuda.current_device()) if device.index is None else int(device.index)
    elif isinstance(device, int):
        dev_idx = int(device)
    elif device is None:
        dev_idx = int(torch.cuda.current_device())
    else:
        dev = torch.device(device)
        if dev.type != "cuda":
            return "triton"
        dev_idx = int(torch.cuda.current_device()) if dev.index is None else int(dev.index)
    cached = _SM103_4ELEM_SUM_MODE_CACHE.get(dev_idx)
    if cached is not None:
        return cached
    if torch.cuda.is_current_stream_capturing():
        return "triton"
    try:
        import triton
        import triton.language as tl

        global _SM103_4ELEM_SUM_PROBE_KERNEL
        if _SM103_4ELEM_SUM_PROBE_KERNEL is None:

            @triton.jit
            def _probe_4elem_sum(x_ptr, out_ptr):
                offs = tl.arange(0, 128)
                x = tl.load(x_ptr + offs).to(tl.float32)
                tl.store(out_ptr, tl.sum(x, axis=0))

            _SM103_4ELEM_SUM_PROBE_KERNEL = _probe_4elem_sum

        with torch.cuda.device(dev_idx):
            compiled = _SM103_4ELEM_SUM_PROBE_KERNEL.warmup(
                triton.MockTensor(torch.float32),
                triton.MockTensor(torch.float32),
                grid=(1,),
                num_warps=1,
            )
            ptx = compiled.asm.get("ptx", "") if hasattr(compiled, "asm") else ""
        mode = _classify_triton_4elem_sum_ptx(ptx)
    except Exception:
        mode = "triton"
    _SM103_4ELEM_SUM_MODE_CACHE[dev_idx] = mode
    return mode


__all__ = [
    "ArchProfile",
    "BLACKWELL_SM100_FAMILY",
    "SM90",
    "SM100",
    "SM103",
    "SUPPORTED_CUTE_DSL_VERSIONS",
    "UnsupportedArchitectureError",
    "_classify_triton_4elem_sum_ptx",
    "cute_arch_tag",
    "cute_compile_options",
    "discover_arch_profiles",
    "fallback_chain",
    "get_arch_profile",
    "gpu_profile",
    "is_sm90",
    "is_sm100",
    "is_sm103",
    "probe_backend_sms",
    "register_arch_profile",
    "registered_sms",
    "resolve_backend",
    "resolve_sm103_triton_4elem_sum_mode",
    "sm_capability",
    "sm_count",
    "unregister_arch_profile",
]
