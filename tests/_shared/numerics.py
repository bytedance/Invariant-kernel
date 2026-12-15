# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared numerical helpers for 0-ULP bitwise equality and CUDA Graph replay."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

import torch


def _bit_view(tensor: torch.Tensor) -> torch.Tensor:
    """View a contiguous tensor as an integer tensor of identical bit width."""
    contiguous = tensor.detach().contiguous()
    if contiguous.is_complex():
        contiguous = torch.view_as_real(contiguous).contiguous()
    if contiguous.dtype in (
        torch.bool,
        torch.uint8,
        torch.int8,
        torch.int16,
        torch.int32,
        torch.int64,
    ):
        return contiguous
    width = contiguous.element_size()
    if width == 1:
        return contiguous.view(torch.uint8)
    if width == 2:
        return contiguous.view(torch.int16)
    if width == 4:
        return contiguous.view(torch.int32)
    if width == 8:
        return contiguous.view(torch.int64)
    raise TypeError(
        f"Unsupported tensor dtype for bit-exact comparison: {contiguous.dtype}"
    )


def diff_bits(a: torch.Tensor, b: torch.Tensor) -> int:
    """Return the exact number of elements whose bit patterns differ between ``a`` and ``b``."""
    if not isinstance(a, torch.Tensor) or not isinstance(b, torch.Tensor):
        raise TypeError(
            f"diff_bits expects two torch.Tensors, got {type(a).__name__} and {type(b).__name__}"
        )
    if a.shape != b.shape:
        raise ValueError(f"Shape mismatch in diff_bits: {tuple(a.shape)} != {tuple(b.shape)}")
    if a.dtype != b.dtype:
        raise ValueError(f"Dtype mismatch in diff_bits: {a.dtype} != {b.dtype}")
    if a.numel() == 0:
        return 0
    va = _bit_view(a)
    vb = _bit_view(b.to(device=a.device))
    if a.is_complex():
        # Count each complex element once if either real or imaginary bits differ.
        elem_diff = (va != vb).any(dim=-1)
        return int(elem_diff.sum().item())
    return int((va != vb).sum().item())


def assert_zero_ulp(
    actual: torch.Tensor,
    expected: torch.Tensor,
    *,
    label: str = "",
) -> None:
    """Assert exact 0-ULP bitwise equality between ``actual`` and ``expected``."""
    prefix = f"{label}: " if label else ""
    assert isinstance(actual, torch.Tensor) and isinstance(expected, torch.Tensor), (
        f"{prefix}expected torch.Tensor pair, got "
        f"{type(actual).__name__} and {type(expected).__name__}"
    )
    assert actual.shape == expected.shape, (
        f"{prefix}shape mismatch: actual {tuple(actual.shape)} != expected {tuple(expected.shape)}"
    )
    assert actual.dtype == expected.dtype, (
        f"{prefix}dtype mismatch: actual {actual.dtype} != expected {expected.dtype}"
    )
    mismatches = diff_bits(actual, expected)
    if mismatches == 0:
        return

    total = actual.numel()
    detail = ""
    if actual.is_floating_point():
        af = actual.detach().to(torch.float32)
        ef = expected.detach().to(device=actual.device, dtype=torch.float32)
        va = _bit_view(actual)
        vb = _bit_view(expected.to(device=actual.device))
        diff_mask = (va != vb).reshape(-1)
        first_idx = int(torch.nonzero(diff_mask, as_tuple=False)[0].item())
        a_val = float(af.reshape(-1)[first_idx].item())
        e_val = float(ef.reshape(-1)[first_idx].item())
        a_bits = int(va.reshape(-1)[first_idx].item())
        e_bits = int(vb.reshape(-1)[first_idx].item())
        finite_mask = torch.isfinite(af) & torch.isfinite(ef)
        max_abs = (
            float((af[finite_mask] - ef[finite_mask]).abs().max().item())
            if bool(finite_mask.any().item())
            else float("nan")
        )
        detail = (
            f" (max_finite_abs_diff={max_abs:.6g}, first_flat_idx={first_idx}, "
            f"actual={a_val!r} [bits={a_bits}], expected={e_val!r} [bits={e_bits}])"
        )
    raise AssertionError(
        f"{prefix}0-ULP bitwise mismatch: {mismatches}/{total} element(s) differ "
        f"(shape={tuple(actual.shape)}, dtype={actual.dtype}){detail}"
    )


def _clone_tree(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().clone()
    if isinstance(obj, tuple):
        return tuple(_clone_tree(v) for v in obj)
    if isinstance(obj, list):
        return [_clone_tree(v) for v in obj]
    if isinstance(obj, Mapping):
        return {k: _clone_tree(v) for k, v in obj.items()}
    return obj


def _copy_tree_inplace(dst: Any, src: Any, *, path: str = "inputs") -> None:
    if isinstance(dst, torch.Tensor):
        if not isinstance(src, torch.Tensor):
            raise TypeError(f"{path}: expected torch.Tensor, got {type(src).__name__}")
        if dst.shape != src.shape or dst.dtype != src.dtype:
            raise ValueError(
                f"{path}: mutated input mismatch: "
                f"({tuple(src.shape)}, {src.dtype}) != ({tuple(dst.shape)}, {dst.dtype})"
            )
        dst.copy_(src.to(device=dst.device))
        return
    if isinstance(dst, (tuple, list)):
        if not isinstance(src, (tuple, list)) or len(dst) != len(src):
            raise ValueError(f"{path}: mutated sequence structure mismatch")
        for idx, (d_item, s_item) in enumerate(zip(dst, src, strict=True)):
            _copy_tree_inplace(d_item, s_item, path=f"{path}[{idx}]")
        return
    if isinstance(dst, Mapping):
        if not isinstance(src, Mapping) or set(dst.keys()) != set(src.keys()):
            raise ValueError(f"{path}: mutated mapping keys mismatch")
        for key in dst:
            _copy_tree_inplace(dst[key], src[key], path=f"{path}[{key!r}]")
        return
    if dst != src:
        raise ValueError(
            f"{path}: non-tensor argument changed across CUDA Graph replay ({dst!r} != {src!r})"
        )


def _invoke(fn: Callable[..., Any], inputs: Any) -> Any:
    if isinstance(inputs, Mapping):
        return fn(**inputs)
    if isinstance(inputs, (tuple, list)):
        return fn(*inputs)
    return fn(inputs)


def _assert_tree_zero_ulp(actual: Any, expected: Any, *, label: str) -> None:
    if isinstance(expected, torch.Tensor):
        assert_zero_ulp(actual, expected, label=label)
        return
    if expected is None:
        assert actual is None, f"{label}: expected None, got {type(actual).__name__}"
        return
    if isinstance(expected, (tuple, list)):
        assert isinstance(actual, (tuple, list)) and len(actual) == len(expected), (
            f"{label}: output sequence length mismatch"
        )
        for idx, (a_item, e_item) in enumerate(zip(actual, expected, strict=True)):
            _assert_tree_zero_ulp(a_item, e_item, label=f"{label}[{idx}]")
        return
    if isinstance(expected, Mapping):
        assert isinstance(actual, Mapping) and set(actual.keys()) == set(expected.keys()), (
            f"{label}: output mapping keys mismatch"
        )
        for key in expected:
            _assert_tree_zero_ulp(actual[key], expected[key], label=f"{label}[{key!r}]")
        return
    assert actual == expected, f"{label}: scalar output mismatch ({actual!r} != {expected!r})"


def assert_cudagraph_replay_zero_ulp(
    fn: Callable[..., Any],
    inputs: Any,
    mutated_inputs: Any,
    *,
    warmup: int = 3,
    label: str = "",
) -> tuple[Any, Any]:
    """Capture ``fn`` in a CUDA Graph and assert 0-ULP replay on initial and mutated inputs.

    ``inputs`` and ``mutated_inputs`` may be a single ``torch.Tensor``, a tuple/list
    of positional arguments, or a dict/Mapping of keyword arguments. Tensor leaves in
    ``static_inputs`` are updated in-place from ``mutated_inputs`` before the second
    replay so stale host scalars, cached outputs, or unregistered scratch buffers fail
    immediately.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("assert_cudagraph_replay_zero_ulp requires a CUDA device")
    if warmup < 1:
        raise ValueError(f"warmup must be >= 1, got {warmup}")

    prefix = f"{label}: " if label else ""
    static_inputs = _clone_tree(inputs)
    # Validate mutated_inputs compatibility up front before capturing.
    _copy_tree_inplace(_clone_tree(static_inputs), mutated_inputs)

    eager_initial = _clone_tree(_invoke(fn, inputs))
    eager_mutated = _clone_tree(_invoke(fn, mutated_inputs))
    torch.cuda.synchronize()

    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream):
        for _ in range(warmup):
            _invoke(fn, static_inputs)
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        graph_output = _invoke(fn, static_inputs)

    graph.replay()
    torch.cuda.synchronize()
    replay_initial = _clone_tree(graph_output)
    _assert_tree_zero_ulp(
        replay_initial,
        eager_initial,
        label=f"{prefix}cudagraph replay (initial)",
    )

    _copy_tree_inplace(static_inputs, mutated_inputs)
    graph.replay()
    torch.cuda.synchronize()
    replay_mutated = _clone_tree(graph_output)
    _assert_tree_zero_ulp(
        replay_mutated,
        eager_mutated,
        label=f"{prefix}cudagraph replay (mutated)",
    )
    return replay_initial, replay_mutated


def assert_zero_host_sync(
    fn: Callable[..., Any],
    *args: Any,
    warmup: int = 1,
    **kwargs: Any,
) -> Any:
    """Execute ``fn(*args, **kwargs)`` under ``torch.cuda.set_sync_debug_mode('error')``.

    Runs ``warmup`` warmup calls and synchronizes before enabling strict sync
    debug mode so one-time JIT compilation or allocator setup does not trigger
    false positives. PyTorch's ``"error"`` sync debug mode automatically raises
    ``RuntimeError`` on both explicit syncs (``.cpu()``, ``.tolist()``,
    ``.item()``, ``.numpy()``, ``torch.cuda.synchronize()``) and implicit
    Python-level device-to-host syncs such as ``py_list[gpu_scalar_tensor]``,
    ``int(gpu_scalar)``, ``bool(gpu_scalar)``, ``t.nonzero()``, and
    ``torch.unique(t)``.
    """
    if not torch.cuda.is_available():
        raise RuntimeError("assert_zero_host_sync requires a CUDA device")
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")

    for _ in range(warmup):
        fn(*args, **kwargs)
    if warmup > 0:
        torch.cuda.synchronize()

    prev_mode = torch.cuda.get_sync_debug_mode()
    try:
        torch.cuda.set_sync_debug_mode("error")
        return fn(*args, **kwargs)
    finally:
        torch.cuda.set_sync_debug_mode(prev_mode)


def assert_cuda_graph_changed_input_0ulp(
    fn: Callable[..., Any],
    inputs_a: Any,
    inputs_b: Any,
    *,
    warmup: int = 3,
    label: str = "",
) -> tuple[Any, Any]:
    """Capture ``fn`` in a CUDA Graph and assert 0-ULP replay across changed inputs ``inputs_a`` -> ``inputs_b``."""
    return assert_cudagraph_replay_zero_ulp(
        fn,
        inputs_a,
        inputs_b,
        warmup=warmup,
        label=label,
    )


def cos_sim(a: torch.Tensor, b: torch.Tensor) -> float:
    """Return float32 cosine similarity between flattened ``a`` and ``b``."""
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    denom = float((af.norm() * bf.norm()).item())
    if denom == 0.0:
        return 1.0 if torch.equal(af, bf) else 0.0
    return float((torch.dot(af, bf) / denom).item())


def cosine_f64(a: torch.Tensor, b: torch.Tensor, *, chunk: int | None = None) -> float:
    """Return float64 cosine similarity, optionally streaming in ``chunk * 1024`` slices."""
    af = a.detach().reshape(-1)
    bf = b.detach().reshape(-1)
    if chunk is not None:
        step = chunk * 1024
        dot = 0.0
        na_sq = 0.0
        nb_sq = 0.0
        for start in range(0, af.numel(), step):
            xa = af[start : start + step].to(torch.float64)
            xb = bf[start : start + step].to(torch.float64)
            dot += float((xa * xb).sum().item())
            na_sq += float((xa * xa).sum().item())
            nb_sq += float((xb * xb).sum().item())
        na = na_sq**0.5
        nb = nb_sq**0.5
        if na == 0.0 and nb == 0.0:
            return 1.0
        if na == 0.0 or nb == 0.0:
            return 0.0
        return dot / (na * nb)
    af64 = af.to(torch.float64)
    bf64 = bf.to(torch.float64)
    na = float(torch.linalg.vector_norm(af64).item())
    nb = float(torch.linalg.vector_norm(bf64).item())
    if na == 0.0 and nb == 0.0:
        return 1.0
    if na == 0.0 or nb == 0.0:
        return 0.0
    return float(torch.dot(af64, bf64).item() / (na * nb))


def rel_l2(a: torch.Tensor, b: torch.Tensor, *, eps: float = 0.0) -> float:
    """Return relative L2 error ``||a - b||_2 / ||b||_2`` in float32."""
    af = a.detach().float().reshape(-1)
    bf = b.detach().float().reshape(-1)
    norm_b = float(bf.norm().item())
    if eps > 0.0:
        return float((af - bf).norm().item() / max(norm_b, eps))
    if norm_b == 0.0:
        return float(af.norm().item())
    return float((af - bf).norm().item() / norm_b)
