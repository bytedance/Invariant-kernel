# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Cell-scoped NVMe mmap=True input cache, fast bit-exact output digest, and streaming FP64 fidelity.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

from contextvars import ContextVar
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path

from .contract import digest

_CELL_CACHE_ENV = "KBENCH_CELL_INPUT_CACHE_DIR"
_CELL_CACHE_MIN_BYTES_ENV = "KBENCH_CELL_INPUT_CACHE_MIN_BYTES"
_DEFAULT_MIN_CACHE_BYTES = 1 << 20          # 1 MiB: skip disk round-trip for tiny decode shapes
_DEFAULT_MAX_KV_CACHE_BYTES = 8 << 30       # 8 GiB cap for host-cached paged KV streams
_IN_CELL_INPUT_BUILD: ContextVar[bool] = ContextVar("_IN_CELL_INPUT_BUILD", default=False)

# Signed int64 SplitMix64-style odd mixing constants (strictly within [-2**63, 2**63 - 1]).
_M1 = -7046029254386353131   # 0x9E3779B97F4A7C15
_M2 = -4658895280553007687   # 0xBF58476D1CE4E5B9
_M3 = -7723592293110705685   # 0x94D049BB133111EB
_M4 = -4265267296055464877   # 0xC4CEB9FE1A85EC53
_LANES = 1024                # 1024 x 2 x 64-bit = 16 KiB device->host summary
_SLAB_ROWS = 8192            # 8192 x 1024 x 8 B = 64 MiB per slab (bounds scratch memory)
_SMALL_DIGEST_BYTES = 1 << 20


def resolve_cell_input_cache_dir() -> Path | None:
    raw = os.environ.get(_CELL_CACHE_ENV)
    if raw is None:
        return None
    raw = raw.strip()
    if raw.lower() in ("", "0", "off", "false", "none"):
        return None
    return Path(raw)


def _min_cache_bytes(override: int | None = None) -> int:
    if override is not None:
        return max(0, int(override))
    raw = os.environ.get(_CELL_CACHE_MIN_BYTES_ENV)
    if raw is not None and raw.strip():
        try:
            return max(0, int(raw.strip()))
        except ValueError:
            pass
    return _DEFAULT_MIN_CACHE_BYTES


def _stat_sig(path: Path) -> list[int]:
    st = path.stat()
    return [int(st.st_dev), int(st.st_ino), int(st.st_size), int(st.st_mtime_ns)]


def _load_verified_dict_entry(torch, pt_path: Path, meta_path: Path, *, required_keys=None, mmap: bool = True):
    if not (pt_path.is_file() and meta_path.is_file()):
        return None
    try:
        meta = json.loads(meta_path.read_text())
        if _stat_sig(pt_path) != meta.get("stat"):
            return None
        loaded = torch.load(pt_path, map_location="cpu", weights_only=True, mmap=mmap)
        if not isinstance(loaded, dict):
            return None
        if required_keys and not set(required_keys).issubset(loaded):
            return None
        return loaded, meta
    except (OSError, ValueError, RuntimeError):
        return None


def _load_verified_cell_entry(torch, pt_path: Path, meta_path: Path):
    hit = _load_verified_dict_entry(torch, pt_path, meta_path, mmap=True)
    if hit is None:
        return None
    loaded, meta = hit
    inp_digest = meta.get("input_digest")
    if not isinstance(inp_digest, str) or len(inp_digest) != 64:
        return None
    return loaded, inp_digest


def _payload_bytes(payload: dict) -> int:
    return sum(
        int(t.numel()) * int(t.element_size())
        for t in payload.values()
        if callable(getattr(t, "numel", None)) and callable(getattr(t, "element_size", None))
    )


def _atomic_save_cell_entry(torch, cache_dir: Path, stem: str, payload: dict, input_digest: str | None, total_bytes: int):
    pt_path = cache_dir / f"{stem}.pt"
    meta_path = cache_dir / f"{stem}.meta.json"
    tmp_pt = cache_dir / f"{stem}.pt.tmp.{os.getpid()}"
    tmp_meta = cache_dir / f"{stem}.meta.json.tmp.{os.getpid()}"
    try:
        torch.save(payload, tmp_pt)
        os.chmod(tmp_pt, 0o444)
        os.replace(tmp_pt, pt_path)
        meta = {
            "schema_version": 1,
            "stat": _stat_sig(pt_path),
            "total_bytes": int(total_bytes),
        }
        if input_digest is not None:
            meta["input_digest"] = input_digest
        tmp_meta.write_text(json.dumps(meta, sort_keys=True) + "\n")
        os.chmod(tmp_meta, 0o444)
        os.replace(tmp_meta, meta_path)
    finally:
        tmp_pt.unlink(missing_ok=True)
        tmp_meta.unlink(missing_ok=True)


def load_or_build_cached_dict(
    torch,
    stem: str,
    builder_fn,
    *,
    required_keys=None,
    min_bytes: int = 0,
    mmap: bool = True,
):
    """Cell-scoped NVMe `mmap=True` dict cache backed by `KBENCH_CELL_INPUT_CACHE_DIR`.

    Uses immutable `0o444` `.pt` + `.meta.json` stat-signature verification instead of
    per-round full-file `hashlib.file_digest` re-hashing. When called inside an active
    `load_or_build_cell_inputs()` build, skips redundant intermediate disk writes so each
    cell persists a single combined `.pt` file.
    """
    if _IN_CELL_INPUT_BUILD.get():
        return builder_fn()
    cache_dir = resolve_cell_input_cache_dir()
    if cache_dir is None:
        return builder_fn()
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return builder_fn()
    pt_path = cache_dir / f"{stem}.pt"
    meta_path = cache_dir / f"{stem}.meta.json"
    lock_path = cache_dir / f"{stem}.lock"
    threshold = max(0, int(min_bytes))
    try:
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            hit = _load_verified_dict_entry(torch, pt_path, meta_path, required_keys=required_keys, mmap=mmap)
            if hit is not None:
                return hit[0]
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            hit = _load_verified_dict_entry(torch, pt_path, meta_path, required_keys=required_keys, mmap=mmap)
            if hit is not None:
                return hit[0]
            payload = builder_fn()
            total_bytes = _payload_bytes(payload)
            if total_bytes < threshold:
                return payload
            _atomic_save_cell_entry(torch, cache_dir, stem, payload, None, total_bytes)
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            hit = _load_verified_dict_entry(torch, pt_path, meta_path, required_keys=required_keys, mmap=mmap)
            return hit[0] if hit is not None else payload
    except OSError:
        return builder_fn()


def load_or_build_cell_inputs(
    case,
    seed,
    builder_fn,
    *,
    tag=None,
    min_bytes: int | None = None,
    max_bytes: int | None = None,
    digest_fn=None,
):
    """Build or mmap-load cell host inputs and compute `input_digest` ONCE per cell.

    When `KBENCH_CELL_INPUT_CACHE_DIR` is set (managed by `runner.run()` in a private per-cell
    NVMe directory), Round 0 Arm 0 generates inputs, computes exact `tensor_digest(inputs)` once,
    and persists a read-only `.pt` + `.meta.json`. Round 0 Arm 1 and Rounds 1..N verify the
    immutable `(dev, ino, size, mtime_ns)` stat signature and `mmap=True` load directly without
    repeating multi-GiB CPU RNG or single-threaded SHA-256 hashing.
    """
    import torch
    from .adapters import tensor_digest

    compute_digest = tensor_digest if digest_fn is None else digest_fn

    def _build():
        token = _IN_CELL_INPUT_BUILD.set(True)
        try:
            return builder_fn()
        finally:
            _IN_CELL_INPUT_BUILD.reset(token)

    cache_dir = resolve_cell_input_cache_dir()
    if cache_dir is None:
        inputs = _build()
        return inputs, compute_digest(inputs)
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        inputs = _build()
        return inputs, compute_digest(inputs)
    stem = f"cell_{digest([case, seed, tag])[:16]}"
    pt_path = cache_dir / f"{stem}.pt"
    meta_path = cache_dir / f"{stem}.meta.json"
    lock_path = cache_dir / f"{stem}.lock"
    threshold = _min_cache_bytes(min_bytes)
    try:
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            hit = _load_verified_cell_entry(torch, pt_path, meta_path)
            if hit is not None:
                return hit
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            hit = _load_verified_cell_entry(torch, pt_path, meta_path)
            if hit is not None:
                return hit
            inputs = _build()
            inp_digest = compute_digest(inputs)
            total_bytes = _payload_bytes(inputs)
            if total_bytes < threshold or (max_bytes is not None and total_bytes > max_bytes):
                return inputs, inp_digest
            _atomic_save_cell_entry(torch, cache_dir, stem, inputs, inp_digest, total_bytes)
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            hit = _load_verified_cell_entry(torch, pt_path, meta_path)
            return hit if hit is not None else (inputs, inp_digest)
    except OSError:
        inputs = _build()
        return inputs, compute_digest(inputs)


def load_or_build_cell_kv_pages(
    torch,
    *,
    kv_tokens: int,
    page_size: int,
    kv_heads: int,
    head_dim: int,
    seed: int,
    chunk: int = 8192,
    tag: str = "kv",
    max_cache_bytes: int = _DEFAULT_MAX_KV_CACHE_BYTES,
    min_bytes: int | None = None,
):
    """Build or mmap-load paged KV host tensors `(k_pages, v_pages)` and their exact streaming SHA-256 hex.

    Returns `(k_pages, v_pages, kv_digest_hex)` or `None` when the cache is disabled or KV exceeds `max_cache_bytes`.
    The hash matches `_stream_kv_to_copies` byte-for-byte (chunk-wise `k_chunk` then `v_chunk`).
    """
    cache_dir = resolve_cell_input_cache_dir()
    total_bytes = 2 * kv_tokens * kv_heads * head_dim * 2
    if cache_dir is None or total_bytes > max_cache_bytes or total_bytes < _min_cache_bytes(min_bytes):
        return None
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    stem = f"kv_{digest([tag, kv_tokens, page_size, kv_heads, head_dim, seed, chunk])[:16]}"
    pt_path = cache_dir / f"{stem}.pt"
    meta_path = cache_dir / f"{stem}.meta.json"
    lock_path = cache_dir / f"{stem}.lock"
    try:
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            hit = _load_verified_cell_entry(torch, pt_path, meta_path)
            if hit is not None:
                loaded, kv_hex = hit
                return loaded["k_pages"], loaded["v_pages"], kv_hex
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_EX)
            hit = _load_verified_cell_entry(torch, pt_path, meta_path)
            if hit is not None:
                loaded, kv_hex = hit
                return loaded["k_pages"], loaded["v_pages"], kv_hex
            pages = kv_tokens // page_size
            k_pages = torch.empty((pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16)
            v_pages = torch.empty((pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16)
            g = torch.Generator(device="cpu").manual_seed(seed)
            h = hashlib.sha256()
            for start in range(0, kv_tokens, chunk):
                n = min(chunk, kv_tokens - start)
                k_chunk = torch.randn((n, kv_heads, head_dim), generator=g, dtype=torch.float32).to(torch.bfloat16)
                v_chunk = torch.randn((n, kv_heads, head_dim), generator=g, dtype=torch.float32).to(torch.bfloat16)
                h.update(k_chunk.view(torch.uint8).numpy().tobytes())
                h.update(v_chunk.view(torch.uint8).numpy().tobytes())
                p0, pn = start // page_size, n // page_size
                k_pages[p0 : p0 + pn].copy_(k_chunk.view(pn, page_size, kv_heads, head_dim))
                v_pages[p0 : p0 + pn].copy_(v_chunk.view(pn, page_size, kv_heads, head_dim))
            kv_hex = h.hexdigest()
            _atomic_save_cell_entry(
                torch, cache_dir, stem, {"k_pages": k_pages, "v_pages": v_pages}, kv_hex, total_bytes
            )
        with lock_path.open("a+") as lf:
            fcntl.flock(lf.fileno(), fcntl.LOCK_SH)
            hit = _load_verified_cell_entry(torch, pt_path, meta_path)
            if hit is not None:
                loaded, kv_hex = hit
                return loaded["k_pages"], loaded["v_pages"], kv_hex
            return k_pages, v_pages, kv_hex
    except OSError:
        return None


def snapshot_cell_input_cache(cache_dir: Path) -> dict[str, dict]:
    """Record `{pt_path: meta}` for every immutable cache entry created during Round 0."""
    snap = {}
    if not cache_dir.is_dir():
        return snap
    for meta_path in sorted(cache_dir.glob("*.meta.json")):
        pt_path = meta_path.with_name(meta_path.name[: -len(".meta.json")] + ".pt")
        if pt_path.is_file():
            try:
                snap[str(pt_path)] = json.loads(meta_path.read_text())
            except (OSError, ValueError):
                pass
    return snap


def verify_cell_input_cache(snapshot: dict[str, dict]) -> None:
    """Ensure no cached input `.pt` file was mutated or replaced across rounds."""
    for pt_str, meta in snapshot.items():
        pt_path = Path(pt_str)
        if not pt_path.is_file() or _stat_sig(pt_path) != meta.get("stat"):
            raise ValueError(f"cell input cache entry modified during run: {pt_path.name}")


def _hash_tensor_fast(torch, h, name: str, tensor) -> None:
    """Fold tensor metadata and exact raw bytes into `h` (bit-exact across CPU and CUDA)."""
    h.update(digest([name, list(tensor.shape), str(tensor.dtype)]).encode())
    flat = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
    n_bytes = int(flat.numel())
    h.update(n_bytes.to_bytes(8, "little"))
    if n_bytes == 0:
        return
    if n_bytes <= _SMALL_DIGEST_BYTES:
        h.update(flat.cpu().numpy().tobytes())
        return
    # Process aligned 8-byte words via a deterministic, position- and bit-sensitive
    # 1024-lane int64 reduction (integer mod-2^64 sum is strictly associative/commutative,
    # guaranteeing bit-identical summaries across CPU and CUDA execution orders).
    n_words = n_bytes // 8
    tail_offset = n_words * 8
    words = flat[:tail_offset].view(torch.int64)
    dev = words.device
    acc1 = torch.zeros((_LANES,), dtype=torch.int64, device=dev)
    acc2 = torch.zeros((_LANES,), dtype=torch.int64, device=dev)
    full_rows = n_words // _LANES
    row_base = 0
    for start_row in range(0, full_rows, _SLAB_ROWS):
        end_row = min(full_rows, start_row + _SLAB_ROWS)
        slab = words[start_row * _LANES : end_row * _LANES].view(end_row - start_row, _LANES)
        row_idx = torch.arange(row_base + 1, row_base + (end_row - start_row) + 1, dtype=torch.int64, device=dev).unsqueeze(1)
        x1 = (slab ^ (row_idx * _M1)) * _M2
        acc1 = acc1 + x1.sum(dim=0, dtype=torch.int64)
        mixed = slab ^ torch.bitwise_right_shift(slab, 33)
        x2 = (mixed + (row_idx * _M3)) * _M4
        acc2 = acc2 + x2.sum(dim=0, dtype=torch.int64)
        row_base += end_row - start_row
    h.update(acc1.cpu().numpy().tobytes())
    h.update(acc2.cpu().numpy().tobytes())
    rem_words_start = full_rows * _LANES
    if rem_words_start < n_words:
        h.update(flat[rem_words_start * 8 : tail_offset].cpu().numpy().tobytes())
    if tail_offset < n_bytes:
        h.update(flat[tail_offset:].cpu().numpy().tobytes())


def fast_output_digest(outputs) -> str:
    """Bit-exact, device-independent 64-hex-char digest over output tensors (GPU-accelerated on CUDA)."""
    import torch

    h = hashlib.sha256()
    if isinstance(outputs, dict):
        items = sorted(outputs.items())
    else:
        items = [(f"output{i}", t) for i, t in enumerate(outputs)]
    for name, tensor in items:
        _hash_tensor_fast(torch, h, name, tensor)
    return h.hexdigest()


def streaming_numerical_metrics(actual, expected, *, chunk_elems: int = 1 << 22) -> dict:
    """Full-population FP64 metrics matching `common.numerical_metrics`, accelerated on GPU when available."""
    import torch

    if actual.shape != expected.shape:
        raise ValueError(f"comparison shape mismatch: {actual.shape} != {expected.shape}")
    a, b = actual.detach().reshape(-1), expected.detach().reshape(-1)
    n = int(a.numel())
    dev = expected.device if expected.is_cuda else (actual.device if actual.is_cuda else actual.device)
    sae = dot = aa = bb = 0.0
    maximum, maximum_index, finite = 0.0, None, True
    for start in range(0, n, chunk_elems):
        end = min(n, start + chunk_elems)
        x = a[start:end].to(device=dev, dtype=torch.float64)
        y = b[start:end].to(device=dev, dtype=torch.float64)
        valid = bool((torch.isfinite(x) & torch.isfinite(y)).all().item())
        finite = finite and valid
        diff = (x - y).abs()
        sae += float(diff.sum().item())
        dot += float((x * y).sum().item())
        aa += float((x * x).sum().item())
        bb += float((y * y).sum().item())
        if diff.numel():
            mx, ix = diff.max(0)
            mx_val = float(mx.item())
            if mx_val > maximum:
                maximum, maximum_index = mx_val, start + int(ix.item())
    cosine = dot / math.sqrt(aa * bb) if aa and bb else (1.0 if aa == bb == 0 else 0.0)
    return {
        "mae": sae / max(n, 1),
        "cosine": min(1.0, cosine),
        "finite": finite,
        "max_abs": maximum,
        "max_abs_index": maximum_index,
        "count": n,
        "actual_l2": math.sqrt(aa),
        "expected_l2": math.sqrt(bb),
    }


def compare_tensor_sequences(
    left_tensors,
    right_tensors,
    thresholds,
    *,
    per_output=None,
    declared=None,
    expected_left_digest: str | None = None,
) -> dict:
    """Full-population comparison between two tensor sequences (supports mmap CPU left + GPU right)."""
    if expected_left_digest is not None:
        actual_left_digest = fast_output_digest(left_tensors)
        if actual_left_digest != expected_left_digest:
            raise ValueError("saved round-0 candidate output digest mismatch before fidelity check")
    if len(left_tensors) != len(right_tensors):
        raise ValueError("output population differs")
    checks = []
    for i, (x, y) in enumerate(zip(left_tensors, right_tensors)):
        if declared:
            for t, contract_i in zip((x, y), declared):
                if list(t.shape) != contract_i[i]["shape"] or str(t.dtype) != contract_i[i]["dtype"]:
                    raise ValueError("output differs from its arm's declared shape/dtype")
        if x.shape != y.shape or (x.dtype != y.dtype and not declared):
            raise ValueError("output shape/dtype differs")
        thresholds_i = per_output[i] if per_output else thresholds
        mixed = x.dtype != y.dtype
        metrics = streaming_numerical_metrics(x, y)
        passed = (
            metrics["finite"]
            and metrics["mae"] <= thresholds_i["mae"]
            and metrics["cosine"] >= thresholds_i["cosine"]
        )
        metrics = {
            k: (None if isinstance(v, float) and not math.isfinite(v) else v)
            for k, v in metrics.items()
        }
        checks.append({
            **metrics,
            "passed": passed,
            "thresholds": thresholds_i,
            "dtypes": [str(x.dtype), str(y.dtype)],
            "mixed_dtype": mixed,
        })
    return {
        "checks": checks,
        "passed": bool(checks) and all(c["passed"] for c in checks),
        "scope": "full visible outputs of this synthetic input only; not complete Gate 2",
    }
