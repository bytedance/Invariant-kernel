#!/usr/bin/env python3
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Precompile CuTe AOT and Triton kernels into a node-local cache directory.

Populates ``$XDG_CACHE_HOME/invariant_kernel/cute_aot`` (default
``~/.cache/invariant_kernel/rl_cache/invariant_kernel/cute_aot``) plus sibling
Triton/QuACK/DeepGEMM/FA4/CUDA-phase caches before launching RL or evaluation jobs
so worker processes load precompiled C-ABI ``.o`` objects and cubins directly
without cold JIT stalls or multi-rank compile contention.

Example::

    CUDA_VISIBLE_DEVICES=3 .venv/bin/python tools/precompile_kernels.py --model qwen35
"""

from __future__ import annotations

import argparse
from contextlib import nullcontext
from dataclasses import dataclass
import gc
import inspect
import json
import os
from pathlib import Path
import sys
import tempfile
import time
from typing import Any, Callable, Iterable, Sequence

_REPO_ROOT = str(Path(__file__).resolve().parents[1])
_REPO_SRC_DIR = str(Path(__file__).resolve().parents[1] / "src")
for _entry in (_REPO_ROOT, _REPO_SRC_DIR):
    if os.path.isdir(_entry) and _entry not in sys.path:
        sys.path.insert(0, _entry)

from tools._common import sanitize_single_node_nccl_and_alloc_env  # noqa: E402

DEFAULT_AOT_DIR = "~/.cache/invariant_kernel/rl_cache/invariant_kernel/cute_aot"
DEFAULT_CACHE_ROOT = "~/.cache/invariant_kernel/rl_cache"

# All 4 distinct SM100 FA4 BwdConfig specializations for Qwen3.5 text attention
# (pack_factor=1, pack_factor=2, pack_factor=4, and pack_factor=2 + head_loop=True).
_QWEN35_SM100_FA4_BWD_BUCKETS: tuple[tuple[int, int], ...] = (
    (1, 256),
    (1, 2048),
    (2, 2048),
    (4, 2048),
)


@dataclass(frozen=True)
class CachePaths:
    """Resolved node-local cache directories and environment mapping."""

    aot_dir: Path
    cache_root: Path
    env_vars: dict[str, str]


@dataclass(frozen=True)
class ModelPrecompileSpec:
    """Declarative precompile specification for one model kernel envelope."""

    name: str
    suites: tuple[tuple[str, Callable[..., dict[str, Any]]], ...]

    @property
    def suite_names(self) -> tuple[str, ...]:
        return tuple(suite_name for suite_name, _ in self.suites)


def resolve_cache_paths(
    *,
    aot_dir: str | Path | None = None,
    cache_root: str | Path | None = None,
    environ: dict[str, str] | os._Environ[str] = os.environ,
) -> CachePaths:
    """Resolve AOT and sibling compiler cache directories without side effects."""
    xdg_env = environ.get("XDG_CACHE_HOME", "").strip()
    if cache_root is not None:
        resolved_root = Path(cache_root).expanduser().resolve()
    elif aot_dir is not None:
        cand_aot = Path(aot_dir).expanduser().resolve()
        if cand_aot.name == "cute_aot" and cand_aot.parent.name == "invariant_kernel":
            resolved_root = cand_aot.parent.parent
        elif cand_aot.name == "cute_aot":
            resolved_root = cand_aot.parent
        else:
            resolved_root = Path(xdg_env or DEFAULT_CACHE_ROOT).expanduser().resolve()
    elif xdg_env:
        resolved_root = Path(xdg_env).expanduser().resolve()
    else:
        resolved_root = Path(DEFAULT_CACHE_ROOT).expanduser().resolve()

    resolved_aot = (
        Path(aot_dir).expanduser().resolve()
        if aot_dir is not None
        else (resolved_root / "invariant_kernel" / "cute_aot")
    )

    env_vars = {
        "XDG_CACHE_HOME": str(resolved_root),
        "TRITON_CACHE_DIR": str(resolved_root / "triton"),
        "TORCHINDUCTOR_CACHE_DIR": str(resolved_root / "inductor"),
        "CUTE_DSL_CACHE_DIR": str(resolved_root / "cute_dsl"),
        "CUDA_CACHE_PATH": str(resolved_root / "cuda"),
        "QUACK_CACHE_ENABLED": "1",
        "QUACK_CACHE_DIR": str(resolved_root / "quack"),
        "DG_JIT_CACHE_DIR": str(resolved_root / "deepgemm"),
        "FLASH_ATTENTION_CUTE_DSL_CACHE_ENABLED": "1",
        "FLASH_ATTENTION_CUTE_DSL_CACHE_DIR": str(resolved_root / "fa4_cute"),
        "VLLM_CACHE_ROOT": str(resolved_root / "vllm"),
    }
    return CachePaths(aot_dir=resolved_aot, cache_root=resolved_root, env_vars=env_vars)


def apply_cache_env(
    paths: CachePaths,
    *,
    force_aot_dir: bool = False,
    force_cache_root: bool = False,
    create_dirs: bool = True,
) -> dict[str, str]:
    """Populate persistent cache environment variables before importing GPU frameworks."""
    from invariant_kernel.kernels.common.cute_aot_cache import set_default_cute_aot_dir

    if force_aot_dir or paths.aot_dir != (paths.cache_root / "invariant_kernel" / "cute_aot"):
        set_default_cute_aot_dir(paths.aot_dir)
    if create_dirs:
        paths.aot_dir.mkdir(parents=True, exist_ok=True)
    applied: dict[str, str] = {}
    for key, default_val in paths.env_vars.items():
        force = force_cache_root or (force_aot_dir and key == "XDG_CACHE_HOME")
        if force or not os.environ.get(key):
            os.environ[key] = default_val
        applied[key] = os.environ[key]
        if create_dirs and (key == "XDG_CACHE_HOME" or key.endswith(("_DIR", "_PATH", "_ROOT"))):
            Path(applied[key]).mkdir(parents=True, exist_ok=True)
    return applied


def resolve_selected_suites(
    model: str,
    suites: list[str] | None = None,
) -> list[tuple[str, str]]:
    """Return ordered ``(model, suite)`` pairs for the CLI selection."""
    if model == "all":
        models = tuple(MODEL_SUITES.keys())
    elif model in MODEL_SUITES:
        models = (model,)
    else:
        raise ValueError(f"Unknown model {model!r}; valid: {sorted(MODEL_SUITES)}")

    requested = (
        {item.strip() for raw in suites for item in raw.split(",") if item.strip()}
        if suites
        else None
    )

    plan: list[tuple[str, str]] = []
    known_all: set[str] = set()
    for m in models:
        avail = MODEL_SUITES[m]
        known_all.update(avail)
        for s in avail:
            if requested is None or s in requested or f"{m}.{s}" in requested:
                plan.append((m, s))

    if requested is not None:
        valid_tokens = known_all | {f"{m}.{s}" for m in models for s in MODEL_SUITES[m]}
        unknown = sorted(requested - valid_tokens)
        if unknown:
            raise ValueError(f"Unknown suite(s) for --model {model}: {unknown}; valid: {sorted(valid_tokens)}")
    return plan


def _is_temp_cache_name(name: str) -> bool:
    return name.startswith(".") or ".tmp" in name or name.startswith("tmp.pid_")


def _count_aot_artifacts(aot_dir: Path) -> dict[str, int]:
    if not aot_dir.is_dir():
        return {"o_files": 0, "so_files": 0, "total_bytes": 0}
    o_files = so_files = total_bytes = 0
    try:
        entries = list(aot_dir.iterdir())
    except OSError:
        return {"o_files": 0, "so_files": 0, "total_bytes": 0}
    for entry in entries:
        if _is_temp_cache_name(entry.name):
            continue
        try:
            if not entry.is_file():
                continue
            size = entry.stat().st_size
        except OSError:
            continue
        if entry.suffix == ".o":
            o_files += 1
            total_bytes += size
        elif entry.suffix == ".so":
            so_files += 1
            total_bytes += size
    return {"o_files": o_files, "so_files": so_files, "total_bytes": total_bytes}


def _count_files(directory: str | Path) -> int:
    path = Path(directory)
    if not path.is_dir():
        return 0
    total = 0
    for root, dirs, files in os.walk(path):
        dirs[:] = [d for d in dirs if not _is_temp_cache_name(d)]
        for fname in files:
            if _is_temp_cache_name(fname):
                continue
            try:
                if (Path(root) / fname).is_file():
                    total += 1
            except OSError:
                continue
    return total


def write_json_atomic(path: Path | str, payload: dict[str, Any]) -> Path:
    """Atomically write ``payload`` as UTF-8 JSON using a temp file + ``os.replace``."""
    target = Path(path).expanduser().resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{target.name}.tmp.", suffix=".json", dir=target.parent)
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(json.dumps(payload, indent=2, sort_keys=True) + "\n")
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target)
    except BaseException:
        try:
            tmp_path.unlink(missing_ok=True)
        except OSError:
            pass
        raise
    return target


def _release_cuda(device: Any) -> None:
    import torch

    gc.collect()
    torch.cuda.synchronize(device)
    torch.cuda.empty_cache()


# ---------------------------------------------------------------------------
# Shared warmup helpers
# ---------------------------------------------------------------------------


def _bf16_randn(
    device: Any,
    shape: tuple[int, ...],
    *,
    scale: float = 1.0,
    requires_grad: bool = False,
) -> Any:
    import torch

    t = torch.randn(shape, dtype=torch.bfloat16, device=device)
    if scale != 1.0:
        t = (t * scale).contiguous()
    return t.requires_grad_(True) if requires_grad else t


def _run_optional_component(
    components: dict[str, Any],
    name: str,
    device: Any,
    fn: Callable[[], Any],
    *,
    release: bool = True,
) -> None:
    try:
        components[name] = fn()
    except Exception as exc:
        components[name] = f"skipped: {type(exc).__name__}: {exc}"
    if release:
        _release_cuda(device)


def _warm_linear_dispatch_tables(
    device: Any,
    tables: Iterable[tuple[tuple[int, int], Sequence[tuple[Any, str]]]],
    load_deep_gemm: Callable[[], Any],
    *,
    deepgemm_keys: Iterable[str] = ("deep_gemm",),
    custom_spec_sets: Sequence[Iterable[str]] = (),
    custom_runner_fn: Callable[[str], Any] | None = None,
    extra_custom_specs: Iterable[str] = (),
    m_probe: int = 64,
) -> tuple[list[str], list[str], list[tuple[int, int]]]:
    import torch

    from invariant_kernel.kernels.common.linear.sm100_core import _get_runner

    dg_keys = set(deepgemm_keys)
    custom_known = {spec for group in custom_spec_sets for spec in group}
    unique_specs: list[str] = []
    custom_specs: list[str] = []
    dg_shapes: list[tuple[int, int]] = []
    seen_specs: set[str] = set()
    seen_custom: set[str] = set()
    seen_dg: set[tuple[int, int]] = set()

    for shape, schedule in tables:
        has_dg = False
        for _m_max, spec in schedule:
            if spec in dg_keys:
                has_dg = True
                continue
            if spec in custom_known:
                if spec not in seen_custom:
                    seen_custom.add(spec)
                    custom_specs.append(spec)
            elif spec not in seen_specs:
                seen_specs.add(spec)
                unique_specs.append(spec)
        if has_dg and shape not in seen_dg:
            seen_dg.add(shape)
            dg_shapes.append(shape)

    for spec in extra_custom_specs:
        if spec not in seen_custom:
            seen_custom.add(spec)
            custom_specs.append(spec)

    for spec in unique_specs:
        _get_runner(spec, load_deep_gemm)
    if custom_runner_fn is not None:
        for spec in custom_specs:
            custom_runner_fn(spec)

    from invariant_kernel.kernels.common.arch import is_sm103

    if is_sm103(device):
        from invariant_kernel.kernels.common.linear.sm100_core import (
            _select_deep_gemm_fallback_spec,
            _sm103_deep_gemm_fallback_probe_ms,
        )

        # SM103 bypasses DeepGEMM BF16; precompile the calibrated 0-ULP QuACK/Lean fallback specs.
        seen_fb: set[str] = set()
        for n, _k in dg_shapes:
            for pm in _sm103_deep_gemm_fallback_probe_ms(n):
                fb = _select_deep_gemm_fallback_spec(pm, n)
                if fb not in seen_fb:
                    seen_fb.add(fb)
                    _get_runner(fb, load_deep_gemm)
    else:
        dg = load_deep_gemm()
        for n, k in dg_shapes:
            x = _bf16_randn(device, (m_probe, k))
            w = _bf16_randn(device, (n, k))
            out = torch.empty((m_probe, n), dtype=torch.bfloat16, device=device)
            dg.bf16_gemm_nt(x, w, out, compiled_dims="nk")
            del x, w, out

    return unique_specs, custom_specs, dg_shapes


def _make_moe_routes(device: Any, m: int, n_exp: int, k_routes: int) -> tuple[Any, Any]:
    import torch

    base = torch.arange(k_routes, device=device, dtype=torch.int32).unsqueeze(0)
    off = (torch.arange(m, device=device, dtype=torch.int32).unsqueeze(1) * 7) % n_exp
    ids = ((base + off) % n_exp).contiguous()
    weights = torch.full((m, k_routes), 1.0 / k_routes, dtype=torch.float32, device=device)
    return ids, weights


def _warm_swiglu_bwd_needs(
    state: Any,
    dy: Any,
    bwd_state_fn: Callable[..., Any],
    *,
    include_partial_needs: bool,
) -> None:
    import torch

    bwd_state_fn(
        state,
        dy,
        needs=(True, True, True, True),
        dw_dtype=torch.bfloat16,
        droute_dtype=torch.bfloat16,
        release_state=not include_partial_needs,
    )
    if include_partial_needs:
        for needs, release in (((True, True, True, False), False), ((True, False, False, True), True)):
            bwd_state_fn(
                state,
                dy,
                needs=needs,
                dw_dtype=torch.bfloat16,
                droute_dtype=torch.bfloat16,
                release_state=release,
            )


def _warm_sm100_causal_conv1d(
    device: Any,
    conv_d: int,
    *,
    forward_only: bool,
) -> dict[str, Any]:
    """Warm SM100 CuTe DSL causal_conv1d forward (0-ULP) and fused backward AOT caches."""
    import torch

    from invariant_kernel.kernels.gdn.causal_conv1d_sm100 import (
        sm100_causal_conv1d_bwd,
        sm100_causal_conv1d_fwd,
    )

    t_conv = 128
    cx = _bf16_randn(device, (t_conv, conv_d))
    cw_bf16 = _bf16_randn(device, (conv_d, 4))
    cb_bf16 = _bf16_randn(device, (conv_d,))
    c_cu = torch.tensor([0, 64, t_conv], dtype=torch.int32, device=device)

    fwd_bias_flags = (False, True)
    for has_bias in fwd_bias_flags:
        _ = sm100_causal_conv1d_fwd(cx, cw_bf16, cb_bf16 if has_bias else None, cu_seqlens=c_cu, activation="silu")

    bwd_variants: list[tuple[bool, bool]] = []
    if not forward_only:
        cdy = _bf16_randn(device, (t_conv, conv_d))
        cw_fp32, cb_fp32 = cw_bf16.float(), cb_bf16.float()
        for has_bias in (False, True):
            for out_fp32 in (False, True):
                w_arg = cw_fp32 if out_fp32 else cw_bf16
                b_arg = (cb_fp32 if out_fp32 else cb_bf16) if has_bias else None
                _ = sm100_causal_conv1d_bwd(cdy, cx, w_arg, b_arg, cu_seqlens=c_cu, activation="silu")
                bwd_variants.append((has_bias, out_fp32))
        del cdy, cw_fp32, cb_fp32

    del cx, cw_bf16, cb_bf16, c_cu
    return {
        "conv_d": conv_d,
        "fwd_has_bias": list(fwd_bias_flags),
        "bwd_variants": [[hb, fp32] for hb, fp32 in bwd_variants],
    }


def _warm_causal_wy_gdn_sm100(
    device: Any,
    h: int,
    hv: int,
    *,
    include_decode: bool,
    dt_bias_bf16_flags: tuple[bool, ...] = (False, True),
) -> dict[str, Any]:
    """Warm SM100 CuTe AOT caches for Causal-WY (C=64) GDN prefill and decode."""
    import torch

    from invariant_kernel.kernels.gdn.causal_wy_decode import (
        _compile_causal_wy_advance_pos_sm100,
        _compile_causal_wy_decode_sm100,
    )
    from invariant_kernel.kernels.gdn.causal_wy_prefill import (
        _compile_causal_wy_stage1_sm100,
        _compile_causal_wy_stage2_sm100,
        _compile_causal_wy_stage3_sm100,
    )

    with torch.cuda.device(device):
        for split_qkv in (False, True):
            for save_open_tail in (False, True):
                for dt_bf16 in dt_bias_bf16_flags:
                    _compile_causal_wy_stage1_sm100(
                        h, hv, split_qkv, save_open_tail,
                        a_log_bf16=False, dt_bias_bf16=dt_bf16,
                    )
            _compile_causal_wy_stage3_sm100(h, hv, split_qkv)
        for has_e0 in (False, True):
            for save_open_tail in (False, True):
                for bv in (32, 64, 128):
                    _compile_causal_wy_stage2_sm100(h, hv, has_e0, save_open_tail, bv=bv)
        if include_decode:
            for sched in (False, True):
                for dt_bf16 in dt_bias_bf16_flags:
                    _compile_causal_wy_decode_sm100(
                        h, hv, sched, a_log_bf16=False, dt_bias_bf16=dt_bf16,
                    )
            for has_lu in (False, True):
                _compile_causal_wy_advance_pos_sm100(has_lu)
    return {"hk": h, "hv": hv, "include_decode": include_decode, "dt_bias_bf16_flags": list(dt_bias_bf16_flags)}


def _warm_gdn_decode_steps(
    device: Any,
    h: int,
    hv: int,
    kd: int,
    chunk_size: int,
    a_log: Any,
    dt_bias: Any,
    ssm_contig: Any,
    *,
    n_slots: int,
    ssm_paged_backing: Any = None,
    maybe_recurrent: Callable[..., Any],
    maybe_decode_fused: Callable[..., Any],
    split_append_fn: Callable[..., Any] | None = None,
    include_clock_variant: bool = False,
) -> None:
    import torch

    k_buf = torch.zeros((n_slots, chunk_size, h, kd), dtype=torch.bfloat16, device=device)
    v_buf = torch.zeros((n_slots, chunk_size, hv, kd), dtype=torch.bfloat16, device=device)
    g_buf = torch.zeros((n_slots, chunk_size, hv), dtype=torch.bfloat16, device=device)
    b_buf = torch.zeros((n_slots, chunk_size, hv), dtype=torch.bfloat16, device=device)
    for n_dec in (1, 16):
        slots_n = max(n_slots, n_dec)
        grow = slots_n > n_slots
        ssm_c = torch.zeros((slots_n, hv, kd, kd), dtype=torch.float32, device=device) if grow else ssm_contig
        pools = [ssm_c]
        ssm_pb = None
        if ssm_paged_backing is not None:
            ssm_pb = torch.zeros((slots_n, 2, hv, kd, kd), dtype=torch.float32, device=device) if grow else ssm_paged_backing
            pools.append(ssm_pb[:, 0])
        k_b = torch.zeros((slots_n, chunk_size, h, kd), dtype=torch.bfloat16, device=device) if grow else k_buf
        v_b = torch.zeros((slots_n, chunk_size, hv, kd), dtype=torch.bfloat16, device=device) if grow else v_buf
        g_b = torch.zeros((slots_n, chunk_size, hv), dtype=torch.bfloat16, device=device) if grow else g_buf
        b_b = torch.zeros((slots_n, chunk_size, hv), dtype=torch.bfloat16, device=device) if grow else b_buf

        qd = _bf16_randn(device, (n_dec, 1, h, kd))
        kd_t = _bf16_randn(device, (n_dec, 1, h, kd))
        vd = _bf16_randn(device, (n_dec, 1, hv, kd))
        ad = _bf16_randn(device, (n_dec, hv))
        bd = _bf16_randn(device, (n_dec, hv))
        yd = _bf16_randn(device, (n_dec, 2 * h * kd + hv * kd))
        rows_i64 = torch.arange(n_dec, dtype=torch.int64, device=device)
        pos_i64 = torch.zeros((slots_n,), dtype=torch.int64, device=device)
        lu_i64 = torch.zeros((slots_n,), dtype=torch.int64, device=device)
        clock_i64 = torch.ones((1,), dtype=torch.int64, device=device)
        out_dec = torch.empty((n_dec, hv, kd), dtype=torch.bfloat16, device=device)
        s_idx = torch.arange(n_dec, dtype=torch.int32, device=device)

        for ssm_pool in pools:
            _ = maybe_recurrent(qd, kd_t, vd, ad, bd, a_log, dt_bias, ssm_state=ssm_pool, state_indices=s_idx, cu_seqlens=None)
            _ = maybe_decode_fused(
                yd, ad, bd, a_log, dt_bias,
                ssm_state=ssm_pool, state_indices=s_idx, rows=rows_i64, pos=pos_i64,
                k_buf=k_b, v_buf=v_b, g_buf=g_b, b_buf=b_b, last_used=None, clock=None, output=out_dec,
            )
            if include_clock_variant:
                _ = maybe_decode_fused(
                    yd, ad, bd, a_log, dt_bias,
                    ssm_state=ssm_pool, state_indices=s_idx, rows=rows_i64, pos=pos_i64,
                    k_buf=k_b, v_buf=v_b, g_buf=g_b, b_buf=b_b, last_used=lu_i64, clock=clock_i64, output=out_dec,
                )

        if split_append_fn is not None and n_dec == 1:
            _ = split_append_fn(yd, ad, bd, rows_i64, pos_i64, k_b, v_b, g_b, b_b, last_used=lu_i64, clock=clock_i64)
        del qd, kd_t, vd, ad, bd, yd, rows_i64, pos_i64, lu_i64, clock_i64, out_dec, s_idx, pools
        if grow:
            del ssm_c, ssm_pb, k_b, v_b, g_b, b_b
    del k_buf, v_buf, g_buf, b_buf


def _warm_gdn_backward_lengths(
    device: Any,
    h: int,
    hv: int,
    kd: int,
    chunk_size: int,
    a_log: Any,
    dt_bias: Any,
    native_core_vjp: Callable[..., Any],
    chunk_vjp: Callable[..., Any],
    lengths: tuple[int, ...] = (128, 4096),
) -> None:
    import torch

    from invariant_kernel.kernels.gdn.sm100_backward import (
        sm100_gdn_mixed_eligible,
        sm100_gdn_native_mixed_vjp,
    )

    for t_bwd in lengths:
        qb = _bf16_randn(device, (1, t_bwd, h, kd))
        kb = _bf16_randn(device, (1, t_bwd, h, kd))
        vb = _bf16_randn(device, (1, t_bwd, hv, kd))
        dob = _bf16_randn(device, (1, t_bwd, hv, kd))
        ab = _bf16_randn(device, (t_bwd, hv))
        bb = _bf16_randn(device, (t_bwd, hv))
        gb = -torch.rand((1, t_bwd, hv), dtype=torch.float32, device=device) * 0.1
        betab = torch.sigmoid(_bf16_randn(device, (1, t_bwd, hv)))
        cu_b = torch.tensor([0, t_bwd], dtype=torch.int32, device=device)
        _ = native_core_vjp(qb, kb, vb, ab, bb, a_log, dt_bias, dob, cu_seqlens=cu_b, chunk_size=chunk_size)
        _ = chunk_vjp(qb, kb, vb, gb, betab, dob, None, cu_b, chunk_size)
        del qb, kb, vb, dob, ab, bb, gb, betab, cu_b

    conv_d = (2 * h + hv) * kd
    for t_bwd in tuple(dict.fromkeys((*lengths, 16384))):
        mixed_b = _bf16_randn(device, (t_bwd, conv_d))
        if sm100_gdn_mixed_eligible(mixed_b, Hk=h, Hv=hv, chunk_size=chunk_size):
            dob = _bf16_randn(device, (1, t_bwd, hv, kd))
            ab = _bf16_randn(device, (t_bwd, hv))
            bb = _bf16_randn(device, (t_bwd, hv))
            cu_b = torch.tensor([0, t_bwd], dtype=torch.int32, device=device)
            _ = sm100_gdn_native_mixed_vjp(
                mixed_b, ab, bb, a_log, dt_bias, dob,
                Hk=h, Hv=hv, cu_seqlens=cu_b, chunk_size=chunk_size,
            )
            del dob, ab, bb, cu_b
        del mixed_b


def _warm_selected_logprob_suite(
    device: Any,
    vocab_size: int,
    selected_fn: Callable[..., Any],
    *,
    forward_only: bool,
    logits_vjp_fns: Sequence[Callable[..., Any]] = (),
    first_order_vjp_fn: Callable[..., Any] | None = None,
    aux_max_contiguous_4: bool | None = None,
    aux_tempered: tuple[bool, ...] = (False,),
) -> dict[str, Any]:
    """Warm one model's selected-logprob kernels.

    ``aux_max_contiguous_4`` (the head's lane assignment) also warms the same-pass entropy /
    sum(p^2) kernels of its fused head, for the ``aux_tempered`` routes that head requests.
    """
    import torch

    for rows in (4, 128, 4097):
        logits = _bf16_randn(device, (rows, vocab_size))
        ids = torch.randint(0, vocab_size, (rows,), dtype=torch.int64, device=device)
        _ = selected_fn(logits, ids)
        del logits, ids

    if not forward_only:
        for rows in (4, 128):
            labels = torch.randint(0, vocab_size, (rows,), dtype=torch.int64, device=device)
            grad_sel = torch.randn((rows,), dtype=torch.float32, device=device)
            for dtype in (torch.bfloat16, torch.float32):
                logits = torch.randn((rows, vocab_size), dtype=dtype, device=device)
                for vjp_fn in logits_vjp_fns:
                    _ = vjp_fn(logits, labels, grad_sel)
                del logits
            if rows == 4 and first_order_vjp_fn is not None:
                probs = torch.rand((rows, vocab_size), dtype=torch.float32, device=device)
                for out_dtype in (torch.bfloat16, torch.float32):
                    _ = first_order_vjp_fn(probs, labels, grad_sel, out_dtype)
                del probs
            del labels, grad_sel

    result: dict[str, Any] = {"vocab_size": vocab_size, "forward_only": forward_only}
    if aux_max_contiguous_4 is not None:
        result["aux_metrics"] = _warm_selected_logprob_aux_suite(
            device,
            vocab_size,
            max_contiguous_4=aux_max_contiguous_4,
            tempered=aux_tempered,
            forward_only=forward_only,
        )
    return result


def _warm_selected_logprob_aux_suite(
    device: Any,
    vocab_size: int,
    *,
    max_contiguous_4: bool,
    tempered: tuple[bool, ...],
    forward_only: bool,
) -> dict[str, Any]:
    """Warm the same-pass entropy / sum(p^2) kernels behind the fused selected-logprob head.

    ``rows`` cover the two split-tile grids (``<= 64`` and ``<= 4096`` rows) and the 1-CTA
    scan above them; each is compiled with and without ``sum(p^2)``.
    """
    import torch

    from invariant_kernel.kernels.common.logprob.sm100_selected_aux import (
        launch_sm100_selected_logprobs_aux,
        selected_logprob_aux_vjp_fast,
    )

    for rows in (4, 128, 4097):
        logits = _bf16_randn(device, (rows, vocab_size))
        ids = torch.randint(0, vocab_size, (rows,), dtype=torch.int64, device=device)
        out_lp, out_ent, out_sq = (
            torch.empty((rows,), dtype=torch.float32, device=device) for _ in range(3)
        )
        for is_tempered in tempered:
            temps = torch.ones((rows,), dtype=torch.float32, device=device) if is_tempered else None
            for sum_pi_squared in (None, out_sq):
                launch_sm100_selected_logprobs_aux(
                    logits,
                    ids,
                    out_lp,
                    out_ent,
                    max_contiguous_4=max_contiguous_4,
                    sum_pi_squared=sum_pi_squared,
                    temperatures=temps,
                )
            if not forward_only and rows <= 128:
                grad = torch.randn((rows,), dtype=torch.float32, device=device)
                for with_sq in (False, True):
                    _ = selected_logprob_aux_vjp_fast(
                        logits,
                        ids,
                        grad,
                        grad,
                        out_ent,
                        grad_sum_pi_squared=grad if with_sq else None,
                        sum_pi_squared=out_sq if with_sq else None,
                        temperatures=temps,
                    )
                del grad
            del temps
        del logits, ids, out_lp, out_ent, out_sq

    return {"max_contiguous_4": max_contiguous_4, "tempered": list(tempered)}


# ---------------------------------------------------------------------------
# Qwen3.5 suites
# ---------------------------------------------------------------------------


def _precompile_qwen35_linear(device: Any, *, forward_only: bool) -> dict[str, Any]:
    del forward_only

    from invariant_kernel.kernels.qwen35.linear import (
        QWEN35_HIDDEN_SIZE,
        _N1_SM100_SCHEDULE,
        _get_n1_sm100_runner,
        _load_deep_gemm,
        qwen35_router_linear_forward,
    )
    from invariant_kernel.kernels.qwen35.linear_sm100 import QWEN35_SM100_DISPATCH

    unique_specs, _, dg_shapes = _warm_linear_dispatch_tables(
        device, QWEN35_SM100_DISPATCH.items(), _load_deep_gemm
    )
    for _m_max, (warps, bm, bk, stages) in _N1_SM100_SCHEDULE:
        _get_n1_sm100_runner(warps, bm, bk, stages, QWEN35_HIDDEN_SIZE)

    rx = _bf16_randn(device, (64, QWEN35_HIDDEN_SIZE))
    rw = _bf16_randn(device, (256, QWEN35_HIDDEN_SIZE))
    _ = qwen35_router_linear_forward(rx, rw)
    del rx, rw

    return {
        "lean_quack_specs": len(unique_specs),
        "deep_gemm_nk_shapes": len(dg_shapes),
        "n1_gemv_schedules": len(_N1_SM100_SCHEDULE),
    }


def _precompile_qwen35_moe(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.moe.pointwise import bf16_silu_mul
    from invariant_kernel.kernels.common.moe.sm100_routing import (
        _get_qwen35_compiled,
        sm100_ordered_topk_into,
    )
    from invariant_kernel.kernels.common.moe.sm100_swiglu import (
        _patch_quack_sm100,
        sm100_cast_expert_weights_bf16,
        sm100_swiglu_moe_forward,
        sm100_swiglu_moe_forward_with_state,
    )
    from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
        sm100_swiglu_moe_backward_from_state,
    )
    from invariant_kernel.kernels.qwen35.moe import (
        qwen35_fused_scalar_gate_into,
        qwen35_route,
    )

    _patch_quack_sm100()

    routing_variants = ((False, False), (True, False), (False, True), (True, True))
    for has_exp, has_pad in routing_variants:
        _get_qwen35_compiled(has_exp, has_pad)
    logits = _bf16_randn(device, (64, 256))
    route_w = torch.empty((64, 8), dtype=torch.float32, device=device)
    route_ids = torch.empty((64, 8), dtype=torch.int32, device=device)
    sm100_ordered_topk_into(logits, route_w, route_ids, E=256, K=8)
    del logits, route_w, route_ids

    e, h, inter, k = 256, 2048, 512, 8
    w13 = _bf16_randn(device, (e, 2 * inter, h), scale=0.02)
    w2 = _bf16_randn(device, (e, h, inter), scale=0.02)
    rw = _bf16_randn(device, (e, h), scale=0.02)
    sw = _bf16_randn(device, (1, h), scale=0.02)

    x64 = _bf16_randn(device, (64, h), scale=0.02)
    _ = qwen35_route(x64, rw)
    scalar_out = torch.empty((64, 1), dtype=torch.bfloat16, device=device)
    qwen35_fused_scalar_gate_into(x64, sw, scalar_out)
    gate64, up64 = _bf16_randn(device, (64, inter)), _bf16_randn(device, (64, inter))
    _ = bf16_silu_mul(gate64, up64)
    _ = sm100_cast_expert_weights_bf16(w13[:4].float().contiguous(), w2[:4].float().contiguous())
    del x64, scalar_out, gate64, up64

    # Cover every reachable gemma4_sort_v2_scan_cu_kernel BLOCK_T constexpr (2, 4, 8, 16, 32)
    # at tpb=64 (m<=2048) plus the large-M tpb=128 schedule (m>=4096).
    fwd_ms = (1, 64, 256, 512, 1024, 2048, 4096, 8192, 32768)
    for m in fwd_ms:
        x = _bf16_randn(device, (m, h), scale=0.02)
        ids, weights = _make_moe_routes(device, m, e, k)
        _ = sm100_swiglu_moe_forward(x, w13, w2, weights, ids)
        del x, ids, weights

    bwd_ms: tuple[int, ...] = ()
    if not forward_only:
        bwd_ms = (1024, 2048, 4096, 8192, 16384)
        for m in bwd_ms:
            x = _bf16_randn(device, (m, h), scale=0.02)
            dy = _bf16_randn(device, (m, h), scale=0.02)
            ids, weights_f32 = _make_moe_routes(device, m, e, k)
            _, state = sm100_swiglu_moe_forward_with_state(x, w13, w2, weights_f32.to(torch.bfloat16), ids)
            _warm_swiglu_bwd_needs(state, dy, sm100_swiglu_moe_backward_from_state, include_partial_needs=(m == 2048))
            del x, dy, ids, weights_f32, state

    del w13, w2, rw, sw
    fp8_summary = _precompile_qwen35_fp8(device, forward_only=forward_only)
    return {
        "routing_aot_variants": len(routing_variants),
        "forward_m_buckets": list(fwd_ms),
        "backward_m_buckets": list(bwd_ms),
        "fp8": fp8_summary,
    }


def _precompile_qwen35_fp8(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.fp8.linear import (
        sm100_fp8_linear_cute_prepare,
        sm100_fp8_linear_forward,
    )
    from invariant_kernel.kernels.common.fp8.moe import (
        _get_combine_k8_runner,
        _get_prep_a1_runner,
        _get_swiglu_quant_fc1_runner,
        _get_swiglu_quant_runner,
        sm100_fp8_swiglu_moe_forward,
    )
    from invariant_kernel.kernels.common.fp8.quant import (
        _get_sm100_act_quant_packed_runner,
        _get_sm100_weight_quant_runner,
        fp8_quantize_weight_128x128,
    )
    from invariant_kernel.kernels.common.fp8.small_m_cute import (
        sm100_fp8_small_m_cute_prepare,
    )
    from invariant_kernel.kernels.qwen35.moe_fp8 import (
        _get_pack_shared_gate_up_sm100_runner,
        _get_shared_silu_mul_quant_sm100_runner,
        qwen35_fp8_complete_moe_parts,
    )

    if forward_only:
        sm100_fp8_linear_cute_prepare(device, forward_only=True)
    else:
        sm100_fp8_linear_cute_prepare(device)
    sm100_fp8_small_m_cute_prepare(device)
    _get_sm100_act_quant_packed_runner()
    for in_f32 in ((False,) if forward_only else (False, True)):
        _get_sm100_weight_quant_runner(in_f32)
    _get_sm100_weight_quant_runner(False, use_256ld=True)
    for use_prequant in (False, True):
        for sort_mode in (0, 1, 2):
            _get_prep_a1_runner(use_prequant=use_prequant, sort_mode=sort_mode)
    _get_swiglu_quant_runner()
    if not forward_only:
        _get_swiglu_quant_fc1_runner()
    _get_combine_k8_runner()
    _get_shared_silu_mul_quant_sm100_runner()
    _get_pack_shared_gate_up_sm100_runner()

    e, h, inter, k = 256, 2048, 512, 8
    linear_shapes = ((9216, 2048), (2048, 4096), (1024, 2048), (2048, 512))
    # Warm both Lean CuTe small-M (M=64 <= 256) and DeepGEMM fp8_gemm_nt (M=384 > 256).
    from invariant_kernel.kernels.common.arch import is_sm103

    fp8_warm_ms = (64, 384, 1088) if is_sm103(device) else (64, 384)
    for m_warm in fp8_warm_ms:
        x_warm = _bf16_randn(device, (m_warm, h), scale=0.02)
        for n_out, k_in in linear_shapes:
            w = _bf16_randn(device, (n_out, k_in), scale=0.02)
            w_q, w_s = fp8_quantize_weight_128x128(w, use_ue8m0=True)
            xk = x_warm if k_in == h else _bf16_randn(device, (m_warm, k_in), scale=0.02)
            _ = sm100_fp8_linear_forward(xk, w_q, w_s, use_ue8m0=True)
            del w, w_q, w_s
            if k_in != h:
                del xk
        del x_warm

    w13 = _bf16_randn(device, (e, 2 * inter, h), scale=0.02)
    w2 = _bf16_randn(device, (e, h, inter), scale=0.02)
    w13_q, w13_s = fp8_quantize_weight_128x128(w13, use_ue8m0=True)
    w2_q, w2_s = fp8_quantize_weight_128x128(w2, use_ue8m0=True)
    del w13, w2

    moe_ms = (64, 512, 2048)
    for m in moe_ms:
        x = _bf16_randn(device, (m, h), scale=0.02)
        ids, weights = _make_moe_routes(device, m, e, k)
        _ = sm100_fp8_swiglu_moe_forward(x, w13_q, w13_s, w2_q, w2_s, weights, ids, use_ue8m0=True)
        del x, ids, weights

    rw = _bf16_randn(device, (e, h), scale=0.02)
    sg_q, sg_s = fp8_quantize_weight_128x128(_bf16_randn(device, (inter, h), scale=0.02), use_ue8m0=True)
    su_q, su_s = fp8_quantize_weight_128x128(_bf16_randn(device, (inter, h), scale=0.02), use_ue8m0=True)
    sd_q, sd_s = fp8_quantize_weight_128x128(_bf16_randn(device, (h, inter), scale=0.02), use_ue8m0=True)
    ss = _bf16_randn(device, (1, h), scale=0.02)
    x64 = _bf16_randn(device, (64, h), scale=0.02)
    _ = qwen35_fp8_complete_moe_parts(
        x64, rw, w13_q, w13_s, w2_q, w2_s, sg_q, sg_s, su_q, su_s, sd_q, sd_s, ss, use_ue8m0=True
    )
    del x64, rw, w13_q, w13_s, w2_q, w2_s, sg_q, sg_s, su_q, su_s, sd_q, sd_s, ss
    return {
        "linear_shapes": [list(s) for s in linear_shapes],
        "moe_m_buckets": list(moe_ms),
        "forward_only": forward_only,
    }


def _precompile_qwen35_norm_rope(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_backward
    from invariant_kernel.kernels.gdn.gated_norm_stats import (
        sm100_gdn_gated_rms_norm_backward,
    )
    from invariant_kernel.kernels.qwen35.norm_rope import (
        qwen35_cached_rope_forward,
        qwen35_fused_add_zero_centered_rms_norm_forward,
        qwen35_gdn_gated_rms_norm_forward,
        qwen35_text_rope_forward,
        qwen35_zero_centered_rms_norm_forward,
    )
    from invariant_kernel.kernels.qwen35.rope_backward import qwen35_text_rope_vjp

    w2048, w256, w128 = _bf16_randn(device, (2048,)), _bf16_randn(device, (256,)), _bf16_randn(device, (128,))
    for rows in (1, 64, 512):
        x, res, extra = _bf16_randn(device, (rows, 2048)), _bf16_randn(device, (rows, 2048)), _bf16_randn(device, (rows, 2048))
        _ = qwen35_zero_centered_rms_norm_forward(x, w2048)
        _ = qwen35_fused_add_zero_centered_rms_norm_forward(x, res, w2048, extra=None)
        _ = qwen35_fused_add_zero_centered_rms_norm_forward(x, res, w2048, extra=extra)
        del x, res, extra

    for rows in (1, 16, 512, 4096):
        _ = qwen35_zero_centered_rms_norm_forward(_bf16_randn(device, (rows, 256)), w256)

    for t in (1, 16, 256):
        q_gate = _bf16_randn(device, (t, 16, 512))
        _ = qwen35_zero_centered_rms_norm_forward(q_gate[..., :256], w256)
        k_wide = _bf16_randn(device, (t, 4, 256))
        _ = qwen35_zero_centered_rms_norm_forward(k_wide[:, :2, :], w256)
        del q_gate, k_wide

    for t in (1, 8):
        x, g = _bf16_randn(device, (t, 32, 128)), _bf16_randn(device, (t, 32, 128))
        _ = qwen35_gdn_gated_rms_norm_forward(x, g, w128)
        packed = _bf16_randn(device, (t, 12352))
        _ = qwen35_gdn_gated_rms_norm_forward(x, packed[:, 8192:12288].view(t, 32, 128), w128)
        del x, g, packed

    table = _bf16_randn(device, (256, 64))
    axes = torch.zeros((128,), dtype=torch.int64, device=device)
    cols = torch.arange(128, dtype=torch.int64, device=device) % 64
    for t in (1, 64):
        q, k, gate = _bf16_randn(device, (t, 16, 256)), _bf16_randn(device, (t, 2, 256)), _bf16_randn(device, (t, 16, 256))
        cos, sin = _bf16_randn(device, (t, 64)), _bf16_randn(device, (t, 64))
        _ = qwen35_text_rope_forward(q, k, cos, sin)
        pos1d = torch.arange(t, dtype=torch.int64, device=device)
        pos3d = pos1d.unsqueeze(0).expand(3, t).contiguous()
        for pos in (pos1d, pos3d):
            _ = qwen35_cached_rope_forward(q, k, gate, pos, table, axes, cols)
        del q, k, gate, cos, sin, pos1d, pos3d
    del table, axes, cols

    if not forward_only:
        bwd_kw = {"zero_centered": True, "round_weight_to_input": True}
        for rows in (16, 512):
            x2048, dy2048 = _bf16_randn(device, (rows, 2048)), _bf16_randn(device, (rows, 2048))
            for need_w in (True, False):
                _ = sm100_rms_norm_backward(x2048, dy2048, w2048, 1e-6, needs_input_grad=True, needs_weight_grad=need_w, **bwd_kw)
            _ = sm100_rms_norm_backward(_bf16_randn(device, (rows, 256)), _bf16_randn(device, (rows, 256)), w256, 1e-6, needs_input_grad=True, needs_weight_grad=True, **bwd_kw)
            del x2048, dy2048

        for t in (4, 64):
            q_gate, dy_q = _bf16_randn(device, (t, 16, 512)), _bf16_randn(device, (t, 16, 256))
            _ = sm100_rms_norm_backward(q_gate[..., :256], dy_q, w256, 1e-6, needs_input_grad=True, needs_weight_grad=True, **bwd_kw)
            k_wide, dy_k = _bf16_randn(device, (t, 4, 256)), _bf16_randn(device, (t, 2, 256))
            _ = sm100_rms_norm_backward(k_wide[:, :2, :], dy_k, w256, 1e-6, needs_input_grad=True, needs_weight_grad=True, **bwd_kw)
            del q_gate, dy_q, k_wide, dy_k

        for t in (1, 8):
            _ = sm100_gdn_gated_rms_norm_backward(
                _bf16_randn(device, (t, 32, 128)), _bf16_randn(device, (t, 32, 128)), w128,
                _bf16_randn(device, (t, 32, 128)), 1e-6, needs=(True, True, True),
            )

        dq, dk = _bf16_randn(device, (64, 16, 256)), _bf16_randn(device, (64, 2, 256))
        cos, sin = _bf16_randn(device, (64, 64)), _bf16_randn(device, (64, 64))
        for needs in ((True, True), (True, False), (False, True)):
            _ = qwen35_text_rope_vjp(dq, dk, cos, sin, needs=needs)
        del dq, dk, cos, sin

    del w2048, w256, w128
    return {"widths": [2048, 256, 128], "forward_only": forward_only}


def _precompile_qwen35_gdn(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.gdn.cute_decode_fused import maybe_cute_decode_fused
    from invariant_kernel.kernels.gdn.cute_prefill import (
        cute_prefill_bf16_single_seq,
        cute_prefill_bf16_state,
    )
    from invariant_kernel.kernels.gdn.cute_recurrent import maybe_cute_recurrent
    from invariant_kernel.kernels.gdn.fused_split import fused_split_qkvab
    from invariant_kernel.kernels.gdn.fused_split_append import split_append
    from invariant_kernel.kernels.gdn.ops import gdn_l2norm, gdn_native_chunk_synced
    from invariant_kernel.kernels.gdn.sm100_backward import (
        sm100_gdn_chunk_vjp,
        sm100_gdn_native_core_vjp,
    )

    h, hv, kd, chunk_size, t_fwd, n_slots = 16, 32, 128, 64, 128, 4
    a_log_f32 = torch.zeros((hv,), dtype=torch.float32, device=device)
    dt_bias_variants = (
        torch.zeros((hv,), dtype=torch.bfloat16, device=device),
        torch.zeros((hv,), dtype=torch.float32, device=device),
    )

    q, k, v = _bf16_randn(device, (1, t_fwd, h, kd)), _bf16_randn(device, (1, t_fwd, h, kd)), _bf16_randn(device, (1, t_fwd, hv, kd))
    a, b = _bf16_randn(device, (t_fwd, hv)), _bf16_randn(device, (t_fwd, hv))
    cu = torch.tensor([0, 64, t_fwd], dtype=torch.int32, device=device)
    _ = gdn_l2norm(q)
    _ = fused_split_qkvab(_bf16_randn(device, (t_fwd, 2 * h * kd + hv * kd)), h * kd, hv * kd, a, b)

    ssm_contig = torch.zeros((n_slots, hv, kd, kd), dtype=torch.float32, device=device)
    ssm_paged_backing = torch.zeros((n_slots, 2, hv, kd, kd), dtype=torch.float32, device=device)
    ssm_paged = ssm_paged_backing[:, 0]
    entry_contig = torch.zeros_like(ssm_contig)
    h_snap = torch.zeros((2, hv, kd, kd), dtype=torch.bfloat16, device=device)
    pos_buf = torch.zeros((n_slots,), dtype=torch.int64, device=device)
    row_t = torch.tensor([0], dtype=torch.int64, device=device)
    pos_new = torch.tensor([16], dtype=torch.int64, device=device)
    idx_1d = torch.tensor([0, 1], dtype=torch.int32, device=device)
    idx_2d = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32, device=device)

    for dt_bias in dt_bias_variants:
        _ = gdn_native_chunk_synced(q, k, v, a, b, a_log_f32, dt_bias, cu_seqlens=cu)
        _ = cute_prefill_bf16_state(q, k, v, a, b, a_log_f32, dt_bias, h_snap, cu)
        _ = cute_prefill_bf16_state(_bf16_randn(device, (1, t_fwd, h + 1, kd))[:, :, :h, :], k, v, a, b, a_log_f32, dt_bias, h_snap, cu)

        for has_closed in (True, False):
            slen = 64 if has_closed else 16
            final_s = torch.zeros((1, hv, kd, kd), dtype=torch.float32, device=device)
            for ssm_pool, entry_pool in ((ssm_contig, entry_contig), (ssm_paged, ssm_paged)):
                _ = cute_prefill_bf16_single_seq(
                    q[:, :slen], k[:, :slen], v[:, :slen], a[:slen], b[:slen], a_log_f32, dt_bias,
                    h_state=h_snap[:1] if has_closed else None,
                    final_state=final_s if has_closed else None,
                    ssm_state=ssm_pool, entry_state=entry_pool, pos=pos_buf, row=row_t, pos_new=pos_new,
                )
            del final_s

        for ssm_pool in (ssm_contig, ssm_paged):
            for idx in (idx_1d, idx_2d):
                _ = maybe_cute_recurrent(q, k, v, a, b, a_log_f32, dt_bias, ssm_state=ssm_pool, state_indices=idx, cu_seqlens=cu)

        _warm_gdn_decode_steps(
            device, h, hv, kd, chunk_size, a_log_f32, dt_bias, ssm_contig,
            n_slots=n_slots, ssm_paged_backing=ssm_paged_backing,
            maybe_recurrent=maybe_cute_recurrent, maybe_decode_fused=maybe_cute_decode_fused,
            split_append_fn=split_append if dt_bias is dt_bias_variants[0] else None,
            include_clock_variant=True,
        )

    _warm_causal_wy_gdn_sm100(device, h, hv, include_decode=True, dt_bias_bf16_flags=(False, True))

    del q, k, v, a, b, cu, ssm_contig, ssm_paged_backing, ssm_paged, entry_contig, h_snap, pos_buf, row_t, pos_new, idx_1d, idx_2d

    conv_d = 2 * h * kd + hv * kd
    conv1d_sm100 = _warm_sm100_causal_conv1d(device, conv_d, forward_only=forward_only)

    try:
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn, causal_conv1d_update

        cw = _bf16_randn(device, (conv_d, 4))
        c_state = torch.zeros((3, conv_d, 3), dtype=torch.bfloat16, device=device)
        c_idx = torch.tensor([1, 2], dtype=torch.int32, device=device)
        _ = causal_conv1d_fn(
            _bf16_randn(device, (conv_d, 128)), cw, None, conv_states=c_state,
            query_start_loc=torch.tensor([0, 64, 128], dtype=torch.int32, device=device),
            cache_indices=c_idx, has_initial_state=torch.tensor([False, False], dtype=torch.bool, device=device),
            activation="silu",
        )
        _ = causal_conv1d_update(_bf16_randn(device, (2, conv_d)), c_state, cw, None, activation="silu", conv_state_indices=c_idx)
        del cw, c_state, c_idx
    except Exception:
        pass

    if not forward_only:
        _warm_gdn_backward_lengths(device, h, hv, kd, chunk_size, a_log_f32, dt_bias_variants[0], sm100_gdn_native_core_vjp, sm100_gdn_chunk_vjp)

    del a_log_f32, dt_bias_variants
    return {"h": h, "hv": hv, "d": kd, "causal_conv1d_sm100": conv1d_sm100, "forward_only": forward_only}


def _precompile_qwen35_fa4(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.integrations.transformers.qwen3_5.attention_backward import gated_attention_vjp
    from invariant_kernel.integrations.transformers.qwen3_5.attention_fa4 import Qwen35FA4RaggedAttention
    from invariant_kernel.kernels.qwen35.attention_config import QWEN35_ATTENTION_REGION
    from invariant_kernel.kernels.qwen35.fa4.decode_sm100 import Sm100Decode
    from invariant_kernel.kernels.qwen35.fa4.runtime import Attention, Config, run_varlen_paged_virtual

    del Attention
    region = QWEN35_ATTENTION_REGION
    page_sizes = (64, 128)
    decode_plans = (
        (1, 512), (8, 512), (48, 1024), (96, 16384),
        (1, 1024), (8, 1024), (1, 4096), (8, 4096), (256, 4096),
        (1, 16384), (1, 36864), (8, 36864), (32, 36864), (96, 36864),
        (8, 262144),
    )
    for page_size in page_sizes:
        for batch, capacity in decode_plans:
            _ = Sm100Decode(batch, capacity, region, page_size, True, False, True, device)

    ragged = Qwen35FA4RaggedAttention(device, region_size=region)
    for seqlen in (1, 256):
        q, k, v, g = (
            _bf16_randn(device, (seqlen, 16, 256)),
            _bf16_randn(device, (seqlen, 2, 256)),
            _bf16_randn(device, (seqlen, 2, 256)),
            _bf16_randn(device, (seqlen, 16, 256)),
        )
        indptr = torch.tensor([0, seqlen], dtype=torch.int32, device=device)
        for return_aux in (False, True):
            _ = ragged.run(q, k, v, g, indptr, return_aux=return_aux)
        del q, k, v, g, indptr
    del ragged

    q_pg, g_pg = _bf16_randn(device, (256, 16, 256)), _bf16_randn(device, (256, 16, 256))
    out_pg = torch.empty_like(q_pg)
    lse_pg = torch.empty((256, 16), dtype=torch.float32, device=device)
    cu_q_pg = torch.tensor([0, 128, 256], dtype=torch.int32, device=device)
    seqused_q_pg = torch.tensor([128, 128], dtype=torch.int32, device=device)
    pt = torch.arange(4, dtype=torch.int32, device=device).view(2, 2)
    used_k = torch.tensor([128, 128], dtype=torch.int32, device=device)
    cfg_pg = Config(region_size=region)
    for page_size in page_sizes:
        kv_buf = _bf16_randn(device, (8, 2, page_size, 512))
        k_raw, v_raw = kv_buf.transpose(1, 2).split(256, dim=-1)
        for sq in (None, seqused_q_pg):
            run_varlen_paged_virtual(
                q_pg, k_raw, v_raw, cu_q_pg, used_k, pt,
                output=out_pg, lse=lse_pg, gate=g_pg, seqused_q=sq, config=cfg_pg,
            )
        del kv_buf, k_raw, v_raw
    del q_pg, g_pg, out_pg, lse_pg, cu_q_pg, seqused_q_pg, pt, used_k

    if not forward_only:
        for batch_size, seq_len in _QWEN35_SM100_FA4_BWD_BUCKETS:
            tq = batch_size * seq_len
            indptr = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device) * seq_len
            _ = gated_attention_vjp(
                _bf16_randn(device, (tq, 16, 256)), _bf16_randn(device, (tq, 2, 256)),
                _bf16_randn(device, (tq, 2, 256)), _bf16_randn(device, (tq, 16, 256)),
                indptr, _bf16_randn(device, (tq, 16, 256)),
                torch.zeros((tq, 16), dtype=torch.float32, device=device),
                _bf16_randn(device, (tq, 16, 256)),
                max_seqlen=seq_len, needs=(True, True, True, True),
            )
            del indptr

    return {
        "decode_plans": len(decode_plans) * len(page_sizes),
        "page_sizes": list(page_sizes),
        "bwd_buckets": [list(b) for b in _QWEN35_SM100_FA4_BWD_BUCKETS] if not forward_only else [],
        "region_size": region,
        "forward_only": forward_only,
    }


def _precompile_qwen35_logprob(device: Any, *, forward_only: bool) -> dict[str, Any]:
    from invariant_kernel.kernels.common.logprob.selected_backward import selected_logprob_first_order_vjp
    from invariant_kernel.kernels.common.logprob.softmax_backward import selected_logprob_logits_vjp
    from invariant_kernel.kernels.qwen35.log_softmax import QWEN35_VOCAB_SIZE, qwen35_selected_logprobs

    return _warm_selected_logprob_suite(
        device,
        QWEN35_VOCAB_SIZE,
        qwen35_selected_logprobs,
        forward_only=forward_only,
        logits_vjp_fns=(selected_logprob_logits_vjp,),
        first_order_vjp_fn=selected_logprob_first_order_vjp,
        aux_max_contiguous_4=True,
        aux_tempered=(False, True),
    )


def _precompile_qwen35_vision(device: Any, *, forward_only: bool) -> dict[str, Any]:
    del forward_only
    try:
        from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    except ImportError:
        from invariant_kernel.kernels.common.training_vision import linear_batch_invariant

    x, w, b = _bf16_randn(device, (64, 1152)), _bf16_randn(device, (4304, 1152)), _bf16_randn(device, (4304,))
    _ = linear_batch_invariant(x, w, None)
    _ = linear_batch_invariant(x, w, b)
    del x, w, b
    return {"vision_shapes": [(4304, 1152)]}


def _precompile_qwen35_veomni_native(device: Any, *, forward_only: bool) -> dict[str, Any]:
    """Pre-warm native VeOmni Arm 1 kernels (FLA, fused_quack MoE, FA4, Liger CE)."""
    import importlib.util

    missing_stacks: list[str] = []
    for pkg_name in ("veomni", "fla"):
        try:
            present = importlib.util.find_spec(pkg_name) is not None
        except (ImportError, ValueError):
            present = False
        if not present:
            missing_stacks.append(pkg_name)
    if missing_stacks:
        return {
            "skipped": True,
            "reason": f"optional VeOmni/FLA packages absent ({', '.join(missing_stacks)})",
            "forward_only": forward_only,
        }

    import torch

    from invariant_kernel.integrations.veomni.verl_default import (
        canonicalize_fla_unused_nb_keys,
        discover_fla_unused_nb_kernels,
    )

    newly_patched_nb = canonicalize_fla_unused_nb_keys()
    discovered_nb = [f"{mod}.{kern}" for mod, kern in discover_fla_unused_nb_kernels()]
    nb_canonicalized = list(dict.fromkeys([*discovered_nb, *newly_patched_nb]))

    components: dict[str, Any] = {}
    need_grad = not forward_only

    def _varlen_cu(total_t: int) -> torch.Tensor:
        q = total_t // 4
        return torch.tensor([0, q, 2 * q, 3 * q, total_t], dtype=torch.int32, device=device)

    def _warm_fla_conv1d() -> list[int]:
        from fla.modules.convolution import causal_conv1d

        w_conv = _bf16_randn(device, (8192, 4), requires_grad=need_grad)
        lengths = (65536, 4100)
        for t_len in lengths:
            x = _bf16_randn(device, (1, t_len, 8192), requires_grad=need_grad)
            y, _ = causal_conv1d(x=x, weight=w_conv, bias=None, activation="silu", cu_seqlens=_varlen_cu(t_len), backend="triton")
            if need_grad:
                y.backward(torch.randn_like(y))
                w_conv.grad = None
            del x, y
        del w_conv
        return list(lengths)

    def _warm_fla_gdn() -> list[int]:
        from fla.ops.gated_delta_rule import chunk_gated_delta_rule

        lengths = (65536, 4100)
        for t_len in lengths:
            q = _bf16_randn(device, (1, t_len, 32, 128), requires_grad=need_grad)
            k = _bf16_randn(device, (1, t_len, 32, 128), requires_grad=need_grad)
            v = _bf16_randn(device, (1, t_len, 32, 128), requires_grad=need_grad)
            g = (-torch.rand((1, t_len, 32), dtype=torch.float32, device=device) * 0.1).requires_grad_(need_grad)
            beta = torch.sigmoid(_bf16_randn(device, (1, t_len, 32))).requires_grad_(need_grad)
            o, _ = chunk_gated_delta_rule(
                q, k, v, g=g, beta=beta, output_final_state=False,
                use_qk_l2norm_in_kernel=True, cu_seqlens=_varlen_cu(t_len),
            )
            if need_grad:
                o.backward(torch.randn_like(o))
            del q, k, v, g, beta, o
        return list(lengths)

    def _warm_fla_norm_gate() -> list[int]:
        from fla.modules.fused_norm_gate import rms_norm_gated

        w_ng = _bf16_randn(device, (128,), requires_grad=need_grad)
        lengths = (65536, 4100)
        for t_len in lengths:
            rows = t_len * 32
            x = _bf16_randn(device, (rows, 128), requires_grad=need_grad)
            gate = _bf16_randn(device, (rows, 128), requires_grad=need_grad)
            y = rms_norm_gated(x, gate, w_ng, None, activation="silu", eps=1e-6)
            if need_grad:
                y.backward(torch.randn_like(y))
                w_ng.grad = None
            del x, gate, y
        del w_ng
        return list(lengths)

    def _warm_quack_moe() -> list[int]:
        from veomni.ops.kernels.moe_experts.standard.quack import wrapper as quack_moe_wrapper

        e, h, inter, top_k = 256, 2048, 512, 8
        w13 = _bf16_randn(device, (e, 2 * inter, h), scale=0.02, requires_grad=need_grad)
        w2 = _bf16_randn(device, (e, h, inter), scale=0.02, requires_grad=need_grad)
        empty = w13.new_empty(0)
        lengths = (2048, 2051)
        for m_len in lengths:
            x = _bf16_randn(device, (m_len, h), requires_grad=need_grad)
            ids = torch.randint(0, e, (m_len, top_k), dtype=torch.int64, device=device)
            rw = torch.full((m_len, top_k), 1.0 / top_k, dtype=torch.bfloat16, device=device, requires_grad=need_grad)
            out = quack_moe_wrapper(x, rw, ids, empty, empty, w2, w13, num_experts=e)
            if need_grad:
                out.backward(torch.randn_like(out))
                w13.grad = w2.grad = None
            del x, ids, rw, out
        del w13, w2, empty
        return list(lengths)

    def _warm_veomni_fa4() -> list[str]:
        from flash_attn.cute import flash_attn_varlen_func

        warmed: list[str] = []
        cu_inf = torch.tensor([0, 1024, 2048], dtype=torch.int32, device=device)
        with torch.no_grad():
            _ = flash_attn_varlen_func(
                _bf16_randn(device, (2048, 16, 256)), _bf16_randn(device, (2048, 2, 256)),
                _bf16_randn(device, (2048, 2, 256)),
                cu_seqlens_q=cu_inf, cu_seqlens_k=cu_inf, max_seqlen_q=1024, max_seqlen_k=1024, causal=True,
            )
        del cu_inf
        warmed.append("text_h16_kv2_d256_causal_nograd_b2_s1024")

        if need_grad:
            for batch_size, seq_len in _QWEN35_SM100_FA4_BWD_BUCKETS:
                tq = batch_size * seq_len
                cu = torch.arange(0, batch_size + 1, dtype=torch.int32, device=device) * seq_len
                o = flash_attn_varlen_func(
                    _bf16_randn(device, (tq, 16, 256), requires_grad=True),
                    _bf16_randn(device, (tq, 2, 256), requires_grad=True),
                    _bf16_randn(device, (tq, 2, 256), requires_grad=True),
                    cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=seq_len, max_seqlen_k=seq_len, causal=True,
                )
                if isinstance(o, tuple):
                    o = o[0]
                o.backward(torch.randn_like(o))
                del cu, o
                warmed.append(f"text_h16_kv2_d256_causal_bwd_b{batch_size}_s{seq_len}")

        cuv = torch.tensor([0, 128, 256], dtype=torch.int32, device=device)
        _ = flash_attn_varlen_func(
            _bf16_randn(device, (256, 16, 72)), _bf16_randn(device, (256, 16, 72)),
            _bf16_randn(device, (256, 16, 72)),
            cu_seqlens_q=cuv, cu_seqlens_k=cuv, max_seqlen_q=128, max_seqlen_k=128, causal=False,
        )
        del cuv
        warmed.append("vit_h16_kv16_d72_noncausal")
        return warmed

    def _warm_liger_ce() -> list[int]:
        from liger_kernel.ops.fused_linear_cross_entropy import LigerFusedLinearCrossEntropyFunction

        h_in = _bf16_randn(device, (1024, 2048), requires_grad=need_grad)
        w_lm = _bf16_randn(device, (248320, 2048), requires_grad=need_grad)
        lbl = torch.randint(0, 248320, (1024,), dtype=torch.int64, device=device)
        loss = LigerFusedLinearCrossEntropyFunction.apply(h_in, w_lm, lbl)
        if isinstance(loss, tuple):
            loss = loss[0]
        if need_grad:
            loss.backward()
        del h_in, w_lm, lbl, loss
        return [1024, 248320]

    for comp_name, comp_fn, release in (
        ("fla_causal_conv1d", _warm_fla_conv1d, True),
        ("fla_chunk_gdn", _warm_fla_gdn, True),
        ("fla_rms_norm_gated", _warm_fla_norm_gate, True),
        ("veomni_fused_quack_moe", _warm_quack_moe, True),
        ("veomni_fa4", _warm_veomni_fa4, True),
        ("liger_fused_linear_ce", _warm_liger_ce, False),
    ):
        _run_optional_component(components, comp_name, device, comp_fn, release=release)

    return {"forward_only": forward_only, "nb_canonicalized": nb_canonicalized, "components": components}


# ---------------------------------------------------------------------------
# Gemma4 suites
# ---------------------------------------------------------------------------


def _precompile_gemma4_linear(device: Any, *, forward_only: bool) -> dict[str, Any]:
    del forward_only
    import torch

    from invariant_kernel.kernels.common.linear.sm100_core import (
        DEEPGEMM_SPEC_KEYS,
        DEFAULT_SOFTCAP30_SPEC,
        run_sm100_softcap30_spec_into,
    )
    from invariant_kernel.kernels.gemma4.linear import _load_deep_gemm
    from invariant_kernel.kernels.gemma4.linear_sm100 import _DISPATCH_BY_NK

    unique_specs, _, dg_shapes = _warm_linear_dispatch_tables(
        device, _DISPATCH_BY_NK.items(), _load_deep_gemm, deepgemm_keys=DEEPGEMM_SPEC_KEYS
    )
    so = torch.empty((64, 64), dtype=torch.bfloat16, device=device)
    run_sm100_softcap30_spec_into(_bf16_randn(device, (64, 2816)), _bf16_randn(device, (64, 2816)), so, spec=DEFAULT_SOFTCAP30_SPEC)
    del so
    return {"lean_quack_specs": len(unique_specs), "deep_gemm_nk_shapes": len(dg_shapes)}


def _precompile_gemma4_moe(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.moe.sm100_routing import _get_gemma4_compiled
    from invariant_kernel.kernels.gemma4.moe.backward_gather import gemma4_moe_gather_backward_from_state
    from invariant_kernel.kernels.gemma4.moe.moe import (
        gemma4_moe_forward_with_state,
        gemma4_moe_native_schedule_forward,
    )
    from invariant_kernel.kernels.gemma4.moe.router_gradient import _compile_sm100_router_bwd_kernels
    from invariant_kernel.kernels.gemma4.moe.router_projection import (
        _compile_router_projection,
        _compile_tcgen05_splitk,
    )

    _compile_router_projection()
    for splitk_args in ((64, 64, 8, 64, 2), (128, 64, 8, 32, 2), (128, 128, 6, 32, 1)):
        _compile_tcgen05_splitk(*splitk_args)
    for has_exp in (False, True):
        _get_gemma4_compiled(has_exp)

    e, h, inter, k = 128, 2816, 704, 8
    w13 = _bf16_randn(device, (e, 2 * inter, h), scale=0.02)
    w2 = _bf16_randn(device, (e, h, inter), scale=0.02)
    m_buckets = (64, 2048, 4096)
    for m in m_buckets:
        x = _bf16_randn(device, (m, h), scale=0.02)
        ids = torch.arange(k, device=device, dtype=torch.int32).unsqueeze(0).expand(m, k).contiguous()
        weights = torch.full((m, k), 1.0 / k, dtype=torch.float32, device=device)
        if m in (64, 2048):
            _ = gemma4_moe_native_schedule_forward(x, w13, w2, weights, ids)
        _, state = gemma4_moe_forward_with_state(x, w13, w2, weights, ids)
        if not forward_only:
            _ = gemma4_moe_gather_backward_from_state(state, _bf16_randn(device, (m, h), scale=0.02), dw_dtype=torch.bfloat16)
        del x, ids, weights, state
    del w13, w2

    if not forward_only:
        for flag in (False, True):
            _compile_sm100_router_bwd_kernels(flag)

    return {"m_buckets": list(m_buckets), "forward_only": forward_only}


def _precompile_gemma4_norm_rope(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.gemma4.gated_gelu import gemma4_gated_gelu
    from invariant_kernel.kernels.gemma4.rms_norm import (
        gemma4_26b_a4b_rms_norm_forward,
        gemma4_rms_norm_backward,
    )
    from invariant_kernel.kernels.gemma4.rope.cached_pair import gemma4_rope_cached_pair
    from invariant_kernel.kernels.gemma4.rope.direct import gemma4_rope_direct
    from invariant_kernel.kernels.gemma4.rope.rope import (
        build_gemma4_rope_cache,
        gemma4_rope_backward,
        gemma4_rope_forward,
    )

    for width in (256, 512, 2816):
        w = _bf16_randn(device, (width,))
        for rows in (1, 64, 512):
            x = _bf16_randn(device, (rows, width))
            _ = gemma4_26b_a4b_rms_norm_forward(x, w)
            if not forward_only and rows == 64:
                dy = _bf16_randn(device, (rows, width))
                _ = gemma4_rms_norm_backward(x, dy, w, 1e-6, needs_input_grad=True, needs_weight_grad=True)
                if width in (256, 512):
                    _ = gemma4_rms_norm_backward(x, dy, None, 1e-6, needs_input_grad=True, needs_weight_grad=False)
                del dy
            del x
        del w

    for m in (64, 2048):
        g = torch.randn((m, 2112), dtype=torch.bfloat16, device=device, requires_grad=not forward_only)
        u = torch.randn((m, 2112), dtype=torch.bfloat16, device=device, requires_grad=not forward_only)
        out = gemma4_gated_gelu(g, u)
        if not forward_only:
            out.backward(torch.randn_like(out))
        del g, u, out

    t_rope = 64
    pos = torch.arange(t_rope, dtype=torch.int64, device=device)
    for q_heads, k_heads, dim in ((16, 8, 256), (16, 2, 512)):
        cache = build_gemma4_rope_cache(head_dim=dim, max_position_embeddings=128, base=10000.0, dtype=torch.bfloat16, device=device)
        q3, k3 = _bf16_randn(device, (t_rope, q_heads, dim)), _bf16_randn(device, (t_rope, k_heads, dim))
        _ = gemma4_rope_cached_pair(q3, k3, pos, cache, inverse=False)
        _ = gemma4_rope_forward(q3, k3, pos, cache)
        if not forward_only:
            _ = gemma4_rope_cached_pair(q3, k3, pos, cache, inverse=True)
            _ = gemma4_rope_backward(q3, k3, pos, cache)

        cos, sin = _bf16_randn(device, (1, t_rope, dim)), _bf16_randn(device, (1, t_rope, dim))
        for n_heads in (q_heads, k_heads):
            x4 = _bf16_randn(device, (1, t_rope, n_heads, dim), requires_grad=not forward_only)
            y4 = gemma4_rope_direct(x4, cos, sin)
            if not forward_only:
                y4.backward(torch.randn_like(y4))
            del x4, y4
        del cache, q3, k3, cos, sin
    del pos

    return {"forward_only": forward_only}


def _precompile_gemma4_attention(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.gemma4.attention.bwd_sm100 import (
        _compile_bwd_kernels,
        _compile_bwd_varlen_kernels,
    )
    from invariant_kernel.kernels.gemma4.attention.fa4.decode_sm100 import (
        Sm100Decode,
        select_sm100_decode_plan,
        select_sm100_decode_q128_d_splits,
    )
    from invariant_kernel.kernels.gemma4.attention.fa4.runtime import (
        Attention,
        Config,
        run_varlen_contiguous_virtual,
    )

    dev_idx = int(device.index or 0)
    sm_count = int(torch.cuda.get_device_properties(device).multi_processor_count)
    compiled_keys: set[tuple[Any, ...]] = set()
    for batch in (1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256):
        for capacity in (512, 1024, 4096, 16384, 32768):
            splits = (capacity + 511) // 512
            plan = select_sm100_decode_plan(batch, capacity, splits, sm_count=sm_count)
            d_splits = select_sm100_decode_q128_d_splits(batch, splits, plan[4], plan[0], False, sm_count=sm_count)
            key = (plan[0], plan[1], plan[2], plan[3], plan[8], plan[9], d_splits)
            if key not in compiled_keys:
                compiled_keys.add(key)
                _ = Sm100Decode(batch, capacity, 512, True, False, device)

    cfg = Config(region_size=512, tile_n=32)
    for seqlen in (64, 256):
        _ = Attention(
            _bf16_randn(device, (1, seqlen, 16, 512)),
            _bf16_randn(device, (1, seqlen, 2, 512)),
            _bf16_randn(device, (1, seqlen, 2, 512)),
            config=cfg,
            route="virtual",
        ).run()

    pt = torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0)
    used = torch.tensor([128], dtype=torch.int32, device=device)
    _ = Attention(
        _bf16_randn(device, (1, 128, 16, 512)), _bf16_randn(device, (4, 32, 2, 512)), _bf16_randn(device, (4, 32, 2, 512)),
        page_table=pt, seqused_q=used, seqused_k=used, kv_capacity=128, config=cfg, route="virtual", validate_metadata=False,
    ).run()
    del pt, used

    cu_v = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
    out_v = torch.empty((128, 16, 512), dtype=torch.bfloat16, device=device)
    lse_v = torch.empty((128, 16), dtype=torch.float32, device=device)
    _ = run_varlen_contiguous_virtual(
        _bf16_randn(device, (128, 16, 512)),
        _bf16_randn(device, (128, 2, 512)),
        _bf16_randn(device, (128, 2, 512)),
        cu_v,
        cu_v,
        output=out_v,
        lse=lse_v,
        config=cfg,
    )
    del cu_v, out_v, lse_v

    if not forward_only:
        _compile_bwd_kernels(dev_idx)
        _compile_bwd_varlen_kernels(dev_idx)

    return {"decode_plans": len(compiled_keys), "forward_only": forward_only}


def _precompile_gemma4_swa(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.gemma4.swa.backward_cute import (
        gemma4_swa_backward_cute,
        gemma4_swa_backward_cute_varlen,
    )
    from invariant_kernel.kernels.gemma4.swa.decode_sm100 import (
        _get_cute_swa_decode_cluster_fn,
        _get_cute_swa_decode_fn,
        _get_cute_swa_persist_fn,
    )
    from invariant_kernel.kernels.gemma4.swa.fa4 import (
        gemma4_swa_fa4_contiguous_forward,
        gemma4_swa_fa4_paged_forward,
        gemma4_swa_fa4_varlen_forward,
    )

    from invariant_kernel.kernels.common.arch import sm_count

    _get_cute_swa_decode_fn(device, rw=64, rg=192, ev_k=True, ev_v=True)
    _get_cute_swa_decode_fn(device, rw=96, rg=192, ev_k=True, ev_v=False)
    _get_cute_swa_persist_fn(
        device, ks=2, ps=3, sv=4, rw=80, rg=160, ev_k=True, ev_v=True, grid_ctas=max(1, sm_count(device))
    )
    _get_cute_swa_decode_cluster_fn(device)

    q, k, v = _bf16_randn(device, (1, 16, 256, 256)), _bf16_randn(device, (1, 8, 256, 256)), _bf16_randn(device, (1, 8, 256, 256))
    o, lse = gemma4_swa_fa4_contiguous_forward(q, k, v)
    _ = gemma4_swa_fa4_paged_forward(
        _bf16_randn(device, (64, 16, 256)), _bf16_randn(device, (4, 16, 8, 256)), _bf16_randn(device, (4, 16, 8, 256)),
        query_start_loc=torch.tensor([0, 64], dtype=torch.int32, device=device),
        seq_lens=torch.tensor([64], dtype=torch.int32, device=device),
        block_table=torch.arange(4, dtype=torch.int32, device=device).unsqueeze(0),
        max_query_len=64,
    )
    cu_swa = torch.tensor([0, 64, 128], dtype=torch.int32, device=device)
    qv, kv, vv = (
        _bf16_randn(device, (128, 16, 256)),
        _bf16_randn(device, (128, 8, 256)),
        _bf16_randn(device, (128, 8, 256)),
    )
    ov, lsev = gemma4_swa_fa4_varlen_forward(qv, kv, vv, cu_seqlens=cu_swa, max_query_len=64)
    if not forward_only:
        _ = gemma4_swa_backward_cute(q, k, v, o, lse, torch.randn_like(o))
        qv_bhnd = qv.transpose(0, 1).unsqueeze(0).contiguous()
        kv_bhnd = kv.transpose(0, 1).unsqueeze(0).contiguous()
        vv_bhnd = vv.transpose(0, 1).unsqueeze(0).contiguous()
        ov_bhnd = ov.transpose(0, 1).unsqueeze(0).contiguous()
        lsev_bhn = lsev.transpose(0, 1).unsqueeze(0).contiguous()
        _ = gemma4_swa_backward_cute_varlen(
            qv_bhnd,
            kv_bhnd,
            vv_bhnd,
            ov_bhnd,
            lsev_bhn,
            torch.randn_like(ov_bhnd),
            cu_swa,
            cu_swa,
            max_seqlen_q=64,
            max_seqlen_k=64,
        )
        del qv_bhnd, kv_bhnd, vv_bhnd, ov_bhnd, lsev_bhn
    del q, k, v, o, lse, cu_swa, qv, kv, vv, ov, lsev
    return {"forward_only": forward_only}


def _precompile_gemma4_head(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.gemma4.head.log_softmax import gemma4_log_softmax
    from invariant_kernel.kernels.gemma4.head.selected import selected_backward, selected_forward

    vocab = 262144
    logits = _bf16_randn(device, (8, vocab))
    labels = torch.randint(0, vocab, (8,), dtype=torch.int64, device=device)
    temps = torch.ones((8,), dtype=torch.float32, device=device)
    _ = gemma4_log_softmax(logits)
    _, state = selected_forward(logits, labels, temps, need_state=not forward_only)
    if not forward_only:
        _ = selected_backward(logits, labels, temps, state, torch.ones((8,), dtype=torch.float32, device=device))
    del logits, labels, temps, state
    return {"vocab_size": vocab, "forward_only": forward_only}


# ---------------------------------------------------------------------------
# Qwen3.8 suites
# ---------------------------------------------------------------------------


def _call_with_supported_kwargs(
    fn: Callable[..., Any],
    *args: Any,
    **kwargs: Any,
) -> Any:
    """Invoke ``fn(*args, **filtered_kwargs)``, passing only kwargs accepted by ``fn``."""
    try:
        sig = inspect.signature(fn)
    except (TypeError, ValueError):
        return fn(*args)
    params = sig.parameters
    if any(p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()):
        return fn(*args, **kwargs)
    supported = {k: v for k, v in kwargs.items() if k in params}
    return fn(*args, **supported)


@dataclass(frozen=True)
class _Qwen4PrecompileProfile:
    """Model-specific precompile envelope wrapping ``Qwen4ModelSpec``."""

    slug: str
    spec: Any
    gdn_head_pairs: tuple[tuple[int, int], ...]
    gdn_decode_pairs: frozenset[tuple[int, int]]
    gdn_prefix_tp_shapes: tuple[tuple[int, int], ...]
    gdn_ple_strided_sid: bool
    gr_up_gate_nts: tuple[int, ...]
    qsa_geoms: tuple[tuple[int, int], ...]
    fp8_linear_shapes: tuple[tuple[int, int], ...]
    vision_tp: int
    moe_fwd_ms: tuple[int, ...] = ()
    moe_bwd_ms: tuple[int, ...] = ()
    q4_dg_shapes: tuple[tuple[int, int], ...] = ()


_QWEN4_PROFILE_CACHE: dict[str, _Qwen4PrecompileProfile] = {}


def _qwen4_profile(slug: str) -> _Qwen4PrecompileProfile:
    cached = _QWEN4_PROFILE_CACHE.get(slug)
    if cached is not None:
        return cached
    from invariant_kernel.kernels.qwen38.spec import QWEN4_SPECS_BY_SLUG

    spec = QWEN4_SPECS_BY_SLUG[slug]
    h = spec.hidden_size
    if slug == "qwen38":
        profile = _Qwen4PrecompileProfile(
            slug="qwen38",
            spec=spec,
            gdn_head_pairs=((4, 12), (spec.gdn_key_heads, spec.gdn_value_heads)),
            gdn_decode_pairs=frozenset({(4, 12)}),
            gdn_prefix_tp_shapes=((4, 12), (2, 6)),
            gdn_ple_strided_sid=True,
            gr_up_gate_nts=(2, 5, 10),
            qsa_geoms=((6, 1),),
            fp8_linear_shapes=((12288, h), (512, h), (640, h), (4224, h), (2688, h), (h, 1536), (h, 768)),
            vision_tp=4,
        )
    else:
        gdn_tp1 = (spec.gdn_key_heads, spec.gdn_value_heads)
        gdn_tp2 = (spec.gdn_key_heads // 2, spec.gdn_value_heads // 2)
        profile = _Qwen4PrecompileProfile(
            slug="qwen4_35b",
            spec=spec,
            gdn_head_pairs=(gdn_tp1, gdn_tp2),
            gdn_decode_pairs=frozenset({gdn_tp1, gdn_tp2}),
            gdn_prefix_tp_shapes=(gdn_tp1, gdn_tp2),
            gdn_ple_strided_sid=False,
            gr_up_gate_nts=(2, 4, 8),
            qsa_geoms=(
                (spec.qsa.num_query_heads, spec.qsa.num_kv_heads),
                (spec.qsa.num_query_heads // 2, spec.qsa.num_kv_heads // 2),
            ),
            fp8_linear_shapes=(
                (12288, h), (9856, h), (8192, h), (4096, h), (10240, h), (2048, h), (512, h), (h, 4096), (h, 512),
            ),
            vision_tp=2,
            moe_fwd_ms=(1, 64, 256, 512, 1024, 2048, 4096, 8192, 32768),
            moe_bwd_ms=(1024, 2048, 4096, 8192, 16384),
            q4_dg_shapes=(
                (12288, h), (8192, h), (4096, h), (64, h), (32, h), (9856, h), (640, h),
                (512, h), (256, h), (10240, h), (2048, h), (2048, 4096), (2048, 512), (spec.linear.vocab_size, h),
            ),
        )
    _QWEN4_PROFILE_CACHE[slug] = profile
    return profile


def _precompile_qwen38_linear(
    device: Any,
    *,
    forward_only: bool,
    profile: _Qwen4PrecompileProfile | None = None,
) -> dict[str, Any]:
    del forward_only
    import torch

    from invariant_kernel.kernels.common.linear.sm100_core import DEEPGEMM_SPEC_KEYS
    from invariant_kernel.kernels.qwen38.linear import _load_deep_gemm
    from invariant_kernel.kernels.qwen38.linear_sm100 import (
        QWEN38_N1_SM100_DISPATCH,
        QWEN38_VLLM_EXTRA_SM100_DISPATCH,
        _QWEN38_ATTN_CUSTOM_OVERRIDES,
        _QWEN38_CUSTOM_LEAN_SPECS,
        _QWEN38_CUSTOM_QUACK_SPECS,
        _get_head_rowmax_runner,
        _get_qwen38_custom_runner,
        _get_qwen38_n1_runner,
    )

    is_q4 = profile is not None and profile.slug == "qwen4_35b"
    if not is_q4:
        from invariant_kernel.kernels.common.dist_p2p import (
            _get_sm100_p2p_allreduce_runner,
            launch_tree_reduce,
        )
        from invariant_kernel.kernels.qwen38.linear_sm100 import (
            QWEN38_HEAD_SHAPE,
            QWEN38_HEAD_SM100_DISPATCH,
            QWEN38_MOE_SHARED_SM100_DISPATCH,
            QWEN38_PLE_VALUE_SHAPE,
            QWEN38_PLE_VALUE_SM100_DISPATCH,
            QWEN38_SM100_DISPATCH,
            QWEN38_TP4_HEAD_SHAPE,
            QWEN38_TP4_HEAD_SM100_DISPATCH,
        )
        from invariant_kernel.kernels.qwen38.o_projection_cute import qwen38_o_projection_cute_prepare

        all_tables = (
            list(QWEN38_SM100_DISPATCH.items())
            + list(QWEN38_MOE_SHARED_SM100_DISPATCH.items())
            + list(QWEN38_VLLM_EXTRA_SM100_DISPATCH.items())
            + [
                (QWEN38_HEAD_SHAPE, QWEN38_HEAD_SM100_DISPATCH),
                (QWEN38_PLE_VALUE_SHAPE, QWEN38_PLE_VALUE_SM100_DISPATCH),
                (QWEN38_TP4_HEAD_SHAPE, QWEN38_TP4_HEAD_SM100_DISPATCH),
            ]
        )
    else:
        assert profile is not None
        from invariant_kernel.kernels.qwen38.linear_sm100 import (
            QWEN4_35B_HEAD_SHAPE,
            QWEN4_35B_HEAD_SM100_DISPATCH,
            QWEN4_35B_MOE_SHARED_SM100_DISPATCH,
            QWEN4_35B_SM100_DISPATCH,
        )

        h = profile.spec.hidden_size
        q4_k_values = {h, 4096, 512, 8192, 256}
        all_tables = [
            (shape, sched)
            for table in (QWEN4_35B_SM100_DISPATCH, QWEN4_35B_MOE_SHARED_SM100_DISPATCH)
            for shape, sched in table.items()
        ]
        all_tables.extend(
            (shape, sched)
            for shape, sched in QWEN38_VLLM_EXTRA_SM100_DISPATCH.items()
            if shape[1] in q4_k_values
        )
        all_tables.append((QWEN4_35B_HEAD_SHAPE, QWEN4_35B_HEAD_SM100_DISPATCH))

    extra_custom = [
        spec
        for ranges in _QWEN38_ATTN_CUSTOM_OVERRIDES.values()
        for _lo, _hi, spec in ranges
    ]
    unique_specs, custom_specs, dg_shapes = _warm_linear_dispatch_tables(
        device,
        all_tables,
        _load_deep_gemm,
        deepgemm_keys=DEEPGEMM_SPEC_KEYS,
        custom_spec_sets=(_QWEN38_CUSTOM_LEAN_SPECS, _QWEN38_CUSTOM_QUACK_SPECS),
        custom_runner_fn=_get_qwen38_custom_runner,
        extra_custom_specs=extra_custom,
    )

    seen_dg = set(dg_shapes)
    if is_q4:
        assert profile is not None
        from invariant_kernel.kernels.common.arch import is_sm103

        if is_sm103(device):
            from invariant_kernel.kernels.common.linear.sm100_core import (
                _get_runner,
                _select_deep_gemm_fallback_spec,
                _sm103_deep_gemm_fallback_probe_ms,
            )

            seen_fb: set[str] = set()
            for n, k in profile.q4_dg_shapes:
                if (n, k) in seen_dg:
                    continue
                for pm in _sm103_deep_gemm_fallback_probe_ms(n):
                    fb = _select_deep_gemm_fallback_spec(pm, n)
                    if fb not in seen_fb:
                        seen_fb.add(fb)
                        _get_runner(fb, _load_deep_gemm)
                seen_dg.add((n, k))
        else:
            dg = _load_deep_gemm()
            for n, k in profile.q4_dg_shapes:
                if (n, k) in seen_dg:
                    continue
                x = _bf16_randn(device, (64, k))
                w = _bf16_randn(device, (n, k))
                out = torch.empty((64, n), dtype=torch.bfloat16, device=device)
                dg.bf16_gemm_nt(x, w, out, compiled_dims="nk")
                del x, w, out
                seen_dg.add((n, k))

    h_n1 = profile.spec.hidden_size if (is_q4 and profile is not None) else 2560
    n1_key = (1, h_n1) if (is_q4 and (1, h_n1) in QWEN38_N1_SM100_DISPATCH) else (1, 2560)
    n1_specs = [spec for _m_max, spec in QWEN38_N1_SM100_DISPATCH[n1_key]]
    for spec in n1_specs:
        _get_qwen38_n1_runner(spec)
    _get_head_rowmax_runner()

    if is_q4:
        assert profile is not None
        return {
            "hidden_size": profile.spec.hidden_size,
            "lean_quack_specs": len(unique_specs),
            "custom_specs": len(custom_specs),
            "n1_specs": len(n1_specs),
            "deep_gemm_nk_shapes": len(seen_dg),
        }

    qwen38_o_projection_cute_prepare()
    p2p_ar_world_sizes, p2p_ar_protocols = (4, 8), (0, 1, 2, 3)
    p2p_ar_modes = ((False, False), (True, False), (False, True))
    p2p_ar_variants = 0
    for ws in p2p_ar_world_sizes:
        for rank in range(ws):
            for protocol in p2p_ar_protocols:
                num_threads = 1024 if protocol == 3 else 512
                for has_residual, has_pre_addend in p2p_ar_modes:
                    _get_sm100_p2p_allreduce_runner(
                        ws,
                        rank,
                        num_threads=num_threads,
                        protocol=protocol,
                        has_residual=has_residual,
                        has_pre_addend=has_pre_addend,
                    )
                    p2p_ar_variants += 1
        reduced = torch.empty((64, 2560), dtype=torch.bfloat16, device=device)
        launch_tree_reduce(_bf16_randn(device, (ws, 64, 2560)), reduced)
        del reduced

    return {
        "lean_quack_specs": len(unique_specs),
        "custom_specs": len(custom_specs),
        "n1_specs": len(n1_specs),
        "deep_gemm_nk_shapes": len(dg_shapes),
        "p2p_allreduce_world_sizes": list(p2p_ar_world_sizes),
        "p2p_allreduce_protocols": list(p2p_ar_protocols),
        "p2p_allreduce_variants": p2p_ar_variants,
    }


def _precompile_qwen38_moe(
    device: Any,
    *,
    forward_only: bool,
    profile: _Qwen4PrecompileProfile | None = None,
) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.moe.sm100_swiglu import (
        _patch_quack_sm100,
        sm100_cast_expert_weights_bf16,
        sm100_swiglu_moe_combine_slots,
        sm100_swiglu_moe_forward,
        sm100_swiglu_moe_forward_routed,
        sm100_swiglu_moe_forward_with_state,
    )
    from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
        sm100_swiglu_moe_backward,
        sm100_swiglu_moe_backward_from_state,
    )

    _patch_quack_sm100()
    is_q4 = profile is not None and profile.slug == "qwen4_35b"
    routing_variants = ((False, False), (True, False), (False, True), (True, True))

    if not is_q4:
        from invariant_kernel.kernels.common.moe.ep_all2all import (
            _get_sm100_ep_remote_leaf_reduce_k10_runner,
        )
        from invariant_kernel.kernels.common.moe.sm100_routing import _get_qwen38_compiled
        from invariant_kernel.kernels.qwen38.moe_complete import qwen38_moe_linear, qwen38_route

        for has_exp, has_pad in routing_variants:
            _get_qwen38_compiled(has_exp, has_pad)
        for lpr in (1, 2):
            _get_sm100_ep_remote_leaf_reduce_k10_runner(lpr)
        full_e, local_e, h, inter, top_k = 512, 128, 2560, 640, 10
        ep8_local_e = 64
        ep_tree_leaves_all = (0, 4, 8)
    else:
        assert profile is not None
        from invariant_kernel.kernels.common.moe.pointwise import bf16_silu_mul
        from invariant_kernel.kernels.common.moe.sm100_routing import (
            _get_qwen35_compiled,
            sm100_ordered_topk_into,
        )

        for has_exp, has_pad in routing_variants:
            _get_qwen35_compiled(has_exp, has_pad)
        full_e = profile.spec.moe.num_experts
        local_e, ep8_local_e = full_e // 4, full_e // 8
        h, inter, top_k = profile.spec.hidden_size, profile.spec.moe.intermediate_size, profile.spec.moe.top_k
        ep_tree_leaves_all = (0,)
        logits = _bf16_randn(device, (64, full_e))
        route_w = torch.empty((64, top_k), dtype=torch.float32, device=device)
        route_ids = torch.empty((64, top_k), dtype=torch.int32, device=device)
        sm100_ordered_topk_into(logits, route_w, route_ids, E=full_e, K=top_k)
        del logits, route_w, route_ids

    w13_full = _bf16_randn(device, (full_e, 2 * inter, h), scale=0.02)
    w2_full = _bf16_randn(device, (full_e, h, inter), scale=0.02)
    w13_local, w2_local = w13_full[:local_e], w2_full[:local_e]
    w13_ep8, w2_ep8 = w13_full[:ep8_local_e], w2_full[:ep8_local_e]

    if not is_q4:
        rw = _bf16_randn(device, (full_e, h), scale=0.02)
        _ = qwen38_route(_bf16_randn(device, (64, h), scale=0.02), rw)
        for n_sh, k_sh in ((1, h), (80, h), (160, h), (320, h), (640, h), (h, 80), (h, 160), (h, 320), (h, 640)):
            _ = qwen38_moe_linear(_bf16_randn(device, (64, k_sh)), _bf16_randn(device, (n_sh, k_sh)))
        del rw
    else:
        gate64, up64 = _bf16_randn(device, (64, inter)), _bf16_randn(device, (64, inter))
        _ = bf16_silu_mul(gate64, up64)
        del gate64, up64
    _ = sm100_cast_expert_weights_bf16(w13_full[:4].float().contiguous(), w2_full[:4].float().contiguous())

    def _shared_opt_pairs(leaves: int, m: int) -> list[torch.Tensor | None]:
        return [None] if leaves == 0 else [None, _bf16_randn(device, (leaves, m, h), scale=0.02)]

    if not is_q4:
        fwd_plan = (
            (ep8_local_e, w13_ep8, w2_ep8, (16, 64, 128, 256, 2048, 4096, 8192), {64, 256, 2048, 8192}),
            (local_e, w13_local, w2_local, (16, 64, 384, 768, 2048, 4096, 6144, 8192), {64, 384, 6144, 8192}),
            (full_e, w13_full, w2_full, (64, 256, 2048, 4096, 8192), {64, 256, 4096, 8192}),
        )
        for n_exp, w13_e, w2_e, ms, tree_ms in fwd_plan:
            for m in ms:
                x = _bf16_randn(device, (m, h), scale=0.02)
                ids, weights = _make_moe_routes(device, m, n_exp, top_k)
                leaf_list = ep_tree_leaves_all if m in tree_ms else (0,)
                for leaves in leaf_list:
                    for sh in _shared_opt_pairs(leaves, m):
                        _ = sm100_swiglu_moe_forward(x, w13_e, w2_e, weights, ids, expert_offset=0, ep_tree_leaves=leaves, shared_leaves=sh)
                        del sh
                del x, ids, weights
    else:
        assert profile is not None
        for m in profile.moe_fwd_ms:
            x = _bf16_randn(device, (m, h), scale=0.02)
            ids, weights = _make_moe_routes(device, m, full_e, top_k)
            _ = sm100_swiglu_moe_forward(x, w13_full, w2_full, weights, ids, ep_tree_leaves=0)
            del x, ids, weights

    def _warm_routed_slices(slices: tuple[tuple[int, Any, Any, int], ...]) -> None:
        for n_exp, w13_e, w2_e, cut_m in slices:
            for n_recv in (512, cut_m):
                ids_r, _ = _make_moe_routes(device, n_recv, n_exp, 1)
                _ = sm100_swiglu_moe_forward_routed(_bf16_randn(device, (n_recv, h), scale=0.02), w13_e, w2_e, ids_r, mask_invalid=False)
                del ids_r

    combine_calls = 0
    if not is_q4:
        for m_comb, run_inv, run_direct in ((64, False, True), (256, True, True), (1536, False, True), (8192, True, False)):
            routed_flat = _bf16_randn(device, (m_comb * top_k, h), scale=0.02)
            routed_3d = routed_flat.view(m_comb, top_k, h)
            inv_vec = torch.arange(m_comb * top_k, dtype=torch.int32, device=device) if run_inv else None
            out_comb = torch.empty((m_comb, h), dtype=torch.bfloat16, device=device)
            for n_exp in (ep8_local_e, local_e, full_e):
                ids_c, w_f32 = _make_moe_routes(device, m_comb, n_exp, top_k)
                w_variants = (w_f32, w_f32.to(torch.bfloat16))
                for leaves in ep_tree_leaves_all:
                    if (run_direct and m_comb == 1536 and leaves > 0) or (run_inv and m_comb == 8192 and leaves == 0):
                        continue
                    for sh in _shared_opt_pairs(leaves, m_comb):
                        for w_c in w_variants:
                            if run_inv and inv_vec is not None:
                                _ = sm100_swiglu_moe_combine_slots(
                                    routed_flat, w_c, ids_c, n_exp, expert_offset=0,
                                    inverse=inv_vec, out=out_comb, ep_tree_leaves=leaves, shared_leaves=sh,
                                )
                                combine_calls += 1
                            if run_direct:
                                for used_pdl in (False, True):
                                    _ = sm100_swiglu_moe_combine_slots(
                                        routed_3d, w_c, ids_c, n_exp, expert_offset=0,
                                        out=out_comb, used_pdl=used_pdl, ep_tree_leaves=leaves, shared_leaves=sh,
                                    )
                                    combine_calls += 1
                        del sh
                del ids_c, w_f32, w_variants
            del routed_flat, routed_3d, inv_vec, out_comb
        _warm_routed_slices(((ep8_local_e, w13_ep8, w2_ep8, 4096), (local_e, w13_local, w2_local, 8192)))
    else:
        _warm_routed_slices(((local_e, w13_local, w2_local, 4096), (ep8_local_e, w13_ep8, w2_ep8, 4096)))
        for m_comb in (64, 256):
            routed_flat = _bf16_randn(device, (m_comb * top_k, h), scale=0.02)
            routed_3d = routed_flat.view(m_comb, top_k, h)
            inv_vec = torch.arange(m_comb * top_k, dtype=torch.int32, device=device)
            out_comb = torch.empty((m_comb, h), dtype=torch.bfloat16, device=device)
            ids_c, w_f32 = _make_moe_routes(device, m_comb, full_e, top_k)
            for w_c in (w_f32, w_f32.to(torch.bfloat16)):
                _ = sm100_swiglu_moe_combine_slots(routed_flat, w_c, ids_c, full_e, expert_offset=0, inverse=inv_vec, out=out_comb, ep_tree_leaves=0)
                _ = sm100_swiglu_moe_combine_slots(routed_3d, w_c, ids_c, full_e, expert_offset=0, out=out_comb, ep_tree_leaves=0)
            del routed_flat, routed_3d, inv_vec, out_comb, ids_c, w_f32

    bwd_ms_q4: tuple[int, ...] = ()
    if not forward_only:
        if not is_q4:
            bwd_plan = (
                (ep8_local_e, w13_ep8, w2_ep8, (512, 2048, 4096, 8256)),
                (local_e, w13_local, w2_local, (512, 2048, 4096, 8256)),
                (full_e, w13_full, w2_full, (2048, 4096, 8192, 12352)),
            )
            ep_bwd_slices = ((ep8_local_e, w13_ep8, w2_ep8), (local_e, w13_local, w2_local))
            ep_bwd_recvs = (512, 2048, 4096, 8192)
        else:
            assert profile is not None
            bwd_ms_q4 = profile.moe_bwd_ms
            bwd_plan = ((full_e, w13_full, w2_full, bwd_ms_q4),)
            ep_bwd_slices = ((local_e, w13_local, w2_local), (ep8_local_e, w13_ep8, w2_ep8))
            ep_bwd_recvs = (512, 2048, 4096)

        for n_exp, w13_e, w2_e, bwd_ms in bwd_plan:
            for m in bwd_ms:
                x, dy = _bf16_randn(device, (m, h), scale=0.02), _bf16_randn(device, (m, h), scale=0.02)
                ids_e, w_f32 = _make_moe_routes(device, m, n_exp, top_k)
                w_bf16 = w_f32.to(torch.bfloat16)
                if not is_q4 and m == 2048:
                    for leaves in ep_tree_leaves_all:
                        for sh in _shared_opt_pairs(leaves, m):
                            for w_arg in (w_f32, w_bf16):
                                _, st_tmp = sm100_swiglu_moe_forward_with_state(
                                    x, w13_e, w2_e, w_arg, ids_e, expert_offset=0, ep_tree_leaves=leaves, shared_leaves=sh,
                                )
                                del st_tmp
                            del sh
                fws_kw = {"ep_tree_leaves": 0} if is_q4 else {"expert_offset": 0, "ep_tree_leaves": 0}
                _, state = sm100_swiglu_moe_forward_with_state(x, w13_e, w2_e, w_bf16, ids_e, **fws_kw)
                _warm_swiglu_bwd_needs(state, dy, sm100_swiglu_moe_backward_from_state, include_partial_needs=(m == 2048))
                del x, dy, ids_e, w_f32, w_bf16, state

        for n_exp, w13_e, w2_e in ep_bwd_slices:
            for n_recv in ep_bwd_recvs:
                ids_r, w_r = _make_moe_routes(device, n_recv, n_exp, 1)
                _ = sm100_swiglu_moe_backward(
                    _bf16_randn(device, (n_recv, h), scale=0.02), w13_e, w2_e, w_r,
                    _bf16_randn(device, (n_recv, h), scale=0.02), ids_r,
                    needs=(True, True, True, True), dw13_dtype=torch.bfloat16, dw2_dtype=torch.bfloat16,
                )
                del ids_r, w_r

    if is_q4:
        assert profile is not None
        optional_components: dict[str, Any] = {}

        def _warm_qwen4_moe_wrapper() -> str:
            from invariant_kernel.kernels.qwen38.moe_complete import qwen38_moe_linear, qwen38_route

            rw_q4 = _bf16_randn(device, (full_e, h), scale=0.02)
            _ = qwen38_route(_bf16_randn(device, (64, h), scale=0.02), rw_q4)
            for n_sh, k_sh in ((1, h), (inter, h), (h, inter)):
                _ = qwen38_moe_linear(_bf16_randn(device, (64, k_sh)), _bf16_randn(device, (n_sh, k_sh)))
            del rw_q4
            return "warmed"

        _run_optional_component(optional_components, "qwen4_moe_wrapper", device, _warm_qwen4_moe_wrapper)
        del w13_full, w2_full, w13_local, w2_local, w13_ep8, w2_ep8
        return {
            "full_e": full_e,
            "ep4_local_e": local_e,
            "ep8_local_e": ep8_local_e,
            "hidden_size": h,
            "inter": inter,
            "top_k": top_k,
            "forward_m_buckets": list(profile.moe_fwd_ms),
            "backward_m_buckets": list(bwd_ms_q4),
            "optional_components": optional_components,
            "forward_only": forward_only,
        }

    del w13_full, w2_full, w13_local, w2_local, w13_ep8, w2_ep8
    return {
        "ep8_local_e": ep8_local_e,
        "local_e": local_e,
        "full_e": full_e,
        "inter": inter,
        "top_k": top_k,
        "ep_tree_leaves": list(ep_tree_leaves_all),
        "combine_slots_calls": combine_calls,
        "forward_only": forward_only,
    }


def _precompile_qwen38_fp8(
    device: Any,
    *,
    forward_only: bool,
    profile: _Qwen4PrecompileProfile | None = None,
) -> dict[str, Any]:
    from invariant_kernel.kernels.common.fp8.linear import (
        sm100_fp8_linear_cute_prepare,
        sm100_fp8_linear_forward,
    )
    from invariant_kernel.kernels.common.fp8.moe import (
        _get_prep_a1_runner,
        _get_swiglu_quant_fc1_runner,
        _get_swiglu_quant_runner,
        sm100_fp8_swiglu_moe_forward,
        sm100_fp8_swiglu_moe_forward_routed,
    )
    from invariant_kernel.kernels.common.fp8.quant import (
        _get_sm100_act_quant_packed_runner,
        _get_sm100_weight_quant_runner,
        fp8_quantize_weight_128x128,
    )
    from invariant_kernel.kernels.common.fp8.small_m_cute import (
        sm100_fp8_small_m_cute_prepare,
    )

    p = profile or _qwen4_profile("qwen38")
    is_q4 = p.slug == "qwen4_35b"
    if forward_only:
        sm100_fp8_linear_cute_prepare(device, forward_only=True)
    else:
        sm100_fp8_linear_cute_prepare(device)
    sm100_fp8_small_m_cute_prepare(device)
    if not is_q4:
        from invariant_kernel.kernels.common.moe.ep_all2all import (
            _get_sm100_ep_remote_leaf_reduce_k10_runner,
            _get_sm100_fp8_ep_gather_prequant_a1_runner,
            _get_sm100_fp8_ep_quant_pack_local_runner,
            _get_sm100_fp8_ep_quant_scatter_a1_runner,
            _get_sm100_fp8_ep_swiglu_quant_runner,
        )

        _get_sm100_fp8_ep_swiglu_quant_runner()
        _get_sm100_fp8_ep_quant_scatter_a1_runner()
        _get_sm100_fp8_ep_quant_pack_local_runner()
        _get_sm100_fp8_ep_gather_prequant_a1_runner()
        for lpr in (1, 2):
            _get_sm100_ep_remote_leaf_reduce_k10_runner(lpr)
    _get_sm100_act_quant_packed_runner()
    for in_f32 in ((False,) if forward_only else (False, True)):
        _get_sm100_weight_quant_runner(in_f32)
    _get_sm100_weight_quant_runner(False, use_256ld=True)
    for use_prequant in (False, True):
        for sort_mode in (0, 1, 2):
            _get_prep_a1_runner(use_prequant=use_prequant, sort_mode=sort_mode)
    _get_swiglu_quant_runner()
    if not forward_only:
        _get_swiglu_quant_fc1_runner()

    if not is_q4:
        from invariant_kernel.kernels.common.fp8.moe import _get_combine_k10_runner

        _get_combine_k10_runner()
    else:
        from invariant_kernel.kernels.common.fp8.moe import _get_combine_k8_runner

        _get_combine_k8_runner()

    spec = p.spec
    h, inter, top_k, full_e = spec.hidden_size, spec.moe.intermediate_size, spec.moe.top_k, spec.moe.num_experts
    linear_shapes = p.fp8_linear_shapes
    expert_counts = (full_e // 8, full_e // 4, full_e)
    local_routed = (full_e // 8, full_e // 4)
    ep_leaves = spec.moe.default_ep_tree_leaves

    from invariant_kernel.kernels.common.arch import is_sm103

    fp8_warm_ms = (64, 384, 1088) if is_sm103(device) else (64, 384)
    for m_warm in fp8_warm_ms:
        x_warm = _bf16_randn(device, (m_warm, h), scale=0.02)
        for n_out, k_in in linear_shapes:
            w = _bf16_randn(device, (n_out, k_in), scale=0.02)
            w_q, w_s = fp8_quantize_weight_128x128(w, use_ue8m0=True)
            xk = x_warm if k_in == h else _bf16_randn(device, (m_warm, k_in), scale=0.02)
            _ = sm100_fp8_linear_forward(xk, w_q, w_s, use_ue8m0=True)
            del w, w_q, w_s
            if k_in != h:
                del xk
        del x_warm

    moe_ms = (64, 512, 2048)
    for n_exp in expert_counts:
        w13 = _bf16_randn(device, (n_exp, 2 * inter, h), scale=0.02)
        w2 = _bf16_randn(device, (n_exp, h, inter), scale=0.02)
        w13_q, w13_s = fp8_quantize_weight_128x128(w13, use_ue8m0=True)
        w2_q, w2_s = fp8_quantize_weight_128x128(w2, use_ue8m0=True)
        del w13, w2
        for m in moe_ms:
            x = _bf16_randn(device, (m, h), scale=0.02)
            ids, weights = _make_moe_routes(device, m, n_exp, top_k)
            extra_kw = {"ep_tree_leaves": ep_leaves} if (ep_leaves > 0 and n_exp == full_e) else {}
            _ = sm100_fp8_swiglu_moe_forward(
                x, w13_q, w13_s, w2_q, w2_s, weights, ids, use_ue8m0=True, **extra_kw
            )
            del x, ids, weights
        if n_exp in local_routed:
            for n_recv in (512, 2048):
                x_r = _bf16_randn(device, (n_recv, h), scale=0.02)
                ids_r, _ = _make_moe_routes(device, n_recv, n_exp, 1)
                _ = sm100_fp8_swiglu_moe_forward_routed(
                    x_r, w13_q, w13_s, w2_q, w2_s, ids_r, use_ue8m0=True, mask_invalid=False
                )
                del x_r, ids_r
        del w13_q, w13_s, w2_q, w2_s

    optional_components: dict[str, Any] = {}
    if not is_q4:
        def _warm_o_proj() -> str:
            from invariant_kernel.kernels.common.fp8.tp_tree_cute import sm100_fp8_tp_tree_cute_prepare
            from invariant_kernel.kernels.qwen38.linear_fp8 import qwen38_fp8_fsdp_o_projection

            sm100_fp8_tp_tree_cute_prepare(
                device, tp_sizes=(4, 8), include_f32_weight=(not forward_only)
            )
            xo = _bf16_randn(device, (64, 6144), scale=0.02)
            wo = _bf16_randn(device, (h, 6144), scale=0.02)
            _ = qwen38_fp8_fsdp_o_projection(xo, wo, tp_size=4, use_ue8m0=True)
            del xo, wo
            return "warmed"

        _run_optional_component(optional_components, "o_projection_fp8", device, _warm_o_proj)

    def _warm_complete_moe() -> str:
        from invariant_kernel.kernels.qwen38.moe_fp8 import qwen38_fp8_complete_moe_forward

        xc = _bf16_randn(device, (64, h), scale=0.02)
        rw = _bf16_randn(device, (full_e, h), scale=0.02)
        w13c = _bf16_randn(device, (full_e, 2 * inter, h), scale=0.02)
        w2c = _bf16_randn(device, (full_e, h, inter), scale=0.02)
        sg = _bf16_randn(device, (inter, h), scale=0.02)
        su = _bf16_randn(device, (inter, h), scale=0.02)
        sd = _bf16_randn(device, (h, inter), scale=0.02)
        ss = _bf16_randn(device, (1, h), scale=0.02)
        _ = qwen38_fp8_complete_moe_forward(
            xc, rw, w13c, w2c, sg, su, sd, ss, max_tokens=2048, ep_tree_leaves=ep_leaves, use_ue8m0=True
        )
        del xc, rw, w13c, w2c, sg, su, sd, ss
        return "warmed"

    _run_optional_component(optional_components, "complete_moe_fp8", device, _warm_complete_moe)
    return {
        "linear_shapes": [list(s) for s in linear_shapes],
        "moe_expert_counts": list(expert_counts),
        "moe_m_buckets": list(moe_ms),
        "optional_components": optional_components,
        "forward_only": forward_only,
    }


def _precompile_qwen38_gdn(
    device: Any,
    *,
    forward_only: bool,
    profile: _Qwen4PrecompileProfile | None = None,
) -> dict[str, Any]:
    from types import SimpleNamespace
    import torch

    from invariant_kernel.kernels.gdn.cute_decode_fused import maybe_cute_decode_fused
    from invariant_kernel.kernels.gdn.cute_prefill import (
        cute_prefill_bf16_single_seq,
        cute_prefill_bf16_state,
    )
    from invariant_kernel.kernels.gdn.cute_recurrent import maybe_cute_recurrent
    from invariant_kernel.kernels.gdn.fused_split import fused_split_qkvab
    from invariant_kernel.kernels.gdn.ops import gdn_l2norm, gdn_native_chunk_synced
    from invariant_kernel.kernels.gdn.sm100_backward import (
        sm100_gdn_chunk_vjp,
        sm100_gdn_native_core_vjp,
    )
    from invariant_kernel.kernels.qwen38.ple_prefix import qwen38_ple_write_prefix_conv_state

    p = profile or _qwen4_profile("qwen38")
    spec = p.spec
    is_q4 = p.slug == "qwen4_35b"
    kd, chunk_size, t_fwd, ple_w = spec.gdn_head_dim, 64, 128, 9
    head_pairs, decode_pairs = p.gdn_head_pairs, p.gdn_decode_pairs
    bwd_pair = (spec.gdn_key_heads, spec.gdn_value_heads)
    conv_d = (2 * spec.gdn_key_heads + spec.gdn_value_heads) * kd
    ple_c, h_val = spec.gr.hyper_hidden_size, spec.hidden_size
    tp_prefix_shapes, strided_sid = p.gdn_prefix_tp_shapes, p.gdn_ple_strided_sid

    cu = torch.tensor([0, 64, t_fwd], dtype=torch.int32, device=device)
    for h, hv in head_pairs:
        a_log = torch.zeros((hv,), dtype=torch.float32, device=device)
        dt_bias = torch.zeros((hv,), dtype=torch.bfloat16, device=device)
        q, k, v = _bf16_randn(device, (1, t_fwd, h, kd)), _bf16_randn(device, (1, t_fwd, h, kd)), _bf16_randn(device, (1, t_fwd, hv, kd))
        a, b = _bf16_randn(device, (t_fwd, hv)), _bf16_randn(device, (t_fwd, hv))
        _ = gdn_l2norm(q)
        _ = fused_split_qkvab(_bf16_randn(device, (t_fwd, 2 * h * kd + hv * kd)), h * kd, hv * kd, a, b)
        _ = gdn_native_chunk_synced(q, k, v, a, b, a_log, dt_bias, cu_seqlens=cu)

        if (h, hv) in decode_pairs:
            n_slots = 4
            ssm = torch.zeros((n_slots, hv, kd, kd), dtype=torch.float32, device=device)
            entry = torch.zeros_like(ssm)
            h_snap = torch.zeros((2, hv, kd, kd), dtype=torch.bfloat16, device=device)
            _ = cute_prefill_bf16_state(q, k, v, a, b, a_log, dt_bias, h_snap, cu)
            _ = cute_prefill_bf16_single_seq(
                q[:, :64], k[:, :64], v[:, :64], a[:64], b[:64], a_log, dt_bias,
                h_state=h_snap[:1], final_state=torch.zeros((1, hv, kd, kd), dtype=torch.float32, device=device),
                ssm_state=ssm, entry_state=entry,
                pos=torch.zeros((n_slots,), dtype=torch.int64, device=device),
                row=torch.tensor([0], dtype=torch.int64, device=device),
                pos_new=torch.tensor([16], dtype=torch.int64, device=device),
            )
            _ = maybe_cute_recurrent(q, k, v, a, b, a_log, dt_bias, ssm_state=ssm, state_indices=torch.tensor([0, 1], dtype=torch.int32, device=device), cu_seqlens=cu)
            _warm_gdn_decode_steps(
                device, h, hv, kd, chunk_size, a_log, dt_bias, ssm,
                n_slots=n_slots, maybe_recurrent=maybe_cute_recurrent, maybe_decode_fused=maybe_cute_decode_fused,
            )
            _warm_causal_wy_gdn_sm100(device, h, hv, include_decode=True, dt_bias_bf16_flags=(True, False))
            del ssm, entry, h_snap
        else:
            _warm_causal_wy_gdn_sm100(device, h, hv, include_decode=False, dt_bias_bf16_flags=(True, False))
        if (h, hv) == bwd_pair and not forward_only:
            _warm_gdn_backward_lengths(device, h, hv, kd, chunk_size, a_log, dt_bias, sm100_gdn_native_core_vjp, sm100_gdn_chunk_vjp)
        del a_log, dt_bias, q, k, v, a, b

    conv1d_sm100 = _warm_sm100_causal_conv1d(device, conv_d, forward_only=forward_only)
    del cu

    is_cuda = getattr(device, "type", None) == "cuda"
    ple_x = _bf16_randn(device, (65, ple_c))
    ple_pages = torch.tensor([0], dtype=torch.int32, device=device)
    for ple_cs in (
        torch.zeros((2, ple_w, ple_c), dtype=torch.bfloat16, device=device).transpose(-1, -2),
        torch.zeros((2, ple_c, ple_w), dtype=torch.bfloat16, device=device),
    ):
        ple_prev = ple_cs[:1].clone()
        qwen38_ple_write_prefix_conv_state(ple_x, ple_cs, ple_pages, [0], [65], [0], ple_w)
        qwen38_ple_write_prefix_conv_state(ple_x, ple_cs, ple_pages, [60], [65], [0], ple_w, previous=ple_prev)
        del ple_prev
    del ple_x, ple_pages

    optional_components: dict[str, Any] = {}

    def _warm_gdn_prefix_copy() -> list[list[int]]:
        from invariant_kernel.kernels.gdn.prefix_copy import PrivatePrefixCopies

        warmed_tp: list[list[int]] = []
        rows = torch.zeros((1, 1), dtype=torch.int64, device=device)
        pages = torch.zeros((1, 1), dtype=torch.int64, device=device)
        for h_tp, hv_tp in tp_prefix_shapes:
            conv_c = (2 * h_tp + hv_tp) * kd
            state = SimpleNamespace(
                entry_state=torch.zeros((2, hv_tp, kd, kd), dtype=torch.float32, device=device),
                ssm_state=torch.zeros((2, hv_tp, kd, kd), dtype=torch.float32, device=device),
                conv_state=torch.zeros((2, conv_c, 3), dtype=torch.bfloat16, device=device),
                _prefix_cache_entry=torch.zeros((2, hv_tp, kd, kd), dtype=torch.float32, device=device),
                _prefix_cache_running=torch.zeros((2, hv_tp, kd, kd), dtype=torch.float32, device=device),
                _prefix_cache_conv=torch.zeros((2, conv_c, 3), dtype=torch.bfloat16, device=device),
            )
            PrivatePrefixCopies([state]).publish(rows, pages)
            del state
            warmed_tp.append([h_tp, hv_tp, conv_c])
        del rows, pages
        return warmed_tp

    def _warm_vllm_ple_ops() -> dict[str, Any]:
        from vllm.models.qwen4_exp.common.ops.ple import ple_conv, ple_gate, ple_ngram_ids

        qsl = torch.tensor([0, 4, 8], dtype=torch.int32, device=device)
        ngram_ctx = torch.zeros((2, 2), dtype=torch.int64, device=device)
        multipliers = torch.tensor([1, 3, 5], dtype=torch.int64, device=device)
        vocab_sizes = torch.full((16,), 1024, dtype=torch.int64, device=device)
        head_offsets = torch.arange(16, dtype=torch.int64, device=device) * 1024
        for id_dtype in (torch.int32, torch.int64):
            inp_ids = torch.zeros((8,), dtype=id_dtype, device=device)
            _ = ple_ngram_ids(
                inp_ids, qsl, ngram_ctx, multipliers, vocab_sizes, head_offsets,
                eos_token_id=248044, heads_per_ngram=8,
            )
            del inp_ids
        del ngram_ctx, multipliers, vocab_sizes, head_offsets

        key, val, hid = _bf16_randn(device, (8, ple_c)), _bf16_randn(device, (8, h_val)), _bf16_randn(device, (8, ple_c))
        nw = torch.ones((ple_c,), dtype=torch.bfloat16, device=device)
        _ = ple_gate(key, val, hid, nw, nw, nw, 1e-6)
        del key, val, hid, nw

        c_in, c_res, c_outer = _bf16_randn(device, (8, ple_c)), _bf16_randn(device, (8, ple_c)), _bf16_randn(device, (8, ple_c))
        c_w = _bf16_randn(device, (ple_c, 4))
        sid_d = torch.arange(8, dtype=torch.int32, device=device)
        sid_p_contig = torch.tensor([0, 1], dtype=torch.int32, device=device)
        sid_p_list = [sid_p_contig]
        if strided_sid:
            sid_p_list.append(torch.tensor([[0, 2], [1, 3]], dtype=torch.int32, device=device)[:, 0])
        hi_d = torch.ones((8,), dtype=torch.bool, device=device)
        hi_p = torch.tensor([False, True], dtype=torch.bool, device=device)
        for c_state in (
            torch.zeros((8, ple_w, ple_c), dtype=torch.bfloat16, device=device).transpose(-1, -2),
            torch.zeros((8, ple_c, ple_w), dtype=torch.bfloat16, device=device),
        ):
            for outer_arg in (None, c_outer):
                ple_conv(c_in, c_res, c_state, c_w, sid_d, outer_arg, mode="decode", dilation=3, has_initial_states=None)
                ple_conv(c_in, c_res, c_state, c_w, sid_d, outer_arg, mode="decode", dilation=3, has_initial_states=hi_d)
                for sid_p in sid_p_list:
                    ple_conv(c_in, c_res, c_state, c_w, sid_p, outer_arg, mode="prefill", dilation=3, query_start_loc=qsl, has_initial_states=hi_p)
        del qsl, c_in, c_res, c_outer, c_w, sid_d, sid_p_contig, sid_p_list, hi_d, hi_p
        return {"ple_c": ple_c, "dilation": 3, "modes": ["decode", "prefill"]}

    if is_cuda:
        _run_optional_component(optional_components, "gdn_prefix_copy", device, _warm_gdn_prefix_copy, release=True)
        _run_optional_component(optional_components, "vllm_ple_ops", device, _warm_vllm_ple_ops, release=True)

    result = {
        "rollout_hq_hv": list(head_pairs[0]),
        "train_hq_hv": list(bwd_pair),
        "causal_conv1d_sm100": conv1d_sm100,
        "ple_prefix_width": ple_w,
        "optional_components": optional_components,
        "forward_only": forward_only,
    }
    if is_q4:
        result["tp2_hq_hv"] = list(head_pairs[1])
    return result


def _precompile_qwen38_qsa(
    device: Any,
    *,
    forward_only: bool,
    profile: _Qwen4PrecompileProfile | None = None,
) -> dict[str, Any]:
    import torch
    import triton

    from invariant_kernel.integrations.vllm.qwen3_8.qsa_selection import (
        qwen38_qsa_v32_ordered_expand_block_indices,
    )
    from invariant_kernel.kernels.common.arch import sm_count
    from invariant_kernel.kernels.qwen38.qsa.backward._bridge import (
        _compile_qsa_d256_backward,
        _compile_v2_convert_dkv,
        _compile_v2_dkv,
        _compile_v2_dq_dense,
        _compile_v2_dq_sparse,
        _compile_v2_kv_csr,
        _compile_v2_lse_odo,
        _compile_v2_pack_routes,
        _compile_v2_qouter_csr,
    )
    from invariant_kernel.kernels.qwen38.qsa.contiguous import (
        _qwen38_qsa_contiguous_score_kernel,
        qwen38_qsa_contiguous_qk_gate,
    )
    from invariant_kernel.kernels.qwen38.qsa.cute_fwd import (
        _compile_qsa_cute_classify,
        _compile_qsa_cute_compact_splits,
        _compile_qsa_cute_decode,
        _compile_qsa_cute_decode_warp_mma,
        _compile_qsa_cute_fwd,
        _compile_qsa_cute_merge,
        _compile_qsa_cute_sparse,
        qwen38_qsa_apply_sigmoid_gate,
    )
    from invariant_kernel.kernels.qwen38.qsa.qsa import (
        qwen38_qsa_fixed_sparse_paged_attention,
        qwen38_qsa_ordered_expand_block_indices,
    )
    from invariant_kernel.kernels.qwen38.qsa.topk import qwen38_qsa_resolve_cutoff_ties

    decode_configs = (
        (8, False, False, False), (8, False, False, True), (8, True, False, False),
        (4, False, False, False), (4, False, False, True),
        (2, False, True, False), (2, False, True, True),
        (1, False, True, False), (1, False, True, True),
    )
    merge_configs = ((False, True), (True, False))

    p = profile or _qwen4_profile("qwen38")
    is_q4 = p.slug == "qwen4_35b"
    optional_components: dict[str, Any] = {}
    q_gate_width = p.spec.qsa.q_gate_width

    def _run_blnhc_geom(
        hq: int,
        hkv: int,
        schedule: tuple[tuple[int, int, bool], ...],
        base_idx_2048: torch.Tensor,
    ) -> None:
        kv_all = _bf16_randn(device, (2, 2, hkv, 1600, 512), scale=0.02)
        kc_blnhc, vc_blnhc = kv_all[:, 0].transpose(1, 2).split(256, dim=-1)
        for num_reqs, plen, inc_unpad in schedule:
            rows = num_reqs * plen
            q_t = _bf16_randn(device, (rows, hq, 256), scale=0.02)
            g_t = _bf16_randn(device, (rows, hq, 256), scale=0.02)
            bt = torch.zeros((num_reqs, 2), dtype=torch.int32, device=device)
            bt[:, 1] = 1
            t2r = torch.arange(num_reqs, dtype=torch.int32, device=device)
            if plen > 1:
                t2r = t2r.repeat_interleave(plen)
            idx_2052 = torch.full((rows, 2052), -1, dtype=torch.int32, device=device)
            idx_2052[:, :2048] = base_idx_2048.unsqueeze(0)
            idx_2052[:, 2051] = 2048
            _ = qwen38_qsa_fixed_sparse_paged_attention(q_t, kc_blnhc, vc_blnhc, idx_2052, bt, t2r)
            _ = qwen38_qsa_fixed_sparse_paged_attention(q_t, kc_blnhc, vc_blnhc, idx_2052, bt, t2r, output_gate=g_t)
            if inc_unpad:
                _ = qwen38_qsa_fixed_sparse_paged_attention(q_t, kc_blnhc, vc_blnhc, idx_2052[:, :2051], bt, t2r, output_gate=g_t)
            del q_t, g_t, bt, t2r, idx_2052
        _ = qwen38_qsa_apply_sigmoid_gate(_bf16_randn(device, (64, hq, 256)), _bf16_randn(device, (64, hq, 256)))
        del kv_all, kc_blnhc, vc_blnhc

    def _warm_qk_gate() -> list[int]:
        qw_norm, kw_norm = _bf16_randn(device, (256,), scale=0.02), _bf16_randn(device, (256,), scale=0.02)
        rows_list = (64, 512)
        for rows in rows_list:
            _ = qwen38_qsa_contiguous_qk_gate(
                _bf16_randn(device, (rows, q_gate_width), scale=0.02),
                _bf16_randn(device, (rows, 512), scale=0.02),
                _bf16_randn(device, (rows, 64), scale=0.02),
                _bf16_randn(device, (rows, 64), scale=0.02),
                qw_norm, kw_norm, eps=1e-6,
            )
        del qw_norm, kw_norm
        return list(rows_list)

    def _warm_indexer_and_ties() -> tuple[int, ...]:
        cutoff_cols = (800, 601)
        for cols in cutoff_cols:
            scores = torch.zeros((4, cols), dtype=torch.float32, device=device)
            scores[:, :511] = 10.0
            scores[:, [511, 550]] = 5.0
            blocks = torch.arange(512, dtype=torch.int32, device=device).expand(4, -1).clone()
            blocks[:, -1] = 550
            _ = qwen38_qsa_resolve_cutoff_ties(scores, torch.full((4,), 600, dtype=torch.int32, device=device), blocks)
            del scores, blocks

        blk_exp = torch.arange(512, dtype=torch.int32, device=device).unsqueeze(0).expand(4, -1).contiguous()
        vis_exp = torch.full((4,), 512, dtype=torch.int32, device=device)
        out_v32_exp = torch.empty((4, 2052), dtype=torch.int32, device=device)
        for qpos_dtype in (torch.int64, torch.int32):
            _ = qwen38_qsa_v32_ordered_expand_block_indices(
                blk_exp, torch.full((4,), 2050, dtype=qpos_dtype, device=device), vis_exp, 4, 2048, out_v32_exp
            )
        _ = qwen38_qsa_ordered_expand_block_indices(
            blk_exp, torch.full((4,), 2050, dtype=torch.int64, device=device),
            torch.full((4,), 2051, dtype=torch.int32, device=device),
            torch.arange(4, dtype=torch.int32, device=device), 4, 2048,
            torch.empty((4, 2051), dtype=torch.int32, device=device),
        )
        del blk_exp, vis_exp, out_v32_exp

        score_buckets = (
            (1, 1, 16, 800), (4, 1, 64, 800), (4, 2, 64, 1280), (4, 8, 64, 5120),
            (16, 1, 256, 800), (16, 2, 256, 1280), (16, 8, 256, 5120),
        )
        for row_block, tiles_per_prog, rows, cols in score_buckets:
            q_idx = _bf16_randn(device, (rows, 4, 128), scale=0.02)
            k_cmp = _bf16_randn(device, (1, cols, 128), scale=0.02)
            logits_idx = torch.empty((rows, cols), dtype=torch.float32, device=device)
            _qwen38_qsa_contiguous_score_kernel[(triton.cdiv(rows, row_block), triton.cdiv(cols, 64 * tiles_per_prog))](
                q_idx, k_cmp, torch.zeros((rows,), dtype=torch.int32, device=device),
                torch.full((rows,), cols * 4 - 1, dtype=torch.int64, device=device),
                torch.tensor([cols * 4], dtype=torch.int32, device=device),
                torch.empty((rows,), dtype=torch.int32, device=device), logits_idx,
                q_idx.stride(0), q_idx.stride(1), q_idx.stride(2),
                k_cmp.stride(0), k_cmp.stride(1), k_cmp.stride(2), logits_idx.stride(0), cols, 1,
                NUM_HEADS=4, HEAD_DIM=128, BLOCK_N=64, BLOCK_D=128, TILES_PER_PROG=tiles_per_prog,
                STAGES=2, MAX_N=16, COMPRESS_RATIO=4, num_rows=rows, ROW_BLOCK=row_block, num_warps=2,
            )
            del q_idx, k_cmp, logits_idx
        return cutoff_cols

    bwd_topks = (2048, 2051) if not forward_only else ()
    bwd_v2_qouter_tiers = (2048, 8192) if not forward_only else ()
    bwd_v2_kv_csr_tiers = (1024, 2048, 4096, 8192) if not forward_only else ()
    bwd_v2_fns = (
        _compile_v2_lse_odo,
        _compile_v2_dq_dense,
        _compile_v2_dq_sparse,
        _compile_v2_dkv,
        _compile_v2_convert_dkv,
        _compile_v2_pack_routes,
    )

    if not is_q4:
        from invariant_kernel.kernels.common.moe.ep_all2all import _get_sm100_ep_stream_runner

        for cluster_size, use_pdl_split, evict_kv, fused_gate in decode_configs:
            _compile_qsa_cute_decode(cluster_size, use_pdl_split, evict_kv, fused_gate)
        for fused_gate, write_ungated in merge_configs:
            _compile_qsa_cute_merge(6, False, fused_gate, write_ungated)
        contig_merge_configs = (
            (False, False, True),
            (False, True, False),
            (False, True, True),
            (True, False, True),
            (True, True, True),
        )
        for write_lse, fused_gate, write_ungated in contig_merge_configs:
            _compile_qsa_cute_merge(24, write_lse, fused_gate, write_ungated)
        for fused_gate in (False, True):
            _compile_qsa_cute_decode_warp_mma(True, fused_gate)
        compact_configs = ((6, 16), (12, 8))
        for group_size, r_q in compact_configs:
            _compile_qsa_cute_compact_splits(group_size, r_q)
        for group_size, r_q, split_mode in ((6, 16, False), (6, 20, True), (12, 8, False), (12, 8, True)):
            _compile_qsa_cute_classify(group_size, r_q, split_mode)
        for cfg in (
            (6, True, False, False, True), (6, True, False, True, False),
            (12, True, False, False, True), (12, True, False, True, False),
            (12, False, False, False, True), (12, False, False, True, True),
            (12, False, True, False, True), (12, False, True, True, True),
        ):
            _compile_qsa_cute_sparse(*cfg)
        for has_src_idx in (False, True):
            _get_sm100_ep_stream_runner(has_src_idx)
        fwd_configs = (
            (6, 20, True, True, False), (6, 16, True, False, False),
            (12, 8, True, True, False), (12, 8, True, False, False),
            (12, 1, False, True, False), (12, 8, False, True, False),
            (12, 8, False, False, False), (12, 8, False, False, True),
        )
        for cfg in fwd_configs:
            _compile_qsa_cute_fwd(*cfg)

        base_idx_2048 = torch.arange(2048, dtype=torch.int32, device=device)
        blnhc_decode_rows = (1, 16, 32, 64, 96, max(192, sm_count(device) + 4))
        blnhc_prefill_shapes = ((2, 128), (2, 1028))
        _run_blnhc_geom(
            6, 1,
            tuple((r, 1, True) for r in blnhc_decode_rows) + tuple((r, p, False) for r, p in blnhc_prefill_shapes),
            base_idx_2048,
        )
        del base_idx_2048

        cutoff_tie_cols = _warm_indexer_and_ties()
        qk_gate_rows = _warm_qk_gate()
        if not forward_only:
            for fn in bwd_v2_fns:
                fn()
            for max_kv_blks in bwd_v2_qouter_tiers:
                _compile_v2_qouter_csr(max_kv_blks)
            for max_kv_blks in bwd_v2_kv_csr_tiers:
                _compile_v2_kv_csr(max_kv_blks)
            for max_topk in bwd_topks:
                _compile_qsa_d256_backward(max_topk)

        if getattr(device, "type", None) == "cuda":
            def _warm_vllm_qsa_paged_prefill() -> list[list[int]]:
                import vllm.models.qwen4_exp.nvidia.ops.qsa_indexer as vllm_qsa_indexer

                warmed_cfgs: list[list[int]] = []
                for page_size in (16, 64):
                    for table_width in (2, 16):
                        num_reqs, num_queries = 2, 128
                        logits_width = page_size * table_width
                        q_idx = _bf16_randn(device, (num_queries, 4, 128), scale=0.02)
                        k_cache = _bf16_randn(device, (table_width, page_size, 128), scale=0.02)
                        pt = torch.arange(table_width, dtype=torch.int32, device=device).unsqueeze(0).expand(num_reqs, -1).contiguous()
                        qsl = torch.tensor([0, 64, num_queries], dtype=torch.int32, device=device)
                        vis = torch.full((num_queries,), logits_width, dtype=torch.int32, device=device)
                        logits = torch.empty((num_queries, logits_width), dtype=torch.float32, device=device)
                        grid = (num_reqs, triton.cdiv(64, 64), triton.cdiv(logits_width, 64 * 16))
                        vllm_qsa_indexer._qsa_mqa_paged_prefill_kernel[grid](
                            q_idx, k_cache, pt, qsl, vis, logits,
                            *q_idx.stride()[:-1], *k_cache.stride()[:2], *pt.stride()[:-1], *logits.stride()[:-1],
                            num_queries, 0, table_width,
                            PAGE_SIZE=page_size, NUM_HEADS=4, HEAD_DIM=128, TILE_R=64,
                            BLOCK_N=64, K_TILES=16, STAGES=2, num_warps=2,
                        )
                        del q_idx, k_cache, pt, qsl, vis, logits
                        warmed_cfgs.append([page_size, table_width])
                return warmed_cfgs

            _run_optional_component(
                optional_components, "vllm_qsa_paged_prefill", device, _warm_vllm_qsa_paged_prefill, release=True
            )

        return {
            "decode_variants": len(decode_configs),
            "merge_variants": len(merge_configs) + len(contig_merge_configs),
            "warp_mma_variants": 2,
            "compact_variants": len(compact_configs),
            "fwd_variants": len(fwd_configs),
            "blnhc_decode_rows": list(blnhc_decode_rows),
            "blnhc_prefill_rows": [r * p for r, p in blnhc_prefill_shapes],
            "cutoff_tie_cols": list(cutoff_tie_cols),
            "qk_gate_sm100_v2_rows": qk_gate_rows,
            "bwd_max_topks": list(bwd_topks),
            "bwd_v2_qouter_tiers": list(bwd_v2_qouter_tiers),
            "bwd_v2_kv_csr_tiers": list(bwd_v2_kv_csr_tiers),
            "optional_components": optional_components,
            "forward_only": forward_only,
        }

    def _warm_q4_cute_aot() -> dict[str, int]:
        for num_kv_heads in (2, 1):
            for cluster_size, use_pdl_split, evict_kv, fused_gate in decode_configs:
                _call_with_supported_kwargs(
                    _compile_qsa_cute_decode,
                    cluster_size, use_pdl_split, evict_kv, fused_gate, group_size=8, num_kv_heads=num_kv_heads,
                )
            for fused_gate in (False, True):
                _call_with_supported_kwargs(
                    _compile_qsa_cute_decode_warp_mma,
                    True, fused_gate, group_size=8, num_kv_heads=num_kv_heads,
                )
        for num_heads in (16, 8):
            for write_lse in (False, True):
                for fused_gate, write_ungated in ((False, True), (True, False), (True, True)):
                    _compile_qsa_cute_merge(num_heads, write_lse, fused_gate, write_ungated)
        for r_q in (12, 14, 16):
            _compile_qsa_cute_compact_splits(8, r_q)
        for r_q, split_mode in ((16, False), (14, True), (12, True)):
            _compile_qsa_cute_classify(8, r_q, split_mode)
        for num_kv_heads, paged in ((2, True), (1, True), (2, False)):
            for write_lse, fused_gate, write_ungated in (
                (False, False, True), (False, True, False), (False, True, True), (True, False, True), (True, True, True),
            ):
                if paged and write_lse:
                    continue
                _call_with_supported_kwargs(
                    _compile_qsa_cute_sparse,
                    8, paged, write_lse, fused_gate, write_ungated, num_kv_heads=num_kv_heads,
                )
        for num_kv_heads, paged, r_q, split_mode, write_lse in (
            (2, True, 16, False, False), (2, True, 14, True, False),
            (1, True, 16, False, False), (1, True, 14, True, False),
            (2, False, 16, False, False), (2, False, 16, False, True),
            (2, False, 14, True, False), (2, False, 14, True, True),
        ):
            _call_with_supported_kwargs(
                _compile_qsa_cute_fwd,
                8, r_q, paged, split_mode, write_lse, num_kv_heads=num_kv_heads,
            )
        return {"group_size": 8, "head_configs": 2}

    def _warm_q4_paged_exec() -> dict[str, Any]:
        base_idx_2048 = torch.arange(2048, dtype=torch.int32, device=device)
        schedule = (
            (1, 1, True), (16, 1, True), (64, 1, True),
            (max(192, sm_count(device) + 4), 1, False), (2, 128, False), (2, 1028, False),
        )
        warmed_geoms: list[list[int]] = []
        for hq, hkv in p.qsa_geoms:
            _run_blnhc_geom(hq, hkv, schedule, base_idx_2048)
            warmed_geoms.append([hq, hkv])
        del base_idx_2048
        return {"geoms": warmed_geoms}

    def _warm_q4_bwd() -> dict[str, Any]:
        for fn in bwd_v2_fns:
            _call_with_supported_kwargs(fn, num_heads=16, num_kv_heads=2, group_size=8)
        for max_kv_blks in bwd_v2_qouter_tiers:
            _call_with_supported_kwargs(_compile_v2_qouter_csr, max_kv_blks, num_heads=16, num_kv_heads=2)
        for max_kv_blks in bwd_v2_kv_csr_tiers:
            _call_with_supported_kwargs(_compile_v2_kv_csr, max_kv_blks, num_heads=16, num_kv_heads=2)
        for max_topk in bwd_topks:
            _call_with_supported_kwargs(_compile_qsa_d256_backward, max_topk, num_heads=16, num_kv_heads=2)
        return {"num_heads": 16, "num_kv_heads": 2}

    _run_optional_component(optional_components, "qsa_cute_aot_gqa8", device, _warm_q4_cute_aot)
    _run_optional_component(optional_components, "qsa_paged_16q_8q", device, _warm_q4_paged_exec)
    _run_optional_component(optional_components, "qsa_qk_gate_16q", device, _warm_qk_gate)
    _warm_indexer_and_ties()
    if not forward_only:
        _run_optional_component(optional_components, "qsa_backward_16q", device, _warm_q4_bwd)
    return {
        "qsa_geoms": [list(g) for g in p.qsa_geoms],
        "optional_components": optional_components,
        "forward_only": forward_only,
    }


def _precompile_qwen38_gr(
    device: Any,
    *,
    forward_only: bool,
    profile: _Qwen4PrecompileProfile | None = None,
) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.qwen38.gr.fused_ops import (
        _get_inj_bwd_runner,
        _get_rms_bwd_runner,
        gr_inject_combine_fwd,
        gr_inject_combine_norm_fwd,
    )
    from invariant_kernel.kernels.qwen38.gr.fused_up_gate import _get_up_gate_runner
    from invariant_kernel.kernels.qwen38.gr.gated_residual import (
        _ensure_gr_up_spec_registered,
        _gr_up_extra_specs,
    )
    from invariant_kernel.kernels.qwen38.gr.virtual import (
        _compile,
        _selected_virtual_config,
        gr_gemm,
    )

    p = profile or _qwen4_profile("qwen38")
    spec = p.spec
    is_q4 = p.slug == "qwen4_35b"
    h, k = spec.hidden_size, spec.gr.hyper_hidden_size
    low_rank, merged = spec.gr.low_rank, spec.gr.merged_down_width
    split_k, rms_chunks, nts = spec.gr.virtual_splits, spec.gr.rms_chunks, p.gr_up_gate_nts

    def _warm_virtual() -> tuple[list[list[int]], list[list[int]]]:
        warmed: list[list[int]] = []
        for n in (4, low_rank, merged):
            ms = (4, 64, 128, 512, 2048) if n == 4 else (4, 64, 128, 256, 384, 512, 1024, 4096, 8192)
            for m in ms:
                x_gr = _bf16_randn(device, (m, k))
                w_gr = _bf16_randn(device, (n, k))
                out = torch.empty_strided((m, n), (max(n, 8), 1), dtype=torch.bfloat16, device=device)
                gr_gemm(x_gr, w_gr, out)
                warmed.append([m, n, k])
                del x_gr, w_gr, out
        virtual_extra: list[list[int]] = []
        if not forward_only:
            large_cfg = (
                _call_with_supported_kwargs(_selected_virtual_config, 32768, low_rank, k=k, split_k=split_k)
                if is_q4
                else _selected_virtual_config(32768, low_rank)
            )
            if large_cfg is not None:
                ctx = torch.cuda.device(device) if getattr(device, "type", None) == "cuda" else nullcontext()
                with ctx:
                    if is_q4:
                        _call_with_supported_kwargs(_compile, n=low_rank, k=k, debug=False, **large_cfg)
                    else:
                        _compile(n=low_rank, debug=False, **large_cfg)
                virtual_extra.append([32768, low_rank, k])
        return warmed, virtual_extra

    def _warm_up_gate_and_ops() -> dict[str, Any]:
        up_gate_specs: list[list[Any]] = []
        for store_gate in ((False,) if forward_only else (False, True)):
            for nt in nts:
                if is_q4:
                    _call_with_supported_kwargs(
                        _get_up_gate_runner, nt, store_gate=store_gate, hidden_size=h, low_rank=low_rank,
                    )
                else:
                    _get_up_gate_runner(nt, store_gate=store_gate)
                up_gate_specs.append([nt, store_gate])

        h_in, b_out, inj_w = _bf16_randn(device, (256, k)), _bf16_randn(device, (256, h)), _bf16_randn(device, (256, 4))
        norm_w = torch.ones((k,), dtype=torch.bfloat16, device=device)
        gr_inject_combine_fwd(h_in, b_out, inj_w)
        for store_rstd in ((False,) if forward_only else (False, True)):
            gr_inject_combine_norm_fwd(h_in, b_out, inj_w, norm_w, 1e-6, store_rstd=store_rstd)
        del h_in, b_out, inj_w, norm_w

        bwd_specs: list[str] = []
        if not forward_only:
            for has_res in (False, True):
                for has_inj in (False, True):
                    if is_q4:
                        _call_with_supported_kwargs(_get_rms_bwd_runner, has_res, has_inj, hidden_size=h, chunks=rms_chunks)
                    else:
                        _get_rms_bwd_runner(has_res, has_inj)
                    bwd_specs.append(f"rms_bwd_res{int(has_res)}_inj{int(has_inj)}")
            if is_q4:
                _call_with_supported_kwargs(_get_inj_bwd_runner, hidden_size=h)
            else:
                _get_inj_bwd_runner()
            bwd_specs.append("inj_bwd")

        gr_up_specs = sorted(
            _call_with_supported_kwargs(_gr_up_extra_specs, low_rank=low_rank).keys()
            if is_q4
            else _gr_up_extra_specs().keys()
        )
        for spec_key in gr_up_specs:
            if is_q4:
                _call_with_supported_kwargs(_ensure_gr_up_spec_registered, spec_key, device, low_rank=low_rank)
            else:
                _ensure_gr_up_spec_registered(spec_key, device)
        return {"up_gate_specs": up_gate_specs, "gr_up_specs": gr_up_specs, "bwd_specs": bwd_specs}

    if is_q4:
        optional_components: dict[str, Any] = {}
        _run_optional_component(optional_components, "gr_virtual_s8", device, lambda: _warm_virtual()[0])
        _run_optional_component(optional_components, "gr_up_gate_and_ops", device, _warm_up_gate_and_ops)
        return {
            "hidden_size": h,
            "hyper_hidden_size": k,
            "low_rank": low_rank,
            "split_k": split_k,
            "optional_components": optional_components,
            "forward_only": forward_only,
        }

    warmed, virtual_extra = _warm_virtual()
    ops_res = _warm_up_gate_and_ops()
    return {
        "shapes": warmed,
        "virtual_extra": virtual_extra,
        **ops_res,
        "forward_only": forward_only,
    }


def _precompile_qwen38_logprob(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.logprob.selected_backward import selected_logprob_first_order_vjp
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp,
        selected_logprob_logits_vjp_fast,
    )
    from invariant_kernel.kernels.qwen38.linear_sm100 import QWEN38_HEAD_VOCAB_SIZE
    from invariant_kernel.kernels.qwen38.log_softmax import qwen38_selected_logprobs

    result = _warm_selected_logprob_suite(
        device,
        QWEN38_HEAD_VOCAB_SIZE,
        qwen38_selected_logprobs,
        forward_only=forward_only,
        logits_vjp_fns=(selected_logprob_logits_vjp, selected_logprob_logits_vjp_fast),
        first_order_vjp_fn=selected_logprob_first_order_vjp,
        # The Qwen3.8 fused head requests auxiliary metrics only at unit temperature.
        aux_max_contiguous_4=False,
        aux_tempered=(False,),
    )

    optional_components: dict[str, Any] = {}
    is_cuda = getattr(device, "type", None) == "cuda"

    def _warm_vllm_topk_log_softmax() -> dict[str, Any]:
        from vllm.v1.worker.gpu.sample.logprob import compute_token_logprobs

        tok_ids = torch.zeros((4, 1), dtype=torch.int64, device=device)
        warmed_dtypes: list[str] = []
        for dt in (torch.bfloat16, torch.float32):
            logits = torch.randn((4, QWEN38_HEAD_VOCAB_SIZE), dtype=dt, device=device)
            _ = compute_token_logprobs(logits, tok_ids)
            del logits
            warmed_dtypes.append(str(dt).removeprefix("torch."))
        del tok_ids
        return {"vocab_size": QWEN38_HEAD_VOCAB_SIZE, "dtypes": warmed_dtypes, "num_logprobs": 1}

    _run_optional_component(
        optional_components,
        "vllm_topk_log_softmax",
        device,
        _warm_vllm_topk_log_softmax,
        release=is_cuda,
    )
    result["optional_components"] = optional_components
    return result


def _precompile_qwen38_vision(
    device: Any,
    *,
    forward_only: bool,
    profile: _Qwen4PrecompileProfile | None = None,
) -> dict[str, Any]:
    del forward_only
    try:
        from vllm.model_executor.determinism.batch_invariant import linear_batch_invariant
    except ImportError:
        from invariant_kernel.kernels.common.training_vision import linear_batch_invariant

    p = profile or _qwen4_profile("qwen38")
    vspec = p.spec.vision
    vh, vi, out_h, tp = vspec.hidden_size, vspec.intermediate_size, vspec.out_hidden_size, p.vision_tp
    merger_h = 4 * vh
    vision_shapes: tuple[tuple[int, int], ...] = (
        (vh, 1536),                # patch_embed
        (3 * vh, vh),              # attn.qkv (TP1)
        (3 * vh // tp, vh),        # attn.qkv (TP)
        (vh, vh),                  # attn.proj (TP1)
        (vh, vh // tp),            # attn.proj (TP)
        (vi, vh),                  # mlp.linear_fc1 (TP1)
        (vi // tp, vh),            # mlp.linear_fc1 (TP)
        (vh, vi),                  # mlp.linear_fc2 (TP1)
        (vh, vi // tp),            # mlp.linear_fc2 (TP)
        (merger_h, merger_h),      # merger.linear_fc1 (TP1)
        (merger_h // tp, merger_h),# merger.linear_fc1 (TP)
        (out_h, merger_h),         # merger.linear_fc2 (TP1)
        (out_h, merger_h // tp),   # merger.linear_fc2 (TP)
    )
    m_buckets = (64, 68)
    for n, k in vision_shapes:
        w = _bf16_randn(device, (n, k), scale=0.02)
        b = _bf16_randn(device, (n,), scale=0.02)
        for m in m_buckets:
            x = _bf16_randn(device, (m, k), scale=0.02)
            _ = linear_batch_invariant(x, w, None)
            _ = linear_batch_invariant(x, w, b)
            del x
        del w, b
    return {
        "vision_shapes": [list(shape) for shape in vision_shapes],
        "m_buckets": list(m_buckets),
    }


# ---------------------------------------------------------------------------
# Qwen4-35B-A3B suites (parameterized over Qwen4ModelSpec via _Qwen4PrecompileProfile)
# ---------------------------------------------------------------------------


def _precompile_qwen4_35b_linear(device: Any, *, forward_only: bool) -> dict[str, Any]:
    return _precompile_qwen38_linear(device, forward_only=forward_only, profile=_qwen4_profile("qwen4_35b"))


def _precompile_qwen4_35b_moe(device: Any, *, forward_only: bool) -> dict[str, Any]:
    return _precompile_qwen38_moe(device, forward_only=forward_only, profile=_qwen4_profile("qwen4_35b"))


def _precompile_qwen4_35b_fp8(device: Any, *, forward_only: bool) -> dict[str, Any]:
    return _precompile_qwen38_fp8(device, forward_only=forward_only, profile=_qwen4_profile("qwen4_35b"))


def _precompile_qwen4_35b_gdn(device: Any, *, forward_only: bool) -> dict[str, Any]:
    return _precompile_qwen38_gdn(device, forward_only=forward_only, profile=_qwen4_profile("qwen4_35b"))


def _precompile_qwen4_35b_qsa(device: Any, *, forward_only: bool) -> dict[str, Any]:
    return _precompile_qwen38_qsa(device, forward_only=forward_only, profile=_qwen4_profile("qwen4_35b"))


def _precompile_qwen4_35b_gr(device: Any, *, forward_only: bool) -> dict[str, Any]:
    return _precompile_qwen38_gr(device, forward_only=forward_only, profile=_qwen4_profile("qwen4_35b"))


def _precompile_qwen4_35b_logprob(device: Any, *, forward_only: bool) -> dict[str, Any]:
    return _precompile_qwen38_logprob(device, forward_only=forward_only)


def _precompile_qwen4_35b_vision(device: Any, *, forward_only: bool) -> dict[str, Any]:
    return _precompile_qwen38_vision(device, forward_only=forward_only, profile=_qwen4_profile("qwen4_35b"))


# ---------------------------------------------------------------------------
# GLM-5.3 suites
# ---------------------------------------------------------------------------


def _precompile_glm5_linear(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.dist_p2p import (
        _get_sm100_p2p_allreduce_runner,
        launch_tree_reduce,
    )
    from invariant_kernel.kernels.common.fp8.linear import (
        sm100_fp8_linear_cute_prepare,
        sm100_fp8_linear_forward,
    )
    from invariant_kernel.kernels.common.fp8.quant import (
        FP8_BWD_SCALE_FLOOR,
        _get_sm100_act_quant_packed_runner,
        _get_sm100_weight_quant_runner,
        fp8_quantize_weight_128x128,
    )
    from invariant_kernel.kernels.common.fp8.tp_tree_cute import (
        sm100_fp8_tp_tree_cute_prepare,
    )
    from invariant_kernel.kernels.common.arch import is_sm103
    from invariant_kernel.kernels.common.linear.deep_gemm_loader import load_deep_gemm

    dg = load_deep_gemm(
        consumer_label="GLM-5.3 linear",
        allow_vllm_vendored=True,
        require_bf16_gemm_nt=True,
    )
    sm103_dev = is_sm103(device)
    sm100_fp8_linear_cute_prepare(device, forward_only=forward_only)
    sm100_fp8_tp_tree_cute_prepare(
        device,
        tp_sizes=(2, 4, 8),
        include_f32_weight=not forward_only,
    )
    m_probe = 64
    bf16_shapes: tuple[tuple[int, int], ...] = (
        (576, 6144),     # kv_a_proj_with_mqa (non-128-aligned, BF16 in all modes)
        (4096, 2048),    # indexer.wq_b (BF16 in all modes)
        (128, 6144),     # indexer.wk (BF16 in all modes)
        (154880, 6144),  # lm_head full (BF16 in all modes)
        (38720, 6144),   # lm_head TP=4
        (19360, 6144),   # lm_head TP=8
        (2048, 6144),    # q_a_proj / shared_experts.{gate,up}_proj
        (16384, 2048),   # q_b_proj
        (6144, 16384),   # o_proj
        (12288, 6144),   # dense mlp.{gate,up}_proj
        (6144, 12288),   # dense mlp.down_proj
        (6144, 2048),    # shared_experts.down_proj
    )
    if sm103_dev:
        from invariant_kernel.kernels.common.linear.sm100_core import (
            _get_runner,
            _select_deep_gemm_fallback_spec,
            _sm103_deep_gemm_fallback_probe_ms,
        )

        seen_fb: set[str] = set()
        for n_out, _k_in in bf16_shapes:
            for pm in _sm103_deep_gemm_fallback_probe_ms(n_out):
                fb = _select_deep_gemm_fallback_spec(pm, n_out)
                if fb not in seen_fb:
                    seen_fb.add(fb)
                    _get_runner(fb, load_deep_gemm)
    else:
        dg = load_deep_gemm(
            consumer_label="GLM-5.3 linear",
            allow_vllm_vendored=True,
            require_bf16_gemm_nt=True,
        )
        for n_out, k_in in bf16_shapes:
            x = _bf16_randn(device, (m_probe, k_in), scale=0.02)
            w = _bf16_randn(device, (n_out, k_in), scale=0.02)
            out = torch.empty((m_probe, n_out), dtype=torch.bfloat16, device=device)
            dg.bf16_gemm_nt(x, w, out, compiled_dims="nk")
            del x, w, out

    _get_sm100_act_quant_packed_runner()
    if not forward_only:
        _get_sm100_act_quant_packed_runner(amax_floor=FP8_BWD_SCALE_FLOOR)
    for in_f32 in ((False,) if forward_only else (False, True)):
        _get_sm100_weight_quant_runner(in_f32)
    _get_sm100_weight_quant_runner(False, use_256ld=True)

    fp8_shapes: tuple[tuple[int, int], ...] = (
        (2048, 6144),    # q_a_proj / shared_experts.{gate,up}_proj
        (16384, 2048),   # q_b_proj (full)
        (4096, 2048),    # q_b_proj (TP=4)
        (2048, 2048),    # q_b_proj (TP=8)
        (6144, 16384),   # o_proj (full)
        (6144, 4096),    # o_proj (TP=4)
        (6144, 2048),    # o_proj (TP=8) / shared_experts.down_proj (full)
        (12288, 6144),   # dense mlp.{gate,up}_proj (full)
        (6144, 12288),   # dense mlp.down_proj (full)
        (6144, 6144),    # packed dense [gate;up] (TP=4)
        (3072, 6144),    # packed dense [gate;up] (TP=8)
        (6144, 3072),    # dense down_proj (TP=4)
        (6144, 1536),    # dense down_proj (TP=8)
        (1024, 6144),    # packed shared [gate;up] (TP=4)
        (512, 6144),     # packed shared [gate;up] (TP=8)
        (6144, 512),     # shared down_proj (TP=4)
        (6144, 256),     # shared down_proj (TP=8)
    )
    fp8_probe_ms = (64, 512, 1088) if sm103_dev else (64, 512)
    for n_out, k_in in fp8_shapes:
        w = _bf16_randn(device, (n_out, k_in), scale=0.02)
        w_q, w_s = fp8_quantize_weight_128x128(w, use_ue8m0=True)
        for m_p in fp8_probe_ms:
            x = _bf16_randn(device, (m_p, k_in), scale=0.02)
            _ = sm100_fp8_linear_forward(x, w_q, w_s, use_ue8m0=True)
            del x
        del w, w_q, w_s

    p2p_ar_world_sizes, p2p_ar_protocols = (8,), (0, 1, 2, 3)
    p2p_ar_modes = ((False, False), (True, False), (False, True))
    p2p_ar_variants = 0
    for ws in p2p_ar_world_sizes:
        for rank in range(ws):
            for protocol in p2p_ar_protocols:
                num_threads = 1024 if protocol == 3 else 512
                for has_residual, has_pre_addend in p2p_ar_modes:
                    _get_sm100_p2p_allreduce_runner(
                        ws,
                        rank,
                        num_threads=num_threads,
                        protocol=protocol,
                        has_residual=has_residual,
                        has_pre_addend=has_pre_addend,
                    )
                    p2p_ar_variants += 1
        reduced = torch.empty((64, 6144), dtype=torch.bfloat16, device=device)
        launch_tree_reduce(_bf16_randn(device, (ws, 64, 6144)), reduced)
        del reduced

    return {
        "bf16_deepgemm_shapes": [list(s) for s in bf16_shapes],
        "fp8_linear_shapes": [list(s) for s in fp8_shapes],
        "p2p_allreduce_world_sizes": list(p2p_ar_world_sizes),
        "p2p_allreduce_variants": p2p_ar_variants,
        "forward_only": forward_only,
    }


def _precompile_glm5_moe(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.fp8.moe import (
        _get_combine_k8_runner,
        _get_prep_a1_runner,
        _get_swiglu_quant_fc1_runner,
        _get_swiglu_quant_runner,
        sm100_fp8_swiglu_moe_forward,
        sm100_fp8_swiglu_moe_forward_routed,
    )
    from invariant_kernel.kernels.common.fp8.moe_backward import (
        sm100_fp8_moe_backward_cute_prepare,
    )
    from invariant_kernel.kernels.common.fp8.quant import (
        FP8_BWD_SCALE_FLOOR,
        fp8_quantize_weight_128x128,
    )
    from invariant_kernel.kernels.common.fp8.small_m_cute import (
        sm100_fp8_small_m_cute_prepare,
    )
    from invariant_kernel.kernels.common.moe.ep_all2all import (
        _get_sm100_ep_remote_leaf_reduce_k8_runner,
        _get_sm100_ep_stream_runner,
        _get_sm100_ep_wait_admit_runner,
        _get_sm100_fp8_ep_gather_prequant_a1_runner,
        _get_sm100_fp8_ep_quant_pack_local_runner,
        _get_sm100_fp8_ep_quant_scatter_a1_runner,
        _get_sm100_fp8_ep_swiglu_quant_runner,
    )
    from invariant_kernel.kernels.common.moe.pointwise import bf16_silu_mul
    from invariant_kernel.kernels.common.moe.sm100_swiglu import (
        _patch_quack_sm100,
        sm100_cast_expert_weights_bf16,
        sm100_swiglu_moe_forward,
        sm100_swiglu_moe_forward_with_state,
    )
    from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
        sm100_swiglu_moe_backward_from_state,
    )
    from invariant_kernel.kernels.glm5.ep_tree import glm5_combine_k8_ep_tree
    from invariant_kernel.kernels.glm5.router_rope import (
        GLM5_HIDDEN_SIZE,
        GLM5_NUM_EXPERTS,
        GLM5_TOP_K,
    )

    _patch_quack_sm100()
    for has_src_idx in (False, True):
        _get_sm100_ep_stream_runner(has_src_idx)
    for lpr in (1, 2):
        _get_sm100_ep_remote_leaf_reduce_k8_runner(lpr)
    _get_sm100_ep_wait_admit_runner()
    _get_sm100_fp8_ep_swiglu_quant_runner()
    _get_sm100_fp8_ep_quant_scatter_a1_runner()
    _get_sm100_fp8_ep_quant_pack_local_runner()
    if not forward_only:
        _get_sm100_fp8_ep_quant_pack_local_runner(amax_floor=FP8_BWD_SCALE_FLOOR)
    _get_sm100_fp8_ep_gather_prequant_a1_runner()

    h = GLM5_HIDDEN_SIZE  # 6144
    inter = 2048
    k = GLM5_TOP_K        # 8
    local_e = 32          # EP=8 shard of E=256 (fits comfortably on 1 GPU)

    # Warm canonical K=8 EP-tree combine across EP=2/4/8 (both direct and inv_perm layouts).
    y_comb = _bf16_randn(device, (64 * k, h), scale=0.02)
    ids_comb, w_comb = _make_moe_routes(device, 64, GLM5_NUM_EXPERTS, k)
    inv_comb = torch.arange(64 * k, dtype=torch.int32, device=device)
    for leaves in (2, 4, 8):
        _ = glm5_combine_k8_ep_tree(
            y_comb, None, ids_comb, w_comb, num_experts=GLM5_NUM_EXPERTS, ep_tree_leaves=leaves
        )
        _ = glm5_combine_k8_ep_tree(
            y_comb, inv_comb, ids_comb, w_comb, num_experts=GLM5_NUM_EXPERTS, ep_tree_leaves=leaves
        )
    del y_comb, ids_comb, w_comb, inv_comb

    # Shared expert (I=2048) & dense MLP (I=12288) SwiGLU pointwise op.
    for d_inter in (inter, 12288):
        _ = bf16_silu_mul(_bf16_randn(device, (64, d_inter)), _bf16_randn(device, (64, d_inter)))

    # BF16 routed MoE (EP=8 local shard local_e=32, H=6144, I=2048, K=8).
    w13 = _bf16_randn(device, (local_e, 2 * inter, h), scale=0.02)
    w2 = _bf16_randn(device, (local_e, h, inter), scale=0.02)
    _ = sm100_cast_expert_weights_bf16(w13[:4].float().contiguous(), w2[:4].float().contiguous())

    # Cover every reachable gemma4_sort_v2_scan_cu_kernel BLOCK_T constexpr
    # (2, 4, 8, 16, 32) at tpb=64 (m<=2048: n_tiles=1, 4, 8, 16, 32) plus the
    # large-M tpb=128 schedule (m=4096 > 2048) used during batched prefill.
    fwd_ms = (1, 64, 256, 512, 1024, 2048, 4096)
    for m in fwd_ms:
        x = _bf16_randn(device, (m, h), scale=0.02)
        ids, weights = _make_moe_routes(device, m, local_e, k)
        _ = sm100_swiglu_moe_forward(x, w13, w2, weights, ids)
        del x, ids, weights

    bwd_ms: tuple[int, ...] = ()
    if not forward_only:
        bwd_ms = (512, 2048)
        for m in bwd_ms:
            x = _bf16_randn(device, (m, h), scale=0.02)
            dy = _bf16_randn(device, (m, h), scale=0.02)
            ids, weights_f32 = _make_moe_routes(device, m, local_e, k)
            _, state = sm100_swiglu_moe_forward_with_state(x, w13, w2, weights_f32.to(torch.bfloat16), ids)
            _warm_swiglu_bwd_needs(state, dy, sm100_swiglu_moe_backward_from_state, include_partial_needs=(m == 2048))
            del x, dy, ids, weights_f32, state

    # FP8 W8A8 routed MoE runners + grouped GEMM warmup.
    sm100_fp8_small_m_cute_prepare(device)
    for use_prequant in (False, True):
        for sort_mode in (0, 1, 2):
            _get_prep_a1_runner(use_prequant=use_prequant, sort_mode=sort_mode)
    _get_swiglu_quant_runner()
    if not forward_only:
        _get_swiglu_quant_fc1_runner()
        sm100_fp8_moe_backward_cute_prepare(device)
    _get_combine_k8_runner()

    w13_q, w13_s = fp8_quantize_weight_128x128(w13, use_ue8m0=True)
    w2_q, w2_s = fp8_quantize_weight_128x128(w2, use_ue8m0=True)
    del w13, w2

    # Real production EP=8 shard (E_local=32, I=2048, H=6144, K=8) across small-M decode
    # (m=1, 32) and prefill/training (m=64, 512, 2048), plus routed-only EP dispatch.
    fp8_moe_ms = (1, 32, 64, 512, 2048)
    for m in fp8_moe_ms:
        x = _bf16_randn(device, (m, h), scale=0.02)
        ids, weights = _make_moe_routes(device, m, local_e, k)
        _ = sm100_fp8_swiglu_moe_forward(x, w13_q, w13_s, w2_q, w2_s, weights, ids, use_ue8m0=True)
        del x, ids, weights
    for m in (1, 32, 64):
        x = _bf16_randn(device, (m, h), scale=0.02)
        ids_ep, weights_ep = _make_moe_routes(device, m, GLM5_NUM_EXPERTS, k)
        _ = sm100_fp8_swiglu_moe_forward(
            x,
            w13_q,
            w13_s,
            w2_q,
            w2_s,
            weights_ep,
            ids_ep,
            use_ue8m0=True,
            expert_offset=0,
            num_total_experts=GLM5_NUM_EXPERTS,
        )
        del x, ids_ep, weights_ep
    for n_recv in (512, 2048):
        x_r = _bf16_randn(device, (n_recv, h), scale=0.02)
        ids_r, _ = _make_moe_routes(device, n_recv, local_e, 1)
        _ = sm100_fp8_swiglu_moe_forward_routed(
            x_r, w13_q, w13_s, w2_q, w2_s, ids_r, use_ue8m0=True, mask_invalid=False
        )
        del x_r, ids_r
    del w13_q, w13_s, w2_q, w2_s

    return {
        "local_e": local_e,
        "hidden_size": h,
        "moe_intermediate_size": inter,
        "forward_m_buckets": list(fwd_ms),
        "backward_m_buckets": list(bwd_ms),
        "fp8_moe_m_buckets": list(fp8_moe_ms),
        "forward_only": forward_only,
    }


def _precompile_glm5_norm_rope(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.rms_norm import (
        sm100_rms_norm_backward,
        sm100_rms_norm_forward,
    )
    from invariant_kernel.kernels.glm5.indexer import GLM5_INDEXER_HEAD_DIM
    from invariant_kernel.kernels.glm5.router_rope import (
        GLM5_HIDDEN_SIZE,
        GLM5_INDEXER_K_NORM_EPS,
        GLM5_NUM_EXPERTS,
        GLM5_ROPE_DIM,
        GLM5_ROPE_THETA,
        _get_interleaved_rope_d64_sm100,
        _get_noaux_tc_routing_256_sm100,
        _get_router_tcgen05_sm100,
        glm5_build_rope_cos_sin_cache,
        glm5_interleaved_rope,
        glm5_layernorm_fp32,
        glm5_noaux_tc_routing,
        glm5_router_logits,
        glm5_topk_router,
    )

    for inverse in (False, True):
        for pos_is_i64 in (False, True):
            _get_interleaved_rope_d64_sm100(inverse=inverse, pos_is_i64=pos_is_i64)
    # Explicitly precompile all dispatched SM100 CuTe router GEMM & noaux-TC routing variants
    # (including M > 6144 training tiles and split-K vs non-split-K weights_proj).
    for bm, bn, bk, stages, is_bf16x3, write_partial in (
        (128, 32, 128, 3, True, False),
        (128, 32, 128, 3, True, True),
        (128, 64, 128, 2, True, False),
        (128, 128, 64, 3, True, False),
        (128, 32, 128, 3, False, False),
        (128, 64, 128, 3, False, False),
        (128, 128, 128, 3, False, False),
    ):
        _get_router_tcgen05_sm100(
            bm=bm,
            bn=bn,
            bk=bk,
            stages=stages,
            is_bf16x3=is_bf16x3,
            write_partial=write_partial,
        )
    for has_bias in (False, True):
        for norm_topk_prob in (False, True):
            for warps_per_cta in (1, 4):
                _get_noaux_tc_routing_256_sm100(
                    top_k=8,
                    has_bias=has_bias,
                    norm_topk_prob=norm_topk_prob,
                    warps_per_cta=warps_per_cta,
                )

    widths = (6144, 2048, 512)
    for width in widths:
        w = _bf16_randn(device, (width,))
        # For width=512, sm100_rms_norm_forward dispatches _sm100_rms_norm_block_2d_direct
        # across (BLOCK_R=2/4/8, ALIGNED=True/False) and GLM-5 passes both contiguous
        # tensors and the strided compressed_kv[..., :512] view (row_stride=576).
        rms_rows = (1, 2, 3, 64, 512, 513, 4096, 4097) if width == 512 else (1, 64, 512)
        for rows in rms_rows:
            x = _bf16_randn(device, (rows, width))
            _ = sm100_rms_norm_forward(
                x, w, 1e-5, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
            )
            del x
            if width == 512:
                x_kv = _bf16_randn(device, (rows, 576))
                _ = sm100_rms_norm_forward(
                    x_kv[..., :512], w, 1e-5, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
                )
                del x_kv
        if not forward_only:
            # Warm BOTH BF16 and FP32 master-weight RMSNorm backward (including SM100
            # CuTe rms_norm_cute_bwd for widths 512 and 2048 used in VeOmni FSDP2).
            w_f32 = torch.randn((width,), dtype=torch.float32, device=device)
            for w_bwd in (w, w_f32):
                for rows in (16, 512):
                    x, dy = _bf16_randn(device, (rows, width)), _bf16_randn(device, (rows, width))
                    for need_w in (True, False):
                        _ = sm100_rms_norm_backward(
                            x,
                            dy,
                            w_bwd,
                            1e-5,
                            needs_input_grad=True,
                            needs_weight_grad=need_w,
                            zero_centered=False,
                            round_weight_to_input=False,
                        )
                    del x, dy
            del w_f32
        del w

    rope_cache = glm5_build_rope_cos_sin_cache(
        4096, GLM5_ROPE_DIM, GLM5_ROPE_THETA, device=device
    )
    for heads in (64, 32, 1):
        for t in (1, 64, 512):
            x = _bf16_randn(device, (t, heads, GLM5_ROPE_DIM), requires_grad=not forward_only)
            pos = torch.arange(t, dtype=torch.int64, device=device)
            y = glm5_interleaved_rope(x, pos, rope_cache)
            if not forward_only:
                y.backward(torch.ones_like(y))
            del x, pos, y
    del rope_cache

    ln_w = _bf16_randn(device, (GLM5_INDEXER_HEAD_DIM,), requires_grad=not forward_only)
    ln_b = _bf16_randn(device, (GLM5_INDEXER_HEAD_DIM,), requires_grad=not forward_only)
    for rows in (1, 64, 512):
        x = _bf16_randn(device, (rows, GLM5_INDEXER_HEAD_DIM), requires_grad=not forward_only)
        y = glm5_layernorm_fp32(
            x, ln_w, ln_b, GLM5_INDEXER_K_NORM_EPS, output_dtype=torch.bfloat16
        )
        if not forward_only:
            y.backward(torch.ones_like(y))
            ln_w.grad = None
            ln_b.grad = None
        del x, y
    del ln_w, ln_b

    # Warm GLM-5.3 MoE router (Tier-A E=16, full E=256, H=6144) & indexer weights_proj (N=32)
    # CuTe AOT + Triton paths across decode (T=1,64) and prefill/training (T=512).
    for n_exp in (16, GLM5_NUM_EXPERTS):
        router_w_f32 = torch.randn((n_exp, GLM5_HIDDEN_SIZE), dtype=torch.float32, device=device) * 0.02
        router_w_f32.requires_grad_(not forward_only)
        router_bias = torch.zeros((n_exp,), dtype=torch.float32, device=device)
        for t in (1, 64, 512):
            x = _bf16_randn(device, (t, GLM5_HIDDEN_SIZE), scale=0.02, requires_grad=not forward_only)
            logits, topk_w, _ = glm5_topk_router(x, router_w_f32, router_bias)
            if not forward_only:
                topk_w.sum().backward()
                router_w_f32.grad = None
            else:
                _ = glm5_noaux_tc_routing(logits.detach(), router_bias)
            del x, logits, topk_w
        del router_w_f32, router_bias
    weights_proj_w = torch.randn((32, GLM5_HIDDEN_SIZE), dtype=torch.float32, device=device) * 0.02
    for t in (1, 64, 512):
        _ = glm5_router_logits(_bf16_randn(device, (t, GLM5_HIDDEN_SIZE), scale=0.02), weights_proj_w)
    del weights_proj_w

    return {"rms_widths": list(widths), "rope_dim": GLM5_ROPE_DIM, "forward_only": forward_only}


def _precompile_glm5_indexer(device: Any, *, forward_only: bool) -> dict[str, Any]:
    del forward_only  # Lightning Indexer runs under @torch.no_grad().
    import torch

    from invariant_kernel.kernels.glm5.indexer import (
        GLM5_INDEXER_DEFAULT_TOPK,
        GLM5_INDEXER_HEAD_DIM,
        GLM5_INDEXER_HEADS,
        _get_contig_score_sm100,
        _get_paged_score_sm100,
        _get_radix_topk_sm100,
        glm5_indexer_scores_and_topk_contiguous,
        glm5_indexer_topk_paged,
        glm5_indexer_write_k_cache,
    )

    # Explicitly precompile every SM100 CuTe AOT helper for Lightning Indexer.
    for bq in (4, 8):
        _get_contig_score_sm100(block_q=bq)
    for mode in ("tma64", "tma16", "gather4"):
        _get_paged_score_sm100(mode)
    for num_threads in (256, 512):
        _get_radix_topk_sm100(num_threads=num_threads)

    h_idx = GLM5_INDEXER_HEADS
    d_idx = GLM5_INDEXER_HEAD_DIM
    top_k = GLM5_INDEXER_DEFAULT_TOPK
    block_size = 64

    # Warm paged K-cache writer (both BLOCK_R=1 for T<32 decode and BLOCK_R=16 for T>=32 prefill)
    # + contiguous prefill/train + paged decode & chunked prefill.
    n_blocks = 36
    k_cache = torch.zeros((n_blocks, block_size, d_idx), dtype=torch.bfloat16, device=device)
    for t_w in (1, 64):
        k_write = _bf16_randn(device, (t_w, d_idx), scale=0.02)
        slots = torch.arange(t_w, dtype=torch.int32, device=device)
        glm5_indexer_write_k_cache(k_write, k_cache, slots)
        del k_write, slots

    for t in (64, 2049):
        q = _bf16_randn(device, (t, h_idx, d_idx), scale=0.02)
        k = _bf16_randn(device, (t, d_idx), scale=0.02)
        w = torch.randn((t, h_idx), dtype=torch.float32, device=device) * 0.05
        _ = glm5_indexer_scores_and_topk_contiguous(q, k, w, top_k=top_k, return_scores=False)
        del q, k, w

    kv_len = 2049
    max_blocks = (kv_len + block_size - 1) // block_size
    for bsz in (1, 8):
        q = _bf16_randn(device, (bsz, h_idx, d_idx), scale=0.02)
        w = torch.randn((bsz, h_idx), dtype=torch.float32, device=device) * 0.05
        bt = torch.arange(max_blocks, dtype=torch.int32, device=device).unsqueeze(0).expand(bsz, -1).contiguous()
        slens = torch.full((bsz,), kv_len, dtype=torch.int32, device=device)
        _ = glm5_indexer_topk_paged(q, k_cache, w, bt, slens, top_k=top_k)
        del q, w, bt, slens

    q_pf = _bf16_randn(device, (64, h_idx, d_idx), scale=0.02)
    w_pf = torch.randn((64, h_idx), dtype=torch.float32, device=device) * 0.05
    bt_pf = torch.arange(max_blocks, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
    slens_pf = torch.tensor([kv_len], dtype=torch.int32, device=device)
    cu_pf = torch.tensor([0, 64], dtype=torch.int32, device=device)
    _ = glm5_indexer_topk_paged(q_pf, k_cache, w_pf, bt_pf, slens_pf, top_k=top_k, cu_seqlens_q=cu_pf)
    del q_pf, w_pf, bt_pf, slens_pf, cu_pf, k_cache

    return {
        "cute_aot_contig_block_q": [4, 8],
        "cute_aot_paged_modes": ["tma64", "tma16", "gather4"],
        "top_k": top_k,
        "block_size": block_size,
    }


def _precompile_glm5_sparse_mla(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.glm5.sparse_mla import (
        GLM5_MLA_DEFAULT_TOPK,
        GLM5_MLA_KV_LORA_RANK,
        GLM5_MLA_NUM_HEADS,
        GLM5_MLA_QK_NOPE_HEAD_DIM,
        GLM5_MLA_QK_ROPE_HEAD_DIM,
        GLM5_MLA_V_HEAD_DIM,
        _BATCHED_PROJ_LEAN_BNS,
        _BATCHED_PROJ_QUACK_SPECS,
        _get_batched_proj_lean_cute_kernel,
        _get_batched_proj_quack_cute_kernel,
        _get_sparse_mla_bwd_cute_kernel,
        _get_sparse_mla_cute_kernel,
        _get_sparse_mla_fp8_recomp_cute_kernel,
        _get_sparse_mla_merge_cute_kernel,
        glm5_mla_absorb_q,
        glm5_mla_project_v,
        glm5_mla_write_kv_cache,
        glm5_sparse_mla_autograd,
        glm5_sparse_mla_forward_contiguous,
        glm5_sparse_mla_forward_paged,
    )

    # Explicitly precompile every SM100 CuTe AOT helper for Absorbed Sparse MLA
    # and MLA batched projections (absorb_q / project_v).
    for is_paged in (False, True):
        for split_kv in (False, True):
            for half_heads in (False, True):
                _get_sparse_mla_cute_kernel(
                    is_paged=is_paged,
                    split_kv=split_kv,
                    half_heads=half_heads,
                )
    _get_sparse_mla_merge_cute_kernel()
    for bn in _BATCHED_PROJ_LEAN_BNS:
        _get_batched_proj_lean_cute_kernel(bn)
    for spec_key in _BATCHED_PROJ_QUACK_SPECS:
        _get_batched_proj_quack_cute_kernel(spec_key)

    h = GLM5_MLA_NUM_HEADS           # 64
    d_nope = GLM5_MLA_KV_LORA_RANK   # 512
    d_rope = GLM5_MLA_QK_ROPE_HEAD_DIM  # 64
    d_qk_nope = GLM5_MLA_QK_NOPE_HEAD_DIM  # 192
    d_v = GLM5_MLA_V_HEAD_DIM        # 256
    d_kv = d_nope + d_rope           # 576
    top_k = GLM5_MLA_DEFAULT_TOPK    # 2048
    sm_scale = (d_qk_nope + d_rope) ** -0.5
    block_size = 64

    w_uk = _bf16_randn(device, (h, d_qk_nope, d_nope), scale=0.02, requires_grad=not forward_only)
    w_uv = _bf16_randn(device, (h, d_nope, d_v), scale=0.02, requires_grad=not forward_only)
    for t in (1, 64, 512):
        qn_raw = _bf16_randn(device, (t, h, d_qk_nope), scale=0.02, requires_grad=not forward_only)
        q_abs = glm5_mla_absorb_q(qn_raw, w_uk)
        v_proj = glm5_mla_project_v(q_abs, w_uv)
        if not forward_only:
            v_proj.backward(torch.ones_like(v_proj))
            w_uk.grad = None
            w_uv.grad = None
        del qn_raw, q_abs, v_proj
    del w_uk, w_uv

    n_blocks = 36
    kv_cache = torch.zeros((n_blocks, block_size, d_kv), dtype=torch.bfloat16, device=device)
    glm5_mla_write_kv_cache(
        _bf16_randn(device, (64, d_nope), scale=0.02),
        _bf16_randn(device, (64, d_rope), scale=0.02),
        kv_cache,
        torch.arange(64, dtype=torch.int32, device=device),
    )

    for t in (1, 64, 512):
        q_nope = _bf16_randn(device, (t, h, d_nope), scale=0.02)
        q_pe = _bf16_randn(device, (t, h, d_rope), scale=0.02)
        kv_lat = _bf16_randn(device, (t, d_kv), scale=0.02)
        topk = torch.full((t, top_k), -1, dtype=torch.int32, device=device)
        cols = torch.arange(t, dtype=torch.int32, device=device)
        topk[:, :t] = cols.unsqueeze(0)
        _ = glm5_sparse_mla_forward_contiguous(q_nope, q_pe, kv_lat, topk, sm_scale, return_lse=False)
        _ = glm5_sparse_mla_forward_contiguous(q_nope, q_pe, kv_lat, topk, sm_scale, return_lse=True)
        del q_nope, q_pe, kv_lat, topk, cols

    kv_len = 2049
    max_blocks = (kv_len + block_size - 1) // block_size
    base_topk = torch.arange(top_k, dtype=torch.int32, device=device)
    for bsz in (1, 8):
        q_nope = _bf16_randn(device, (bsz, h, d_nope), scale=0.02)
        q_pe = _bf16_randn(device, (bsz, h, d_rope), scale=0.02)
        bt = torch.arange(max_blocks, dtype=torch.int32, device=device).unsqueeze(0).expand(bsz, -1).contiguous()
        slens = torch.full((bsz,), kv_len, dtype=torch.int32, device=device)
        topk = base_topk.unsqueeze(0).expand(bsz, -1).contiguous()
        _ = glm5_sparse_mla_forward_paged(q_nope, q_pe, kv_cache, bt, slens, topk, sm_scale)
        del q_nope, q_pe, bt, slens, topk

    q_pf = _bf16_randn(device, (64, h, d_nope), scale=0.02)
    qpe_pf = _bf16_randn(device, (64, h, d_rope), scale=0.02)
    bt_pf = torch.arange(max_blocks, dtype=torch.int32, device=device).unsqueeze(0).contiguous()
    slens_pf = torch.tensor([kv_len], dtype=torch.int32, device=device)
    qsl_pf = torch.tensor([0, 64], dtype=torch.int32, device=device)
    topk_pf = base_topk.unsqueeze(0).expand(64, -1).contiguous()
    _ = glm5_sparse_mla_forward_paged(
        q_pf, qpe_pf, kv_cache, bt_pf, slens_pf, topk_pf, sm_scale, query_start_loc=qsl_pf
    )
    del q_pf, qpe_pf, bt_pf, slens_pf, qsl_pf, topk_pf, base_topk, kv_cache

    if not forward_only:
        _get_sparse_mla_bwd_cute_kernel()
        _get_sparse_mla_fp8_recomp_cute_kernel()
        t_bwd = 64
        q_nope = _bf16_randn(device, (t_bwd, h, d_nope), scale=0.02, requires_grad=True)
        q_pe = _bf16_randn(device, (t_bwd, h, d_rope), scale=0.02, requires_grad=True)
        kv_lat = _bf16_randn(device, (t_bwd, d_kv), scale=0.02, requires_grad=True)
        cu = torch.tensor([0, 32, 64], dtype=torch.int32, device=device)
        topk = torch.full((t_bwd, top_k), -1, dtype=torch.int32, device=device)
        cols32 = torch.arange(32, dtype=torch.int32, device=device)
        topk[:, :32] = cols32.unsqueeze(0)
        out_bwd = glm5_sparse_mla_autograd(q_nope, q_pe, kv_lat, topk, sm_scale, cu_seqlens_q=cu, cu_seqlens_k=cu)
        out_bwd.backward(torch.ones_like(out_bwd))
        del q_nope, q_pe, kv_lat, cu, topk, cols32, out_bwd

    return {"heads": h, "kv_lora_rank": d_nope, "top_k": top_k, "forward_only": forward_only}


def _precompile_glm5_logprob(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.logprob.selected_backward import (
        selected_logprob_first_order_vjp,
    )
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        GLM5_VOCAB_SIZE,
        launch_sm100_selected_logprobs,
        launch_sm100_tempered_selected_logprobs,
    )
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp,
        selected_logprob_logits_vjp_fast,
        selected_logprob_tempered_vjp_fast,
    )

    vocab_size = GLM5_VOCAB_SIZE
    for rows in (1, 4, 16, 128, 4097):
        logits = _bf16_randn(device, (rows, vocab_size))
        ids = torch.randint(0, vocab_size, (rows,), dtype=torch.int64, device=device)
        temps = torch.ones((rows,), dtype=torch.float32, device=device)
        out_lp = torch.empty((rows,), dtype=torch.float32, device=device)
        launch_sm100_selected_logprobs(
            logits, ids, out_lp, num_token_ids=1, max_contiguous_4=True, scalar_topk=True
        )
        launch_sm100_selected_logprobs(
            logits, ids.unsqueeze(1), out_lp.unsqueeze(1), num_token_ids=1, max_contiguous_4=False, scalar_topk=False
        )
        launch_sm100_tempered_selected_logprobs(logits, ids, temps, out_lp)
        del logits, ids, temps, out_lp

    if not forward_only:
        for rows in (4, 128):
            labels = torch.randint(0, vocab_size, (rows,), dtype=torch.int64, device=device)
            grad_sel = torch.randn((rows,), dtype=torch.float32, device=device)
            temps = torch.ones((rows,), dtype=torch.float32, device=device)
            for dtype in (torch.bfloat16, torch.float32):
                logits = torch.randn((rows, vocab_size), dtype=dtype, device=device)
                _ = selected_logprob_logits_vjp(logits, labels, grad_sel)
                _ = selected_logprob_logits_vjp_fast(logits, labels, grad_sel)
                _ = selected_logprob_tempered_vjp_fast(logits, labels, grad_sel, temps)
                del logits
            if rows == 4:
                probs = torch.rand((rows, vocab_size), dtype=torch.float32, device=device)
                for out_dtype in (torch.bfloat16, torch.float32):
                    _ = selected_logprob_first_order_vjp(probs, labels, grad_sel, out_dtype)
                del probs
            del labels, grad_sel, temps

    aux_metrics = _warm_selected_logprob_aux_suite(
        device,
        vocab_size,
        max_contiguous_4=True,
        tempered=(False, True),
        forward_only=forward_only,
    )
    return {"vocab_size": vocab_size, "forward_only": forward_only, "aux_metrics": aux_metrics}


# ---------------------------------------------------------------------------
# Inkling-2-Small suites
# ---------------------------------------------------------------------------


def _precompile_inkling2_linear(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.dist_p2p import (
        _get_sm100_p2p_allreduce_runner,
        launch_tree_reduce,
    )
    from invariant_kernel.kernels.common.fp8.linear import (
        sm100_fp8_linear_cute_prepare,
        sm100_fp8_linear_forward,
    )
    from invariant_kernel.kernels.common.fp8.quant import (
        FP8_BWD_SCALE_FLOOR,
        _get_sm100_act_quant_packed_runner,
        _get_sm100_weight_quant_runner,
        fp8_quantize_weight_128x128,
    )
    from invariant_kernel.kernels.common.fp8.tp_tree_cute import (
        sm100_fp8_tp_tree_cute_prepare,
    )
    from invariant_kernel.integrations.transformers.inkling2.modeling import (
        _INKLING2_SM100_DISPATCH_BY_NK,
        _load_inkling2_sm100_deep_gemm,
    )
    from invariant_kernel.integrations.vllm.inkling2.attention import (
        _INKLING2_VLLM_SM100_DISPATCH_BY_NK,
    )
    from invariant_kernel.kernels.common.linear.deep_gemm_loader import load_deep_gemm
    from invariant_kernel.kernels.inkling2.router import precompile_inkling2_router_sm100

    dg = load_deep_gemm(
        consumer_label="Inkling-2 linear",
        allow_vllm_vendored=True,
        require_bf16_gemm_nt=True,
    )
    unique_dense_specs, _, _ = _warm_linear_dispatch_tables(
        device,
        (
            *_INKLING2_SM100_DISPATCH_BY_NK.items(),
            *_INKLING2_VLLM_SM100_DISPATCH_BY_NK.items(),
        ),
        _load_inkling2_sm100_deep_gemm,
        deepgemm_keys=("dg_nk",),
    )
    router_aot = precompile_inkling2_router_sm100(device=device, forward_only=forward_only)
    sm100_fp8_linear_cute_prepare(device, forward_only=forward_only)
    sm100_fp8_tp_tree_cute_prepare(
        device,
        tp_sizes=(2, 4, 8),
        include_f32_weight=not forward_only,
    )

    m_probe = 64
    bf16_shapes: tuple[tuple[int, int], ...] = (
        (6144, 4608),     # q_proj / gate_attn full (48 * 128)
        (768, 4608),      # q_proj / gate_attn TP=8; r_proj full (48 * 16)
        (1024, 4608),     # k_proj / v_proj full (8 * 128)
        (128, 4608),      # k_proj / v_proj TP=8 (1 * 128)
        (128, 4608),      # r_proj TP=8 padded 96 -> 128
        (4608, 6144),     # o_proj full
        (4608, 768),      # o_proj TP=8 (K_leaf=768, N=4608)
        (64, 4608),       # wr_du / attn_sink_proj padded 32/48 -> 64
        (384, 4608),      # MoE router gate (E=384)
        (200064, 4608),   # lm_head full (64-aligned)
        (25024, 4608),    # lm_head TP=8 shard (64-aligned)
    )
    for n_out, k_in in dict.fromkeys(bf16_shapes):
        x = _bf16_randn(device, (m_probe, k_in), scale=0.02)
        w = _bf16_randn(device, (n_out, k_in), scale=0.02)
        out = torch.empty((m_probe, n_out), dtype=torch.bfloat16, device=device)
        dg.bf16_gemm_nt(x, w, out, compiled_dims="nk")
        del x, w, out

    _get_sm100_act_quant_packed_runner()
    if not forward_only:
        _get_sm100_act_quant_packed_runner(amax_floor=FP8_BWD_SCALE_FLOOR)
    for in_f32 in ((False,) if forward_only else (False, True)):
        _get_sm100_weight_quant_runner(in_f32)
    _get_sm100_weight_quant_runner(False, use_256ld=True)

    fp8_shapes: tuple[tuple[int, int], ...] = (
        (6144, 4608),     # q_proj / gate_attn full
        (1024, 4608),     # k_proj / v_proj full
        (768, 4608),      # q_proj / gate_attn TP=8
        (4608, 6144),     # o_proj full
        (4608, 768),      # o_proj TP=8
    )
    for n_out, k_in in fp8_shapes:
        w = _bf16_randn(device, (n_out, k_in), scale=0.02)
        w_q, w_s = fp8_quantize_weight_128x128(w, use_ue8m0=True)
        for m_p in (64, 512):
            x = _bf16_randn(device, (m_p, k_in), scale=0.02)
            _ = sm100_fp8_linear_forward(x, w_q, w_s, use_ue8m0=True)
            del x
        del w, w_q, w_s

    p2p_ar_world_sizes, p2p_ar_protocols = (8,), (0, 1, 2, 3)
    p2p_ar_modes = ((False, False), (True, False), (False, True))
    p2p_ar_variants = 0
    for ws in p2p_ar_world_sizes:
        for rank in range(ws):
            for protocol in p2p_ar_protocols:
                num_threads = 1024 if protocol == 3 else 512
                for has_residual, has_pre_addend in p2p_ar_modes:
                    _get_sm100_p2p_allreduce_runner(
                        ws,
                        rank,
                        num_threads=num_threads,
                        protocol=protocol,
                        has_residual=has_residual,
                        has_pre_addend=has_pre_addend,
                    )
                    p2p_ar_variants += 1
        reduced = torch.empty((64, 4608), dtype=torch.bfloat16, device=device)
        launch_tree_reduce(_bf16_randn(device, (ws, 64, 4608)), reduced)
        del reduced

    return {
        "bf16_deepgemm_shapes": [list(s) for s in bf16_shapes],
        "bf16_cute_specs": unique_dense_specs,
        "router_sm100_aot": router_aot,
        "fp8_linear_shapes": [list(s) for s in fp8_shapes],
        "p2p_allreduce_world_sizes": list(p2p_ar_world_sizes),
        "p2p_allreduce_variants": p2p_ar_variants,
        "forward_only": forward_only,
    }


def _precompile_inkling2_moe(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.fp8.moe import (
        _get_combine_k8_runner,
        _get_prep_a1_runner,
        _get_swiglu_quant_fc1_runner,
        _get_swiglu_quant_runner,
        sm100_fp8_swiglu_moe_forward,
        sm100_fp8_swiglu_moe_forward_routed,
    )
    from invariant_kernel.kernels.common.fp8.moe_backward import (
        sm100_fp8_moe_backward_cute_prepare,
    )
    from invariant_kernel.kernels.common.fp8.quant import (
        FP8_BWD_SCALE_FLOOR,
        fp8_quantize_weight_128x128,
    )
    from invariant_kernel.kernels.common.fp8.small_m_cute import (
        sm100_fp8_small_m_cute_prepare,
    )
    from invariant_kernel.kernels.common.moe.ep_all2all import (
        _get_sm100_ep_remote_leaf_reduce_k8_runner,
        _get_sm100_ep_stream_runner,
        _get_sm100_ep_wait_admit_runner,
        _get_sm100_fp8_ep_gather_prequant_a1_runner,
        _get_sm100_fp8_ep_quant_pack_local_runner,
        _get_sm100_fp8_ep_quant_scatter_a1_runner,
        _get_sm100_fp8_ep_swiglu_quant_runner,
    )
    from invariant_kernel.kernels.common.moe.sm100_swiglu import (
        INKLING2_GATE_SOFTCAP,
        INKLING2_UP_SOFTCAP,
        _patch_quack_sm100,
        sm100_cast_expert_weights_bf16,
        sm100_swiglu_moe_forward,
        sm100_swiglu_moe_forward_with_state,
    )
    from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
        sm100_swiglu_moe_backward_from_state,
    )
    from invariant_kernel.kernels.inkling2.moe import inkling2_moe_forward
    from invariant_kernel.kernels.inkling2.router import inkling2_moe_router

    _patch_quack_sm100()
    for has_src_idx in (False, True):
        _get_sm100_ep_stream_runner(has_src_idx)
    for lpr in (1, 2):
        _get_sm100_ep_remote_leaf_reduce_k8_runner(lpr)
    _get_sm100_ep_wait_admit_runner()
    _get_sm100_fp8_ep_swiglu_quant_runner()
    _get_sm100_fp8_ep_swiglu_quant_runner(INKLING2_GATE_SOFTCAP, INKLING2_UP_SOFTCAP)
    _get_sm100_fp8_ep_quant_scatter_a1_runner()
    _get_sm100_fp8_ep_quant_pack_local_runner()
    if not forward_only:
        _get_sm100_fp8_ep_quant_pack_local_runner(amax_floor=FP8_BWD_SCALE_FLOOR)
    _get_sm100_fp8_ep_gather_prequant_a1_runner()

    h = 4608
    inter = 2304
    num_experts = 384
    local_e = 48  # EP=8 local shard of E=384
    k = 8

    # Warm Inkling-2-Small sigmoid+bias log-space router (E=384, H=4608, K=8).
    router_w = _bf16_randn(device, (num_experts, h), scale=0.02)
    router_bias = torch.zeros((num_experts,), dtype=torch.float32, device=device)
    for t in (1, 64, 512):
        _ = inkling2_moe_router(_bf16_randn(device, (t, h), scale=0.02), router_w, router_bias)
    del router_w, router_bias

    # BF16 routed MoE (E_local=48, H=4608, I=2304, K=8, SiTU gate_cap=4/up_cap=25).
    w13 = _bf16_randn(device, (local_e, 2 * inter, h), scale=0.02)
    w2 = _bf16_randn(device, (local_e, h, inter), scale=0.02)
    _ = sm100_cast_expert_weights_bf16(w13[:4].float().contiguous(), w2[:4].float().contiguous())

    # Cover every reachable gemma4_sort_v2_scan_cu_kernel BLOCK_T constexpr
    # (2, 4, 8, 16, 32) at tpb=64 (m<=2048: n_tiles=1, 4, 8, 16, 32) plus the
    # large-M tpb=128 schedule (m=4096 > 2048) used during batched prefill.
    fwd_ms = (1, 64, 256, 512, 1024, 2048, 4096)
    for m in fwd_ms:
        x = _bf16_randn(device, (m, h), scale=0.02)
        ids, weights = _make_moe_routes(device, m, local_e, k)
        _ = inkling2_moe_forward(x, w13, w2, weights, ids, fp8_w8a8=False)
        _ = sm100_swiglu_moe_forward(x, w13, w2, weights, ids)
        del x, ids, weights

    bwd_ms: tuple[int, ...] = ()
    if not forward_only:
        bwd_ms = (512, 2048)
        for m in bwd_ms:
            x = _bf16_randn(device, (m, h), scale=0.02)
            dy = _bf16_randn(device, (m, h), scale=0.02)
            ids, weights_f32 = _make_moe_routes(device, m, local_e, k)
            _, state = sm100_swiglu_moe_forward_with_state(
                x, w13, w2, weights_f32.to(torch.bfloat16), ids
            )
            _warm_swiglu_bwd_needs(
                state, dy, sm100_swiglu_moe_backward_from_state, include_partial_needs=(m == 2048)
            )
            del x, dy, ids, weights_f32, state

    sm100_fp8_small_m_cute_prepare(device)
    sm100_fp8_small_m_cute_prepare(
        device,
        gate_softcap=INKLING2_GATE_SOFTCAP,
        up_softcap=INKLING2_UP_SOFTCAP,
    )
    for use_prequant in (False, True):
        for sort_mode in (0, 1, 2):
            _get_prep_a1_runner(use_prequant=use_prequant, sort_mode=sort_mode)
    _get_swiglu_quant_runner()
    _get_swiglu_quant_runner(INKLING2_GATE_SOFTCAP, INKLING2_UP_SOFTCAP)
    if not forward_only:
        _get_swiglu_quant_fc1_runner()
        _get_swiglu_quant_fc1_runner(INKLING2_GATE_SOFTCAP, INKLING2_UP_SOFTCAP)
        sm100_fp8_moe_backward_cute_prepare(
            device,
            situ_softcaps=((INKLING2_GATE_SOFTCAP, INKLING2_UP_SOFTCAP),),
        )
    _get_combine_k8_runner()

    w13_q, w13_s = fp8_quantize_weight_128x128(w13, use_ue8m0=True)
    w2_q, w2_s = fp8_quantize_weight_128x128(w2, use_ue8m0=True)
    del w13, w2

    fp8_moe_ms = (1, 32, 64, 512, 2048)
    for m in fp8_moe_ms:
        x = _bf16_randn(device, (m, h), scale=0.02)
        ids, weights = _make_moe_routes(device, m, local_e, k)
        _ = inkling2_moe_forward(
            x,
            w13_q,
            w2_q,
            weights,
            ids,
            fp8_w8a8=True,
            use_ue8m0=True,
            gate_up_scale=w13_s,
            down_scale=w2_s,
        )
        _ = sm100_fp8_swiglu_moe_forward(x, w13_q, w13_s, w2_q, w2_s, weights, ids, use_ue8m0=True)
        del x, ids, weights
    for m in (1, 32, 64):
        x = _bf16_randn(device, (m, h), scale=0.02)
        ids_ep, weights_ep = _make_moe_routes(device, m, num_experts, k)
        _ = sm100_fp8_swiglu_moe_forward(
            x,
            w13_q,
            w13_s,
            w2_q,
            w2_s,
            weights_ep,
            ids_ep,
            use_ue8m0=True,
            expert_offset=0,
            num_total_experts=num_experts,
        )
        del x, ids_ep, weights_ep
    for n_recv in (512, 2048):
        x_r = _bf16_randn(device, (n_recv, h), scale=0.02)
        ids_r, _ = _make_moe_routes(device, n_recv, local_e, 1)
        _ = sm100_fp8_swiglu_moe_forward_routed(
            x_r, w13_q, w13_s, w2_q, w2_s, ids_r, use_ue8m0=True, mask_invalid=False
        )
        del x_r, ids_r
    del w13_q, w13_s, w2_q, w2_s

    return {
        "num_experts": num_experts,
        "local_e": local_e,
        "hidden_size": h,
        "moe_intermediate_size": inter,
        "forward_m_buckets": list(fwd_ms),
        "backward_m_buckets": list(bwd_ms),
        "fp8_moe_m_buckets": list(fp8_moe_ms),
        "forward_only": forward_only,
    }


def _precompile_inkling2_norm_attn_res(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.rms_norm import (
        SM100_RMS_NORM_WIDTHS,
        precompile_sm100_rms_norm_4608,
        sm100_rms_norm_backward,
        sm100_rms_norm_forward,
    )
    from invariant_kernel.kernels.inkling2.attn_res import inkling2_attn_res
    from invariant_kernel.kernels.inkling2.spec import INKLING2_SMALL_SPEC, RMS_NORM_EPS

    cute_rms_4608_count = precompile_sm100_rms_norm_4608(device=device)
    h = INKLING2_SMALL_SPEC.hidden_size  # 4608
    warmed_rms: list[int] = []
    if h in SM100_RMS_NORM_WIDTHS:
        warmed_rms.append(h)
        w = _bf16_randn(device, (h,))
        for rows in (1, 64, 512):
            x = _bf16_randn(device, (rows, h))
            _ = sm100_rms_norm_forward(
                x, w, RMS_NORM_EPS, zero_centered=False, use_rsqrt=True, use_gemma_sum=True
            )
            del x
        if not forward_only:
            w_f32 = torch.randn((h,), dtype=torch.float32, device=device)
            for w_bwd in (w, w_f32):
                for rows in (16, 512):
                    x, dy = _bf16_randn(device, (rows, h)), _bf16_randn(device, (rows, h))
                    for need_w in (True, False):
                        _ = sm100_rms_norm_backward(
                            x,
                            dy,
                            w_bwd,
                            RMS_NORM_EPS,
                            needs_input_grad=True,
                            needs_weight_grad=need_w,
                            zero_centered=False,
                            round_weight_to_input=False,
                        )
                    del x, dy
            del w_f32
        del w

    # Warm Block AttnRes SM100 CuTe AOT across all N=1..9 sources (48L uses 8 blocks + 1 partial),
    # Q=1 (with/without addend) & Q=3 (layer attn norm), and BF16/FP32 norm weights.
    attn_res_ns = tuple(range(1, 10))
    for n_src in attn_res_ns:
        q_w1 = torch.randn((h,), dtype=torch.float32, device=device) * 0.02
        q_w3 = torch.randn((3, h), dtype=torch.float32, device=device) * 0.02
        nw_bf16 = _bf16_randn(device, (h,))
        nw_f32 = torch.randn((h,), dtype=torch.float32, device=device)
        nw3_bf16 = _bf16_randn(device, (3, h))
        nw3_f32 = torch.randn((3, h), dtype=torch.float32, device=device)
        srcs64 = [_bf16_randn(device, (64, h), scale=0.05) for _ in range(n_src)]
        add64 = _bf16_randn(device, (64, h), scale=0.05)
        for nw_1, nw_3 in ((nw_bf16, nw3_bf16), (nw_f32, nw3_f32)):
            for use_add in (False, True):
                add_t = add64 if use_add else None
                for q_pre in (False, True):
                    if not forward_only and not q_pre:
                        s_g = [s.detach().clone().requires_grad_(True) for s in srcs64]
                        q_g = q_w1.detach().clone().requires_grad_(True)
                        nw_g = nw_1.detach().clone().requires_grad_(True)
                        a_g = (
                            add_t.detach().clone().requires_grad_(True)
                            if add_t is not None
                            else None
                        )
                        y = inkling2_attn_res(
                            s_g, q_g, nw_g, last_addend=a_g, query_prescaled=q_pre
                        )
                        y.backward(torch.ones_like(y))
                        del s_g, q_g, nw_g, a_g, y
                    else:
                        _ = inkling2_attn_res(
                            srcs64, q_w1, nw_1, last_addend=add_t, query_prescaled=q_pre
                        )
            for q_pre in (False, True):
                if not forward_only and not q_pre:
                    s_g = [s.detach().clone().requires_grad_(True) for s in srcs64]
                    q_g = q_w3.detach().clone().requires_grad_(True)
                    nw_g = nw_3.detach().clone().requires_grad_(True)
                    y = inkling2_attn_res(s_g, q_g, nw_g, query_prescaled=q_pre)
                    y.backward(torch.ones_like(y))
                    del s_g, q_g, nw_g, y
                else:
                    _ = inkling2_attn_res(srcs64, q_w3, nw_3, query_prescaled=q_pre)
        del q_w1, q_w3, nw_bf16, nw_f32, nw3_bf16, nw3_f32, srcs64, add64

    return {
        "rms_widths": warmed_rms,
        "cute_rms_4608_binaries": cute_rms_4608_count,
        "attn_res_ns": list(attn_res_ns),
        "hidden_size": h,
        "forward_only": forward_only,
    }


def _precompile_inkling2_sconv(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.inkling2.sconv import (
        inkling2_dynamic_sconv_paged,
        inkling2_dynamic_sconv_varlen,
        inkling2_dynamic_sconv_with_proj,
        inkling2_dynamic_tap_proj,
        inkling2_static_sconv_paged,
        inkling2_static_sconv_varlen,
    )

    block_size = 16
    num_blocks = 8
    num_heads = 8
    head_dim = 128

    # Static ShortConv varlen (C=1024 KV/value streams, C=4608 hidden stream; BF16 & FP32 weights;
    # with/without fused residual+addend) & paged.
    static_channels = (1024, 4608)
    for ch in static_channels:
        for w_dtype in (torch.bfloat16, torch.float32):
            w = torch.randn((ch, 4), dtype=w_dtype, device=device) * 0.1
            for t in (1, 64, 512):
                req_g = not forward_only and t == 64
                x = _bf16_randn(device, (t, ch), scale=0.05, requires_grad=req_g)
                w_run = w.detach().clone().requires_grad_(req_g) if req_g else w
                cu = torch.tensor([0, t], dtype=torch.int32, device=device)
                y = inkling2_static_sconv_varlen(x, w_run, cu_seqlens=cu)
                if req_g:
                    y.backward(torch.ones_like(y))
                if t == 64 and ch == 4608:
                    add_t = _bf16_randn(device, (t, ch), scale=0.05)
                    res_t = _bf16_randn(device, (t, ch), scale=0.05)
                    _ = inkling2_static_sconv_varlen(
                        x.detach(), w, cu_seqlens=cu, addend=add_t, residual=res_t
                    )
                    del add_t, res_t
                del x, w_run, cu, y
            del w

    # Paged static + dynamic ShortConv over InklingConvState cache [B, H=8, block_size=16, D=1024].
    sconv_cache = torch.zeros(
        (num_blocks, num_heads, block_size, 1024), dtype=torch.bfloat16, device=device
    )
    w_kv_static = _bf16_randn(device, (1024, 4), scale=0.1)
    w_kv_dyn = _bf16_randn(device, (4, 1024), scale=0.1)
    w_dyn_proj = _bf16_randn(device, (32, 4608), scale=0.02)
    bt = torch.arange(num_blocks, dtype=torch.int32, device=device).unsqueeze(0)
    for t in (1, 64):
        x_kv = _bf16_randn(device, (t, 1024), scale=0.05)
        x_h = _bf16_randn(device, (t, 4608), scale=0.05)
        pos = torch.arange(t, dtype=torch.int32, device=device)
        seq_idx = torch.zeros((t,), dtype=torch.int32, device=device)
        slots = torch.arange(t, dtype=torch.int32, device=device)
        q_start = torch.tensor([0, t], dtype=torch.int32, device=device)
        _ = inkling2_static_sconv_paged(
            x_kv, w_kv_static, sconv_cache, pos, bt, seq_idx, slots, q_start, stream_offset=0, stream_width=head_dim
        )
        dyn = inkling2_dynamic_tap_proj(x_h, w_dyn_proj)
        _ = inkling2_dynamic_sconv_paged(
            x_kv, w_kv_dyn, dyn, sconv_cache, pos, bt, seq_idx, slots, q_start,
            stream_offset=head_dim, stream_width=head_dim, head_dim=head_dim,
        )
        cu = torch.tensor([0, t], dtype=torch.int32, device=device)
        _ = inkling2_dynamic_sconv_varlen(x_kv, w_kv_dyn, dyn, cu_seqlens=cu, head_dim=head_dim)
        if not forward_only and t == 64:
            for w_dyn_dt in (torch.bfloat16, torch.float32):
                x_kv_g = x_kv.detach().clone().requires_grad_(True)
                x_h_g = x_h.detach().clone().requires_grad_(True)
                w_dyn_g = w_kv_dyn.to(w_dyn_dt).detach().clone().requires_grad_(True)
                y_dyn = inkling2_dynamic_sconv_with_proj(
                    x_kv_g, x_h_g, w_dyn_g, w_dyn_proj, cu_seqlens=cu, head_dim=head_dim
                )
                y_dyn.backward(torch.ones_like(y_dyn))
                del x_kv_g, x_h_g, w_dyn_g, y_dyn
        del x_kv, x_h, pos, seq_idx, slots, q_start, dyn, cu
    del sconv_cache, w_kv_static, w_kv_dyn, w_dyn_proj, bt

    return {
        "static_channels": list(static_channels),
        "dynamic_channels": 1024,
        "head_dim": head_dim,
        "forward_only": forward_only,
    }


def _precompile_inkling2_attention(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.inkling2.attention import (
        allocate_inkling2_decode_workspace,
        inkling2_attention,
        inkling2_attention_decode_paged,
        inkling2_attention_forward_paged,
        inkling2_attention_forward_varlen,
        precompile_inkling2_attention_cute,
    )
    from invariant_kernel.kernels.inkling2.prologue import inkling2_attention_prologue
    from invariant_kernel.kernels.inkling2.spec import D, D_REL, GQA, REL_EXTENT, W_SWA

    cute_attn_counts = precompile_inkling2_attention_cute(
        device=device,
        page_sizes=(16, 64, 256),
        include_otf_rel=True,
        include_bwd=(not forward_only),
    )

    # Warm both TP=8 local (6Q/1KV) and full (48Q/8KV) head layouts, local SWA + global full,
    # covering BOTH materialized rel_logits and Wave-2 zero-mRel/mDRel OTF (r_eff, rel_proj).
    page_size = 64
    head_configs = ((6, 1), (48, 8))
    for hq, hkv in head_configs:
        q_scale = torch.ones((hq, D), dtype=torch.bfloat16, device=device)
        r_scale = torch.ones((hq, D_REL), dtype=torch.bfloat16, device=device)
        rel_proj = _bf16_randn(device, (D_REL, REL_EXTENT), scale=0.02)
        rel_proj_colmajor = rel_proj.transpose(0, 1).contiguous().transpose(0, 1)

        for is_local in (True, False):
            # Varlen prefill/training forward + tiled prologue (materialized & OTF).
            for t in (64, 257):
                q_in = _bf16_randn(device, (t, hq, D), scale=0.05)
                k_in = _bf16_randn(device, (t, hkv, D), scale=0.05)
                v_in = _bf16_randn(device, (t, hkv, D), scale=0.05)
                r_in = _bf16_randn(device, (t, hq, D_REL), scale=0.05)
                gate = _bf16_randn(device, (t, hq, D), scale=0.05)
                sinks_t = torch.zeros((t, hq), dtype=torch.bfloat16, device=device)
                pos = torch.arange(t, dtype=torch.int32, device=device)
                cu = torch.tensor([0, t], dtype=torch.int32, device=device)
                for materialize_rel in (True, False):
                    q, k, v, rel_or_r, _ = inkling2_attention_prologue(
                        q_in,
                        k_in,
                        v_in,
                        r_in,
                        q_scale,
                        r_scale,
                        rel_proj,
                        pos,
                        is_full_layer=not is_local,
                        materialize_rel_logits=materialize_rel,
                    )
                    _ = inkling2_attention_forward_varlen(
                        q,
                        k,
                        v,
                        rel_or_r if materialize_rel else None,
                        sinks_t,
                        gate,
                        r_eff=None if materialize_rel else rel_or_r,
                        rel_proj=None if materialize_rel else rel_proj,
                        cu_seqlens_q=cu,
                        cu_seqlens_k=cu,
                        max_seqlen_q=t,
                        is_local=is_local,
                        window_size=W_SWA,
                    )
                    del q, k, v, rel_or_r
                del q_in, k_in, v_in, r_in, gate, sinks_t, pos, cu

            # Paged prefill + paged decode (single-CTA & split-KV) on TP=8 (6Q/1KV) head slice
            # for both materialized and OTF (zero-copy col-major rel_proj view).
            if hq == 6:
                kv_len = 1089
                n_pages = (kv_len + page_size - 1) // page_size
                k_cache = _bf16_randn(device, (n_pages, page_size, hkv, D), scale=0.05)
                v_cache = _bf16_randn(device, (n_pages, page_size, hkv, D), scale=0.05)
                bt = torch.arange(n_pages, dtype=torch.int32, device=device).unsqueeze(0)
                seq_k = torch.tensor([kv_len], dtype=torch.int32, device=device)

                q_pf = _bf16_randn(device, (64, hq, D), scale=0.05)
                rel_pf = _bf16_randn(device, (64, hq, REL_EXTENT), scale=0.02)
                r_eff_pf = _bf16_randn(device, (64, hq, D_REL), scale=0.05)
                sinks_pf = torch.zeros((64, hq), dtype=torch.bfloat16, device=device)
                gate_pf = _bf16_randn(device, (64, hq, D), scale=0.05)
                cu_pf = torch.tensor([0, 64], dtype=torch.int32, device=device)
                for use_otf in (False, True):
                    _ = inkling2_attention_forward_paged(
                        q_pf,
                        k_cache,
                        v_cache,
                        None if use_otf else rel_pf,
                        sinks_pf,
                        bt,
                        seq_k,
                        gate_pf,
                        r_eff=r_eff_pf if use_otf else None,
                        rel_proj=rel_proj_colmajor if use_otf else None,
                        cu_seqlens_q=cu_pf,
                        max_seqlen_q=64,
                        is_local=is_local,
                        window_size=W_SWA,
                    )
                del q_pf, rel_pf, r_eff_pf, sinks_pf, gate_pf, cu_pf

                q_dec = _bf16_randn(device, (1, hq, D), scale=0.05)
                rel_dec = _bf16_randn(device, (1, hq, REL_EXTENT), scale=0.02)
                r_eff_dec = _bf16_randn(device, (1, hq, D_REL), scale=0.05)
                sinks_dec = torch.zeros((1, hq), dtype=torch.bfloat16, device=device)
                gate_dec = _bf16_randn(device, (1, hq, D), scale=0.05)
                ws = allocate_inkling2_decode_workspace(
                    1, hq, kv_len, device=device, head_dim=D, is_local=is_local, window_size=W_SWA
                )
                for use_otf in (False, True):
                    for force_split in (False, True):
                        _ = inkling2_attention_decode_paged(
                            q_dec,
                            k_cache,
                            v_cache,
                            None if use_otf else rel_dec,
                            sinks_dec,
                            bt,
                            seq_k,
                            gate_dec,
                            r_eff=r_eff_dec if use_otf else None,
                            rel_proj=rel_proj_colmajor if use_otf else None,
                            is_local=is_local,
                            window_size=W_SWA,
                            max_kv_len=kv_len,
                            workspace=ws,
                            force_split=force_split,
                        )
                del q_dec, rel_dec, r_eff_dec, sinks_dec, gate_dec, ws, k_cache, v_cache, bt, seq_k

            # Warm differentiable prologue + attention backward on BOTH 6Q/1KV and 48Q/8KV
            # (Triton HQ_C=6/48 preprocess, L2-clip & materialized fallback bwd + SM100 CuTe OTF bwd).
            if not forward_only:
                t_bwd = 128
                cu_b = torch.tensor([0, 64, t_bwd], dtype=torch.int32, device=device)
                pos_b = torch.arange(t_bwd, dtype=torch.int32, device=device)
                for materialize_rel in (True, False):
                    q_raw_b = _bf16_randn(device, (t_bwd, hq, D), scale=0.05, requires_grad=True)
                    k_raw_b = _bf16_randn(device, (t_bwd, hkv, D), scale=0.05, requires_grad=True)
                    v_raw_b = _bf16_randn(device, (t_bwd, hkv, D), scale=0.05, requires_grad=True)
                    r_raw_b = _bf16_randn(device, (t_bwd, hq, D_REL), scale=0.05, requires_grad=True)
                    qs_b = q_scale.detach().clone().requires_grad_(True)
                    rs_b = r_scale.detach().clone().requires_grad_(True)
                    rp_b = rel_proj.detach().clone().requires_grad_(True)
                    sinks_b = torch.zeros((t_bwd, hq), dtype=torch.bfloat16, device=device, requires_grad=True)
                    gate_b = _bf16_randn(device, (t_bwd, hq, D), scale=0.05, requires_grad=True)
                    q_b, k_b, v_b, rel_or_r_b, _ = inkling2_attention_prologue(
                        q_raw_b,
                        k_raw_b,
                        v_raw_b,
                        r_raw_b,
                        qs_b,
                        rs_b,
                        rp_b,
                        pos_b,
                        is_full_layer=not is_local,
                        materialize_rel_logits=materialize_rel,
                    )
                    out_b = inkling2_attention(
                        q_b,
                        k_b,
                        v_b,
                        rel_or_r_b if materialize_rel else None,
                        sinks_b,
                        gate_b,
                        r_eff=None if materialize_rel else rel_or_r_b,
                        rel_proj=None if materialize_rel else rp_b,
                        cu_seqlens_q=cu_b,
                        cu_seqlens_k=cu_b,
                        max_seqlen_q=64,
                        max_seqlen_k=64,
                        is_local=is_local,
                        window_size=W_SWA,
                    )
                    out_b.backward(torch.ones_like(out_b))
                    del q_raw_b, k_raw_b, v_raw_b, r_raw_b, qs_b, rs_b, rp_b, sinks_b, gate_b
                    del q_b, k_b, v_b, rel_or_r_b, out_b
                del cu_b, pos_b

        del q_scale, r_scale, rel_proj, rel_proj_colmajor

    return {
        "head_configs": [list(c) for c in head_configs],
        "head_dim": D,
        "cute_attn_binaries": cute_attn_counts,
        "otf_rel_warmed": True,
        "gqa": GQA,
        "window_size": W_SWA,
        "forward_only": forward_only,
    }


def _precompile_inkling2_vision(device: Any, *, forward_only: bool) -> dict[str, Any]:
    del forward_only  # Perception Encoder ViT is frozen in RL (inference-only).
    import torch

    from invariant_kernel.kernels.inkling2.vision import (
        build_inkling2_vit_metadata,
        inkling2_vit_attention_varlen,
        inkling2_vit_bias_gelu_exact,
        inkling2_vit_layernorm,
        inkling2_vit_layerscale_residual_add,
        inkling2_vit_linear,
        prewarm_inkling2_vit_sm100_fa4,
    )

    _ = build_inkling2_vit_metadata([[1, 16, 16]], device=device)
    vit_shapes: tuple[tuple[int, int], ...] = (
        (1024, 1200),
        (1024, 1024),
        (3072, 1024),
        (4096, 1024),
        (1024, 4096),
        (4096, 4096),
        (4608, 4096),
    )
    for n_out, k_in in vit_shapes:
        x = _bf16_randn(device, (64, k_in), scale=0.02)
        w = _bf16_randn(device, (n_out, k_in), scale=0.02)
        _ = inkling2_vit_linear(x, w)
        del x, w

    ln_w = _bf16_randn(device, (1024,))
    ln_b = _bf16_randn(device, (1024,))
    gamma = _bf16_randn(device, (1024,), scale=0.1)
    for t in (65, 257):
        x = _bf16_randn(device, (t, 1024), scale=0.05)
        u = _bf16_randn(device, (t, 1024), scale=0.05)
        _ = inkling2_vit_layernorm(x, ln_w, ln_b)
        _ = inkling2_vit_layerscale_residual_add(x, u, gamma)
        _ = inkling2_vit_bias_gelu_exact(_bf16_randn(device, (t, 4096), scale=0.05))
        q = _bf16_randn(device, (t, 16, 64), scale=0.05)
        k = _bf16_randn(device, (t, 16, 64), scale=0.05)
        v = _bf16_randn(device, (t, 16, 64), scale=0.05)
        cu = torch.tensor([0, t], dtype=torch.int32, device=device)
        _ = inkling2_vit_attention_varlen(q, k, v, cu, max_seqlen=t)
        del x, u, q, k, v, cu
    warmed_fa4_regimes = prewarm_inkling2_vit_sm100_fa4(device)
    del ln_w, ln_b, gamma

    return {
        "vit_linear_shapes": [list(s) for s in vit_shapes],
        "vit_heads": 16,
        "vit_head_dim": 64,
        "vit_fa4_regimes": list(warmed_fa4_regimes),
    }


def _precompile_inkling2_logprob(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.integrations.transformers.inkling2.chunked_output import (
        INKLING2_HEAD_BWD_VOCAB_ALIGN,
        align_inkling2_vocab_dim,
    )
    from invariant_kernel.kernels.common.logprob.selected_backward import (
        selected_logprob_first_order_vjp,
    )
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        INKLING2_LOGIT_SOFTCAP,
        INKLING2_VOCAB_SIZE,
        apply_sm100_fp32_softcap,
        launch_sm100_selected_logprobs,
        launch_sm100_selected_softcap_vjp_bf16_padded,
        launch_sm100_tempered_selected_logprobs,
    )
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp_fast,
        selected_logprob_tempered_vjp_fast,
    )

    vocab_size = INKLING2_VOCAB_SIZE  # 200058
    vocab_pad = align_inkling2_vocab_dim(vocab_size, INKLING2_HEAD_BWD_VOCAB_ALIGN)  # 200064
    for rows in (1, 4, 16, 128, 4097):
        logits = _bf16_randn(device, (rows, vocab_size))
        ids = torch.randint(0, vocab_size, (rows,), dtype=torch.int64, device=device)
        temps = torch.ones((rows,), dtype=torch.float32, device=device)
        out_lp = torch.empty((rows,), dtype=torch.float32, device=device)
        launch_sm100_selected_logprobs(
            logits,
            ids,
            out_lp,
            num_token_ids=1,
            max_contiguous_4=True,
            scalar_topk=True,
            softcap=INKLING2_LOGIT_SOFTCAP,
        )
        launch_sm100_selected_logprobs(
            logits,
            ids,
            out_lp,
            num_token_ids=1,
            max_contiguous_4=True,
            scalar_topk=True,
            softcap=None,
        )
        launch_sm100_tempered_selected_logprobs(
            logits, ids, temps, out_lp, softcap=INKLING2_LOGIT_SOFTCAP
        )
        del logits, ids, temps, out_lp

    logits_sc = torch.randn((4, vocab_pad), dtype=torch.float32, device=device)
    _ = apply_sm100_fp32_softcap(logits_sc, INKLING2_LOGIT_SOFTCAP, out=logits_sc)
    del logits_sc

    if not forward_only:
        for rows in (4, 128):
            labels = torch.randint(0, vocab_size, (rows,), dtype=torch.int64, device=device)
            grad_sel = torch.randn((rows,), dtype=torch.float32, device=device)
            temps = torch.ones((rows,), dtype=torch.float32, device=device)
            for dtype in (torch.bfloat16, torch.float32):
                logits = torch.randn((rows, vocab_size), dtype=dtype, device=device)
                _ = selected_logprob_logits_vjp_fast(logits, labels, grad_sel)
                _ = selected_logprob_tempered_vjp_fast(logits, labels, grad_sel, temps)
                del logits
            z_pad = torch.randn((rows, vocab_pad), dtype=torch.float32, device=device)
            apply_sm100_fp32_softcap(z_pad, INKLING2_LOGIT_SOFTCAP, out=z_pad)
            z_view = z_pad[:, :vocab_size]
            dz_pad = torch.empty((rows, vocab_pad), dtype=torch.bfloat16, device=device)
            launch_sm100_selected_softcap_vjp_bf16_padded(
                z_view,
                labels,
                grad_sel,
                dz_pad,
                softcap=INKLING2_LOGIT_SOFTCAP,
                temperatures=None,
            )
            launch_sm100_selected_softcap_vjp_bf16_padded(
                z_view,
                labels,
                grad_sel,
                dz_pad,
                softcap=INKLING2_LOGIT_SOFTCAP,
                temperatures=temps,
            )
            del z_pad, z_view, dz_pad
            if rows == 4:
                probs = torch.rand((rows, vocab_size), dtype=torch.float32, device=device)
                for out_dtype in (torch.bfloat16, torch.float32):
                    _ = selected_logprob_first_order_vjp(probs, labels, grad_sel, out_dtype)
                del probs
            del labels, grad_sel, temps

    return {
        "vocab_size": vocab_size,
        "vocab_pad": vocab_pad,
        "final_logit_softcap": INKLING2_LOGIT_SOFTCAP,
        "forward_only": forward_only,
    }


# ---------------------------------------------------------------------------
# DeepSeek-V4.1-Flash suites
# ---------------------------------------------------------------------------


def _precompile_deepseek_v41_linear(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.dist_p2p import (
        _get_sm100_p2p_allreduce_runner,
        launch_tree_reduce,
    )
    from invariant_kernel.kernels.common.fp8.backward import sm100_fp8_linear_backward
    from invariant_kernel.kernels.common.fp8.linear import (
        sm100_fp8_linear_cute_prepare,
        sm100_fp8_linear_forward,
    )
    from invariant_kernel.kernels.common.fp8.quant import (
        FP8_BWD_SCALE_FLOOR,
        _get_sm100_act_quant_packed_runner,
        _get_sm100_weight_quant_runner,
        fp8_quantize_weight_128x128,
    )
    from invariant_kernel.kernels.common.fp8.tp_tree_cute import (
        sm100_fp8_tp_tree_cute_prepare,
    )
    from invariant_kernel.kernels.common.linear.deep_gemm_loader import load_deep_gemm
    from invariant_kernel.kernels.deepseek_v41.ep_tree import (
        dsv41_bf16_row_parallel_tree_forward,
        dsv41_fp8_row_parallel_tree_forward,
    )
    from invariant_kernel.kernels.deepseek_v41.spec import DEEPSEEK_V41_FLASH_SPEC

    dg = load_deep_gemm(
        consumer_label="DeepSeek-V4.1 linear",
        allow_vllm_vendored=True,
        require_bf16_gemm_nt=True,
    )
    sm100_fp8_linear_cute_prepare(device, forward_only=forward_only)
    sm100_fp8_tp_tree_cute_prepare(
        device,
        tp_sizes=(2, 4, 8),
        include_f32_weight=not forward_only,
    )
    spec = DEEPSEEK_V41_FLASH_SPEC
    h = spec.hidden_size                                    # 5120
    v = spec.vocab_size                                     # 129280
    q_lora = spec.q_lora_rank                               # 1280
    head_dim = spec.head_dim                                # 512
    o_lora_total = spec.o_groups * spec.o_lora_rank         # 8192
    inter = spec.moe_intermediate_size                      # 2304
    engram_in = 24 * 256                                    # 6144
    engram_out = h * 5                                      # 25600
    m_probe = 64
    bf16_shapes: tuple[tuple[int, int], ...] = (
        (v, h),                                             # lm_head full (129280, 5120)
        (v // 8, h),                                        # lm_head TP=8 (16160, 5120)
        (q_lora, h),                                        # attention.wq_a (1280, 5120)
        (64 * head_dim, q_lora),                            # attention.wq_b full (32768, 1280)
        (8 * head_dim, q_lora),                             # attention.wq_b TP=8 / indexer.wq_b full (4096, 1280)
        (512, q_lora),                                      # indexer.wq_b TP=8 (512, 1280)
        (128, head_dim),                                    # indexer.wk (128, 512)
        (head_dim, h),                                      # attention.wkv SWA (512, 5120)
        (spec.o_lora_rank, 4096),                           # attention.wo_a per-group (1024, 4096)
        (h, o_lora_total),                                  # attention.wo_b full (5120, 8192)
        (h, o_lora_total // 2),                             # attention.wo_b TP=2 (5120, 4096)
        (h, o_lora_total // 4),                             # attention.wo_b TP=4 (5120, 2048)
        (h, o_lora_total // 8),                             # attention.wo_b TP=8 (5120, 1024)
        (engram_out, engram_in),                            # engram.wkv full (25600, 6144)
        (engram_out // 8, engram_in),                       # engram.wkv TP=8 (3200, 6144)
        (2 * inter, h),                                     # shared_experts.{gate,up}_proj packed (4608, 5120)
        (inter, h),                                         # shared_experts.{w1,w3} training (2304, 5120)
        (h, inter),                                         # shared_experts.w2 (5120, 2304)
        (h, 9216),                                          # aligner.w1 (5120, 9216)
        (h, h),                                             # aligner.w2 (5120, 5120)
        (3072, 1024),                                       # vision.wqkv (3072, 1024)
        (1024, 1024),                                       # vision.wo (1024, 1024)
        (5632, 1024),                                       # vision.w1 (5632, 1024)
        (1024, 2816),                                       # vision.w2 (1024, 2816)
    )
    for n_out, k_in in bf16_shapes:
        m_list = (
            (m_probe, 1024, 2048, 2560, 4096)
            if (n_out == v and k_in == h)
            else (m_probe,)
        )
        w = _bf16_randn(device, (n_out, k_in), scale=0.02)
        for m_cur in m_list:
            x = _bf16_randn(device, (m_cur, k_in), scale=0.02)
            out = torch.empty((m_cur, n_out), dtype=torch.bfloat16, device=device)
            dg.bf16_gemm_nt(x, w, out, compiled_dims="nk")
            del x, out
        del w

    _get_sm100_act_quant_packed_runner()
    if not forward_only:
        _get_sm100_act_quant_packed_runner(amax_floor=FP8_BWD_SCALE_FLOOR)
    for in_f32 in ((False,) if forward_only else (False, True)):
        _get_sm100_weight_quant_runner(in_f32)
    _get_sm100_weight_quant_runner(False, use_256ld=True)

    fp8_shapes: tuple[tuple[int, int], ...] = (
        (q_lora, h),                                        # attention.wq_a (1280, 5120)
        (64 * head_dim, q_lora),                            # attention.wq_b full (32768, 1280)
        (8 * head_dim, q_lora),                             # attention.wq_b TP=8 / indexer.wq_b full (4096, 1280)
        (512, q_lora),                                      # indexer.wq_b TP=8 (512, 1280)
        (128, head_dim),                                    # indexer.wk (128, 512)
        (head_dim, h),                                      # attention.wkv SWA (512, 5120)
        (spec.o_lora_rank, 4096),                           # attention.wo_a per-group (1024, 4096)
        (h, o_lora_total),                                  # attention.wo_b full (5120, 8192)
        (h, o_lora_total // 2),                             # attention.wo_b TP=2 (5120, 4096)
        (h, o_lora_total // 4),                             # attention.wo_b TP=4 (5120, 2048)
        (h, o_lora_total // 8),                             # attention.wo_b TP=8 (5120, 1024)
        (engram_out, engram_in),                            # engram.wkv full (25600, 6144)
        (engram_out // 8, engram_in),                       # engram.wkv TP=8 (3200, 6144)
        (2 * inter, h),                                     # shared_experts.{gate,up}_proj packed (4608, 5120)
        (inter, h),                                         # shared_experts.{w1,w3} training (2304, 5120)
        (h, inter),                                         # shared_experts.w2 (5120, 2304)
        (h, 9216),                                          # aligner.w1 (5120, 9216)
        (h, h),                                             # aligner.w2 (5120, 5120)
        (3072, 1024),                                       # vision.wqkv (3072, 1024)
        (1024, 1024),                                       # vision.wo (1024, 1024)
        (5632, 1024),                                       # vision.w1 (5632, 1024)
        (1024, 2816),                                       # vision.w2 (1024, 2816)
    )
    for n_out, k_in in fp8_shapes:
        if n_out % 128 != 0 or k_in % 128 != 0:
            continue
        w = _bf16_randn(device, (n_out, k_in), scale=0.02)
        w_q, w_s = fp8_quantize_weight_128x128(w, use_ue8m0=True)
        for m_p in (64, 512):
            x = _bf16_randn(device, (m_p, k_in), scale=0.02)
            _ = sm100_fp8_linear_forward(x, w_q, w_s, use_ue8m0=True)
            if not forward_only and m_p == 512:
                dy = _bf16_randn(device, (m_p, n_out), scale=0.02)
                _ = sm100_fp8_linear_backward(dy, x, w, need_x=True, need_w=True, force_fp8=True)
                del dy
            del x
        del w, w_q, w_s

    # Warm wave-quantized SFT M buckets for narrow-N FP8 linears (wkv 512x5120, wq_a 1280x5120)
    # so dynamic packed T in [32K..78K] never triggers mid-training DeepGEMM BLOCK_M compiles.
    if not forward_only:
        for n_out, k_in in ((head_dim, h), (q_lora, h)):
            w = _bf16_randn(device, (n_out, k_in), scale=0.02)
            w_q, w_s = fp8_quantize_weight_128x128(w, use_ue8m0=True)
            for m_sft in (32768, 48000, 50000, 52224, 65536, 77824, 78848):
                x = _bf16_randn(device, (m_sft, k_in), scale=0.02)
                _ = sm100_fp8_linear_forward(x, w_q, w_s, use_ue8m0=True)
                del x
            del w, w_q, w_s

    # Exercise canonical TP={2, 4, 8} row-parallel tree wrappers (FP8 & BF16).
    x_tree = _bf16_randn(device, (64, o_lora_total), scale=0.02)
    w_tree = _bf16_randn(device, (h, o_lora_total), scale=0.02)
    for leaves in (2, 4, 8):
        _ = dsv41_fp8_row_parallel_tree_forward(x_tree, w_tree, tp_tree_leaves=leaves)
        _ = dsv41_bf16_row_parallel_tree_forward(x_tree, w_tree, tp_tree_leaves=leaves)
    del x_tree, w_tree

    p2p_ar_world_sizes, p2p_ar_protocols = (8,), (0, 1, 2, 3)
    p2p_ar_modes = ((False, False), (True, False), (False, True))
    p2p_ar_variants = 0
    for ws in p2p_ar_world_sizes:
        for rank in range(ws):
            for protocol in p2p_ar_protocols:
                num_threads = 1024 if protocol == 3 else 512
                for has_residual, has_pre_addend in p2p_ar_modes:
                    _get_sm100_p2p_allreduce_runner(
                        ws,
                        rank,
                        num_threads=num_threads,
                        protocol=protocol,
                        has_residual=has_residual,
                        has_pre_addend=has_pre_addend,
                    )
                    p2p_ar_variants += 1
        reduced = torch.empty((64, h), dtype=torch.bfloat16, device=device)
        launch_tree_reduce(_bf16_randn(device, (ws, 64, h)), reduced)
        del reduced

    return {
        "hidden_size": h,
        "bf16_deepgemm_shapes": [list(s) for s in bf16_shapes],
        "fp8_deepgemm_shapes": [list(s) for s in fp8_shapes],
        "p2p_allreduce_variants": p2p_ar_variants,
        "forward_only": forward_only,
    }


def _precompile_deepseek_v41_moe(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.fp8.moe import (
        _get_combine_k6_runner,
        _get_prep_a1_runner,
        _get_swiglu_quant_fc1_runner,
        _get_swiglu_quant_runner,
        fp8_moe_prepare_expert_weights,
        sm100_fp8_swiglu_moe_forward,
        sm100_fp8_swiglu_moe_forward_routed,
    )
    from invariant_kernel.kernels.common.fp8.moe_backward import (
        sm100_fp8_moe_backward_cute_prepare,
        sm100_fp8_swiglu_moe_backward,
    )
    from invariant_kernel.kernels.common.fp8.quant import FP8_BWD_SCALE_FLOOR
    from invariant_kernel.kernels.common.fp8.shared_expert import (
        _get_pack_shared_gate_up_sm100_runner,
        fp8_shared_silu_mul_quant_packed_ue8m0,
    )
    from invariant_kernel.kernels.common.fp8.small_m_cute import (
        sm100_fp8_small_m_cute_prepare,
    )
    from invariant_kernel.kernels.common.moe.ep_all2all import (
        _get_sm100_ep_remote_leaf_reduce_k6_runner,
        _get_sm100_ep_stream_runner,
        _get_sm100_ep_wait_admit_runner,
        _get_sm100_fp8_ep_gather_prequant_a1_runner,
        _get_sm100_fp8_ep_quant_pack_local_runner,
        _get_sm100_fp8_ep_quant_scatter_a1_runner,
        _get_sm100_fp8_ep_swiglu_quant_runner,
    )
    from invariant_kernel.kernels.deepseek_v41.ep_tree import dsv41_combine_k6_ep_tree
    from invariant_kernel.kernels.deepseek_v41.spec import DEEPSEEK_V41_FLASH_SPEC

    spec = DEEPSEEK_V41_FLASH_SPEC
    h = spec.hidden_size              # 5120
    inter = spec.moe_intermediate_size  # 2304
    num_e = spec.n_routed_experts     # 384
    k = spec.num_experts_per_tok      # 6
    lim = float(spec.swiglu_limit)    # 10.0
    local_e = num_e // 8              # 48 (EP=8 local shard)

    for has_src_idx in (False, True):
        _get_sm100_ep_stream_runner(has_src_idx)
    for lpr in (1, 2):
        _get_sm100_ep_remote_leaf_reduce_k6_runner(lpr)
    _get_sm100_ep_wait_admit_runner()
    _get_sm100_fp8_ep_swiglu_quant_runner(swiglu_limit=lim)
    _get_sm100_fp8_ep_quant_scatter_a1_runner()
    _get_sm100_fp8_ep_quant_pack_local_runner()
    if not forward_only:
        _get_sm100_fp8_ep_quant_pack_local_runner(amax_floor=FP8_BWD_SCALE_FLOOR)
    _get_sm100_fp8_ep_gather_prequant_a1_runner()

    for use_prequant in (False, True):
        for sort_mode in (0, 1):
            _get_prep_a1_runner(use_prequant=use_prequant, sort_mode=sort_mode)
    _get_swiglu_quant_runner(swiglu_limit=lim)
    _get_swiglu_quant_fc1_runner(swiglu_limit=lim)
    _get_combine_k6_runner()
    _get_pack_shared_gate_up_sm100_runner()

    small_m_info = sm100_fp8_small_m_cute_prepare(device, swiglu_limit=lim)

    # Canonical K=6 EP-tree combine across leaves in (2, 4, 8), with & without inv_perm and shared_leaves.
    y_comb = _bf16_randn(device, (64 * k, h), scale=0.02)
    ids_comb, w_comb = _make_moe_routes(device, 64, num_e, k)
    inv_comb = torch.arange(64 * k, dtype=torch.int32, device=device)
    for leaves in (2, 4, 8):
        sh_comb = _bf16_randn(device, (leaves, 64, h), scale=0.02)
        for sh in (None, sh_comb):
            _ = dsv41_combine_k6_ep_tree(
                y_comb, None, ids_comb, w_comb, num_experts=num_e, ep_tree_leaves=leaves, shared_leaves=sh
            )
            _ = dsv41_combine_k6_ep_tree(
                y_comb, inv_comb, ids_comb, w_comb, num_experts=num_e, ep_tree_leaves=leaves, shared_leaves=sh
            )
        del sh_comb
    del y_comb, ids_comb, w_comb, inv_comb

    # Shared expert clamped SwiGLU + UE8M0 quant (I=512 CuTe & I=2304 Triton across
    # all three Triton BLOCK_M buckets: m<=16 -> 1, m<=256 -> 4, m>256 -> 8).
    for sh_i in (512, inter):
        for sh_m in (1, 64, 512):
            _ = fp8_shared_silu_mul_quant_packed_ue8m0(
                _bf16_randn(device, (sh_m, 2 * sh_i), scale=2.0), swiglu_limit=lim
            )

    # Pure-FP8 routed MoE forward (EP=8 local shard E=48, K=6, H=5120, I=2304, swiglu_limit=10.0).
    w13 = _bf16_randn(device, (local_e, 2 * inter, h), scale=0.02)
    w2 = _bf16_randn(device, (local_e, h, inter), scale=0.02)
    (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)
    for m_p in (1, 16, 128):
        x = _bf16_randn(device, (m_p, h), scale=0.5)
        ids_p, w_p = _make_moe_routes(device, m_p, local_e, k)
        _ = sm100_fp8_swiglu_moe_forward(
            x, w13_q, w13_s, w2_q, w2_s, w_p, ids_p, ep_tree_leaves=8, swiglu_limit=lim
        )
        _ = sm100_fp8_swiglu_moe_forward_routed(
            x, w13_q, w13_s, w2_q, w2_s, ids_p, swiglu_limit=lim
        )
        del x, ids_p, w_p
    del w13, w2, w13_q, w13_s, w2_q, w2_s

    if not forward_only:
        sm100_fp8_moe_backward_cute_prepare(device, swiglu_limits=(lim,))
        # Authentic EP=8 local-shard DeepSeek-V4.1 geometry: (48, 4608, 5120) / (48, 5120, 2304).
        w13_b = _bf16_randn(device, (local_e, 2 * inter, h), scale=0.02)
        w2_b = _bf16_randn(device, (local_e, h, inter), scale=0.02)
        x_b = _bf16_randn(device, (64, h), scale=0.5)
        dy_b = _bf16_randn(device, (64, h), scale=0.5)
        ids_b, w_b = _make_moe_routes(device, 64, local_e, k)
        _ = sm100_fp8_swiglu_moe_backward(
            x_b, w13_b, w2_b, w_b, dy_b, ids_b, swiglu_limit=lim
        )
        del w13_b, w2_b, x_b, dy_b, ids_b, w_b

    return {
        "local_experts": local_e,
        "top_k": k,
        "hidden": h,
        "intermediate": inter,
        "swiglu_limit": lim,
        "small_m_cute": small_m_info,
        "forward_only": forward_only,
    }


def _precompile_deepseek_v41_norm_rope_router(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.rms_norm import (
        sm100_rms_norm_backward,
        sm100_rms_norm_forward,
    )
    from invariant_kernel.kernels.deepseek_v41.router_rope import (
        DSV41_HIDDEN_SIZE,
        DSV41_NUM_EXPERTS,
        DSV41_ROPE_DIM,
        dsv41_build_dual_rope_caches,
        dsv41_interleaved_rope,
        dsv41_noaux_tc_routing,
        dsv41_router_logits,
        dsv41_topk_router,
    )

    for width, eps in ((5120, 1e-20), (1280, 1e-20), (512, 1e-20), (128, 1e-20)):
        w = _bf16_randn(device, (width,), scale=0.05)
        # Warm all _sm100_rms_norm_block_2d_direct (BLOCK_R, num_warps, EVICT_W, ALIGNED)
        # dispatch buckets for H<=512 so B=1..512 decode/prefill never JIT mid-step.
        rms_rows = (
            (1, 2, 3, 64, 65, 512, 513, 4096, 4097)
            if width <= 512
            else (1, 64, 512)
        )
        for rows in rms_rows:
            x = _bf16_randn(device, (rows, width), scale=0.5)
            _ = sm100_rms_norm_forward(x, w, eps, zero_centered=False)
            if not forward_only and rows == 64:
                dy = _bf16_randn(device, (rows, width), scale=0.5)
                _ = sm100_rms_norm_backward(
                    x,
                    dy,
                    w.float(),
                    eps,
                    needs_input_grad=True,
                    needs_weight_grad=True,
                    zero_centered=False,
                )
                del dy
            del x
        del w

    _, yarn_cs = dsv41_build_dual_rope_caches(max_position_embeddings=2048, device=device)
    for heads in (64, 8, 1):
        for inv in (False, True):
            for pos_dtype in (torch.int64, torch.int32):
                pos = torch.arange(64, dtype=pos_dtype, device=device)
                shape = (64, heads, DSV41_ROPE_DIM) if heads > 1 else (64, DSV41_ROPE_DIM)
                x = _bf16_randn(device, shape, scale=0.5)
                if not forward_only and pos_dtype is torch.int64:
                    x.requires_grad_(True)
                    y = dsv41_interleaved_rope(x, pos, yarn_cs, inverse=inv)
                    y.backward(_bf16_randn(device, shape, scale=0.5))
                else:
                    _ = dsv41_interleaved_rope(x, pos, yarn_cs, inverse=inv)
                del x, pos
    del yarn_cs

    w_bf16 = _bf16_randn(device, (DSV41_NUM_EXPERTS, DSV41_HIDDEN_SIZE), scale=0.02)
    w_fp32 = w_bf16.float()
    bias = torch.randn((DSV41_NUM_EXPERTS,), dtype=torch.float32, device=device) * 0.05
    bias_vl = torch.randn((DSV41_NUM_EXPERTS,), dtype=torch.float32, device=device) * 0.05
    for t in (1, 64, 512, 2048, 8192):
        x = _bf16_randn(device, (t, DSV41_HIDDEN_SIZE), scale=0.1)
        img_mask = (torch.arange(t, device=device) % 3) == 0
        for w_in in (w_bf16, w_fp32):
            logits, topk_w, _ = dsv41_topk_router(x, w_in, bias, bias_vl, img_mask)
            if t in (64, 2048) and w_in is w_bf16:
                _ = dsv41_noaux_tc_routing(logits, bias, None, None)
                _ = dsv41_noaux_tc_routing(logits, None, None, None)
            del logits, topk_w
        del x, img_mask
    if not forward_only:
        xg = _bf16_randn(device, (64, DSV41_HIDDEN_SIZE), scale=0.1).requires_grad_(True)
        wg = w_fp32.clone().requires_grad_(True)
        im = (torch.arange(64, device=device) % 2) == 0
        _, tw, _ = dsv41_topk_router(xg, wg, bias, bias_vl, im)
        tw.sum().backward()
        del xg, wg, im, tw
    _ = dsv41_router_logits(_bf16_randn(device, (64, DSV41_HIDDEN_SIZE), scale=0.1), w_bf16)
    del w_bf16, w_fp32, bias, bias_vl

    return {
        "rms_widths": [5120, 1280, 512, 128],
        "rope_dim": DSV41_ROPE_DIM,
        "router_experts": DSV41_NUM_EXPERTS,
        "forward_only": forward_only,
    }


def _precompile_deepseek_v41_sparse_mqa(device: Any, *, forward_only: bool) -> dict[str, Any]:
    from invariant_kernel.kernels.deepseek_v41.sparse_mqa import (
        precompile_deepseek_v41_sparse_mqa_cute,
    )

    return precompile_deepseek_v41_sparse_mqa_cute(device=device, forward_only=forward_only)


def _precompile_deepseek_v41_indexer(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.deepseek_v41.compressor import (
        dsv41_compressor_forward,
        dsv41_compressor_linear,
        round_compress_kv_fp4,
        round_index_act_fp4,
        round_window_kv_fp8,
    )
    from invariant_kernel.kernels.deepseek_v41.indexer import (
        dsv41_indexer_scores_and_topk_contiguous,
        dsv41_indexer_student_scores,
        dsv41_indexer_write_k_cache,
        precompile_deepseek_v41_indexer_cute,
    )

    with torch.cuda.device(device):
        indexer_compiled = precompile_deepseek_v41_indexer_cute(tp_sizes=(1, 2, 4, 8))
        # Warm paged K-cache writer (_dsv41_write_k_cache_kernel) for both BLOCK_R=1 (T<32)
        # and BLOCK_R=16 (T>=32) so first paged KV extension never triggers mid-inference JIT.
        k_cache_w = torch.zeros((16, 64, 128), dtype=torch.bfloat16, device=device)
        for t_w in (1, 64):
            k_w = _bf16_randn(device, (t_w, 128), scale=0.2)
            slots_w = torch.arange(t_w, dtype=torch.int32, device=device)
            dsv41_indexer_write_k_cache(k_w, k_cache_w, slots_w)
            del k_w, slots_w
        del k_cache_w
        # Warm short-packed-doc _fill_short_topk_kernel (CAUSAL_DIRECT=False) + short slab topk.
        q_idx = _bf16_randn(device, (256, 32, 128), scale=0.2)
        k_idx = _bf16_randn(device, (256, 128), scale=0.2)
        w_idx = torch.ones((256, 32), dtype=torch.float32, device=device)
        cu_idx = torch.tensor([0, 128, 256], dtype=torch.int32, device=device)
        _ = dsv41_indexer_scores_and_topk_contiguous(
            q_idx,
            k_idx,
            w_idx,
            top_k=512,
            cu_seqlens_q=cu_idx,
            cu_seqlens_k=cu_idx,
        )
        del q_idx, k_idx, w_idx, cu_idx

        # Warm long-packed-doc two-level candidate source (_dsv41_block_amax_pin_kernel) +
        # candidate-pruned Level-2 consumer (_dsv41_cand_blocks_valid_count_kernel) in
        # SFT's pack_uint16=False & compress_ratio=2 geometry so no Triton/CuTe compiles slip
        # into Steps 2..N on dynamic multimodal packed lengths.
        t_long_q = 4608
        t_long_k = t_long_q // 2
        q_long = _bf16_randn(device, (t_long_q, 32, 128), scale=0.2)
        k_long = _bf16_randn(device, (t_long_k, 128), scale=0.2)
        w_long = torch.ones((t_long_q, 32), dtype=torch.float32, device=device)
        cu_long_q = torch.tensor([0, 256, t_long_q], dtype=torch.int32, device=device)
        cu_long_k = torch.tensor([0, 128, t_long_k], dtype=torch.int32, device=device)
        q_pos_long = torch.cat(
            (
                torch.arange(256, dtype=torch.int32, device=device),
                torch.arange(t_long_q - 256, dtype=torch.int32, device=device),
            )
        )
        _, _, cands_long = dsv41_indexer_scores_and_topk_contiguous(
            q_long,
            k_long,
            w_long,
            top_k=512,
            compress_ratio=2,
            cu_seqlens_q=cu_long_q,
            cu_seqlens_k=cu_long_k,
            q_positions=q_pos_long,
            is_candidate_source=True,
            candidate_topk_blocks=128,
            candidate_block_size=16,
            max_seqlen_k=t_long_k - 128,
            pack_uint16=False,
        )
        _ = dsv41_indexer_scores_and_topk_contiguous(
            q_long,
            k_long,
            w_long,
            top_k=512,
            compress_ratio=2,
            cu_seqlens_q=cu_long_q,
            cu_seqlens_k=cu_long_k,
            q_positions=q_pos_long,
            is_candidate_source=False,
            candidate_topk_blocks=128,
            candidate_block_size=16,
            candidate_blocks=cands_long,
            max_seqlen_k=t_long_k - 128,
            pack_uint16=False,
        )
        del q_long, k_long, w_long, cu_long_q, cu_long_k, q_pos_long, cands_long

    # Warm all 3 SM100 compressor linear tile specs (L_64x64, LT_128x128, Q_256x256) + pooling + kv_round.
    wkv = _bf16_randn(device, (512, 5120), scale=0.02)
    wgate = _bf16_randn(device, (512, 5120), scale=0.02)
    norm_w = torch.ones((512,), dtype=torch.bfloat16, device=device)
    for m_p in (16, 512, 2049):
        x = _bf16_randn(device, (m_p, 5120), scale=0.2)
        _ = dsv41_compressor_linear(x, wkv)
        if m_p == 512:
            _ = dsv41_compressor_linear(x, wkv.float())
            _ = dsv41_compressor_forward(x, wkv, wgate, norm_w, ratio=2)
            _ = dsv41_compressor_forward(x, wkv, None, norm_w, ratio=1)
        del x
    del wkv, wgate, norm_w

    kv_probe = _bf16_randn(device, (64, 512), scale=0.5)
    _ = round_window_kv_fp8(kv_probe)
    _ = round_compress_kv_fp4(kv_probe)
    _ = round_index_act_fp4(_bf16_randn(device, (64, 128), scale=0.5))
    del kv_probe

    if not forward_only:
        x_c = _bf16_randn(device, (64, 5120), scale=0.2).requires_grad_(True)
        wkv_c = _bf16_randn(device, (512, 5120), scale=0.02).requires_grad_(True)
        wgate_c = _bf16_randn(device, (512, 5120), scale=0.02).requires_grad_(True)
        norm_c = torch.ones((512,), dtype=torch.bfloat16, device=device, requires_grad=True)
        y_c2 = dsv41_compressor_forward(x_c, wkv_c, wgate_c, norm_c, ratio=2)
        y_c2.sum().backward()
        x_c.grad = wkv_c.grad = wgate_c.grad = norm_c.grad = None
        y_c1 = dsv41_compressor_forward(x_c, wkv_c, None, norm_c, ratio=1)
        y_c1.sum().backward()
        del x_c, wkv_c, wgate_c, norm_c, y_c2, y_c1

        q = _bf16_randn(device, (64, 32, 128), scale=0.2).requires_grad_(True)
        k = _bf16_randn(device, (64, 128), scale=0.2).requires_grad_(True)
        w = torch.ones((64, 32), dtype=torch.float32, device=device, requires_grad=True)
        topk = torch.arange(64, dtype=torch.int32, device=device).unsqueeze(0).expand(64, 64).contiguous()
        scores = dsv41_indexer_student_scores(q, k, w, topk)
        scores.sum().backward()
        del q, k, w, topk, scores

    return {"indexer_cute_compiled": indexer_compiled, "forward_only": forward_only}


def _precompile_deepseek_v41_mhc_engram_vision(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.deepseek_v41.engram import (
        engram_fp8_lookup_dequant,
        engram_gate,
    )
    from invariant_kernel.kernels.deepseek_v41.mhc import (
        mhc_mixes,
        mhc_post_expand,
        mhc_pre_collapse,
    )
    from invariant_kernel.kernels.deepseek_v41.vision import (
        compute_dsv41_vit_rope_cos_sin,
        dsv41_aligner_forward,
        dsv41_vit_apply_rope,
        dsv41_vit_attention_varlen,
        dsv41_vit_rms_norm,
        dsv41_vit_swiglu,
    )

    # mHC (hc=4, H=5120, mix=24) across split-K (<=2048) & single-pass (>2048).
    hc_fn_f32 = torch.randn((24, 4 * 5120), dtype=torch.float32, device=device) * 0.01
    hc_fn_bf16 = hc_fn_f32.to(torch.bfloat16)
    hc_scale = torch.ones((3,), dtype=torch.float32, device=device) * 0.01
    hc_base = torch.zeros((24,), dtype=torch.float32, device=device)
    for t in (1, 64, 2049):
        x = _bf16_randn(device, (t, 4, 5120), scale=0.2)
        for fn in (hc_fn_f32, hc_fn_bf16):
            pre, post, comb = mhc_mixes(x, fn, hc_scale, hc_base)
            if fn is hc_fn_f32 and t == 64:
                y_pre = mhc_pre_collapse(x, pre)
                _ = mhc_post_expand(y_pre, x, post, comb)
                del y_pre
            del pre, post, comb
        del x
    if not forward_only:
        xg = _bf16_randn(device, (64, 4, 5120), scale=0.2).requires_grad_(True)
        fg = hc_fn_f32.clone().requires_grad_(True)
        sg = hc_scale.clone().requires_grad_(True)
        bg = hc_base.clone().requires_grad_(True)
        pre, post, comb = mhc_mixes(xg, fg, sg, bg)
        yp = mhc_pre_collapse(xg, pre)
        yo = mhc_post_expand(yp, xg, post, comb)
        yo.sum().backward()
        del xg, fg, sg, bg, pre, post, comb, yp, yo
    del hc_fn_f32, hc_fn_bf16, hc_scale, hc_base

    # Engram (FP8 1x32 UE8M0 lookup + signed-sqrt gate fwd & bwd).
    tbl_q = torch.randint(-64, 64, (256, 256), dtype=torch.int8, device=device).to(torch.float8_e4m3fn)
    tbl_s = torch.full((256, 8), 120, dtype=torch.uint8, device=device)
    idx_e = torch.randint(0, 256, (64, 24), dtype=torch.int64, device=device)
    _ = engram_fp8_lookup_dequant(idx_e, tbl_q, tbl_s)
    del tbl_q, tbl_s, idx_e
    h_e = _bf16_randn(device, (64, 4, 5120), scale=0.2)
    k_e = _bf16_randn(device, (64, 4, 5120), scale=0.2)
    v_e = _bf16_randn(device, (64, 5120), scale=0.2)
    qw_e = torch.ones((4, 5120), dtype=torch.bfloat16, device=device)
    kw_e = torch.ones((4, 5120), dtype=torch.bfloat16, device=device)
    mask_e = (torch.arange(64, device=device) % 2) == 0
    if not forward_only:
        h_e.requires_grad_(True)
        k_e.requires_grad_(True)
        v_e.requires_grad_(True)
        qw_e.requires_grad_(True)
        kw_e.requires_grad_(True)
        out_e = engram_gate(h_e, k_e, v_e, qw_e, kw_e, token_mask=mask_e)
        out_e.sum().backward()
        del out_e
    else:
        _ = engram_gate(h_e, k_e, v_e, qw_e, kw_e, token_mask=mask_e)
    del h_e, k_e, v_e, qw_e, kw_e, mask_e

    # Vision (32L ViT ops, D=1024, H=16, head_dim=64, inter=2816 + Aligner downsample=3).
    grids = [(9, 9)]
    n_tok = 81
    cos_v, sin_v = compute_dsv41_vit_rope_cos_sin(9, 9, device=device)
    q_v = _bf16_randn(device, (n_tok, 16, 64), scale=0.2)
    k_v = _bf16_randn(device, (n_tok, 16, 64), scale=0.2)
    q_v, k_v = dsv41_vit_apply_rope(q_v, k_v, cos_v, sin_v)
    v_v = _bf16_randn(device, (n_tok, 16, 64), scale=0.2)
    cu_v = torch.tensor([0, n_tok], dtype=torch.int32, device=device)
    with torch.no_grad():
        _ = dsv41_vit_attention_varlen(q_v, k_v, v_v, cu_v, max_seqlen=n_tok)
        # Warm multi-image varlen SM100 FA4 (single pinned head_dim=64 FwdConfig):
        # both B <= BIN_BATCH_SEARCH_THRESH (256) and B > 256 (use_cu_hint=True for video).
        cu_v2 = torch.tensor([0, 36, n_tok], dtype=torch.int32, device=device)
        _ = dsv41_vit_attention_varlen(q_v, k_v, v_v, cu_v2, max_seqlen=45)
        q_v3 = _bf16_randn(device, (257, 16, 64), scale=0.2)
        k_v3 = _bf16_randn(device, (257, 16, 64), scale=0.2)
        v_v3 = _bf16_randn(device, (257, 16, 64), scale=0.2)
        cu_v3 = torch.arange(0, 258, dtype=torch.int32, device=device)
        _ = dsv41_vit_attention_varlen(q_v3, k_v3, v_v3, cu_v3, max_seqlen=1)
        del cu_v2, q_v3, k_v3, v_v3, cu_v3
    _ = dsv41_vit_rms_norm(
        _bf16_randn(device, (n_tok, 1024), scale=0.2),
        torch.ones((1024,), dtype=torch.bfloat16, device=device),
    )
    _ = dsv41_vit_swiglu(_bf16_randn(device, (n_tok, 2 * 2816), scale=0.2))
    feat_v = _bf16_randn(device, (n_tok, 1024), scale=0.2)
    w1_v = _bf16_randn(device, (5120, 1024 * 9), scale=0.02)
    b1_v = torch.zeros((5120,), dtype=torch.bfloat16, device=device)
    w2_v = _bf16_randn(device, (5120, 5120), scale=0.02)
    b2_v = torch.zeros((5120,), dtype=torch.bfloat16, device=device)
    if not forward_only:
        w1_v.requires_grad_(True)
        w2_v.requires_grad_(True)
        al_out = dsv41_aligner_forward(feat_v, grids, w1_v, b1_v, w2_v, b2_v)
        al_out.sum().backward()
        del al_out
    else:
        _ = dsv41_aligner_forward(feat_v, grids, w1_v, b1_v, w2_v, b2_v)
    del cos_v, sin_v, q_v, k_v, v_v, cu_v, feat_v, w1_v, b1_v, w2_v, b2_v

    return {"mhc_hc": 4, "engram_hidden": 5120, "vit_hidden": 1024, "forward_only": forward_only}


def _precompile_deepseek_v41_logprob(device: Any, *, forward_only: bool) -> dict[str, Any]:
    import torch

    from invariant_kernel.kernels.common.logprob.selected_backward import (
        selected_logprob_first_order_vjp,
    )
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        launch_sm100_selected_logprobs,
        launch_sm100_tempered_selected_logprobs,
    )
    from invariant_kernel.kernels.common.logprob.softmax_backward import (
        selected_logprob_logits_vjp_fast,
        selected_logprob_tempered_vjp_fast,
    )
    from invariant_kernel.kernels.deepseek_v41.spec import DEEPSEEK_V41_FLASH_SPEC

    vocab_size = DEEPSEEK_V41_FLASH_SPEC.vocab_size  # 129280
    for rows in (1, 4, 16, 128, 4097):
        logits = _bf16_randn(device, (rows, vocab_size))
        ids = torch.randint(0, vocab_size, (rows,), dtype=torch.int64, device=device)
        temps = torch.ones((rows,), dtype=torch.float32, device=device)
        out_lp = torch.empty((rows,), dtype=torch.float32, device=device)
        launch_sm100_selected_logprobs(
            logits, ids, out_lp, num_token_ids=1, max_contiguous_4=True, scalar_topk=True
        )
        launch_sm100_selected_logprobs(
            logits, ids.unsqueeze(1), out_lp.unsqueeze(1), num_token_ids=1, max_contiguous_4=False, scalar_topk=False
        )
        launch_sm100_tempered_selected_logprobs(logits, ids, temps, out_lp)
        del logits, ids, temps, out_lp

    if not forward_only:
        for rows in (4, 128):
            labels = torch.randint(0, vocab_size, (rows,), dtype=torch.int64, device=device)
            grad_sel = torch.randn((rows,), dtype=torch.float32, device=device)
            temps = torch.ones((rows,), dtype=torch.float32, device=device)
            for dtype in (torch.bfloat16, torch.float32):
                logits = torch.randn((rows, vocab_size), dtype=dtype, device=device)
                _ = selected_logprob_logits_vjp_fast(logits, labels, grad_sel)
                _ = selected_logprob_tempered_vjp_fast(logits, labels, grad_sel, temps)
                del logits
            if rows == 4:
                probs = torch.rand((rows, vocab_size), dtype=torch.float32, device=device)
                for out_dtype in (torch.bfloat16, torch.float32):
                    _ = selected_logprob_first_order_vjp(probs, labels, grad_sel, out_dtype)
                del probs
            del labels, grad_sel, temps

    aux_metrics = _warm_selected_logprob_aux_suite(
        device,
        vocab_size,
        max_contiguous_4=True,
        tempered=(False, True),
        forward_only=forward_only,
    )
    return {"vocab_size": vocab_size, "forward_only": forward_only, "aux_metrics": aux_metrics}


# ---------------------------------------------------------------------------
# Declarative per-model precompile registry
# ---------------------------------------------------------------------------

MODEL_PRECOMPILE_SPECS: dict[str, ModelPrecompileSpec] = {
    "qwen35": ModelPrecompileSpec(
        name="qwen35",
        suites=(
            ("veomni_native", _precompile_qwen35_veomni_native),
            ("linear", _precompile_qwen35_linear),
            ("moe", _precompile_qwen35_moe),
            ("norm_rope", _precompile_qwen35_norm_rope),
            ("gdn", _precompile_qwen35_gdn),
            ("fa4", _precompile_qwen35_fa4),
            ("logprob", _precompile_qwen35_logprob),
            ("vision", _precompile_qwen35_vision),
        ),
    ),
    "gemma4": ModelPrecompileSpec(
        name="gemma4",
        suites=(
            ("linear", _precompile_gemma4_linear),
            ("moe", _precompile_gemma4_moe),
            ("norm_rope", _precompile_gemma4_norm_rope),
            ("attention", _precompile_gemma4_attention),
            ("swa", _precompile_gemma4_swa),
            ("head", _precompile_gemma4_head),
        ),
    ),
    "qwen38": ModelPrecompileSpec(
        name="qwen38",
        suites=(
            ("linear", _precompile_qwen38_linear),
            ("moe", _precompile_qwen38_moe),
            ("fp8", _precompile_qwen38_fp8),
            ("gdn", _precompile_qwen38_gdn),
            ("qsa", _precompile_qwen38_qsa),
            ("gr", _precompile_qwen38_gr),
            ("logprob", _precompile_qwen38_logprob),
            ("vision", _precompile_qwen38_vision),
        ),
    ),
    "qwen4_35b": ModelPrecompileSpec(
        name="qwen4_35b",
        suites=(
            ("linear", _precompile_qwen4_35b_linear),
            ("moe", _precompile_qwen4_35b_moe),
            ("fp8", _precompile_qwen4_35b_fp8),
            ("gdn", _precompile_qwen4_35b_gdn),
            ("qsa", _precompile_qwen4_35b_qsa),
            ("gr", _precompile_qwen4_35b_gr),
            ("logprob", _precompile_qwen4_35b_logprob),
            ("vision", _precompile_qwen4_35b_vision),
        ),
    ),
    "glm5": ModelPrecompileSpec(
        name="glm5",
        suites=(
            ("linear", _precompile_glm5_linear),
            ("moe", _precompile_glm5_moe),
            ("norm_rope", _precompile_glm5_norm_rope),
            ("indexer", _precompile_glm5_indexer),
            ("sparse_mla", _precompile_glm5_sparse_mla),
            ("logprob", _precompile_glm5_logprob),
        ),
    ),
    "inkling2": ModelPrecompileSpec(
        name="inkling2",
        suites=(
            ("linear", _precompile_inkling2_linear),
            ("moe", _precompile_inkling2_moe),
            ("norm_attn_res", _precompile_inkling2_norm_attn_res),
            ("sconv", _precompile_inkling2_sconv),
            ("attention", _precompile_inkling2_attention),
            ("vision", _precompile_inkling2_vision),
            ("logprob", _precompile_inkling2_logprob),
        ),
    ),
    "deepseek_v41": ModelPrecompileSpec(
        name="deepseek_v41",
        suites=(
            ("linear", _precompile_deepseek_v41_linear),
            ("moe", _precompile_deepseek_v41_moe),
            ("norm_rope_router", _precompile_deepseek_v41_norm_rope_router),
            ("sparse_mqa", _precompile_deepseek_v41_sparse_mqa),
            ("indexer", _precompile_deepseek_v41_indexer),
            ("mhc_engram_vision", _precompile_deepseek_v41_mhc_engram_vision),
            ("logprob", _precompile_deepseek_v41_logprob),
        ),
    ),
}

MODEL_SUITES: dict[str, tuple[str, ...]] = {
    name: spec.suite_names for name, spec in MODEL_PRECOMPILE_SPECS.items()
}
QWEN35_SUITES: tuple[str, ...] = MODEL_SUITES["qwen35"]
GEMMA4_SUITES: tuple[str, ...] = MODEL_SUITES["gemma4"]
QWEN38_SUITES: tuple[str, ...] = MODEL_SUITES["qwen38"]
QWEN4_35B_SUITES: tuple[str, ...] = MODEL_SUITES["qwen4_35b"]
GLM5_SUITES: tuple[str, ...] = MODEL_SUITES["glm5"]
INKLING2_SUITES: tuple[str, ...] = MODEL_SUITES["inkling2"]
DEEPSEEK_V41_SUITES: tuple[str, ...] = MODEL_SUITES["deepseek_v41"]
_SUITE_RUNNERS: dict[tuple[str, str], Callable[..., dict[str, Any]]] = {
    (model_name, suite_name): runner
    for model_name, spec in MODEL_PRECOMPILE_SPECS.items()
    for suite_name, runner in spec.suites
}


def _execute_suite(
    model_name: str,
    suite_name: str,
    device: Any,
    *,
    forward_only: bool,
    quiet: bool,
) -> tuple[str, dict[str, Any]]:
    key = f"{model_name}.{suite_name}"
    runner = _SUITE_RUNNERS[(model_name, suite_name)]
    t0 = time.perf_counter()
    if not quiet:
        print(f"[precompile] running {key} ...", flush=True)
    try:
        details = runner(device, forward_only=forward_only)
    finally:
        _release_cuda(device)
    elapsed = round(time.perf_counter() - t0, 4)
    if not quiet:
        print(f"[precompile] finished {key} in {elapsed:.3f}s ({details})", flush=True)
    return key, {"elapsed_s": elapsed, "details": details}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="tools/precompile_kernels.py",
        description="Precompile CuTe AOT and Triton kernels into node-local NVMe cache.",
    )
    parser.add_argument(
        "--model",
        choices=(*MODEL_SUITES.keys(), "all"),
        default="qwen35",
        help="Target model kernel envelope (default: qwen35).",
    )
    parser.add_argument(
        "--aot-dir",
        default=None,
        help=f"CuTe AOT cache directory (default: $XDG_CACHE_HOME/invariant_kernel/cute_aot or {DEFAULT_AOT_DIR}).",
    )
    parser.add_argument(
        "--cache-root",
        default=None,
        help=(
            "Node-local persistent cache root for Triton/QuACK/DeepGEMM/FA4 "
            f"(default: parent of --aot-dir if named cute_aot, else {DEFAULT_CACHE_ROOT})."
        ),
    )
    parser.add_argument(
        "--suites",
        action="append",
        default=None,
        help="Optional comma-separated or repeatable suite filter (e.g. linear,moe,gdn).",
    )
    parser.add_argument(
        "--device",
        type=int,
        default=0,
        help="Logical CUDA device index (use CUDA_VISIBLE_DEVICES to bind physical GPU; default: 0).",
    )
    parser.add_argument(
        "--forward-only",
        action="store_true",
        help="Skip training backward kernels (only precompile inference/forward kernels).",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print resolved cache paths and suite plan on CPU without compiling.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit only the final JSON summary object to stdout.",
    )
    parser.add_argument(
        "--summary-json",
        default=None,
        help="Optional path to atomically write the JSON summary receipt (skipped on --dry-run).",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    plan = resolve_selected_suites(args.model, args.suites)
    paths = resolve_cache_paths(aot_dir=args.aot_dir, cache_root=args.cache_root)
    applied_env = apply_cache_env(
        paths,
        force_aot_dir=args.aot_dir is not None,
        force_cache_root=args.cache_root is not None,
        create_dirs=not args.dry_run,
    )

    if args.dry_run:
        summary = {
            "dry_run": True,
            "model": args.model,
            "aot_dir": str(paths.aot_dir),
            "cache_root": str(paths.cache_root),
            "cache_env": applied_env,
            "forward_only": bool(args.forward_only),
            "suites": [f"{m}.{s}" for m, s in plan],
        }
        print(json.dumps(summary, indent=2, sort_keys=True))
        return 0

    sanitize_single_node_nccl_and_alloc_env(os.environ, nnodes=1)

    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("tools/precompile_kernels.py requires a visible CUDA GPU")
    torch.cuda.set_device(args.device)
    device = torch.device("cuda", args.device)

    before_aot = _count_aot_artifacts(paths.aot_dir)
    suite_results: dict[str, dict[str, Any]] = {}
    t_total_start = time.perf_counter()

    for model_name, suite_name in plan:
        key, result = _execute_suite(
            model_name, suite_name, device, forward_only=bool(args.forward_only), quiet=bool(args.json)
        )
        suite_results[key] = result

    total_elapsed = round(time.perf_counter() - t_total_start, 4)
    after_aot = _count_aot_artifacts(paths.aot_dir)

    summary = {
        "dry_run": False,
        "model": args.model,
        "device": str(device),
        "gpu_name": torch.cuda.get_device_name(device),
        "aot_dir": str(paths.aot_dir),
        "cache_root": str(paths.cache_root),
        "forward_only": bool(args.forward_only),
        "total_elapsed_s": total_elapsed,
        "aot_before": before_aot,
        "aot_after": after_aot,
        "aot_added_o_files": after_aot["o_files"] - before_aot["o_files"],
        "cache_file_counts": {
            k: _count_files(v)
            for k, v in applied_env.items()
            if k.endswith(("_DIR", "_PATH", "_ROOT"))
        },
        "suites": suite_results,
    }
    if args.summary_json:
        write_json_atomic(args.summary_json, summary)
    if args.json:
        print(json.dumps(summary, indent=2, sort_keys=True))
    else:
        print("PRECOMPILE_KERNELS_JSON " + json.dumps(summary, sort_keys=True), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
