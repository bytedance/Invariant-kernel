# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Load the qualified FLA GDN VJP without changing the invariant forward.

The forward continues to use the repository-owned GDN implementation. Only backward is delegated
to the FLA chunk operator from the local source checkout (``third_party/flash-linear-attention`` or
``$XDG_CACHE_HOME/invariant_kernel/fla-source``, or an explicit ``fla_source_dir`` argument).
``fla_native_core_vjp`` executes FLA's native GQA-aware Triton backward plus fused L2-norm, gate,
and beta-sigmoid VJPs directly on compressed ``H <= HV`` heads with zero PyTorch autograd graph and
zero ``repeat_interleave`` copies.
"""

from __future__ import annotations

from collections import OrderedDict
import logging
import os
import subprocess
import sys
from pathlib import Path

logger = logging.getLogger(__name__)

_QUALIFIED_FLA_REVISION = "ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0"


def _default_fla_source() -> str:
    xdg_cache = os.environ.get("XDG_CACHE_HOME", "").strip()
    home_cache = Path.home() / ".cache"
    cache_base = Path(xdg_cache).expanduser() if xdg_cache else home_cache
    candidates = [
        Path(__file__).resolve().parents[4] / "third_party" / "flash-linear-attention",
        cache_base / "invariant_kernel" / "fla-source",
        cache_base / "invariant_kernel" / "flash-linear-attention",
        cache_base / "fla-source",
        cache_base / "flash-linear-attention",
        home_cache / "invariant_kernel" / "fla-source",
        home_cache / "invariant_kernel" / "flash-linear-attention",
    ]
    for candidate in candidates:
        if (candidate / "fla").is_dir():
            return str(candidate)
    for entry in sys.path:
        if not entry:
            continue
        p = Path(entry).expanduser()
        if (p / ".git").exists() and (p / "fla/ops/gated_delta_rule/__init__.py").is_file():
            return str(p)
    return ""


_fla_chunk = None
_fla_native = None
_fla_kkt_solve = None
_fla_auxiliary = {}
_SINGLE_SEQ_CU_CACHE: OrderedDict = OrderedDict()


def _fla_source(fla_source_dir: str | Path | None = None) -> str:
    if fla_source_dir is not None:
        raw = str(fla_source_dir).strip()
        return raw or _default_fla_source()
    return _default_fla_source()


def validate_fla_backward_source(
    fla_source_dir: str | Path | None = None,
) -> dict[str, str]:
    """Fail before actor construction when the fused-VJP source is unqualified."""
    source = _fla_source(fla_source_dir)
    root = Path(source).expanduser() if source else None
    if root is None or not (root / "fla/ops/gated_delta_rule/__init__.py").is_file():
        raise RuntimeError(
            "Qwen3.5/3.8 actor training requires the qualified FLA fused-backward "
            f"source (flash-linear-attention revision {_QUALIFIED_FLA_REVISION}) under "
            "third_party/flash-linear-attention or $XDG_CACHE_HOME/invariant_kernel/fla-source."
        )
    try:
        revision = subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError) as exc:
        raise RuntimeError(
            f"could not verify the FLA source revision under {root}"
        ) from exc
    if revision != _QUALIFIED_FLA_REVISION:
        raise RuntimeError(
            "FLA backward source revision mismatch: expected "
            f"{_QUALIFIED_FLA_REVISION}, found {revision}"
        )
    return {"source": str(root.resolve()), "revision": revision}


def get_fla_chunk_backward(fla_source_dir: str | Path | None = None):
    """Resolve FLA's fused chunk forward/backward while preserving any shim."""
    global _fla_chunk, _fla_native, _fla_kkt_solve
    if _fla_chunk is not None and fla_source_dir is None:
        return _fla_chunk

    import importlib

    source = validate_fla_backward_source(fla_source_dir=fla_source_dir)["source"]
    os.environ["FLA_DISABLE_BACKEND_DISPATCH"] = "1"
    saved = {
        key: sys.modules.pop(key)
        for key in list(sys.modules)
        if key == "fla" or key.startswith("fla.")
    }
    added_path = bool(source) and source not in sys.path
    if added_path:
        sys.path.insert(0, source)
    try:
        try:
            real = importlib.import_module("fla.ops.gated_delta_rule")
        except ModuleNotFoundError as exc:
            raise ModuleNotFoundError(
                "GDN fused backward requires the qualified flash-linear-attention "
                f"source checkout at revision {_QUALIFIED_FLA_REVISION} under "
                "third_party/flash-linear-attention or $XDG_CACHE_HOME/invariant_kernel/fla-source."
            ) from exc
        chunk = real.chunk_gated_delta_rule
        _warmup(chunk)
        _fla_native = importlib.import_module("fla.ops.gated_delta_rule.chunk")
        _fla_kkt_solve = importlib.import_module(
            "fla.ops.gated_delta_rule.chunk_fwd"
        ).chunk_gated_delta_rule_fwd_kkt_solve_kernel
        _fla_auxiliary["conv"] = importlib.import_module("fla.modules.conv.triton.ops")
        _fla_auxiliary["gated_norm"] = importlib.import_module("fla.modules.fused_norm_gate")
        _fla_chunk = chunk
        version = getattr(importlib.import_module("fla"), "__version__", "?")
        logger.info(
            "[qwen35-gdn] loaded FLA fused backward (v%s) from %s",
            version,
            source or "the installed environment",
        )
    finally:
        for key in [
            key
            for key in sys.modules
            if key == "fla" or key.startswith("fla.")
        ]:
            del sys.modules[key]
        sys.modules.update(saved)
        if added_path:
            try:
                sys.path.remove(source)
            except ValueError:
                pass
    return _fla_chunk


def get_fla_auxiliary_backward(kind):
    """Resolve a native helper from the same verified FLA source, never a shim."""
    if kind not in ("conv", "gated_norm"):
        raise ValueError(f"unknown FLA backward auxiliary {kind!r}")
    get_fla_chunk_backward()
    return _fla_auxiliary[kind]


def _warmup(chunk) -> None:
    """Force FLA's deferred kernel imports while the real package is live."""
    import torch

    if not torch.cuda.is_available():
        return
    device, dtype = "cuda", torch.bfloat16
    with torch.inference_mode(False), torch.enable_grad():
        q = torch.randn(1, 8, 1, 128, device=device, dtype=dtype, requires_grad=True)
        k = torch.randn(1, 8, 1, 128, device=device, dtype=dtype, requires_grad=True)
        v = torch.randn(1, 8, 2, 128, device=device, dtype=dtype, requires_grad=True)
        g = torch.randn(1, 8, 2, device=device, dtype=dtype, requires_grad=True)
        beta = torch.randn(1, 8, 2, device=device, dtype=dtype, requires_grad=True)
        A_log = torch.zeros(2, device=device, dtype=torch.float32, requires_grad=True)
        dt_bias = torch.zeros(2, device=device, dtype=torch.float32, requires_grad=True)
        output, _ = chunk(
            q,
            k,
            v,
            g,
            beta,
            A_log=A_log,
            dt_bias=dt_bias,
            scale=None,
            use_qk_l2norm_in_kernel=True,
            use_gate_in_kernel=True,
            use_beta_sigmoid_in_kernel=True,
        )
        torch.autograd.grad(
            output, [q, k, v, g, beta, A_log, dt_bias], torch.ones_like(output)
        )


def _is_full_single_seq(cu_seqlens, tokens: int) -> bool:
    import torch

    if cu_seqlens is None:
        return True
    if cu_seqlens.numel() != 2:
        return False
    try:
        ver = cu_seqlens._version
    except RuntimeError:
        ver = None
    key = (id(cu_seqlens), ver, int(tokens))
    hit = _SINGLE_SEQ_CU_CACHE.get(key)
    if hit is not None:
        _SINGLE_SEQ_CU_CACHE.move_to_end(key)
        return hit[1]
    if torch.cuda.is_current_stream_capturing():
        return False
    vals = cu_seqlens.tolist()
    is_single = vals == [0, int(tokens)]
    if ver is not None:
        _SINGLE_SEQ_CU_CACHE[key] = (cu_seqlens, is_single)
        if len(_SINGLE_SEQ_CU_CACHE) > 16:
            _SINGLE_SEQ_CU_CACHE.popitem(last=False)
    return is_single


_CUDA_MAX_GRID_YZ = 65535


def _validate_fla_batch_and_chunk_limit(
    batch: int,
    value_heads: int,
    cu,
) -> int:
    """Validate varlen batch=1 and return max sequences per launch keeping ``B_chunk * HV <= 65,535``."""
    if cu is not None and batch != 1:
        raise ValueError(
            f"FLA varlen backward requires batch=1 when cu_seqlens is provided, got {batch}"
        )
    if value_heads <= 0:
        raise ValueError(f"FLA backward requires positive value_heads, got {value_heads}")
    if value_heads > _CUDA_MAX_GRID_YZ:
        raise ValueError(
            f"FLA backward value_heads={value_heads} exceeds CUDA gridDim.y limit {_CUDA_MAX_GRID_YZ}"
        )
    return max(1, _CUDA_MAX_GRID_YZ // value_heads)


def _resolve_fla_varlen_chunk_boundaries(
    cu,
    *,
    num_seqs: int,
    total_tokens: int,
    max_seqs: int,
    cu_seqlens_host,
    op_name: str,
) -> list[int]:
    """Resolve host varlen boundaries for chunked FLA backward without hidden capture syncs."""
    import torch

    if cu_seqlens_host is not None:
        host_vals = [int(v) for v in cu_seqlens_host]
        if len(host_vals) != num_seqs + 1:
            raise ValueError(
                f"{op_name}: cu_seqlens_host length {len(host_vals)} != num_seqs + 1 ({num_seqs + 1})"
            )
        if host_vals[0] != 0 or host_vals[-1] != int(total_tokens):
            raise ValueError(
                f"{op_name}: cu_seqlens_host must span [0, {total_tokens}], "
                f"got [{host_vals[0]}, {host_vals[-1]}]"
            )
        for idx in range(num_seqs):
            if host_vals[idx + 1] < host_vals[idx]:
                raise ValueError(
                    f"{op_name}: cu_seqlens_host must be non-decreasing at index {idx}"
                )
        return host_vals

    if cu.is_cuda and torch.cuda.is_current_stream_capturing():
        raise RuntimeError(
            f"{op_name} varlen sequence chunking ({num_seqs} > {max_seqs} sequences) "
            "requires precomputed cu_seqlens_host under CUDA Graph capture."
        )

    if cu.is_cuda:
        from ..common.degradation import record_degradation

        record_degradation(
            "gdn",
            "fla_backward_varlen_chunk_host_sync",
            (
                f"{op_name} omitted cu_seqlens_host with {num_seqs} packed sequences "
                f"(> gridDim.y chunk limit {max_seqs}); falling back to blocking "
                "cu_seqlens.cpu().tolist() host sync."
            ),
            bucket=f"{op_name}_ms{max_seqs}",
            severity="warning",
            op_name=op_name,
            num_seqs=int(num_seqs),
            max_seqs=int(max_seqs),
        )
    return cu.detach().cpu().tolist()  # host-sync-ok: varlen chunk boundary fallback when cu_seqlens_host omitted outside CUDA Graph capture


def _run_fla_chunk_vjp_replay_slice(
    chunk,
    q,
    k,
    v,
    g,
    beta,
    grad_output,
    initial_state,
    cu_seqlens,
):
    import torch

    with torch.enable_grad():
        leaves = [
            tensor.detach().requires_grad_(True)
            for tensor in (q, k, v, g, beta)
        ]
        output, _ = chunk(
            leaves[0],
            leaves[1],
            leaves[2],
            leaves[3],
            leaves[4],
            scale=None,
            initial_state=initial_state,
            output_final_state=False,
            cu_seqlens=cu_seqlens,
            use_qk_l2norm_in_kernel=False,
            use_beta_sigmoid_in_kernel=False,
        )
        gradients = torch.autograd.grad(
            output, leaves, grad_output.to(output.dtype)
        )
    return [
        gradient.to(tensor.dtype)
        for gradient, tensor in zip(gradients, (q, k, v, g, beta), strict=True)
    ]


def fla_chunk_vjp_replay(
    q,
    k,
    v,
    g,
    beta,
    grad_output,
    initial_state,
    cu_seqlens,
    chunk_size,
    *,
    cu_seqlens_host=None,
):
    """Return the FLA chunk VJP for already-prepared Q/K/gate inputs."""
    del chunk_size
    import torch

    chunk = get_fla_chunk_backward()
    batch = int(k.shape[0])
    value_heads = int(beta.shape[2])
    max_seqs = _validate_fla_batch_and_chunk_limit(batch, value_heads, cu_seqlens)

    if cu_seqlens is None:
        if batch <= max_seqs:
            return _run_fla_chunk_vjp_replay_slice(
                chunk, q, k, v, g, beta, grad_output, initial_state, None
            )
        outs = [torch.empty_like(t) for t in (q, k, v, g, beta)]
        for b0 in range(0, batch, max_seqs):
            b1 = min(batch, b0 + max_seqs)
            init_s = initial_state[b0:b1].contiguous() if initial_state is not None else None
            grads_s = _run_fla_chunk_vjp_replay_slice(
                chunk,
                q[b0:b1].contiguous(),
                k[b0:b1].contiguous(),
                v[b0:b1].contiguous(),
                g[b0:b1].contiguous(),
                beta[b0:b1].contiguous(),
                grad_output[b0:b1].contiguous(),
                init_s,
                None,
            )
            for out, gs in zip(outs, grads_s, strict=True):
                out[b0:b1] = gs
        return outs

    num_seqs = int(cu_seqlens.shape[0]) - 1
    if num_seqs <= max_seqs:
        return _run_fla_chunk_vjp_replay_slice(
            chunk, q, k, v, g, beta, grad_output, initial_state, cu_seqlens
        )
    cu_host = _resolve_fla_varlen_chunk_boundaries(
        cu_seqlens,
        num_seqs=num_seqs,
        total_tokens=int(k.shape[1]),
        max_seqs=max_seqs,
        cu_seqlens_host=cu_seqlens_host,
        op_name="fla_chunk_vjp_replay",
    )
    outs = [torch.zeros_like(t) for t in (q, k, v, g, beta)]
    for s0 in range(0, num_seqs, max_seqs):
        s1 = min(num_seqs, s0 + max_seqs)
        t0 = int(cu_host[s0])
        t1 = int(cu_host[s1])
        if t1 <= t0:
            continue
        cu_sub = (cu_seqlens[s0 : s1 + 1] - t0).to(dtype=cu_seqlens.dtype).contiguous()
        init_s = initial_state[s0:s1].contiguous() if initial_state is not None else None
        grads_s = _run_fla_chunk_vjp_replay_slice(
            chunk,
            q[:, t0:t1].contiguous(),
            k[:, t0:t1].contiguous(),
            v[:, t0:t1].contiguous(),
            g[:, t0:t1].contiguous(),
            beta[:, t0:t1].contiguous(),
            grad_output[:, t0:t1].contiguous(),
            init_s,
            cu_sub,
        )
        for out, gs in zip(outs, grads_s, strict=True):
            out[:, t0:t1] = gs
    return outs


def _launch_fla_kkt_solve(
    k,
    gc,
    beta,
    A,
    *,
    cu,
    indices,
    batch: int,
    tokens: int,
    heads: int,
    value_heads: int,
    width: int,
) -> None:
    """Launch pinned external FLA KKT-solve kernel while keeping ``gridDim.y <= 65,535``."""
    chunks = (tokens + 63) // 64 if cu is None else len(indices)
    if cu is not None:
        if batch != 1:
            raise ValueError(
                f"FLA varlen KKT solve requires batch=1 when cu_seqlens is provided, got {batch}"
            )
        _fla_kkt_solve[(chunks, value_heads)](
            k=k, g=gc, beta=beta, A=A, cu_seqlens=cu, chunk_indices=indices,
            T=tokens, H=heads, HV=value_heads, K=width, BT=64, BC=16,
        )
        return
    if value_heads > _CUDA_MAX_GRID_YZ:
        raise ValueError(
            f"FLA KKT solve value_heads={value_heads} exceeds CUDA gridDim.y limit {_CUDA_MAX_GRID_YZ}"
        )
    max_batch_per_launch = max(1, _CUDA_MAX_GRID_YZ // value_heads)
    for b0 in range(0, batch, max_batch_per_launch):
        b1 = min(batch, b0 + max_batch_per_launch)
        sub_bh = (b1 - b0) * value_heads
        _fla_kkt_solve[(chunks, sub_bh)](
            k=k[b0:b1], g=gc[b0:b1], beta=beta[b0:b1], A=A[b0:b1],
            cu_seqlens=None, chunk_indices=None,
            T=tokens, H=heads, HV=value_heads, K=width, BT=64, BC=16,
        )


def _run_fla_chunk_vjp_slice(
    native,
    q_s,
    k_s,
    v_s,
    g_s,
    beta_s,
    do_s,
    init_s,
    *,
    cu,
    indices,
):
    import torch

    batch_s, tokens_s, heads, width = k_s.shape
    value_heads = beta_s.shape[2]
    gc = native.chunk_local_cumsum(
        g_s, chunk_size=64, scale=native.RCP_LN2,
        cu_seqlens=cu, chunk_indices=indices,
    )
    A = torch.zeros(batch_s, tokens_s, value_heads, 64, device=k_s.device, dtype=k_s.dtype)
    _launch_fla_kkt_solve(
        k_s, gc, beta_s, A,
        cu=cu, indices=indices, batch=batch_s, tokens=tokens_s,
        heads=heads, value_heads=value_heads, width=width,
    )
    dq, dk, dv, db, dg, _, _, _ = native.chunk_gated_delta_rule_bwd(
        q=q_s, k=k_s, v=v_s, g=gc, beta=beta_s, A=A, scale=width ** -0.5,
        initial_state=init_s,
        do=do_s, dht=None,
        cu_seqlens=cu, chunk_indices=indices, chunk_size=64,
    )
    return dq, dk, dv, dg, db


def fla_chunk_vjp(
    q,
    k,
    v,
    g,
    beta,
    grad_output,
    initial_state,
    cu_seqlens,
    chunk_size,
    *,
    cu_seqlens_host=None,
):
    """Pinned FLA VJP with only the auxiliary state its backward consumes."""
    import torch
    from .sm100_backward import sm100_gdn_chunk_vjp, sm100_gdn_eligible

    if sm100_gdn_eligible(q, v, chunk_size):
        return sm100_gdn_chunk_vjp(
            q, k, v, g, beta, grad_output, initial_state, cu_seqlens, chunk_size
        )

    if chunk_size != 64:
        return fla_chunk_vjp_replay(
            q,
            k,
            v,
            g,
            beta,
            grad_output,
            initial_state,
            cu_seqlens,
            chunk_size,
            cu_seqlens_host=cu_seqlens_host,
        )
    from .packed_meta_cache import fla_stable_clone

    get_fla_chunk_backward()
    native = _fla_native
    q_c, k_c, v_c, g_c, beta_c = (x.contiguous() for x in (q, k, v, g, beta))
    do_c = grad_output.to(q_c.dtype).contiguous()
    init_c = initial_state.contiguous() if initial_state is not None else None
    batch, tokens, _heads, _width = k_c.shape
    value_heads = int(beta_c.shape[2])
    if batch == 1 and _is_full_single_seq(cu_seqlens, tokens):
        cu = None
    else:
        cu = fla_stable_clone(cu_seqlens.contiguous()) if cu_seqlens is not None else None

    max_seqs = _validate_fla_batch_and_chunk_limit(batch, value_heads, cu)

    if cu is None:
        if batch <= max_seqs:
            dq, dk, dv, dg, db = _run_fla_chunk_vjp_slice(
                native, q_c, k_c, v_c, g_c, beta_c, do_c, init_c, cu=None, indices=None
            )
            return [
                gradient.to(tensor.dtype)
                for gradient, tensor in zip((dq, dk, dv, dg, db), (q, k, v, g, beta), strict=True)
            ]
        dq_out = torch.empty_like(q_c, dtype=q.dtype)
        dk_out = torch.empty_like(k_c, dtype=k.dtype)
        dv_out = torch.empty_like(v_c, dtype=v.dtype)
        dg_out = torch.empty_like(g_c, dtype=g.dtype)
        db_out = torch.empty_like(beta_c, dtype=beta.dtype)
        for b0 in range(0, batch, max_seqs):
            b1 = min(batch, b0 + max_seqs)
            init_s = init_c[b0:b1].contiguous() if init_c is not None else None
            dq_s, dk_s, dv_s, dg_s, db_s = _run_fla_chunk_vjp_slice(
                native,
                q_c[b0:b1],
                k_c[b0:b1],
                v_c[b0:b1],
                g_c[b0:b1],
                beta_c[b0:b1],
                do_c[b0:b1],
                init_s,
                cu=None,
                indices=None,
            )
            dq_out[b0:b1] = dq_s.to(q.dtype)
            dk_out[b0:b1] = dk_s.to(k.dtype)
            dv_out[b0:b1] = dv_s.to(v.dtype)
            dg_out[b0:b1] = dg_s.to(g.dtype)
            db_out[b0:b1] = db_s.to(beta.dtype)
        return [dq_out, dk_out, dv_out, dg_out, db_out]

    num_seqs = int(cu.shape[0]) - 1
    if num_seqs <= max_seqs:
        indices = native.prepare_chunk_indices(cu, 64)
        dq, dk, dv, dg, db = _run_fla_chunk_vjp_slice(
            native, q_c, k_c, v_c, g_c, beta_c, do_c, init_c, cu=cu, indices=indices
        )
        return [
            gradient.to(tensor.dtype)
            for gradient, tensor in zip((dq, dk, dv, dg, db), (q, k, v, g, beta), strict=True)
        ]

    cu_host = _resolve_fla_varlen_chunk_boundaries(
        cu,
        num_seqs=num_seqs,
        total_tokens=int(q_c.shape[1]),
        max_seqs=max_seqs,
        cu_seqlens_host=cu_seqlens_host,
        op_name="fla_chunk_vjp",
    )
    dq_out = torch.zeros_like(q_c, dtype=q.dtype)
    dk_out = torch.zeros_like(k_c, dtype=k.dtype)
    dv_out = torch.zeros_like(v_c, dtype=v.dtype)
    dg_out = torch.zeros_like(g_c, dtype=g.dtype)
    db_out = torch.zeros_like(beta_c, dtype=beta.dtype)
    for s0 in range(0, num_seqs, max_seqs):
        s1 = min(num_seqs, s0 + max_seqs)
        t0 = int(cu_host[s0])
        t1 = int(cu_host[s1])
        if t1 <= t0:
            continue
        cu_sub = (cu[s0 : s1 + 1] - t0).to(dtype=cu.dtype).contiguous()
        indices_sub = native.prepare_chunk_indices(cu_sub, 64)
        init_s = init_c[s0:s1].contiguous() if init_c is not None else None
        dq_s, dk_s, dv_s, dg_s, db_s = _run_fla_chunk_vjp_slice(
            native,
            q_c[:, t0:t1].contiguous(),
            k_c[:, t0:t1].contiguous(),
            v_c[:, t0:t1].contiguous(),
            g_c[:, t0:t1].contiguous(),
            beta_c[:, t0:t1].contiguous(),
            do_c[:, t0:t1].contiguous(),
            init_s,
            cu=cu_sub,
            indices=indices_sub,
        )
        dq_out[:, t0:t1] = dq_s.to(q.dtype)
        dk_out[:, t0:t1] = dk_s.to(k.dtype)
        dv_out[:, t0:t1] = dv_s.to(v.dtype)
        dg_out[:, t0:t1] = dg_s.to(g.dtype)
        db_out[:, t0:t1] = db_s.to(beta.dtype)
    return [dq_out, dk_out, dv_out, dg_out, db_out]


def _run_fla_native_core_vjp_slice(
    native,
    q_s,
    k_s,
    v_s,
    a3_s,
    b3_s,
    A_log_c,
    dt_bias_c,
    do_s,
    init_s,
    *,
    cu,
    indices,
):
    import torch

    batch_s, tokens_s, heads, width = k_s.shape
    value_heads = v_s.shape[2]
    qn, q_rstd = native.l2norm_fwd(q_s)
    kn, k_rstd = native.l2norm_fwd(k_s)
    beta_f = native.fused_beta_sigmoid(b3_s, scale=1.0)
    gc = native.gdn_gate_chunk_cumsum(
        g=a3_s,
        A_log=A_log_c,
        chunk_size=64,
        scale=native.RCP_LN2,
        dt_bias=dt_bias_c,
        cu_seqlens=cu,
        chunk_indices=indices,
    )
    A = torch.zeros(batch_s, tokens_s, value_heads, 64, device=k_s.device, dtype=k_s.dtype)
    _launch_fla_kkt_solve(
        kn, gc, beta_f, A,
        cu=cu, indices=indices, batch=batch_s, tokens=tokens_s,
        heads=heads, value_heads=value_heads, width=width,
    )
    dqn, dkn, dv, db_f, dg_raw, _, dA_log, ddt_bias = native.chunk_gated_delta_rule_bwd(
        q=qn,
        k=kn,
        v=v_s,
        g=gc,
        beta=beta_f,
        A=A,
        scale=width ** -0.5,
        initial_state=init_s,
        do=do_s,
        dht=None,
        cu_seqlens=cu,
        chunk_indices=indices,
        use_gate_in_kernel=True,
        g_input=a3_s,
        A_log=A_log_c,
        dt_bias=dt_bias_c,
        chunk_size=64,
    )
    dq = native.l2norm_bwd(qn, q_rstd, dqn)
    dk = native.l2norm_bwd(kn, k_rstd, dkn)
    db = native.fused_beta_sigmoid_bwd(b3_s, db_f, scale=1.0)
    return dq, dk, dv, dg_raw, db, dA_log, ddt_bias


def fla_native_core_vjp(
    q,
    k,
    v,
    a,
    b,
    A_log,
    dt_bias,
    grad_output,
    initial_state,
    cu_seqlens,
    chunk_size: int = 64,
    *,
    cu_seqlens_host=None,
):
    """Zero-autograd, zero-``repeat_interleave`` fused FLA VJP for raw native-core leaves.

    Executes ``l2norm_fwd`` -> ``fused_beta_sigmoid`` -> ``gdn_gate_chunk_cumsum`` -> ``_fla_kkt_solve``
    -> ``chunk_gated_delta_rule_bwd(..., use_gate_in_kernel=True)`` -> ``l2norm_bwd`` ->
    ``fused_beta_sigmoid_bwd`` directly on compressed ``H`` heads (``HV % H == 0``).
    """
    import torch
    from .sm100_backward import sm100_gdn_eligible, sm100_gdn_native_core_vjp
    from .packed_meta_cache import fla_stable_clone

    if sm100_gdn_eligible(q, v, chunk_size):
        return sm100_gdn_native_core_vjp(
            q, k, v, a, b, A_log, dt_bias, grad_output, initial_state, cu_seqlens, chunk_size
        )

    if chunk_size != 64:
        HV = v.shape[-2]
        with torch.enable_grad():
            leaves = [t.detach().requires_grad_(True) for t in (q, k, a, b, A_log, dt_bias)]
            ql, kl, al, bl, Al, dl = leaves
            qn = (ql.float() * torch.rsqrt((ql.float() ** 2).sum(-1, keepdim=True) + 1e-6)).to(q.dtype)
            kn = (kl.float() * torch.rsqrt((kl.float() ** 2).sum(-1, keepdim=True) + 1e-6)).to(k.dtype)
            if q.shape[-2] != HV:
                rep = HV // q.shape[-2]
                qn = qn.repeat_interleave(rep, dim=-2)
                kn = kn.repeat_interleave(rep, dim=-2)
            g = -torch.exp(Al.float()) * torch.nn.functional.softplus(al.float() + dl.float())
            beta = bl.sigmoid()
            g = g.reshape(v.shape[0], v.shape[1], HV)
            beta = beta.reshape(v.shape[0], v.shape[1], HV)
            dqn, dkn, dv, dg, dbeta = fla_chunk_vjp_replay(
                qn.detach(), kn.detach(), v.detach(), g.detach(), beta.detach(),
                grad_output, initial_state, cu_seqlens, chunk_size,
            )
            prep_grads = torch.autograd.grad(
                [qn, kn, g, beta],
                leaves,
                [dqn.to(qn.dtype), dkn.to(kn.dtype), dg.to(g.dtype), dbeta.to(beta.dtype)],
            )
        return (
            prep_grads[0].to(q.dtype),
            prep_grads[1].to(k.dtype),
            dv.to(v.dtype),
            prep_grads[2].to(a.dtype),
            prep_grads[3].to(b.dtype),
            prep_grads[4].to(A_log.dtype),
            prep_grads[5].to(dt_bias.dtype),
        )

    get_fla_chunk_backward()
    native = _fla_native

    q_c = q.detach().contiguous()
    k_c = k.detach().contiguous()
    v_c = v.detach().contiguous()
    batch, tokens, _heads, _width = k_c.shape
    value_heads = int(v_c.shape[2])
    a3 = a.detach().reshape(batch, tokens, value_heads).contiguous()
    b3 = b.detach().reshape(batch, tokens, value_heads).contiguous()
    A_log_c = A_log.detach().contiguous()
    dt_bias_c = dt_bias.detach().contiguous()
    do_c = grad_output.detach().to(q_c.dtype).contiguous()
    init_c = initial_state.detach().contiguous() if initial_state is not None else None

    if batch == 1 and _is_full_single_seq(cu_seqlens, tokens):
        cu = None
    else:
        cu = fla_stable_clone(cu_seqlens.contiguous()) if cu_seqlens is not None else None

    max_seqs = _validate_fla_batch_and_chunk_limit(batch, value_heads, cu)

    if cu is None:
        if batch <= max_seqs:
            dq, dk, dv, dg_raw, db, dA_log, ddt_bias = _run_fla_native_core_vjp_slice(
                native,
                q_c,
                k_c,
                v_c,
                a3,
                b3,
                A_log_c,
                dt_bias_c,
                do_c,
                init_c,
                cu=None,
                indices=None,
            )
            return (
                dq.to(q.dtype),
                dk.to(k.dtype),
                dv.to(v.dtype),
                dg_raw.reshape(a.shape).to(a.dtype),
                db.reshape(b.shape).to(b.dtype),
                dA_log.reshape(A_log.shape).to(A_log.dtype),
                ddt_bias.reshape(dt_bias.shape).to(dt_bias.dtype),
            )
        dq_out = torch.empty_like(q_c, dtype=q.dtype)
        dk_out = torch.empty_like(k_c, dtype=k.dtype)
        dv_out = torch.empty_like(v_c, dtype=v.dtype)
        dg_out = torch.empty_like(a3, dtype=a.dtype)
        db_out = torch.empty_like(b3, dtype=b.dtype)
        dA_log_acc = torch.zeros(A_log.shape, device=A_log_c.device, dtype=torch.float32)
        ddt_bias_acc = torch.zeros(dt_bias.shape, device=dt_bias_c.device, dtype=torch.float32)
        for b0 in range(0, batch, max_seqs):
            b1 = min(batch, b0 + max_seqs)
            init_s = init_c[b0:b1].contiguous() if init_c is not None else None
            dq_s, dk_s, dv_s, dg_s, db_s, dA_s, ddt_s = _run_fla_native_core_vjp_slice(
                native,
                q_c[b0:b1],
                k_c[b0:b1],
                v_c[b0:b1],
                a3[b0:b1],
                b3[b0:b1],
                A_log_c,
                dt_bias_c,
                do_c[b0:b1],
                init_s,
                cu=None,
                indices=None,
            )
            dq_out[b0:b1] = dq_s.to(q.dtype)
            dk_out[b0:b1] = dk_s.to(k.dtype)
            dv_out[b0:b1] = dv_s.to(v.dtype)
            dg_out[b0:b1] = dg_s.to(a.dtype)
            db_out[b0:b1] = db_s.to(b.dtype)
            dA_log_acc.add_(dA_s.reshape(A_log.shape).float())
            ddt_bias_acc.add_(ddt_s.reshape(dt_bias.shape).float())
        return (
            dq_out,
            dk_out,
            dv_out,
            dg_out.reshape(a.shape),
            db_out.reshape(b.shape),
            dA_log_acc.to(A_log.dtype),
            ddt_bias_acc.to(dt_bias.dtype),
        )

    num_seqs = int(cu.shape[0]) - 1
    if num_seqs <= max_seqs:
        indices = native.prepare_chunk_indices(cu, 64)
        dq, dk, dv, dg_raw, db, dA_log, ddt_bias = _run_fla_native_core_vjp_slice(
            native,
            q_c,
            k_c,
            v_c,
            a3,
            b3,
            A_log_c,
            dt_bias_c,
            do_c,
            init_c,
            cu=cu,
            indices=indices,
        )
        return (
            dq.to(q.dtype),
            dk.to(k.dtype),
            dv.to(v.dtype),
            dg_raw.reshape(a.shape).to(a.dtype),
            db.reshape(b.shape).to(b.dtype),
            dA_log.reshape(A_log.shape).to(A_log.dtype),
            ddt_bias.reshape(dt_bias.shape).to(dt_bias.dtype),
        )

    cu_host = _resolve_fla_varlen_chunk_boundaries(
        cu,
        num_seqs=num_seqs,
        total_tokens=int(q_c.shape[1]),
        max_seqs=max_seqs,
        cu_seqlens_host=cu_seqlens_host,
        op_name="fla_native_core_vjp",
    )
    dq_out = torch.zeros_like(q_c, dtype=q.dtype)
    dk_out = torch.zeros_like(k_c, dtype=k.dtype)
    dv_out = torch.zeros_like(v_c, dtype=v.dtype)
    dg_out = torch.zeros_like(a3, dtype=a.dtype)
    db_out = torch.zeros_like(b3, dtype=b.dtype)
    dA_log_acc = torch.zeros(A_log.shape, device=A_log_c.device, dtype=torch.float32)
    ddt_bias_acc = torch.zeros(dt_bias.shape, device=dt_bias_c.device, dtype=torch.float32)
    for s0 in range(0, num_seqs, max_seqs):
        s1 = min(num_seqs, s0 + max_seqs)
        t0 = int(cu_host[s0])
        t1 = int(cu_host[s1])
        if t1 <= t0:
            continue
        cu_sub = (cu[s0 : s1 + 1] - t0).to(dtype=cu.dtype).contiguous()
        indices_sub = native.prepare_chunk_indices(cu_sub, 64)
        init_s = init_c[s0:s1].contiguous() if init_c is not None else None
        dq_s, dk_s, dv_s, dg_s, db_s, dA_s, ddt_s = _run_fla_native_core_vjp_slice(
            native,
            q_c[:, t0:t1].contiguous(),
            k_c[:, t0:t1].contiguous(),
            v_c[:, t0:t1].contiguous(),
            a3[:, t0:t1].contiguous(),
            b3[:, t0:t1].contiguous(),
            A_log_c,
            dt_bias_c,
            do_c[:, t0:t1].contiguous(),
            init_s,
            cu=cu_sub,
            indices=indices_sub,
        )
        dq_out[:, t0:t1] = dq_s.to(q.dtype)
        dk_out[:, t0:t1] = dk_s.to(k.dtype)
        dv_out[:, t0:t1] = dv_s.to(v.dtype)
        dg_out[:, t0:t1] = dg_s.to(a.dtype)
        db_out[:, t0:t1] = db_s.to(b.dtype)
        dA_log_acc.add_(dA_s.reshape(A_log.shape).float())
        ddt_bias_acc.add_(ddt_s.reshape(dt_bias.shape).float())
    return (
        dq_out,
        dk_out,
        dv_out,
        dg_out.reshape(a.shape),
        db_out.reshape(b.shape),
        dA_log_acc.to(A_log.dtype),
        ddt_bias_acc.to(dt_bias.dtype),
    )


__all__ = [
    "fla_chunk_vjp",
    "fla_native_core_vjp",
    "get_fla_auxiliary_backward",
    "get_fla_chunk_backward",
    "validate_fla_backward_source",
]
