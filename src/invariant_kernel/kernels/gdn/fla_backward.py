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
):
    """Return the FLA chunk VJP for already-prepared Q/K/gate inputs."""
    del chunk_size
    import torch

    chunk = get_fla_chunk_backward()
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


def fla_chunk_vjp(q, k, v, g, beta, grad_output, initial_state, cu_seqlens, chunk_size):
    """Pinned FLA VJP with only the auxiliary state its backward consumes."""
    import torch
    from .sm100_backward import sm100_gdn_chunk_vjp, sm100_gdn_eligible

    if sm100_gdn_eligible(q, v, chunk_size):
        return sm100_gdn_chunk_vjp(
            q, k, v, g, beta, grad_output, initial_state, cu_seqlens, chunk_size
        )

    if chunk_size != 64:
        return fla_chunk_vjp_replay(
            q, k, v, g, beta, grad_output, initial_state, cu_seqlens, chunk_size
        )
    from .packed_meta_cache import fla_stable_clone

    get_fla_chunk_backward()
    native = _fla_native
    q, k, v, g, beta = (x.contiguous() for x in (q, k, v, g, beta))
    batch, tokens, heads, width = k.shape
    if batch == 1 and _is_full_single_seq(cu_seqlens, tokens):
        cu = None
        indices = None
    else:
        cu = fla_stable_clone(cu_seqlens.contiguous()) if cu_seqlens is not None else None
        indices = native.prepare_chunk_indices(cu, 64) if cu is not None else None
    gc = native.chunk_local_cumsum(
        g, chunk_size=64, scale=native.RCP_LN2,
        cu_seqlens=cu, chunk_indices=indices,
    )
    value_heads = beta.shape[2]
    chunks = (tokens + 63) // 64 if cu is None else len(indices)
    A = torch.zeros(batch, tokens, value_heads, 64, device=k.device, dtype=k.dtype)
    _fla_kkt_solve[(chunks, batch * value_heads)](
        k=k, g=gc, beta=beta, A=A, cu_seqlens=cu, chunk_indices=indices,
        T=tokens, H=heads, HV=value_heads, K=width, BT=64, BC=16,
    )
    dq, dk, dv, db, dg, _, _, _ = native.chunk_gated_delta_rule_bwd(
        q=q, k=k, v=v, g=gc, beta=beta, A=A, scale=k.shape[-1] ** -0.5,
        initial_state=initial_state.contiguous() if initial_state is not None else None,
        do=grad_output.to(q.dtype).contiguous(), dht=None,
        cu_seqlens=cu, chunk_indices=indices, chunk_size=64,
    )
    return [gradient.to(tensor.dtype) for gradient, tensor in
            zip((dq, dk, dv, dg, db), (q, k, v, g, beta), strict=True)]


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
    batch, tokens, heads, width = k_c.shape
    value_heads = v_c.shape[2]
    a3 = a.detach().reshape(batch, tokens, value_heads).contiguous()
    b3 = b.detach().reshape(batch, tokens, value_heads).contiguous()
    A_log_c = A_log.detach().contiguous()
    dt_bias_c = dt_bias.detach().contiguous()

    if batch == 1 and _is_full_single_seq(cu_seqlens, tokens):
        cu = None
        indices = None
    else:
        cu = fla_stable_clone(cu_seqlens.contiguous()) if cu_seqlens is not None else None
        indices = native.prepare_chunk_indices(cu, 64) if cu is not None else None

    qn, q_rstd = native.l2norm_fwd(q_c)
    kn, k_rstd = native.l2norm_fwd(k_c)
    beta_f = native.fused_beta_sigmoid(b3, scale=1.0)
    gc = native.gdn_gate_chunk_cumsum(
        g=a3,
        A_log=A_log_c,
        chunk_size=64,
        scale=native.RCP_LN2,
        dt_bias=dt_bias_c,
        cu_seqlens=cu,
        chunk_indices=indices,
    )
    chunks = (tokens + 63) // 64 if cu is None else len(indices)
    A = torch.zeros(batch, tokens, value_heads, 64, device=k_c.device, dtype=k_c.dtype)
    _fla_kkt_solve[(chunks, batch * value_heads)](
        k=kn, g=gc, beta=beta_f, A=A, cu_seqlens=cu, chunk_indices=indices,
        T=tokens, H=heads, HV=value_heads, K=width, BT=64, BC=16,
    )
    dqn, dkn, dv, db_f, dg_raw, _, dA_log, ddt_bias = native.chunk_gated_delta_rule_bwd(
        q=qn,
        k=kn,
        v=v_c,
        g=gc,
        beta=beta_f,
        A=A,
        scale=width ** -0.5,
        initial_state=initial_state.detach().contiguous() if initial_state is not None else None,
        do=grad_output.detach().to(q_c.dtype).contiguous(),
        dht=None,
        cu_seqlens=cu,
        chunk_indices=indices,
        use_gate_in_kernel=True,
        g_input=a3,
        A_log=A_log_c,
        dt_bias=dt_bias_c,
        chunk_size=64,
    )
    dq = native.l2norm_bwd(qn, q_rstd, dqn)
    dk = native.l2norm_bwd(kn, k_rstd, dkn)
    db = native.fused_beta_sigmoid_bwd(b3, db_f, scale=1.0)
    return (
        dq.to(q.dtype),
        dk.to(k.dtype),
        dv.to(v.dtype),
        dg_raw.reshape(a.shape).to(a.dtype),
        db.reshape(b.shape).to(b.dtype),
        dA_log.reshape(A_log.shape).to(A_log.dtype),
        ddt_bias.reshape(dt_bias.shape).to(dt_bias.dtype),
    )


__all__ = [
    "fla_chunk_vjp",
    "fla_native_core_vjp",
    "get_fla_auxiliary_backward",
    "get_fla_chunk_backward",
    "validate_fla_backward_source",
]
