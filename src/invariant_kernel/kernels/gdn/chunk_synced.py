# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Canonical chunk-synced GDN forward for trainer and engine prefill.

The FLA state pass computes each chunk's boundary state; a fused recurrent scan then computes the
within-chunk outputs, restarting from the corresponding bf16 boundary snapshot upcast to fp32, while the
cross-chunk chain retains FLA's fp32 final state. The bf16 snapshot and the fp32 chain are both part of
the arithmetic contract: substituting an algebraically equivalent state changes output bytes.
"""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch

from ..common.arch import is_sm100

_META_CACHE: OrderedDict = OrderedDict()
_META_CACHE_MAX = 512


def host_meta_enabled() -> bool:
    """Host-built chunk metadata (byte-identical to ``prepare_chunk_indices``/``offsets``)."""
    return True


def host_chunk_meta(lens, chunk_size: int, device, dtype=torch.int32):
    """``(chunk_indices, chunk_offsets)`` for host-known sequence lengths ``lens``."""
    key = (tuple(int(x) for x in lens), int(chunk_size), str(device), dtype)
    hit = _META_CACHE.get(key)
    if hit is not None:
        _META_CACHE.move_to_end(key)
        return hit
    nb = np.asarray([(int(L) + chunk_size - 1) // chunk_size for L in lens], dtype=np.int64)
    if nb.size:
        starts = np.cumsum(nb) - nb
        seq = np.repeat(np.arange(nb.size, dtype=np.int64), nb)
        ch = np.arange(int(nb.sum()), dtype=np.int64) - np.repeat(starts, nb)
        idx_np = np.stack([seq, ch], 1)
        off_np = np.concatenate([[0], np.cumsum(nb)])
    else:  # pragma: no cover - empty batch
        idx_np = np.zeros((0, 2), dtype=np.int64)
        off_np = np.zeros(1, dtype=np.int64)
    idx = torch.from_numpy(idx_np).to(dtype=dtype).to(device=device, non_blocking=True)
    off = torch.from_numpy(off_np).to(device=device, non_blocking=True)
    _META_CACHE[key] = (idx, off)
    if len(_META_CACHE) > _META_CACHE_MAX:
        _META_CACHE.popitem(last=False)
    return idx, off


_SEQ_CACHE: OrderedDict = OrderedDict()
_SEQ_CACHE_MAX = 64


def _seq_cache_key(cu_seqlens: torch.Tensor, chunk_size: int):
    if not torch.is_tensor(cu_seqlens) or cu_seqlens.numel() > 8192 or torch.is_inference(cu_seqlens):
        return None
    try:
        version = cu_seqlens._version
    except RuntimeError:
        return None
    return (id(cu_seqlens), version, int(chunk_size), str(cu_seqlens.device))


def sequence_metadata(cu_seqlens: torch.Tensor, chunk_size: int, device):
    """``(lens, cu_fla, cu_chunked, state_indices, n_chunks)`` for a packed batch, memoized."""
    key = _seq_cache_key(cu_seqlens, chunk_size)
    if key is None:
        lens = packed_lens(cu_seqlens)
        cu_chunked, state_indices, n_chunks = chunked_cu_seqlens_and_indices(cu_seqlens, chunk_size, device, lens=lens)
        return lens, cu_seqlens.clone(), cu_chunked, state_indices, n_chunks
    hit = _SEQ_CACHE.get(key)
    if hit is not None:
        _SEQ_CACHE.move_to_end(key)
        return hit[1]
    lens = packed_lens(cu_seqlens)
    cu_chunked, state_indices, n_chunks = chunked_cu_seqlens_and_indices(cu_seqlens, chunk_size, device, lens=lens)
    entry = (lens, cu_seqlens.clone(), cu_chunked, state_indices, n_chunks)
    _SEQ_CACHE[key] = (cu_seqlens, entry)
    if len(_SEQ_CACHE) > _SEQ_CACHE_MAX:
        _SEQ_CACHE.popitem(last=False)
    return entry


def _cached_uniform_seg_meta(
    seg_len: int, chunk_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    key = (seg_len, chunk_size, str(device))
    cached = _UNIFORM_CU_CACHE.get(key)
    if cached is not None:
        return cached
    cu_s = torch.tensor([0, seg_len], dtype=torch.int32, device=device)
    ci_s, co_s = host_chunk_meta([seg_len], chunk_size, device, cu_s.dtype)
    offsets = list(range(0, seg_len, chunk_size))
    offsets.append(seg_len)
    cu_ch = torch.tensor(offsets, dtype=torch.int32, device=device)
    entry = (cu_s, ci_s, co_s, cu_ch)
    _UNIFORM_CU_CACHE[key] = entry
    return entry


_UNIFORM_CU_CACHE: dict[tuple[int, int, str], tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]] = {}


def _chunk_boundary_states_from_cumsum(
    k: torch.Tensor,
    v: torch.Tensor,
    g_cs: torch.Tensor,
    beta: torch.Tensor,
    cu: torch.Tensor | None,
    chunk_indices: torch.Tensor | None,
    chunk_offsets: torch.Tensor | None,
    chunk_size: int,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    single_seq_len: int | None = None,
    seg_tokens: int | None = None,
):
    from .fla.chunk_delta_h import chunk_gated_delta_rule_fwd_h
    from .fla.chunk_scaled_dot_kkt import chunk_scaled_dot_kkt_fwd
    from .fla.solve_tril import solve_tril
    from .fla.wy_fast import recompute_w_u_fwd

    # Single-sequence SM100 segmented boundary pass: keeps temporary A/w/u buffers inside L2
    # while writing directly into pre-allocated h and propagating exact FP32 final_state.
    if (
        seg_tokens is not None
        and single_seq_len is not None
        and single_seq_len > seg_tokens
        and k.shape[0] == 1
        and k.shape[1] == single_seq_len
        and seg_tokens % chunk_size == 0
    ):
        B, T, _, K = k.shape
        H, V = v.shape[-2], v.shape[-1]
        nt_all = (T + chunk_size - 1) // chunk_size
        h = k.new_empty(B, nt_all, H, V, K)
        state = initial_state
        for s0 in range(0, T, seg_tokens):
            s1 = min(T, s0 + seg_tokens)
            c0 = s0 // chunk_size
            nt_s = (s1 - s0 + chunk_size - 1) // chunk_size
            ks, vs, gcs_s, bs = k[:, s0:s1], v[:, s0:s1], g_cs[:, s0:s1], beta[:, s0:s1]
            A_f32 = chunk_scaled_dot_kkt_fwd(
                k=ks,
                beta=bs,
                g=gcs_s,
                cu_seqlens=None,
                chunk_indices=None,
                chunk_size=chunk_size,
                output_dtype=torch.float32,
            )
            Ai = solve_tril(A=A_f32, cu_seqlens=None, chunk_indices=None, output_dtype=k.dtype)
            del A_f32
            w, u = recompute_w_u_fwd(
                k=ks, v=vs, beta=bs, A=Ai, g_cumsum=gcs_s, cu_seqlens=None, chunk_indices=None
            )
            del Ai
            _, _v_new, state = chunk_gated_delta_rule_fwd_h(
                k=ks,
                w=w,
                u=u,
                g=gcs_s,
                initial_state=state,
                output_final_state=(output_final_state or s1 < T),
                save_new_value=False,
                chunk_size=chunk_size,
                cu_seqlens=None,
                chunk_indices=None,
                chunk_offsets=None,
                h_out=h[:, c0 : c0 + nt_s],
            )
            del w, u
        return h, (state if output_final_state else None), chunk_indices

    A_f32 = chunk_scaled_dot_kkt_fwd(
        k=k,
        beta=beta,
        g=g_cs,
        cu_seqlens=cu,
        chunk_indices=chunk_indices,
        chunk_size=chunk_size,
        output_dtype=torch.float32,
    )
    A = solve_tril(A=A_f32, cu_seqlens=cu, chunk_indices=chunk_indices, output_dtype=k.dtype)
    del A_f32
    w, u = recompute_w_u_fwd(k=k, v=v, beta=beta, A=A, g_cumsum=g_cs, cu_seqlens=cu, chunk_indices=chunk_indices)
    del A
    h, _v_new, final_state = chunk_gated_delta_rule_fwd_h(
        k=k,
        w=w,
        u=u,
        g=g_cs,
        initial_state=initial_state,
        output_final_state=output_final_state,
        save_new_value=False,
        chunk_size=chunk_size,
        cu_seqlens=cu,
        chunk_indices=chunk_indices,
        chunk_offsets=chunk_offsets,
    )
    del w, u
    return h, final_state, chunk_indices


def chunk_boundary_states(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    cu_seqlens: torch.Tensor,
    chunk_size: int,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    lens: "list[int] | None" = None,
    cu_fla: torch.Tensor | None = None,
):
    """Per-chunk boundary states ``h`` via the vendored chunk STATE pass.

    Returns ``(h, final_state, chunk_indices)``. Passes ``save_new_value=False`` so the unused
    ``v_new`` buffer (2 GiB at 262K) is neither allocated nor written.
    """
    from .fla.cumsum import chunk_local_cumsum
    from .fla.index import prepare_chunk_indices, prepare_chunk_offsets
    from .batch_invariant import pin_fla_autotune_configs

    pin_fla_autotune_configs()

    cu = cu_seqlens.clone() if cu_fla is None else cu_fla
    if lens is not None:
        chunk_indices, chunk_offsets = host_chunk_meta(lens, chunk_size, cu.device, cu.dtype)
    else:
        chunk_indices = prepare_chunk_indices(cu, chunk_size)
        chunk_offsets = prepare_chunk_offsets(cu, chunk_size)

    g_cs = chunk_local_cumsum(g, chunk_size=chunk_size, cu_seqlens=cu, chunk_indices=chunk_indices)
    single_seq_len = lens[0] if (lens is not None and len(lens) == 1) else None
    seg_tokens = None
    if (
        single_seq_len is not None
        and k.is_cuda
        and is_sm100(k)
        and chunk_size == 64
        and single_seq_len >= 65536
    ):
        seg_tokens = 4096
    return _chunk_boundary_states_from_cumsum(
        k,
        v,
        g_cs,
        beta,
        cu,
        chunk_indices,
        chunk_offsets,
        chunk_size,
        initial_state=initial_state,
        output_final_state=output_final_state,
        single_seq_len=single_seq_len,
        seg_tokens=seg_tokens,
    )


def packed_lens(cu_seqlens: torch.Tensor) -> list[int]:
    """Host sequence lengths of a packed batch."""
    return (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()


def chunked_cu_seqlens_and_indices(cu_seqlens: torch.Tensor, chunk_size: int, device, lens=None):
    """Split a packed batch at every chunk boundary. Returns ``(cu_chunked, state_indices, n_chunks)``."""
    if lens is None:
        lens = packed_lens(cu_seqlens)
    offsets = [0]
    idx_rows = []
    row = 1  # row 0 of the padded pool is the NULL row
    for seq_len in lens:
        pos = 0
        while pos < seq_len:
            seg = min(chunk_size, seq_len - pos)
            offsets.append(offsets[-1] + seg)
            idx_rows.append(row)
            row += 1
            pos += seg
    cu_chunked = torch.tensor(offsets, dtype=torch.int32, device=device)
    M = len(idx_rows)
    state_indices = torch.zeros(M, chunk_size, dtype=torch.int32, device=device)
    state_indices[:, 0] = torch.tensor(idx_rows, dtype=torch.int32, device=device)
    return cu_chunked, state_indices, row - 1


def prefill_state_mode(state_mode: str | None = None, *, device: torch.device | str | int | None = None) -> str:
    """Select the boundary-state handoff for the chunk-synced trainer/prefill leaf.

    SM100 defaults to ``bf16`` (reading the canonical BF16 snapshot directly in registers);
    non-SM100 CUDA devices use ``pool``; explicit ``state_mode`` overrides for harness variants.
    """
    if state_mode is not None:
        mode = state_mode.strip().lower() or "bf16"
        if mode not in ("bf16", "pool"):
            raise RuntimeError(f"prefill state_mode must be 'bf16' or 'pool', found {state_mode!r}")
        return mode
    if torch.cuda.is_available() and not is_sm100(device):
        return "pool"
    return "bf16"


def _state_pool(h: torch.Tensor, n_chunks: int, device) -> torch.Tensor:
    """The fp32 state pool the recurrent/native core loads from: row 0 is the NULL row."""
    h_flat = h.reshape(-1, *h.shape[-3:])
    pool = torch.empty(n_chunks + 1, *h_flat.shape[-3:], dtype=torch.float32, device=device)
    pool[0].zero_()
    pool[1 : n_chunks + 1].copy_(h_flat[:n_chunks])
    return pool


def native_matched_prep(k_raw: torch.Tensor, a: torch.Tensor, b: torch.Tensor, A_log, dt_bias):
    """Canonical boundary-pass prep: L2-normalised keys and threshold-softplus/sigmoid gating."""
    from .matched_prep_gate import (
        maybe_matched_prep_fused_gate,
        maybe_matched_prep_fused_l2,
    )

    kn = maybe_matched_prep_fused_l2(k_raw)
    if kn is None:
        kf = k_raw.float()
        kn = (kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)).to(k_raw.dtype)

    fused = (
        maybe_matched_prep_fused_gate(a, b, A_log, dt_bias, beta_dtype=k_raw.dtype)
        if a.dtype == k_raw.dtype
        else None
    )
    if fused is None:
        x = a.float() + dt_bias.float()
        softplus = torch.where(x <= 20.0, torch.log(1.0 + torch.exp(x)), x)
        g = -torch.exp(A_log.float()) * softplus
        beta = torch.sigmoid(b.float()).to(k_raw.dtype)
    else:
        g, beta = fused
        if beta.dtype != k_raw.dtype:
            beta = beta.to(k_raw.dtype)
    return kn, g, beta


def gdn_native_chunk_synced_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    chunk_size: int,
    state_mode: str | None = None,
) -> torch.Tensor:
    """Canonical trainer/prefill forward: Causal-WY (SM100 C=64) or chunk-pass boundary + native scan."""
    dev = q.device if torch.is_tensor(q) else None
    mode = prefill_state_mode(state_mode, device=dev)
    if (
        mode == "bf16"
        and dev is not None
        and q.ndim == 4
        and q.shape[0] == 1
        and k.dtype == q.dtype
        and v.dtype == q.dtype
        and a.dtype == q.dtype
        and b.dtype == q.dtype
    ):
        from .causal_wy_prefill import causal_wy_prefill_eligible, causal_wy_prefill_fwd

        if causal_wy_prefill_eligible(
            device=dev,
            dtype=q.dtype,
            Hk=int(q.shape[-2]),
            Hv=int(v.shape[-2]),
            K=int(q.shape[-1]),
            V=int(v.shape[-1]),
            chunk_size=int(chunk_size),
        ):
            lens_host = (
                [int(q.shape[1])]
                if int(cu_seqlens.numel()) == 2
                else sequence_metadata(cu_seqlens, chunk_size, dev)[0]
            )
            return causal_wy_prefill_fwd(
                q,
                k,
                v,
                a,
                b,
                A_log,
                dt_bias,
                cu_seqlens=cu_seqlens,
                lens_host=lens_host,
            )

    from .matched_prep_gate import (
        maybe_matched_prep_fused_gate_cumsum,
        maybe_matched_prep_fused_l2,
    )
    from .ops import gdn_native_core_kernel

    T = q.shape[1]
    lens, cu_fla, cu_chunked, state_indices, n_chunks = sequence_metadata(cu_seqlens, chunk_size, dev)

    # Segmented single-sequence SM100 bf16-snapshot fast path: streams (prep + g + f)
    # in chunk-aligned segments writing directly into pre-allocated output, cutting
    # peak memory by ~7 GiB at 262K while staying bit-identical (exact FP32 carry).
    if (
        mode == "bf16"
        and k.is_cuda
        and is_sm100(k)
        and a.dtype == k.dtype
        and chunk_size == 64
        and len(lens) == 1
        and q.shape[0] == 1
        and T > 32768
        and lens[0] == T
    ):
        from .batch_invariant import pin_fla_autotune_configs
        from .cute_prefill import cute_prefill_bf16_state

        pin_fla_autotune_configs()
        seg_tokens = 32768
        output = torch.empty_like(v)
        state = None
        for s0 in range(0, T, seg_tokens):
            s1 = min(T, s0 + seg_tokens)
            sl = s1 - s0
            qs, ks, vs = q[:, s0:s1], k[:, s0:s1], v[:, s0:s1]
            a_s = a[s0:s1] if a.ndim == 2 else a[:, s0:s1]
            b_s = b[s0:s1] if b.ndim == 2 else b[:, s0:s1]
            cu_s, ci_s, co_s, cu_ch = _cached_uniform_seg_meta(sl, chunk_size, dev)
            fused_seg = maybe_matched_prep_fused_gate_cumsum(
                a_s,
                b_s,
                A_log,
                dt_bias,
                cu_seqlens=cu_s,
                chunk_indices=ci_s,
                chunk_size=chunk_size,
                beta_dtype=ks.dtype,
            )
            kn_s = maybe_matched_prep_fused_l2(ks)
            if kn_s is None:
                kf = ks.float()
                kn_s = (kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)).to(ks.dtype)
            if fused_seg is not None:
                gcs_s, beta_s = fused_seg
                h_s, state, _ = _chunk_boundary_states_from_cumsum(
                    kn_s,
                    vs,
                    gcs_s,
                    beta_s,
                    None,
                    None,
                    None,
                    chunk_size,
                    initial_state=state,
                    output_final_state=(s1 < T),
                )
                del kn_s, gcs_s, beta_s
            else:
                kn_s, g_s, beta_s = native_matched_prep(ks, a_s, b_s, A_log, dt_bias)
                h_s, state, _ = chunk_boundary_states(
                    None,
                    kn_s,
                    vs,
                    g_s.reshape(1, sl, -1),
                    beta_s.reshape(1, sl, -1),
                    cu_s,
                    chunk_size,
                    initial_state=state,
                    output_final_state=(s1 < T),
                    lens=[sl],
                    cu_fla=cu_s,
                )
                del kn_s, g_s, beta_s
            cute_prefill_bf16_state(
                qs,
                ks,
                vs,
                a_s,
                b_s,
                A_log,
                dt_bias,
                h_state=h_s.reshape(-1, *h_s.shape[-3:]),
                cu_seqlens=cu_ch,
                output=output[:, s0:s1],
            )
            del h_s
        return output

    fused_gcs_beta = None
    if k.is_cuda and a.dtype == k.dtype and chunk_size == 64:
        from .batch_invariant import pin_fla_autotune_configs

        pin_fla_autotune_configs()
        chunk_indices, chunk_offsets = host_chunk_meta(lens, chunk_size, cu_fla.device, cu_fla.dtype)
        fused_gcs_beta = maybe_matched_prep_fused_gate_cumsum(
            a,
            b,
            A_log,
            dt_bias,
            cu_seqlens=cu_fla,
            chunk_indices=chunk_indices,
            chunk_size=chunk_size,
            beta_dtype=k.dtype,
        )

    if fused_gcs_beta is not None:
        kn = maybe_matched_prep_fused_l2(k)
        if kn is None:
            kf = k.float()
            kn = (kf * torch.rsqrt((kf * kf).sum(-1, keepdim=True) + 1e-6)).to(k.dtype)
        g_cs, beta3 = fused_gcs_beta
        h, _final, _ci = _chunk_boundary_states_from_cumsum(
            kn, v, g_cs, beta3, cu_fla, chunk_indices, chunk_offsets, chunk_size
        )
        del kn, g_cs, beta3
    else:
        kn, g, beta = native_matched_prep(k, a, b, A_log, dt_bias)
        h, _final, _ci = chunk_boundary_states(
            None,
            kn,
            v,
            g.reshape(1, T, -1),
            beta.reshape(1, T, -1),
            cu_seqlens,
            chunk_size,
            lens=lens,
            cu_fla=cu_fla,
        )
        del kn, g, beta
    if mode == "bf16":
        from .cute_prefill import cute_prefill_bf16_state

        return cute_prefill_bf16_state(
            q, k, v, a, b, A_log, dt_bias,
            h_state=h.reshape(-1, *h.shape[-3:]), cu_seqlens=cu_chunked,
        )
    pool = _state_pool(h, n_chunks, dev)
    return gdn_native_core_kernel(
        q, k, v, a, b, A_log, dt_bias, ssm_state=pool, state_indices=state_indices, cu_seqlens=cu_chunked
    )


def gdn_chunk_synced_fwd(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    chunk_size: int,
) -> torch.Tensor:
    """Canonical trainer/prefill forward for already-prepared inputs."""
    from .ops import gdn_recurrent_kernel

    dev = q.device
    lens, cu_fla, cu_chunked, state_indices, n_chunks = sequence_metadata(cu_seqlens, chunk_size, dev)
    h, _final, _ci = chunk_boundary_states(q, k, v, g, beta, cu_seqlens, chunk_size, lens=lens, cu_fla=cu_fla)
    pool = _state_pool(h, n_chunks, dev)
    return gdn_recurrent_kernel(q, k, v, g, beta, ssm_state=pool, state_indices=state_indices, cu_seqlens=cu_chunked)
