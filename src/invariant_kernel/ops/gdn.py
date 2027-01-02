# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Public SM100 0-ULP Causal-WY Gated DeltaNet (C=64), short causal Conv1d, and L2-norm operators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from invariant_kernel.kernels.gdn.causal_conv1d_sm100 import (
    sm100_causal_conv1d_bwd,
    sm100_causal_conv1d_fwd,
)
from invariant_kernel.kernels.gdn.gated_norm_stats import (
    sm100_gdn_gated_rms_norm_backward,
)
from invariant_kernel.kernels.gdn.ops import (
    gdn_causal_conv,
    gdn_causal_conv_batched,
    gdn_l2norm as _kernel_gdn_l2norm,
    gdn_native_chunk_synced,
    gdn_native_chunk_synced_mixed,
)
from invariant_kernel.kernels.qwen35.norm_rope import (
    sm100_gdn_gated_rms_norm_forward,
)
from invariant_kernel.ops._validation import (
    _ensure_16b_aligned_bf16,
    _require_sm100_cuda,
)

if TYPE_CHECKING:
    from invariant_kernel.kernels.gdn.causal_wy_decode import CausalWyDecodeState

CAUSAL_WY_CHUNK: int = 64
CAUSAL_WY_HEAD_DIM: int = 128


def _validate_gdn_gates(
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    total_tokens: int,
    Hv: int,
    device: torch.device,
    op_name: str,
) -> None:
    for label, gate_t in (("a", a), ("b", b)):
        if (
            not isinstance(gate_t, torch.Tensor)
            or gate_t.device != device
            or gate_t.dtype is not torch.bfloat16
            or int(gate_t.shape[-1]) != Hv
            or int(gate_t.numel()) != total_tokens * Hv
        ):
            raise ValueError(
                f"{op_name} requires bfloat16 {label} with {total_tokens * Hv} elements and "
                f"trailing dim Hv={Hv} on {device}, got shape={getattr(gate_t, 'shape', None)} "
                f"dtype={getattr(gate_t, 'dtype', None)}"
            )
    for label, param_t in (("A_log", A_log), ("dt_bias", dt_bias)):
        if (
            not isinstance(param_t, torch.Tensor)
            or param_t.device != device
            or param_t.dtype not in (torch.float32, torch.bfloat16)
            or int(param_t.numel()) != Hv
        ):
            raise ValueError(
                f"{op_name} requires float32/bfloat16 {label} [{Hv}] on {device}, "
                f"got shape={getattr(param_t, 'shape', None)} dtype={getattr(param_t, 'dtype', None)}"
            )


def causal_wy_gdn(
    q_or_mixed: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    k: torch.Tensor | None = None,
    v: torch.Tensor | None = None,
    Hk: int | None = None,
    Hv: int | None = None,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """Autograd-enabled SM100 Causal-WY Gated DeltaNet (`C=64`, `D=128`) training/varlen operator.

    Executes the 3-stage ``tcgen05`` SM100 Causal-WY forward (`chunk_size=64`, `head_dim=128`)
    with ``0-ULP`` forward parity against :func:`causal_wy_gdn_prefill` (arbitrary chunked
    prefill) and :func:`causal_wy_gdn_decode_step` (step-by-step paged decode), paired with the
    SM100 CuTe ``tcgen05`` backward pass.

    Supports two input layouts:
    1. **Packed post-conv `mixed`** (``k=None, v=None``, ``Hk`` and ``Hv`` required):
       ``q_or_mixed`` has shape ``[T, (2*Hk + Hv)*128]`` or ``[B, S, (2*Hk + Hv)*128]`` BF16.
    2. **Split `(q, k, v)`** (``k`` and ``v`` provided):
       ``q, k`` have shape ``[T, Hk, 128]`` or ``[B, S, Hk, 128]`` BF16, and ``v`` has shape
       ``[T, Hv, 128]`` or ``[B, S, Hv, 128]`` BF16 (``Hv % Hk == 0``).

    Args:
        q_or_mixed: Packed ``mixed`` tensor or split ``q`` tensor in ``torch.bfloat16`` on SM100.
        a: Raw decay projection ``[..., Hv]`` in ``torch.bfloat16``.
        b: Raw update-rate projection ``[..., Hv]`` in ``torch.bfloat16``.
        A_log: Per-head log-decay parameter ``[Hv]`` in ``torch.float32`` or ``torch.bfloat16``.
        dt_bias: Per-head dt bias parameter ``[Hv]`` in ``torch.float32`` or ``torch.bfloat16``.
        k: Optional split key tensor ``[..., Hk, 128]`` in ``torch.bfloat16``.
        v: Optional split value tensor ``[..., Hv, 128]`` in ``torch.bfloat16``.
        Hk: Number of Q/K heads (required when passing packed ``mixed``).
        Hv: Number of V heads (required when passing packed ``mixed``; ``Hv % Hk == 0``).
        cu_seqlens: Optional cumulative sequence lengths ``[N + 1]`` in ``torch.int32`` on device.

    Returns:
        Output tensor ``[..., Hv, 128]`` in ``torch.bfloat16`` matching the leading token/batch
        dimensions of ``q_or_mixed``. Full autograd backward is supported for all inputs.
    """
    _require_sm100_cuda(q_or_mixed, "causal_wy_gdn")
    if q_or_mixed.dtype is not torch.bfloat16:
        raise ValueError(f"causal_wy_gdn requires bfloat16 activations, got {q_or_mixed.dtype}")

    if cu_seqlens is not None:
        if (
            not isinstance(cu_seqlens, torch.Tensor)
            or cu_seqlens.device != q_or_mixed.device
            or cu_seqlens.ndim != 1
            or int(cu_seqlens.numel()) < 2
            or cu_seqlens.dtype not in (torch.int32, torch.int64)
        ):
            raise ValueError(
                "causal_wy_gdn cu_seqlens must be 1D int32/int64 [N + 1] (N >= 1) on the same device"
            )
        if cu_seqlens.dtype is not torch.int32:
            cu_seqlens = cu_seqlens.to(torch.int32)
        if not cu_seqlens.is_contiguous():
            cu_seqlens = cu_seqlens.contiguous()

    if (k is None) != (v is None):
        raise ValueError("causal_wy_gdn requires either both k and v (split mode) or neither (mixed mode)")

    # Mode 1: Packed post-conv mixed [T, (2*Hk+Hv)*128] or [B, S, (2*Hk+Hv)*128].
    if k is None and v is None:
        if Hk is None or Hv is None:
            raise ValueError("causal_wy_gdn packed mixed mode requires explicit Hk and Hv")
        hk, hv = int(Hk), int(Hv)
        if hk <= 0 or hv <= 0 or (hv % hk) != 0:
            raise ValueError(f"causal_wy_gdn requires Hk > 0, Hv > 0, Hv % Hk == 0; got Hk={hk}, Hv={hv}")
        conv_d = (2 * hk + hv) * CAUSAL_WY_HEAD_DIM
        if q_or_mixed.ndim not in (2, 3) or int(q_or_mixed.shape[-1]) != conv_d:
            raise ValueError(
                f"causal_wy_gdn packed mixed expected [T, {conv_d}] or [B, S, {conv_d}], "
                f"got {tuple(q_or_mixed.shape)}"
            )
        if q_or_mixed.ndim == 3 and cu_seqlens is not None and int(q_or_mixed.shape[0]) != 1:
            raise ValueError(
                "causal_wy_gdn with cu_seqlens expects 2D [T, D] or [1, T, D] mixed tensor, "
                f"got {tuple(q_or_mixed.shape)}"
            )
        lead_shape = q_or_mixed.shape[:-1]
        total_tokens = int(q_or_mixed.numel() // conv_d)
        _validate_gdn_gates(
            a, b, A_log, dt_bias,
            total_tokens=total_tokens, Hv=hv, device=q_or_mixed.device, op_name="causal_wy_gdn",
        )
        out = gdn_native_chunk_synced_mixed(
            q_or_mixed,
            a,
            b,
            A_log,
            dt_bias,
            Hk=hk,
            Hv=hv,
            cu_seqlens=cu_seqlens,
        )
        return out.reshape(*lead_shape, hv, CAUSAL_WY_HEAD_DIM)

    # Mode 2: Split (q, k, v) in 3D [T, H*, 128] or 4D [B, S, H*, 128].
    assert k is not None and v is not None
    q = q_or_mixed
    if q.ndim not in (3, 4) or k.shape != q.shape or v.ndim != q.ndim:
        raise ValueError(
            f"causal_wy_gdn split mode expects matching 3D [T, H, 128] or 4D [B, S, H, 128] "
            f"tensors, got q={tuple(q.shape)}, k={tuple(k.shape)}, v={tuple(v.shape)}"
        )
    if k.device != q.device or v.device != q.device or k.dtype is not torch.bfloat16 or v.dtype is not torch.bfloat16:
        raise ValueError("causal_wy_gdn q, k, and v must all be bfloat16 on the same SM100 device")
    if int(q.shape[-1]) != CAUSAL_WY_HEAD_DIM or int(v.shape[-1]) != CAUSAL_WY_HEAD_DIM:
        raise ValueError(
            f"causal_wy_gdn requires head_dim == {CAUSAL_WY_HEAD_DIM}, "
            f"got q_dim={q.shape[-1]}, v_dim={v.shape[-1]}"
        )
    if q.shape[:-2] != v.shape[:-2]:
        raise ValueError(f"causal_wy_gdn q/v leading shape mismatch: {tuple(q.shape)} vs {tuple(v.shape)}")
    hk = int(q.shape[-2])
    hv = int(v.shape[-2])
    if Hk is not None and int(Hk) != hk:
        raise ValueError(f"Hk={Hk} does not match q.shape[-2]={hk}")
    if Hv is not None and int(Hv) != hv:
        raise ValueError(f"Hv={Hv} does not match v.shape[-2]={hv}")
    if hk <= 0 or hv <= 0 or (hv % hk) != 0:
        raise ValueError(f"causal_wy_gdn requires Hk > 0, Hv > 0, Hv % Hk == 0; got Hk={hk}, Hv={hv}")

    lead_shape = q.shape[:-2]
    total_tokens = int(q.numel() // (hk * CAUSAL_WY_HEAD_DIM))
    _validate_gdn_gates(
        a, b, A_log, dt_bias,
        total_tokens=total_tokens, Hv=hv, device=q.device, op_name="causal_wy_gdn",
    )

    if q.ndim == 3:
        cu = (
            cu_seqlens
            if cu_seqlens is not None
            else torch.tensor([0, total_tokens], dtype=torch.int32, device=q.device)
        )
        out_4d = gdn_native_chunk_synced(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            a.reshape(total_tokens, hv),
            b.reshape(total_tokens, hv),
            A_log,
            dt_bias,
            cu_seqlens=cu,
        )
        return out_4d.reshape(*lead_shape, hv, CAUSAL_WY_HEAD_DIM)

    if cu_seqlens is not None and int(q.shape[0]) != 1:
        raise ValueError(
            f"causal_wy_gdn with cu_seqlens expects [T, H, 128] or [1, T, H, 128], got {tuple(q.shape)}"
        )
    out_4d = gdn_native_chunk_synced(
        q,
        k,
        v,
        a.reshape(total_tokens, hv) if cu_seqlens is not None else a,
        b.reshape(total_tokens, hv) if cu_seqlens is not None else b,
        A_log,
        dt_bias,
        cu_seqlens=cu_seqlens,
    )
    return out_4d.reshape(*lead_shape, hv, CAUSAL_WY_HEAD_DIM)


def causal_wy_gdn_prefill(
    mixed: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    Hk: int,
    Hv: int,
    state: CausalWyDecodeState | None = None,
    e_pool: torch.Tensor | None = None,
    state_rows: torch.Tensor | None = None,
    tail_rows: torch.Tensor | None = None,
    has_initial_state: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Stateful SM100 Causal-WY (`C=64`) ragged/chunked prefill forward.

    Supports single-pass ragged varlen prefill as well as arbitrary multi-turn / chunked
    prefill continuations (including mid-chunk open-tail splits where ``pos % 64 != 0``) into
    a :class:`CausalWyDecodeState` + FP32 ``e_pool``. When ``state`` is supplied with
    ``state.pos``, any open ``C=64`` tail from a prior chunked prefill is automatically drained
    to the ``j == 63`` boundary via :func:`causal_wy_decode_step` before launching the 3-stage
    chunked prefill on the aligned remainder, advancing ``state.pos`` in-place and preserving
    exact ``0-ULP`` parity with :func:`causal_wy_gdn` and :func:`causal_wy_gdn_decode_step`.

    Forward-only rollout/inference primitive.

    Args:
        mixed: Packed post-conv QKV ``[T, (2*Hk + Hv)*128]`` in ``torch.bfloat16`` on SM100.
        a: Raw decay projection ``[T, Hv]`` in ``torch.bfloat16``.
        b: Raw update-rate projection ``[T, Hv]`` in ``torch.bfloat16``.
        A_log: Per-head log-decay ``[Hv]`` in ``torch.float32`` or ``torch.bfloat16``.
        dt_bias: Per-head dt bias ``[Hv]`` in ``torch.float32`` or ``torch.bfloat16``.
        cu_seqlens: Cumulative request lengths ``[N + 1]`` in ``torch.int32`` on device.
        Hk: Number of Q/K heads.
        Hv: Number of V heads (``Hv % Hk == 0``).
        state: Optional :class:`CausalWyDecodeState` receiving open-tail buffers & advancing ``pos``.
        e_pool: Optional 16B-aligned FP32 chunk-boundary state pool ``[slots, Hv, 128, 128]``
            (defaults to ``state.E_pool`` when ``state is not None``).
        state_rows: Optional request->``e_pool`` slot mapping ``[N]`` (``int32`` or ``int64``).
        tail_rows: Optional request->``state`` open-tail slot mapping ``[N]`` (``int64``, ``>= 1``
            since row ``0`` of ``CausalWyDecodeState`` is reserved as a scratch row, or any valid slot).
        has_initial_state: Optional ``[N]`` ``int32`` flags (``1`` to resume from existing state,
            ``0`` to start fresh from zero state). When ``None`` and ``state.pos`` is present,
            continuation is inferred automatically from ``state.pos[tail_rows] > 0``.

    Returns:
        Tuple ``(output, out_e_pool)`` where ``output`` has shape ``[T, Hv, 128]`` BF16.
    """
    _require_sm100_cuda(mixed, "causal_wy_gdn_prefill")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad for t in (mixed, a, b, A_log, dt_bias)
    ):
        raise RuntimeError(
            "causal_wy_gdn_prefill is a forward-only stateful inference primitive; "
            "use causal_wy_gdn for autograd training"
        )
    hk, hv = int(Hk), int(Hv)
    if hk <= 0 or hv <= 0 or (hv % hk) != 0:
        raise ValueError(
            f"causal_wy_gdn_prefill requires Hk > 0, Hv > 0, Hv % Hk == 0; got Hk={hk}, Hv={hv}"
        )
    conv_d = (2 * hk + hv) * CAUSAL_WY_HEAD_DIM
    if mixed.ndim != 2 or mixed.dtype is not torch.bfloat16 or int(mixed.shape[1]) != conv_d:
        raise ValueError(
            f"causal_wy_gdn_prefill expects bfloat16 mixed [T, {conv_d}], "
            f"got shape={tuple(mixed.shape)} dtype={mixed.dtype}"
        )
    total_tokens = int(mixed.shape[0])
    _validate_gdn_gates(
        a, b, A_log, dt_bias,
        total_tokens=total_tokens, Hv=hv, device=mixed.device, op_name="causal_wy_gdn_prefill",
    )
    if (
        not isinstance(cu_seqlens, torch.Tensor)
        or cu_seqlens.device != mixed.device
        or cu_seqlens.ndim != 1
        or int(cu_seqlens.numel()) < 2
    ):
        raise ValueError("causal_wy_gdn_prefill requires 1D cu_seqlens [N + 1] on mixed.device")
    cu_i32 = (
        cu_seqlens
        if (cu_seqlens.dtype is torch.int32 and cu_seqlens.is_contiguous())
        else cu_seqlens.to(torch.int32).contiguous()
    )

    if e_pool is None and state is not None:
        e_pool = state.E_pool

    num_reqs = int(cu_i32.numel()) - 1
    if state is not None and tail_rows is None:
        tail_rows = torch.arange(1, num_reqs + 1, dtype=torch.int64, device=mixed.device)
    if e_pool is not None and state_rows is None:
        if tail_rows is not None and int(e_pool.shape[0]) > int(tail_rows.max().item()):
            state_rows = tail_rows.to(torch.int64).contiguous()
        else:
            state_rows = torch.arange(num_reqs, dtype=torch.int64, device=mixed.device)

    from invariant_kernel.kernels.gdn.causal_wy_prefill import causal_wy_prefill_varlen

    # Stateless / non-tail-tracked fastpath.
    if state is None or tail_rows is None or state.pos is None:
        srows_i64 = (
            state_rows.to(torch.int64).contiguous() if state_rows is not None else None
        )
        trows_i64 = (
            tail_rows.to(torch.int64).contiguous() if tail_rows is not None else None
        )
        hinit_i32 = (
            has_initial_state.to(torch.int32).contiguous()
            if has_initial_state is not None
            else None
        )
        use_init = e_pool if (e_pool is not None and hinit_i32 is not None) else None
        return causal_wy_prefill_varlen(
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_i32,
            Hk=hk,
            Hv=hv,
            y=mixed,
            initial_E=use_init,
            out_E=e_pool,
            state_rows=srows_i64,
            has_initial_state=hinit_i32,
            tail_rows=trows_i64,
            tail_state=state,
        )

    if e_pool is None:
        raise ValueError(
            "causal_wy_gdn_prefill requires e_pool (or state.E_pool) when state is provided"
        )
    assert state_rows is not None

    cu_host = [int(v) for v in cu_i32.cpu().tolist()]  # host-sync-ok: chunked prefill metadata planning
    if len(cu_host) != num_reqs + 1 or cu_host[0] != 0 or cu_host[-1] != total_tokens:
        raise ValueError(
            f"cu_seqlens {cu_host} must start at 0 and end at T={total_tokens}"
        )
    lens_host = [cu_host[i + 1] - cu_host[i] for i in range(num_reqs)]
    if any(ln < 0 for ln in lens_host):
        raise ValueError(f"cu_seqlens must be non-decreasing, got {cu_host}")

    trows_i64 = tail_rows.to(device=mixed.device, dtype=torch.int64).contiguous()
    srows_i64 = state_rows.to(device=mixed.device, dtype=torch.int64).contiguous()
    trows_host = [int(v) for v in trows_i64.cpu().tolist()]
    hinit_host = (
        None
        if has_initial_state is None
        else [int(v) for v in has_initial_state.to(device="cpu", dtype=torch.int32).tolist()]
    )

    pos0_list: list[int] = []
    for i in range(num_reqs):
        tr_i = trows_host[i]
        if hinit_host is not None and hinit_host[i] == 0:
            state.pos[tr_i] = 0
            state.zero_rows(trows_i64[i : i + 1])
            pos0_list.append(0)
        else:
            pos0_list.append(int(state.pos[tr_i].item()))

    has_open_tail = any(
        (pos0_list[i] % CAUSAL_WY_CHUNK) != 0 and lens_host[i] > 0 for i in range(num_reqs)
    )
    if not has_open_tail:
        eff_hinit_vals = [
            (hinit_host[i] if hinit_host is not None else (1 if pos0_list[i] > 0 else 0))
            for i in range(num_reqs)
        ]
        any_init = any(v != 0 for v in eff_hinit_vals)
        eff_hinit = (
            torch.tensor(eff_hinit_vals, dtype=torch.int32, device=mixed.device)
            if any_init
            else None
        )
        out, out_e = causal_wy_prefill_varlen(
            a=a,
            b=b,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=cu_i32,
            Hk=hk,
            Hv=hv,
            y=mixed,
            lens_host=lens_host,
            initial_E=e_pool if any_init else None,
            out_E=e_pool,
            state_rows=srows_i64,
            has_initial_state=eff_hinit,
            tail_rows=trows_i64,
            tail_state=state,
        )
        for i in range(num_reqs):
            state.pos[trows_host[i]] = pos0_list[i] + lens_host[i]
        return out, out_e

    # Open-tail continuation path: drain open C=64 tail via decode steps to chunk boundary,
    # then run 3-stage Causal-WY prefill on the chunk-aligned suffix.
    from invariant_kernel.kernels.gdn.causal_wy_decode import causal_wy_decode_step

    out_full = torch.empty((total_tokens, hv, CAUSAL_WY_HEAD_DIM), dtype=torch.bfloat16, device=mixed.device)
    rem_starts: list[int] = []
    for i in range(num_reqs):
        tok_start = cu_host[i]
        ln = lens_host[i]
        p0 = pos0_list[i]
        rem_in_chunk = (CAUSAL_WY_CHUNK - (p0 % CAUSAL_WY_CHUNK)) % CAUSAL_WY_CHUNK
        dec_steps = min(ln, rem_in_chunk) if rem_in_chunk > 0 else 0
        if dec_steps > 0:
            tr_1 = trows_i64[i : i + 1]
            sr_1_i32 = srows_i64[i : i + 1].to(torch.int32)
            for step in range(dec_steps):
                tok = tok_start + step
                causal_wy_decode_step(
                    mixed[tok : tok + 1],
                    a[tok : tok + 1],
                    b[tok : tok + 1],
                    A_log,
                    dt_bias,
                    state=state,
                    e_pool=e_pool,
                    tail_rows=tr_1,
                    state_rows=sr_1_i32,
                    pos_table=state.pos,
                    advance_pos=True,
                    output=out_full[tok : tok + 1],
                )
        rem_starts.append(tok_start + dec_steps)

    rem_seqs = [i for i in range(num_reqs) if rem_starts[i] < cu_host[i + 1]]
    if rem_seqs:
        rem_lens = [cu_host[i + 1] - rem_starts[i] for i in rem_seqs]
        rem_cu_vals = [0]
        for rl in rem_lens:
            rem_cu_vals.append(rem_cu_vals[-1] + rl)
        rem_cu = torch.tensor(rem_cu_vals, dtype=torch.int32, device=mixed.device)
        rem_idx = torch.tensor(rem_seqs, dtype=torch.int64, device=mixed.device)
        rem_trows = trows_i64.index_select(0, rem_idx)
        rem_srows = srows_i64.index_select(0, rem_idx)
        rem_hinit_vals = [
            1 if (pos0_list[i] + (rem_starts[i] - cu_host[i])) > 0 else 0 for i in rem_seqs
        ]
        any_rem_init = any(rem_hinit_vals)
        rem_hinit = (
            torch.tensor(rem_hinit_vals, dtype=torch.int32, device=mixed.device)
            if any_rem_init
            else None
        )
        y_pack = torch.cat([mixed[rem_starts[i] : cu_host[i + 1]] for i in rem_seqs], dim=0)
        a_pack = torch.cat([a[rem_starts[i] : cu_host[i + 1]] for i in rem_seqs], dim=0)
        b_pack = torch.cat([b[rem_starts[i] : cu_host[i + 1]] for i in rem_seqs], dim=0)
        o_pack, _ = causal_wy_prefill_varlen(
            a=a_pack,
            b=b_pack,
            A_log=A_log,
            dt_bias=dt_bias,
            cu_seqlens=rem_cu,
            Hk=hk,
            Hv=hv,
            y=y_pack,
            lens_host=rem_lens,
            initial_E=e_pool if any_rem_init else None,
            out_E=e_pool,
            state_rows=rem_srows,
            has_initial_state=rem_hinit,
            tail_rows=rem_trows,
            tail_state=state,
        )
        off = 0
        for i, rl in zip(rem_seqs, rem_lens, strict=True):
            out_full[rem_starts[i] : cu_host[i + 1]].copy_(o_pack[off : off + rl])
            state.pos[trows_host[i]] = pos0_list[i] + lens_host[i]
            off += rl

    return out_full, e_pool


def causal_wy_gdn_decode_step(
    mixed_step: torch.Tensor,
    a_step: torch.Tensor,
    b_step: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    state: CausalWyDecodeState,
    e_pool: torch.Tensor | None = None,
    tail_rows: torch.Tensor,
    state_rows: torch.Tensor,
    pos_table: torch.Tensor | None = None,
    advance_pos: bool = True,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Single-step SM100 Causal-WY (`C=64`) paged decode with inline ``j == 63`` boundary commit.

    Executes the zero-TMEM ``mma.sync.m16n8k16.bf16`` paged decode kernel across ``N`` active
    requests in parallel, committing ``E`` into ``e_pool[state_rows]`` whenever a request reaches
    token ``j == 63`` of its 64-token chunk. Forward output and state are ``0-ULP`` bitwise
    identical to :func:`causal_wy_gdn` and :func:`causal_wy_gdn_prefill`. Forward-only.

    Args:
        mixed_step: Single-step post-conv QKV ``[N, (2*Hk + Hv)*128]`` in ``torch.bfloat16``.
        a_step: Single-step decay projection ``[N, Hv]`` in ``torch.bfloat16``.
        b_step: Single-step update-rate projection ``[N, Hv]`` in ``torch.bfloat16``.
        A_log: Per-head log-decay ``[Hv]`` in ``torch.float32`` or ``torch.bfloat16``.
        dt_bias: Per-head dt bias ``[Hv]`` in ``torch.float32`` or ``torch.bfloat16``.
        state: Allocated :class:`CausalWyDecodeState`.
        e_pool: FP32 state pool ``[slots, Hv, 128, 128]`` (defaults to ``state.E_pool``).
        tail_rows: Open-tail slot indices ``[N]`` (``int64`` or ``int32``).
        state_rows: Entry-state slot indices ``[N]`` (``int32`` or ``int64``).
        pos_table: Per-slot token position table (defaults to ``state.pos``).
        advance_pos: Advance ``pos_table[tail_rows]`` by ``1`` inside the kernel (default ``True``).
        output: Optional preallocated output tensor ``[N, Hv, 128]`` in ``torch.bfloat16``.

    Returns:
        Decode step output ``[N, Hv, 128]`` in ``torch.bfloat16``.
    """
    _require_sm100_cuda(mixed_step, "causal_wy_gdn_decode_step")
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (mixed_step, a_step, b_step, A_log, dt_bias)
    ):
        raise RuntimeError("causal_wy_gdn_decode_step is a forward-only inference primitive")
    from invariant_kernel.kernels.gdn.causal_wy_decode import (
        CausalWyDecodeState,
        causal_wy_decode_step,
    )

    if not isinstance(state, CausalWyDecodeState):
        raise TypeError(
            f"causal_wy_gdn_decode_step requires state: CausalWyDecodeState, got {type(state).__name__}"
        )
    hk, hv = int(state.Hk), int(state.Hv)
    conv_d = (2 * hk + hv) * CAUSAL_WY_HEAD_DIM
    if mixed_step.ndim != 2 or mixed_step.dtype is not torch.bfloat16 or int(mixed_step.shape[1]) != conv_d:
        raise ValueError(
            f"causal_wy_gdn_decode_step expects bfloat16 mixed_step [N, {conv_d}], "
            f"got shape={tuple(mixed_step.shape)} dtype={mixed_step.dtype}"
        )
    batch = int(mixed_step.shape[0])
    _validate_gdn_gates(
        a_step, b_step, A_log, dt_bias,
        total_tokens=batch, Hv=hv, device=mixed_step.device, op_name="causal_wy_gdn_decode_step",
    )
    resolved_e = state.E_pool if e_pool is None else e_pool
    if resolved_e is None:
        raise ValueError("causal_wy_gdn_decode_step requires e_pool or state.E_pool")
    resolved_pos = state.pos if pos_table is None else pos_table
    if resolved_pos is None:
        raise ValueError("causal_wy_gdn_decode_step requires pos_table or state.pos")
    return causal_wy_decode_step(
        mixed_step,
        a_step,
        b_step,
        A_log,
        dt_bias,
        state=state,
        e_pool=resolved_e,
        tail_rows=tail_rows,
        state_rows=state_rows,
        pos_table=resolved_pos,
        output=output,
        advance_pos=advance_pos,
    )


class _Sm100VarlenCausalConv1dFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        bias: torch.Tensor | None,
        cu_seqlens: torch.Tensor,
        activation: str | None,
    ) -> torch.Tensor:
        x_c = _ensure_16b_aligned_bf16(x)
        w_2d = weight.squeeze(1) if (weight.ndim == 3 and weight.shape[1] == 1) else weight
        w_c = _ensure_16b_aligned_bf16(w_2d)
        b_c = None if bias is None else _ensure_16b_aligned_bf16(bias)
        y = sm100_causal_conv1d_fwd(
            x_c,
            w_c,
            b_c,
            cu_seqlens=cu_seqlens,
            activation=activation,
        )
        if y is None:
            raise ValueError(
                "varlen causal_conv1d on SM100 requires x [T, D] (T > 0, D >= 256, D % 256 == 0) "
                f"and weight [D, 4] (or [D, 1, 4]), got x={tuple(x.shape)} weight={tuple(weight.shape)}"
            )
        ctx.has_bias = bias is not None
        ctx.weight_shape = weight.shape
        ctx.weight_dtype = weight.dtype
        ctx.bias_dtype = bias.dtype if bias is not None else None
        ctx.activation = activation
        # Preserve float32 dtype metadata on w_bwd / b_bwd so sm100_causal_conv1d_bwd sets
        # out_fp32=True and skips stage-2 BF16 truncation of dw/db while evaluating the
        # exact BF16-rounded w_c / b_c weights used in forward.
        w_bwd = w_c.to(torch.float32) if weight.dtype is torch.float32 else w_c
        if bias is not None:
            assert b_c is not None
            b_bwd = b_c.to(torch.float32) if bias.dtype is torch.float32 else b_c
            ctx.save_for_backward(x_c, w_bwd, b_bwd, cu_seqlens)
        else:
            ctx.save_for_backward(x_c, w_bwd, cu_seqlens)
        return y

    @staticmethod
    def backward(
        ctx: Any,
        dy: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        if ctx.has_bias:
            x_c, w_bwd, b_bwd, cu_seqlens = ctx.saved_tensors
        else:
            x_c, w_bwd, cu_seqlens = ctx.saved_tensors
            b_bwd = None
        dy_c = _ensure_16b_aligned_bf16(dy)
        res = sm100_causal_conv1d_bwd(
            dy_c,
            x_c,
            w_bwd,
            b_bwd,
            cu_seqlens=cu_seqlens,
            activation=ctx.activation,
        )
        if res is None:
            raise RuntimeError("SM100 varlen causal_conv1d backward failed eligibility check")
        dx, dw_2d, db = res
        dx_out = dx if ctx.needs_input_grad[0] else None
        dw_out = (
            dw_2d.to(ctx.weight_dtype).view(ctx.weight_shape)
            if ctx.needs_input_grad[1]
            else None
        )
        db_out = (
            db.to(ctx.bias_dtype)
            if (ctx.has_bias and ctx.needs_input_grad[2] and db is not None)
            else None
        )
        return dx_out, dw_out, db_out, None, None


def causal_conv1d(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    cu_seqlens: torch.Tensor | None = None,
    initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
    return_final_state: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Batch-invariant SM100 depthwise short causal 1D convolution.

    - **Packed varlen mode (``cu_seqlens is not None``):** Runs the SM100 CuTe DSL varlen
      ``causal_conv1d`` forward and fused sliding-window backward (`x: [T, D]` BF16,
      `weight: [D, 4]` or `[D, 1, 4]`, `D >= 256, D % 256 == 0`).
    - **Dense / stateful streaming mode (``cu_seqlens is None``):** Runs the ``0-ULP``
      elementwise FP32-accumulated causal depthwise convolution on 2D ``[T, D]`` or 3D
      ``[B, T, D]`` sequences with optional ``initial_state`` and ``return_final_state``.

    Args:
        x: Input activations ``[T, D]`` (or ``[B, T, D]`` when ``cu_seqlens=None``) in
            ``torch.bfloat16`` on an SM100 CUDA device.
        weight: Depthwise convolution taps ``[D, W]`` or ``[D, 1, W]`` (``W == 4`` required for
            varlen ``cu_seqlens`` mode) in ``torch.bfloat16`` or ``torch.float32``.
        bias: Optional per-channel bias ``[D]`` in ``torch.bfloat16`` or ``torch.float32``.
        cu_seqlens: Optional cumulative sequence lengths ``[N + 1]`` in ``torch.int32``.
        initial_state: Optional ring state ``[D, W - 1]`` (2D ``x``) or ``[B, D, W - 1]``
            (3D ``x``) when ``cu_seqlens is None``.
        activation: Activation applied in FP32 before BF16 output rounding: ``"silu"``,
            ``"swish"``, or ``None``.
        return_final_state: When ``True`` (and ``cu_seqlens is None``), returns
            ``(y, final_state)`` for chunked/stepwise streaming.

    Returns:
        Convolved tensor ``y`` matching ``x.shape`` in ``torch.bfloat16``, or
        ``(y, final_state)`` when ``return_final_state=True``. Autograd is supported.
    """
    _require_sm100_cuda(x, "causal_conv1d")
    if x.ndim not in (2, 3):
        raise ValueError(
            f"causal_conv1d expects 2D [T, D] or 3D [B, T, D] x, got {tuple(x.shape)}"
        )
    if x.dtype is not torch.bfloat16:
        raise ValueError(f"causal_conv1d requires bfloat16 x, got {x.dtype}")
    if activation not in (None, "silu", "swish"):
        raise ValueError(
            f"causal_conv1d activation must be None, 'silu', or 'swish', got {activation!r}"
        )
    if not isinstance(weight, torch.Tensor) or weight.device != x.device:
        raise ValueError("causal_conv1d requires weight on the same SM100 device as x")
    if weight.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"causal_conv1d requires bfloat16 or float32 weight, got {weight.dtype}")
    if weight.ndim == 3 and int(weight.shape[1]) == 1:
        w_2d = weight.squeeze(1)
    elif weight.ndim == 2:
        w_2d = weight
    else:
        raise ValueError(
            f"causal_conv1d expects weight [D, W] or [D, 1, W], got {tuple(weight.shape)}"
        )
    if int(w_2d.shape[0]) != int(x.shape[-1]):
        raise ValueError(
            f"causal_conv1d channel dimension mismatch: x={tuple(x.shape)} vs weight={tuple(weight.shape)}"
        )
    if bias is not None:
        if (
            not isinstance(bias, torch.Tensor)
            or bias.device != x.device
            or bias.ndim != 1
            or int(bias.shape[0]) != int(x.shape[-1])
            or bias.dtype not in (torch.bfloat16, torch.float32)
        ):
            raise ValueError(
                f"causal_conv1d bias must be 1D [{int(x.shape[-1])}] bfloat16/float32 on x.device, "
                f"got shape={getattr(bias, 'shape', None)} dtype={getattr(bias, 'dtype', None)}"
            )

    if cu_seqlens is not None:
        if initial_state is not None or return_final_state:
            raise ValueError(
                "varlen causal_conv1d (cu_seqlens != None) starts each packed sequence from zero "
                "state and does not accept initial_state or return_final_state=True"
            )
        if x.ndim != 2:
            raise ValueError(
                f"varlen causal_conv1d expects 2D x [T, D], got {tuple(x.shape)}"
            )
        if (
            not isinstance(cu_seqlens, torch.Tensor)
            or cu_seqlens.device != x.device
            or cu_seqlens.ndim != 1
            or int(cu_seqlens.numel()) < 2
        ):
            raise ValueError("varlen causal_conv1d requires 1D cu_seqlens [N + 1] on x.device")
        cu_i32 = (
            cu_seqlens
            if (cu_seqlens.dtype is torch.int32 and cu_seqlens.is_contiguous())
            else cu_seqlens.to(torch.int32).contiguous()
        )
        t_len, d_dim = int(x.shape[0]), int(x.shape[1])
        if d_dim < 256 or (d_dim % 256) != 0 or tuple(w_2d.shape) != (d_dim, 4):
            raise ValueError(
                f"SM100 varlen causal_conv1d requires D >= 256, D % 256 == 0, and weight [D, 4], "
                f"got x={tuple(x.shape)} weight={tuple(weight.shape)}"
            )
        if t_len == 0:
            return torch.empty_like(x)
        needs_grad = torch.is_grad_enabled() and (
            x.requires_grad or weight.requires_grad or (bias is not None and bias.requires_grad)
        )
        if needs_grad:
            return _Sm100VarlenCausalConv1dFn.apply(x, weight, bias, cu_i32, activation)
        y = sm100_causal_conv1d_fwd(
            _ensure_16b_aligned_bf16(x),
            _ensure_16b_aligned_bf16(w_2d),
            None if bias is None else _ensure_16b_aligned_bf16(bias),
            cu_seqlens=cu_i32,
            activation=activation,
        )
        if y is None:
            raise ValueError(
                f"SM100 varlen causal_conv1d rejected inputs x={tuple(x.shape)} weight={tuple(weight.shape)}"
            )
        return y

    # Dense [T, D] or [B, T, D] without initial_state on eligible SM100 (D % 256 == 0, W == 4)
    # routes through the exact same SM100 CuTe 0-ULP kernel via synthetic cu_seqlens so
    # packed varlen (cu_seqlens != None), single-sequence [T, D], and batched [B, T, D] are
    # 0-ULP bitwise identical and get fused SM100 CuTe forward + backward speedups.
    if (
        initial_state is None
        and x.ndim in (2, 3)
        and int(x.shape[-1]) >= 256
        and (int(x.shape[-1]) % 256) == 0
        and tuple(w_2d.shape) == (int(x.shape[-1]), 4)
    ):
        if x.ndim == 2:
            t_len, d_dim = int(x.shape[0]), int(x.shape[1])
            if t_len == 0:
                y_2d = torch.empty_like(x)
            else:
                auto_cu = torch.tensor([0, t_len], dtype=torch.int32, device=x.device)
                needs_grad = torch.is_grad_enabled() and (
                    x.requires_grad
                    or weight.requires_grad
                    or (bias is not None and bias.requires_grad)
                )
                if needs_grad:
                    y_2d = _Sm100VarlenCausalConv1dFn.apply(x, weight, bias, auto_cu, activation)
                else:
                    y_2d_opt = sm100_causal_conv1d_fwd(
                        _ensure_16b_aligned_bf16(x),
                        _ensure_16b_aligned_bf16(w_2d),
                        None if bias is None else _ensure_16b_aligned_bf16(bias),
                        cu_seqlens=auto_cu,
                        activation=activation,
                    )
                    if y_2d_opt is None:
                        raise ValueError(
                            f"SM100 causal_conv1d rejected inputs x={tuple(x.shape)} weight={tuple(weight.shape)}"
                        )
                    y_2d = y_2d_opt
            if not return_final_state:
                return y_2d
            xp_2d = torch.cat([x.new_zeros((3, d_dim)), x], dim=0)
            return y_2d, xp_2d[t_len:].transpose(0, 1).contiguous()

        n_batch, t_len, d_dim = int(x.shape[0]), int(x.shape[1]), int(x.shape[2])
        if n_batch == 0 or t_len == 0:
            y_3d = torch.empty_like(x)
        else:
            x_flat = x.reshape(n_batch * t_len, d_dim)
            auto_cu = torch.arange(
                0, (n_batch + 1) * t_len, t_len, dtype=torch.int32, device=x.device
            )
            needs_grad = torch.is_grad_enabled() and (
                x.requires_grad
                or weight.requires_grad
                or (bias is not None and bias.requires_grad)
            )
            if needs_grad:
                y_flat = _Sm100VarlenCausalConv1dFn.apply(x_flat, weight, bias, auto_cu, activation)
            else:
                y_flat_opt = sm100_causal_conv1d_fwd(
                    _ensure_16b_aligned_bf16(x_flat),
                    _ensure_16b_aligned_bf16(w_2d),
                    None if bias is None else _ensure_16b_aligned_bf16(bias),
                    cu_seqlens=auto_cu,
                    activation=activation,
                )
                if y_flat_opt is None:
                    raise ValueError(
                        f"SM100 causal_conv1d rejected inputs x={tuple(x.shape)} weight={tuple(weight.shape)}"
                    )
                y_flat = y_flat_opt
            y_3d = y_flat.view(n_batch, t_len, d_dim)
        if not return_final_state:
            return y_3d
        xp_3d = torch.cat([x.new_zeros((n_batch, 3, d_dim)), x], dim=1)
        return y_3d, xp_3d[:, t_len:].transpose(1, 2).contiguous()

    # Stateful streaming / general-width fallback (initial_state != None or D % 256 != 0 or W != 4).
    w_wire = w_2d if w_2d.dtype is torch.bfloat16 else w_2d.to(torch.bfloat16)
    b_wire = None if bias is None else (bias if bias.dtype is torch.bfloat16 else bias.to(torch.bfloat16))
    if x.ndim == 2:
        return gdn_causal_conv(
            x,
            w_wire,
            b_wire,
            initial_state=initial_state,
            activation=activation,
            return_final_state=return_final_state,
        )
    if x.ndim == 3:
        y_3d = gdn_causal_conv_batched(
            x,
            w_wire,
            b_wire,
            initial_state=initial_state,
            activation=activation,
        )
        if not return_final_state:
            return y_3d
        n_batch, t_len, d_dim = x.shape
        k_w = int(w_wire.shape[-1])
        pad = (
            x.new_zeros((n_batch, k_w - 1, d_dim))
            if initial_state is None
            else initial_state.transpose(1, 2).to(x.dtype)
        )
        xp = torch.cat([pad, x], dim=1)
        final_state = xp[:, t_len:].transpose(1, 2).contiguous()
        return y_3d, final_state
    raise ValueError(
        f"causal_conv1d expects 2D [T, D] or 3D [B, T, D] x when cu_seqlens=None, got {tuple(x.shape)}"
    )


def gdn_l2norm(x: torch.Tensor) -> torch.Tensor:
    """Batch-invariant SM100 head-wise ``D=128`` L2 normalization ``x * rsqrt(sum(x^2) + 1e-6)``.

    Args:
        x: Input tensor ``[..., 128]`` in ``torch.bfloat16`` (or ``torch.float32``) on SM100.

    Returns:
        L2-normalized tensor matching ``x.shape`` and ``x.dtype``. Autograd is supported.
    """
    _require_sm100_cuda(x, "gdn_l2norm")
    if x.ndim < 1 or int(x.shape[-1]) != CAUSAL_WY_HEAD_DIM:
        raise ValueError(
            f"gdn_l2norm requires trailing head dimension {CAUSAL_WY_HEAD_DIM}, got {tuple(x.shape)}"
        )
    if x.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(f"gdn_l2norm requires bfloat16 or float32 x, got {x.dtype}")
    return _kernel_gdn_l2norm(x)


class _RmsNormGatedFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        gate: torch.Tensor,
        weight: torch.Tensor,
        eps: float,
        activation: str,
    ) -> torch.Tensor:
        if activation == "sigmoid":
            wire_w = (
                weight
                if (weight.device == x.device and weight.is_contiguous())
                else weight.to(device=x.device).contiguous()
            )
        else:
            wire_w = (
                weight
                if (weight.dtype is torch.bfloat16 and weight.device == x.device and weight.is_contiguous())
                else weight.to(device=x.device, dtype=torch.bfloat16).contiguous()
            )
        out = sm100_gdn_gated_rms_norm_forward(
            x, gate, wire_w, float(eps), activation=activation
        )
        ctx.save_for_backward(x, gate, weight)
        ctx.eps = float(eps)
        ctx.activation = activation
        return out

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        x, gate, weight = ctx.saved_tensors
        needs = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
        )
        if not any(needs):
            return None, None, None, None, None
        dy = grad_output if grad_output.dtype is torch.bfloat16 else grad_output.to(torch.bfloat16)
        with torch.cuda.device(x.device):
            grads = sm100_gdn_gated_rms_norm_backward(
                x,
                gate,
                weight,
                dy,
                ctx.eps,
                activation=ctx.activation,
                needs=needs,
            )
        if grads is None:
            raise RuntimeError(
                f"rms_norm_gated SM100 backward ineligible for x={tuple(x.shape)} "
                f"activation={ctx.activation!r}"
            )
        return grads[0], grads[1], grads[2], None, None


def rms_norm_gated(
    x: torch.Tensor,
    gate: torch.Tensor,
    weight: torch.Tensor,
    *,
    eps: float = 1e-6,
    activation: str = "silu",
) -> torch.Tensor:
    """Batch-invariant SM100 GDN gated RMSNorm ``weight * rms_norm(x) * act(gate)`` (``D=128``).

    Supports arbitrary leading shapes ``[..., 128]`` (including 2D ``[T*H, 128]`` and 3D+
    ``[..., H, 128]``) and ``activation in {"silu", "swish", "sigmoid"}`` with fused SM100
    in-register ``rstd`` backward.

    Args:
        x: Input tensor ``[..., 128]`` in ``torch.bfloat16`` on SM100 CUDA.
        gate: Output gate tensor matching ``x.shape`` in ``torch.bfloat16``.
        weight: Direct scale parameter ``[128]`` in ``torch.bfloat16`` or ``torch.float32``.
        eps: Numerical stability epsilon (default ``1e-6``).
        activation: Gate activation in ``{"silu", "swish", "sigmoid"}`` (default ``"silu"``).

    Returns:
        Gated normalized tensor matching ``x.shape`` in ``torch.bfloat16``. Autograd is supported.
    """
    _require_sm100_cuda(x, "rms_norm_gated")
    act = "silu" if activation is None else str(activation).lower()
    if act not in ("silu", "swish", "sigmoid"):
        raise ValueError(
            f"rms_norm_gated supports activation in ('silu', 'swish', 'sigmoid'), got {activation!r}"
        )
    if x.ndim < 2 or int(x.shape[-1]) != CAUSAL_WY_HEAD_DIM or x.dtype is not torch.bfloat16:
        raise ValueError(
            f"rms_norm_gated requires >=2D bfloat16 x [..., {CAUSAL_WY_HEAD_DIM}], "
            f"got shape={tuple(x.shape)} dtype={x.dtype}"
        )
    if (
        not isinstance(gate, torch.Tensor)
        or gate.shape != x.shape
        or gate.dtype is not torch.bfloat16
        or gate.device != x.device
    ):
        raise ValueError(
            f"rms_norm_gated requires bfloat16 gate matching x.shape={tuple(x.shape)} on {x.device}"
        )
    if (
        not isinstance(weight, torch.Tensor)
        or tuple(weight.shape) != (CAUSAL_WY_HEAD_DIM,)
        or weight.dtype not in (torch.bfloat16, torch.float32)
        or weight.device != x.device
    ):
        raise ValueError(
            f"rms_norm_gated requires bfloat16/float32 weight [{CAUSAL_WY_HEAD_DIM}] on {x.device}"
        )
    if torch.is_grad_enabled() and (x.requires_grad or gate.requires_grad or weight.requires_grad):
        return _RmsNormGatedFn.apply(x, gate, weight, float(eps), act)
    if act == "sigmoid":
        wire_w = weight if weight.is_contiguous() else weight.contiguous()
    else:
        wire_w = (
            weight
            if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
            else weight.to(dtype=torch.bfloat16).contiguous()
        )
    return sm100_gdn_gated_rms_norm_forward(x, gate, wire_w, float(eps), activation=act)


__all__ = [
    "CAUSAL_WY_CHUNK",
    "CAUSAL_WY_HEAD_DIM",
    "CausalWyDecodeState",
    "causal_conv1d",
    "causal_wy_gdn",
    "causal_wy_gdn_decode_step",
    "causal_wy_gdn_prefill",
    "gdn_l2norm",
    "rms_norm_gated",
]


def __getattr__(name: str) -> Any:
    if name == "CausalWyDecodeState":
        from invariant_kernel.kernels.gdn.causal_wy_decode import CausalWyDecodeState

        globals()["CausalWyDecodeState"] = CausalWyDecodeState
        return CausalWyDecodeState
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
