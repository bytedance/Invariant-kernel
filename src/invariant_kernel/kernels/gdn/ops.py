# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared batch-invariant GDN ops -- one implementation used by both the engine and the trainer.

The two runtimes must execute the same code for every op, and that code must be batch- and
context-invariant. ``gdn_causal_conv`` expresses the width-4 causal depthwise conv as a sum of shifted
scaled copies -- all elementwise, so token t depends on tokens t-3..t and nothing else -- accumulating
in fp32 and rounding once, rather than picking one of vLLM's two fused kernels (prefill vs decode do
not agree bitwise). ``gdn_l2norm`` delegates to the row-local ``l2norm_fwd``, and ``gdn_chunk_synced``
runs the CPR chunk-synced delta-rule forward with pinned autotune configs (see ``batch_invariant``).
"""

from __future__ import annotations

import torch


def gdn_native_prefix_cache_enabled() -> bool:
    """Native Mamba ``align`` pages own CPR boundary checkpoints under ``chunk_synced``."""
    return True


def gdn_causal_conv(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
    return_final_state: bool = False,
):
    """Width-`W` causal depthwise conv over a token sequence. Batch/prefix invariant by construction.

    Args:
        x: ``[T, D]`` input tokens (a single sequence, or one chunk of one).
        weight: ``[D, W]`` depthwise taps; ``weight[:, -1]`` multiplies the current token.
        bias: ``[D]`` or None.
        initial_state: ``[D, W-1]`` the previous ``W-1`` inputs (oldest first), or None for a fresh
            sequence (equivalent to zeros).
        activation: ``"silu"`` / ``"swish"`` or None.
        return_final_state: also return the ``[D, W-1]`` state after consuming ``x``.

    Returns:
        ``y [T, D]``, and ``final_state [D, W-1]`` when requested.

    Every op below is elementwise over the token axis, so ``y[t]`` is a pure function of
    ``x[t-W+1 .. t]``; slicing a prefix, changing the batch, or splitting the sequence into chunks
    cannot change it.
    """
    if x.ndim != 2:
        raise ValueError(f"gdn_causal_conv expects x=[T, D], got {tuple(x.shape)}")
    T, D = x.shape
    W = weight.shape[-1]
    if weight.shape[0] != D:
        raise ValueError(f"weight {tuple(weight.shape)} incompatible with x dim {D}")

    if initial_state is None:
        pad = x.new_zeros(W - 1, D)
    else:
        if initial_state.shape != (D, W - 1):
            raise ValueError(f"initial_state must be [D, W-1]={(D, W - 1)}, got {tuple(initial_state.shape)}")
        pad = initial_state.transpose(0, 1).to(x.dtype)  # [W-1, D], oldest first
    xp = torch.cat([pad, x], dim=0)  # [T + W - 1, D]

    # y[t] = sum_i w[:, i] * xp[t + i]   (i = 0..W-1; i = W-1 is the current token)
    acc = torch.zeros(T, D, dtype=torch.float32, device=x.device)
    wf = weight.float()
    for i in range(W):
        acc = acc + wf[:, i].unsqueeze(0) * xp[i : i + T].float()
    if bias is not None:
        acc = acc + bias.float().unsqueeze(0)

    if activation in ("silu", "swish"):
        acc = acc * torch.sigmoid(acc)
    elif activation is not None:
        raise ValueError(f"unsupported activation {activation!r}")

    y = acc.to(x.dtype)
    if not return_final_state:
        return y
    final_state = xp[T:].transpose(0, 1).contiguous()  # last W-1 inputs, [D, W-1]
    return y, final_state


def gdn_causal_conv_batched(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    initial_state: torch.Tensor | None = None,
    activation: str | None = "silu",
) -> torch.Tensor:
    """Batched :func:`gdn_causal_conv`: ``x [N, T, D]``, ``initial_state [N, D, W-1]`` -> ``y [N, T, D]``.

    The same elementwise shifted-sum expression with a leading batch dim, so ``y[i]`` is
    bitwise-identical to ``gdn_causal_conv(x[i], ..., initial_state[i])``: every op is elementwise over
    (batch, token) and fp32-accumulated in the same fixed order. This lets chunk-consistent decode run
    one conv over all open chunks instead of a per-slot python loop.
    """
    if x.ndim != 3:
        raise ValueError(f"gdn_causal_conv_batched expects x=[N, T, D], got {tuple(x.shape)}")
    N, T, D = x.shape
    W = weight.shape[-1]
    if weight.shape[0] != D:
        raise ValueError(f"weight {tuple(weight.shape)} incompatible with x dim {D}")

    if initial_state is None:
        pad = x.new_zeros(N, W - 1, D)
    else:
        if initial_state.shape != (N, D, W - 1):
            raise ValueError(f"initial_state must be [N, D, W-1]={(N, D, W - 1)}, got {tuple(initial_state.shape)}")
        pad = initial_state.transpose(1, 2).to(x.dtype)  # [N, W-1, D], oldest first
    xp = torch.cat([pad, x], dim=1)  # [N, T + W - 1, D]

    acc = torch.zeros(N, T, D, dtype=torch.float32, device=x.device)
    wf = weight.float()
    for i in range(W):
        acc = acc + wf[:, i].unsqueeze(0).unsqueeze(0) * xp[:, i : i + T].float()
    if bias is not None:
        acc = acc + bias.float().unsqueeze(0).unsqueeze(0)

    if activation in ("silu", "swish"):
        acc = acc * torch.sigmoid(acc)
    elif activation is not None:
        raise ValueError(f"unsupported activation {activation!r}")
    return acc.to(x.dtype)


L2NORM_EPS = 1e-6


class _GdnL2NormAutograd(torch.autograd.Function):
    """vLLM's ``l2norm_fwd`` in the forward, autograd of the same expression in the backward.

    ``l2norm_fwd`` is a bare Triton launch writing into ``torch.empty_like(x)``, so its result carries
    no autograd history and backprop through it would silently deliver zero gradient to q and k while
    the loss still fell. Forward keeps the kernel (bitwise with the engine); backward differentiates
    ``x * rsqrt(sum(x^2) + eps)``, the expression the kernel evaluates.
    """

    @staticmethod
    def forward(ctx, x):
        from .fla.l2norm import l2norm_fwd

        with torch.no_grad():
            y = l2norm_fwd(x)
        ctx.save_for_backward(x)
        return y

    @staticmethod
    def backward(ctx, dy):
        (x,) = ctx.saved_tensors
        with torch.enable_grad():
            xd = x.detach().float().requires_grad_(True)
            y = xd * torch.rsqrt(xd.pow(2).sum(-1, keepdim=True) + L2NORM_EPS)
            (dx,) = torch.autograd.grad(y, xd, dy.float())
        return dx.to(x.dtype)


def gdn_l2norm(x: torch.Tensor) -> torch.Tensor:
    """Row-local L2 normalisation, via the same kernel the engine and trainer both import.

    Meta/FakeTensor execution is the official compiler-adapter surface for this opaque manual op.
    It describes only the output tensor contract; it neither decomposes nor reimplements the
    arithmetic, and therefore cannot become an AUTOFUSE candidate itself.
    """
    if x.device.type == "meta":
        return torch.empty_strided(tuple(x.shape), tuple(x.stride()), dtype=x.dtype, device="meta")
    from .fla.l2norm import l2norm_fwd

    if torch.is_grad_enabled() and x.requires_grad:
        return _GdnL2NormAutograd.apply(x)
    return l2norm_fwd(x)


def fla_chunk_size() -> int:
    from .fla.utils import FLA_CHUNK_SIZE

    return FLA_CHUNK_SIZE


from ._torch_chunk_ref import _torch_chunk_gdr, _torch_chunk_gdr_one  # noqa: E402, F401


def gdn_recurrent_kernel(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    ssm_state: torch.Tensor,
    state_indices: torch.Tensor,
    cu_seqlens: torch.Tensor | None = None,
) -> torch.Tensor:
    """The raw fused recurrent delta-rule scan. Advances ``ssm_state`` IN PLACE. Returns ``o``.

    This is the single forward every runtime shares in ``recurrent`` mode: the trainer, the engine's
    prefill and the engine's decode all land here.

    Args:
        q, k: ``[B, T, H, K]``, already L2-normalised and GQA-expanded to ``H == HV``.
        v: ``[B, T, HV, V]``; g, beta: ``[B, T, HV]``.
        ssm_state: the fp32 state POOL, ``[S, HV, V, K]``. Rows are addressed by ``state_indices``,
            never by position -- see below. Written in place.
        state_indices: which row of the pool each (sequence, token) reads/writes.
            ``[N]`` for a one-token-per-sequence decode; ``[N, Tmax]`` otherwise.
        cu_seqlens: ``[N+1]`` int32 for a packed batch (then ``B == 1``); None for ``[B, T, ...]``.

    ``state_indices`` is never None. The kernel's other path addresses the state by the sequence's
    token offset, which would make ``initial_state`` a per-token ``[T, HV, V, K]`` array -- hundreds of
    KB per token per layer. The continuous-batching path indexes by row instead, so it is used
    unconditionally, including in training where the pool is a throwaway ``[N+1]`` scratch.

    The kernel stores the running state after every token (there is no final-state-only flag) but skips
    the store when the index is <= 0. A caller that wants only the final state therefore zeroes every
    column of ``state_indices`` except each sequence's last real token, and the state is written once
    per sequence. The skip cannot perturb ``o``: the state lives in registers and the store is
    write-only.
    """
    from .fla.fused_recurrent import fused_recurrent_gated_delta_rule

    o, _ = fused_recurrent_gated_delta_rule(
        q=q,
        k=k,
        v=v,
        g=g,
        beta=beta,
        scale=None,  # -> K**-0.5, the same scale chunk_gated_delta_rule and the fp32 reference use
        initial_state=ssm_state,
        inplace_final_state=True,  # final state is written back into the pool, at state_indices
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        use_qk_l2norm_in_kernel=False,  # done outside, identically on both sides
    )
    return o


def _recurrent_scratch_state(q, v, cu_seqlens):
    """A throwaway state pool + index map for a forward that wants no state in and none out.

    That is every training call: sequences start from a zero state and nothing downstream reads the
    final one. Row 0 of the pool is unused because the kernel treats index <= 0 as "skip this lane", so
    sequence n lives at row n+1. Only column 0 of the index map is set: it is what the initial-state
    load reads (it must be a valid row, or the kernel returns immediately), and it makes the kernel
    perform exactly one throwaway state store per sequence instead of one per token.
    """
    if cu_seqlens is not None:
        N = cu_seqlens.numel() - 1
        lens = (cu_seqlens[1:] - cu_seqlens[:-1]).tolist()  # host-sync-ok: host-side; training already syncs here
        Tmax = max(lens) if lens else 1
    else:
        N, Tmax = q.shape[0], q.shape[1]

    HV, V, K = v.shape[-2], v.shape[-1], q.shape[-1]
    ssm_state = q.new_zeros(N + 1, HV, V, K, dtype=torch.float32)
    # Stride-stable index grid. The kernels take the grid's row stride as a tl.constexpr, so every
    # distinct stride is a separate Triton compile; an [N, Tmax] allocation would recompile for every
    # distinct max sequence length. Allocating a power-of-2-bucketed row width and handing out a
    # [:, :Tmax] view keeps the values and semantics identical while the stride takes ~log2 values.
    pad = max(64, 1 << (Tmax - 1).bit_length())
    idx = torch.zeros(N, pad, dtype=torch.int32, device=q.device)
    idx[:, 0] = torch.arange(1, N + 1, dtype=torch.int32, device=q.device)
    return ssm_state, idx[:, :Tmax]


def gdn_cute_recurrent_enabled() -> bool:
    """Select the shared SM100 full-head recurrent core for P/D/F forward (eligibility checks SM100)."""
    return True


def gdn_native_core_kernel(q, k, v, a, b, A_log, dt_bias, *, ssm_state, state_indices, cu_seqlens,
                           output=None):
    """The raw native GDN core: vLLM's ``fused_sigmoid_gating_delta_rule_update``. Returns ``o``.

    ``q, k``: raw (un-normalised) ``[B, T, H, K]``. ``H`` may be the GQA-compressed head count (the
    kernel maps ``i_h = i_hv // (HV // H)``) or already expanded to ``HV``; the mapped values are the
    same bits either way, so the engine's compressed heads and Megatron's expanded heads agree.
    ``a``/``b`` are the raw gating inputs ``[T, HV]``, from which the kernel computes
    ``g = -exp(fp32(A_log)) * softplus(a + dt_bias)`` and ``beta = sigmoid(b)`` in fp32 in-kernel.
    ``state_indices``: ``[N]`` for one-token decode, else ``[N, Tmax]`` with column 0 the
    initial-state row and the last real token's column the final-state row (0 skips). Advances
    ``ssm_state`` in place.

    One varlen call equals T sequential decode calls bitwise, including the fp32 state round-trip, and
    a chunk split at any token boundary is exact -- which is what makes chunked prefill and align-mode
    prefix caching exact under this kernel.
    """
    if output is not None:
        from .output import validate_decode_output

        if cu_seqlens is not None or q.shape[1] != 1:
            raise ValueError("GDN caller output is supported only for one-token decode")
        validate_decode_output(output, v.shape, v, q, k, a, b, A_log, dt_bias,
                               ssm_state, state_indices)
    from .cute_recurrent import maybe_cute_recurrent

    cute_output = maybe_cute_recurrent(
        q,
        k,
        v,
        a,
        b,
        A_log,
        dt_bias,
        ssm_state=ssm_state,
        state_indices=state_indices,
        cu_seqlens=cu_seqlens,
        output=output,
    )
    if cute_output is not None:
        return cute_output

    from .fla.fused_sigmoid_gating import fused_sigmoid_gating_delta_rule_update

    o, _ = fused_sigmoid_gating_delta_rule_update(
        A_log=A_log,
        a=a,
        b=b,
        dt_bias=dt_bias,
        q=q,
        k=k,
        v=v,
        initial_state=ssm_state,
        inplace_final_state=True,
        cu_seqlens=cu_seqlens,
        ssm_state_indices=state_indices,
        use_qk_l2norm_in_kernel=True,
    )
    return o if output is None else output.copy_(o)


def _eager_native_composition(q, k, v, a, b, A_log, dt_bias, cu_seqlens, chunk_size):
    """Differentiable fp32 eager equivalent of the native composition, for the VJP only.

    Mirrors what the fused kernel computes -- rsqrt-multiply l2norm, fp32 ``exp(A_log)`` gating --
    then runs the fp32 chunked reference for the scan. It never runs in the forward, so it does not
    have to be bitwise, only a faithful function whose gradient is the gradient of the forward.
    """
    qn = q.float() * torch.rsqrt((q.float() ** 2).sum(-1, keepdim=True) + 1e-6)
    kn = k.float() * torch.rsqrt((k.float() ** 2).sum(-1, keepdim=True) + 1e-6)
    HV = v.shape[-2]
    H = q.shape[-2]
    if H != HV:  # GQA: expand compressed heads the way the kernel maps them
        rep = HV // H
        qn = qn.repeat_interleave(rep, dim=-2)
        kn = kn.repeat_interleave(rep, dim=-2)
    g = -torch.exp(A_log.float()) * torch.nn.functional.softplus(a.float() + dt_bias.float())
    beta = b.float().sigmoid()
    # a/b may arrive [T, HV] (engine convention) or [1, T, HV] (Megatron packed); the reference
    # wants them shaped like v's leading dims.
    g = g.reshape(v.shape[0], v.shape[1], HV)
    beta = beta.reshape(v.shape[0], v.shape[1], HV)
    return _torch_chunk_gdr(qn, kn, v, g, beta, None, cu_seqlens, chunk_size)


def _ensure_aligned_mixed_2d(
    mixed: torch.Tensor, total_tokens: int, conv_d: int
) -> torch.Tensor:
    """Return a contiguous 16-byte-aligned 2D view/copy ``[total_tokens, conv_d]``."""
    mixed_2d = mixed.reshape(total_tokens, conv_d)
    if not mixed_2d.is_contiguous():
        return mixed_2d.contiguous()
    if total_tokens > 0 and mixed_2d.data_ptr() % 16 != 0:
        return mixed_2d.clone()
    return mixed_2d


def _eager_native_vjp_grads(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    do: torch.Tensor,
    cu_seqlens: torch.Tensor | None,
    chunk_size: int,
):
    """Differentiate ``_eager_native_composition`` and cast gradients back to input dtypes."""
    leaves_src = (q, k, v, a, b, A_log, dt_bias)
    with torch.enable_grad():
        leaves = [t.detach().requires_grad_(True) for t in leaves_src]
        o = _eager_native_composition(*leaves, cu_seqlens, chunk_size)
        grads = torch.autograd.grad(o, leaves, do.float())
    return tuple(gr.to(t.dtype) for gr, t in zip(grads, leaves_src))


class _GdnNativeCoreAutograd(torch.autograd.Function):
    """Native fused-kernel forward + eager fp32 reference VJP.

    Same trade as :class:`_GdnChunkAutograd` / :class:`_GdnRecurrentAutograd`: the forward is the exact
    engine kernel, the backward differentiates a faithful eager fp32 equivalent. Because gating and
    l2norm are in-kernel here, ``a``/``b``/``A_log``/``dt_bias`` are forward inputs and get their grads
    from the same eager recompute.
    """

    @staticmethod
    def forward(ctx, q, k, v, a, b, A_log, dt_bias, cu_seqlens, chunk_size):
        with torch.no_grad():
            ssm_state, idx = _recurrent_scratch_state(q, v, cu_seqlens)
            o = gdn_native_core_kernel(
                q, k, v, a, b, A_log, dt_bias, ssm_state=ssm_state, state_indices=idx, cu_seqlens=cu_seqlens
            )
        ctx.save_for_backward(q, k, v, a, b, A_log, dt_bias)
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_size = chunk_size
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, a, b, A_log, dt_bias = ctx.saved_tensors
        from .fla_backward import fla_native_core_vjp

        backward_mode = getattr(ctx, "backward_mode", None)
        if backward_mode != "eager":
            grads = fla_native_core_vjp(
                q, k, v, a, b, A_log, dt_bias, do, None, ctx.cu_seqlens, ctx.chunk_size
            )
            return (*grads, None, None)

        grads = _eager_native_vjp_grads(
            q, k, v, a, b, A_log, dt_bias, do, ctx.cu_seqlens, ctx.chunk_size
        )
        return (*grads, None, None)


class _GdnNativeChunkSyncedAutograd(_GdnNativeCoreAutograd):
    """v2 trainer door: native chunk-synced forward with the same native-composition VJP."""

    @staticmethod
    def forward(ctx, q, k, v, a, b, A_log, dt_bias, cu_seqlens, chunk_size):
        from .chunk_synced import gdn_native_chunk_synced_fwd

        # DLPack rejects requires_grad tensors even inside Function.forward's
        # no-grad context. Export detached views; retain the original leaves
        # below for the independently owned backward and saved-tensor hooks.
        kernel_inputs = tuple(t.detach() for t in (q, k, v, a, b, A_log, dt_bias))
        fwd_kwargs = {"cu_seqlens": cu_seqlens, "chunk_size": chunk_size}
        state_mode = getattr(ctx, "state_mode", None)
        if state_mode is not None:
            fwd_kwargs["state_mode"] = state_mode
        with torch.no_grad():
            o = gdn_native_chunk_synced_fwd(*kernel_inputs, **fwd_kwargs)
        ctx.save_for_backward(q, k, v, a, b, A_log, dt_bias)
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_size = chunk_size
        return o


class _GdnChunkSyncedStateAutograd(_GdnNativeChunkSyncedAutograd):
    """Explicit state_mode variant door for ``gdn_native_chunk_synced(..., state_mode=...)``."""

    @staticmethod
    def forward(ctx, q, k, v, a, b, A_log, dt_bias, cu_seqlens, chunk_size, state_mode):
        ctx.state_mode = state_mode
        return _GdnNativeChunkSyncedAutograd.forward(
            ctx, q, k, v, a, b, A_log, dt_bias, cu_seqlens, chunk_size
        )

    @staticmethod
    def backward(ctx, do):
        return (*_GdnNativeChunkSyncedAutograd.backward(ctx, do), None)


def gdn_native_chunk_synced(q, k, v, a, b, A_log, dt_bias, *, cu_seqlens=None, state_mode: str | None = None):
    """Training/scoring entry for the v2 NATIVE chunk-synced composition (raw q/k + raw a/b)."""
    unbatch = None
    if cu_seqlens is None:
        B, T = q.shape[0], q.shape[1]
        if B != 1:
            q = q.reshape(1, B * T, *q.shape[2:])
            k = k.reshape(1, B * T, *k.shape[2:])
            v = v.reshape(1, B * T, *v.shape[2:])
            a = a.reshape(B * T, a.shape[-1])
            b = b.reshape(B * T, b.shape[-1])
            unbatch = (B, T)
        cu_seqlens = torch.arange(0, (max(B, 1) + 1) * T, T, dtype=torch.int32, device=q.device)
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (q, k, v, a, b, A_log, dt_bias)
    )
    if not needs_grad:
        from .chunk_synced import gdn_native_chunk_synced_fwd

        fwd_kwargs = {"cu_seqlens": cu_seqlens, "chunk_size": fla_chunk_size()}
        if state_mode is not None:
            fwd_kwargs["state_mode"] = state_mode
        with torch.no_grad():
            o = gdn_native_chunk_synced_fwd(q, k, v, a, b, A_log, dt_bias, **fwd_kwargs)
    elif state_mode is not None:
        o = _GdnChunkSyncedStateAutograd.apply(
            q, k, v, a, b, A_log, dt_bias, cu_seqlens, fla_chunk_size(), state_mode
        )
    else:
        o = _GdnNativeChunkSyncedAutograd.apply(q, k, v, a, b, A_log, dt_bias, cu_seqlens, fla_chunk_size())
    if unbatch is not None:
        B, T = unbatch
        o = o.reshape(B, T, *o.shape[2:])
    return o


def _split_mixed_to_qkv(
    mixed_2d: torch.Tensor, Hk: int, Hv: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Split packed ``[T, (2*Hk+Hv)*128]`` into contiguous ``(q, k, v)`` (fallback path)."""
    if mixed_2d.is_cuda and Hk == 16 and Hv % 16 == 0:
        from .split_qkv import gdn_split_qkv_fwd_triton

        return gdn_split_qkv_fwd_triton(mixed_2d, v_heads=Hv, block_r=1 if Hv >= 48 else 4)
    kd = Hk * 128
    vd = Hv * 128
    q, k, v = torch.split(mixed_2d, (kd, kd, vd), dim=-1)
    return (
        q.contiguous().view(1, -1, Hk, 128),
        k.contiguous().view(1, -1, Hk, 128),
        v.contiguous().view(1, -1, Hv, 128),
    )


def _merge_qkv_grads_to_mixed(
    dq: torch.Tensor,
    dk: torch.Tensor,
    dv: torch.Tensor,
    orig_shape: tuple[int, ...],
    Hk: int,
    Hv: int,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Merge separate ``(dq, dk, dv)`` gradients back into packed ``dmixed`` (fallback path)."""
    conv_d = (2 * Hk + Hv) * 128
    total_tokens = int(torch.Size(orig_shape).numel() // conv_d)
    if device.type == "cuda" and Hk == 16 and Hv % 16 == 0:
        from .split_qkv import gdn_split_qkv_bwd_triton

        dmixed = gdn_split_qkv_bwd_triton(
            dq,
            dk,
            dv,
            m=total_tokens,
            v_heads=Hv,
            device=device,
            dtype=dtype,
            block_r=1 if Hv >= 48 else 4,
        )
        assert dmixed is not None
        return dmixed.reshape(orig_shape)
    kd = Hk * 128
    vd = Hv * 128
    return (
        torch.cat(
            (dq.reshape(total_tokens, kd), dk.reshape(total_tokens, kd), dv.reshape(total_tokens, vd)),
            dim=-1,
        )
        .to(dtype)
        .reshape(orig_shape)
    )


class _GdnNativeChunkSyncedMixedAutograd(torch.autograd.Function):
    """Zero-copy packed-``y`` (``mixed``) trainer door: Causal-WY SM100 fwd + mixed SM100 VJP.

    Saves ``(mixed, a, b, A_log, dt_bias)`` (exact same activation bytes as ``(q, k, v, ...)``)
    and eliminates both forward ``gdn_split_qkv`` and backward ``_gdn_split_qkv_bwd_kernel`` on SM100.
    """

    @staticmethod
    def forward(ctx, mixed, a, b, A_log, dt_bias, Hk, Hv, cu_seqlens, chunk_size):
        from .chunk_synced import gdn_native_chunk_synced_fwd, prefill_state_mode, sequence_metadata

        hk = int(Hk)
        hv = int(Hv)
        cs = int(chunk_size)
        conv_d = (2 * hk + hv) * 128
        if mixed.ndim not in (2, 3) or mixed.shape[-1] != conv_d:
            raise ValueError(
                f"gdn_native_chunk_synced_mixed expects mixed shape [T, {conv_d}] or [B, T, {conv_d}], "
                f"got {tuple(mixed.shape)}"
            )
        if hk <= 0 or hv < hk or hv % hk != 0:
            raise ValueError(f"gdn_native_chunk_synced_mixed requires Hv % Hk == 0, got Hk={hk}, Hv={hv}")

        dev = mixed.device
        orig_prefix = mixed.shape[:-1]
        total_tokens = int(mixed.numel() // conv_d)
        out_shape = (*orig_prefix, hv, 128) if len(orig_prefix) == 2 else (1, total_tokens, hv, 128)

        if cu_seqlens is None:
            if len(orig_prefix) == 2:
                b_loc, t_loc = orig_prefix
                cu_arg = torch.arange(b_loc + 1, dtype=torch.int32, device=dev) * t_loc
                lens_host_init: list[int] | None = [t_loc] * b_loc
            else:
                cu_arg = torch.tensor([0, total_tokens], dtype=torch.int32, device=dev)
                lens_host_init = [total_tokens]
        else:
            cu_arg = cu_seqlens
            lens_host_init = None

        state_mode = getattr(ctx, "state_mode", None)
        mode = prefill_state_mode(state_mode, device=dev)

        # DLPack rejects requires_grad tensors even inside Function.forward's no-grad
        # context; pass detached views to kernels while saving the original leaves below.
        mixed_d = mixed.detach()
        a_d = a.detach()
        b_d = b.detach()
        al_d = A_log.detach()
        db_d = dt_bias.detach()

        ctx.save_for_backward(mixed, a, b, A_log, dt_bias)
        ctx.Hk = hk
        ctx.Hv = hv
        ctx.cu_seqlens = cu_arg
        ctx.chunk_size = cs

        if (
            mode == "bf16"
            and dev.type == "cuda"
            and mixed_d.dtype == torch.bfloat16
            and a_d.dtype == torch.bfloat16
            and b_d.dtype == torch.bfloat16
            and al_d.dtype in (torch.float32, torch.bfloat16)
            and db_d.dtype in (torch.float32, torch.bfloat16)
        ):
            from .causal_wy_prefill import causal_wy_prefill_eligible, causal_wy_prefill_varlen

            if causal_wy_prefill_eligible(
                device=dev,
                dtype=mixed_d.dtype,
                Hk=hk,
                Hv=hv,
                K=128,
                V=128,
                chunk_size=cs,
            ):
                mixed_2d = _ensure_aligned_mixed_2d(mixed_d, total_tokens, conv_d)
                a_2d = a_d.reshape(total_tokens, hv)
                b_2d = b_d.reshape(total_tokens, hv)
                al_1d = al_d.reshape(hv)
                db_1d = db_d.reshape(hv)
                if lens_host_init is not None:
                    lens_host = lens_host_init
                elif int(cu_arg.numel()) == 2:
                    lens_host = [total_tokens]
                else:
                    lens_host = sequence_metadata(cu_arg, cs, dev)[0]
                out = torch.empty(out_shape, dtype=torch.bfloat16, device=dev)
                with torch.no_grad():
                    causal_wy_prefill_varlen(
                        a=a_2d,
                        b=b_2d,
                        A_log=al_1d,
                        dt_bias=db_1d,
                        cu_seqlens=cu_arg,
                        Hk=hk,
                        Hv=hv,
                        y=mixed_2d,
                        lens_host=lens_host,
                        out=out,
                    )
                return out

        mixed_2d = mixed_d.reshape(total_tokens, conv_d)
        fwd_kwargs: dict = {"cu_seqlens": cu_arg, "chunk_size": cs}
        if state_mode is not None:
            fwd_kwargs["state_mode"] = state_mode
        with torch.no_grad():
            q, k, v = _split_mixed_to_qkv(mixed_2d, hk, hv)
            out = gdn_native_chunk_synced_fwd(
                q,
                k,
                v,
                a_d.reshape(total_tokens, hv),
                b_d.reshape(total_tokens, hv),
                al_d,
                db_d,
                **fwd_kwargs,
            )
        return out.reshape(out_shape)

    @staticmethod
    def backward(ctx, do):
        mixed, a, b, A_log, dt_bias = ctx.saved_tensors
        if mixed.is_cuda:
            torch.cuda.set_device(mixed.device)
        hk, hv = ctx.Hk, ctx.Hv
        cu_seqlens = ctx.cu_seqlens
        chunk_size = ctx.chunk_size
        backward_mode = getattr(ctx, "backward_mode", None)

        if backward_mode != "eager":
            from .sm100_backward import sm100_gdn_mixed_eligible, sm100_gdn_native_mixed_vjp

            if sm100_gdn_mixed_eligible(mixed, hk, hv, chunk_size):
                dmixed, da, db, dA_log, ddt_bias = sm100_gdn_native_mixed_vjp(
                    mixed,
                    a,
                    b,
                    A_log,
                    dt_bias,
                    do,
                    Hk=hk,
                    Hv=hv,
                    cu_seqlens=cu_seqlens,
                    chunk_size=chunk_size,
                    return_mixed_grad=True,
                )
                return dmixed, da, db, dA_log, ddt_bias, None, None, None, None

        conv_d = (2 * hk + hv) * 128
        total_tokens = int(mixed.numel() // conv_d)
        mixed_2d = mixed.detach().reshape(total_tokens, conv_d)
        q, k, v = _split_mixed_to_qkv(mixed_2d, hk, hv)
        do_4d = do.reshape(1, total_tokens, hv, 128)
        a_2d = a.reshape(total_tokens, hv)
        b_2d = b.reshape(total_tokens, hv)

        if backward_mode != "eager" and mixed.is_cuda:
            from .fla_backward import fla_native_core_vjp

            dq, dk, dv, da, db, dA_log, ddt_bias = fla_native_core_vjp(
                q, k, v, a_2d, b_2d, A_log, dt_bias, do_4d, None, cu_seqlens, chunk_size
            )
        else:
            dq, dk, dv, da, db, dA_log, ddt_bias = _eager_native_vjp_grads(
                q, k, v, a_2d, b_2d, A_log, dt_bias, do_4d, cu_seqlens, chunk_size
            )

        dmixed = _merge_qkv_grads_to_mixed(
            dq, dk, dv, tuple(mixed.shape), hk, hv, mixed.device, mixed.dtype
        )
        return (
            dmixed,
            da.reshape(a.shape),
            db.reshape(b.shape),
            dA_log.reshape(A_log.shape),
            ddt_bias.reshape(dt_bias.shape),
            None,
            None,
            None,
            None,
        )


class _GdnChunkSyncedMixedStateAutograd(_GdnNativeChunkSyncedMixedAutograd):
    """Explicit ``state_mode`` door for ``gdn_native_chunk_synced_mixed(..., state_mode=...)``."""

    @staticmethod
    def forward(ctx, mixed, a, b, A_log, dt_bias, Hk, Hv, cu_seqlens, chunk_size, state_mode):
        ctx.state_mode = state_mode
        return _GdnNativeChunkSyncedMixedAutograd.forward(
            ctx, mixed, a, b, A_log, dt_bias, Hk, Hv, cu_seqlens, chunk_size
        )

    @staticmethod
    def backward(ctx, do):
        return (*_GdnNativeChunkSyncedMixedAutograd.backward(ctx, do), None)


def gdn_native_chunk_synced_mixed(
    mixed: torch.Tensor,
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
    *,
    Hk: int,
    Hv: int,
    cu_seqlens: torch.Tensor | None = None,
    state_mode: str | None = None,
) -> torch.Tensor:
    """Zero-copy training/scoring entry on packed post-conv ``mixed [..., (2*Hk+Hv)*128]``."""
    hk = int(Hk)
    hv = int(Hv)
    needs_grad = torch.is_grad_enabled() and any(
        t is not None and t.requires_grad for t in (mixed, a, b, A_log, dt_bias)
    )
    if not needs_grad:
        ctx = _NoCtx()
        if state_mode is not None:
            ctx.state_mode = state_mode
        return _GdnNativeChunkSyncedMixedAutograd.forward(
            ctx, mixed, a, b, A_log, dt_bias, hk, hv, cu_seqlens, fla_chunk_size()
        )
    if state_mode is not None:
        return _GdnChunkSyncedMixedStateAutograd.apply(
            mixed, a, b, A_log, dt_bias, hk, hv, cu_seqlens, fla_chunk_size(), state_mode
        )
    return _GdnNativeChunkSyncedMixedAutograd.apply(
        mixed, a, b, A_log, dt_bias, hk, hv, cu_seqlens, fla_chunk_size()
    )


def _native_conv_channel_last_input(x: torch.Tensor) -> torch.Tensor:
    """Return vLLM's ``[D, T]`` channel-last causal-conv view of ``x [T, D]``.

    ``causal_conv1d_fn`` selects its fast prefill kernel only when the channel dimension has stride one.
    A row-major ``[T, D]`` tensor already has that storage, so the transpose is a zero-copy ``[D, T]``
    view with strides ``(1, D)``; compacting after the transpose gives strides ``(T, 1)`` and selects
    the much slower channel-first kernel. A non-row-major input is normalized before the transpose.
    """
    if x.ndim != 2:
        raise ValueError(f"native GDN conv expects x=[T, D], got {tuple(x.shape)}")
    if x.shape[1] <= 1:
        raise ValueError(f"native GDN conv requires D > 1, got x shape {tuple(x.shape)}")
    if x.stride(1) != 1:
        x = x.contiguous()
    x_dt = x.transpose(0, 1)
    if x_dt.stride(0) != 1 or x_dt.stride(1) <= 1:
        raise RuntimeError(
            "native GDN conv input must be channel-last [D, T] with strides (1, >1), "
            f"got shape={tuple(x_dt.shape)} strides={tuple(x_dt.stride())}"
        )
    return x_dt


class _GdnNativeConvAutograd(torch.autograd.Function):
    """vLLM ``causal_conv1d_fn`` forward + eager depthwise-conv VJP.

    The kernel and the eager conv compute the same mathematical function, differing only in rounding
    (fp32 accumulator preloaded with bias vs bias added after the taps), so the eager gradient is the
    gradient of the kernel forward to floating-point accuracy.
    """

    @staticmethod
    def forward(ctx, x, weight, bias, cu_seqlens, activation):
        from .causal_conv1d_sm100 import sm100_causal_conv1d_fwd

        y = sm100_causal_conv1d_fwd(x, weight, bias, cu_seqlens=cu_seqlens, activation=activation)
        if y is not None:
            ctx.save_for_backward(x, weight, bias, cu_seqlens)
            ctx.activation = activation
            return y

        # x [T, D] packed; one varlen kernel launch for the whole batch, where the eager path loops
        # sequences in python.
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

        from .packed_meta_cache import causal_conv1d_metadata

        with torch.no_grad():
            N = cu_seqlens.numel() - 1
            W = weight.shape[-1]
            metadata = causal_conv1d_metadata(cu_seqlens)
            if metadata is None:
                # Exact cache-off fallback: retain vLLM's original per-call construction so the
                # packed-meta flag remains a clean causal ablation.
                scratch = x.new_zeros(N + 1, x.shape[-1], W - 1)
                idx = torch.arange(1, N + 1, dtype=torch.int32, device=x.device)
                has0 = torch.zeros(N, dtype=torch.bool, device=x.device)
            else:
                # Every has-initial-state bit is false, so the kernel never reads conv_states for
                # the output: it synthesizes the width-1 zero prefix in registers and only WRITES
                # final states that this stateless trainer call discards. Empty storage therefore
                # removes an unobservable memset without changing output or persistent state.
                scratch = x.new_empty(N + 1, x.shape[-1], W - 1)
                idx = metadata.cache_indices
                has0 = metadata.has_initial_state
            y = causal_conv1d_fn(
                _native_conv_channel_last_input(x),
                weight,
                bias,
                conv_states=scratch,
                query_start_loc=cu_seqlens,
                cache_indices=idx,
                has_initial_state=has0,
                activation=activation,
                metadata=metadata,
            ).transpose(0, 1)
        ctx.save_for_backward(x, weight, bias, cu_seqlens)
        ctx.activation = activation
        return y

    @staticmethod
    def backward(ctx, dy):
        x, weight, bias, cu_seqlens = ctx.saved_tensors
        bounds = cu_seqlens.tolist()
        with torch.enable_grad():
            xl = x.detach().requires_grad_(True)
            wl = weight.detach().requires_grad_(True)
            bl = bias.detach().requires_grad_(True) if bias is not None else None
            ys = []
            for start, stop in zip(bounds[:-1], bounds[1:]):
                y, _ = gdn_causal_conv(
                    xl[start:stop],
                    wl,
                    bl,
                    initial_state=None,
                    activation=ctx.activation,
                    return_final_state=True,
                )
                ys.append(y)
            y = torch.cat(ys, dim=0)
            leaves = [xl, wl] + ([bl] if bl is not None else [])
            grads = torch.autograd.grad(y, leaves, dy)
        dx, dw = grads[0].to(x.dtype), grads[1].to(weight.dtype)
        db = grads[2].to(bias.dtype) if bias is not None else None
        return dx, dw, db, None, None


def gdn_native_conv(x, weight, bias, *, cu_seqlens, activation="silu"):
    """Packed varlen conv through vLLM's ``causal_conv1d_fn``: ``x [T, D] -> y [T, D]``."""
    needs_grad = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (x, weight, bias))
    if not needs_grad:
        return _GdnNativeConvAutograd.forward(_NoCtx(), x, weight, bias, cu_seqlens, activation)
    return _GdnNativeConvAutograd.apply(x, weight, bias, cu_seqlens, activation)


class _NoCtx:
    """Context stand-in for calling an autograd.Function's forward outside autograd (no_grad path)."""

    def save_for_backward(self, *_):
        pass


class _GdnChunkSyncedAutograd(torch.autograd.Function):
    """Chunk-synced forward plus the same fp32 chunked reference VJP the other modes use.

    Chunk-synced is another evaluation strategy of the same delta-rule function (boundary states by the
    chunk state pass, within-chunk outputs by the recurrent scan), so a VJP of the function is a VJP of
    this evaluation and FLA's fused chunk backward applies as-is.
    """

    @staticmethod
    def forward(ctx, q, k, v, g, beta, cu_seqlens, chunk_size):
        from .chunk_synced import gdn_chunk_synced_fwd

        with torch.no_grad():
            o = gdn_chunk_synced_fwd(q, k, v, g, beta, cu_seqlens=cu_seqlens, chunk_size=chunk_size)
        ctx.save_for_backward(q, k, v, g, beta)
        ctx.cu_seqlens = cu_seqlens
        ctx.chunk_size = chunk_size
        return o

    @staticmethod
    def backward(ctx, do):
        q, k, v, g, beta = ctx.saved_tensors
        from .fla_backward import fla_chunk_vjp

        grads = fla_chunk_vjp(q, k, v, g, beta, do, None, ctx.cu_seqlens, ctx.chunk_size)
        return (*grads, None, None)


def gdn_chunk_synced(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    g: torch.Tensor,
    beta: torch.Tensor,
    *,
    initial_state: torch.Tensor | None = None,
    output_final_state: bool = False,
    cu_seqlens: torch.Tensor | None = None,
):
    """Training/scoring-shaped chunk-synced forward: same ``(o, final_state)`` contract as its twins.

    The engine does not come through here -- it owns a real state pool and runs
    ``ChunkSyncedGDN.prefill``/``.decode``, which evaluate the same canonical function incrementally.
    """
    if initial_state is not None or output_final_state:
        raise NotImplementedError(
            "isoexec GDN: gdn_chunk_synced is the stateless (training/prefill-from-zero) entry "
            "point. The engine carries state through ChunkSyncedGDN."
        )
    out_bt: tuple[int, int] | None = None
    if cu_seqlens is None:
        if q.shape[0] != 1:
            # Padded [B, T, ...] layout (the scoring path): flatten to B independent packed sequences,
            # the same treatment the sibling [B, T] kernels give batch rows. Reshapes are graph ops, so
            # grads flow.
            B, T = q.shape[0], q.shape[1]
            out_bt = (B, T)
            q = q.reshape(1, B * T, *q.shape[2:])
            k = k.reshape(1, B * T, *k.shape[2:])
            v = v.reshape(1, B * T, *v.shape[2:])
            g = g.reshape(1, B * T, *g.shape[2:])
            beta = beta.reshape(1, B * T, *beta.shape[2:])
            cu_seqlens = torch.arange(0, (B + 1) * T, T, dtype=torch.int32, device=q.device)
        else:
            cu_seqlens = torch.tensor([0, q.shape[1]], dtype=torch.int32, device=q.device)

    needs_grad = torch.is_grad_enabled() and any(t is not None and t.requires_grad for t in (q, k, v, g, beta))
    if not needs_grad:
        from .chunk_synced import gdn_chunk_synced_fwd

        with torch.no_grad():
            o = gdn_chunk_synced_fwd(q, k, v, g, beta, cu_seqlens=cu_seqlens, chunk_size=fla_chunk_size())
    else:
        o = _GdnChunkSyncedAutograd.apply(q, k, v, g, beta, cu_seqlens, fla_chunk_size())

    if out_bt is not None:
        o = o.reshape(out_bt[0], out_bt[1], *o.shape[2:])
    return o, None


def gdn_gate_and_beta(
    a: torch.Tensor,
    b: torch.Tensor,
    A_log: torch.Tensor,
    dt_bias: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """g = -exp(A_log) * softplus(a + dt_bias) in fp32; beta = sigmoid(b). Elementwise -> invariant.

    Mirrors megatron ``GatedDeltaNet._compute_g_and_beta`` exactly (fp32 g, beta in the input dtype).
    ``A_log.exp()`` is taken in the parameter's own dtype rather than upcast first, because megatron
    stores A_log in ``params_dtype`` (bf16) and exponentiates before the fp32 multiply, and
    ``exp(bf16(x)).float()`` is not ``exp(float(x))``.
    """
    g = -A_log.exp() * torch.nn.functional.softplus(a.float() + dt_bias.float())
    beta = b.sigmoid()
    return g, beta
