# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""HF operator adapter for the rollout-qualified Gemma 4 attention frontier."""

from __future__ import annotations

from typing import Any, Callable, TypeAlias

import torch

GEMMA4_INVARIANT_ATTENTION_BACKEND = "triton_gqa"

AttentionForward = Callable[..., tuple[torch.Tensor, torch.Tensor, Any]]
InvariantSequenceLayout: TypeAlias = tuple[tuple[tuple[int, int], ...], ...]


def compute_gemma4_invariant_sequence_layout(
    position_ids: torch.Tensor | None,
    attention_mask: torch.Tensor | None,
) -> InvariantSequenceLayout | None:
    """Describe dense/right-padded rows or ``[1, T_packed]`` origin-0 packed subsequences."""
    from .._packed_row_metadata import packed_lengths_from_position_ids

    if attention_mask is None:
        if position_ids is None or not isinstance(position_ids, torch.Tensor):
            return None
        if position_ids.layout != torch.strided:
            raise RuntimeError("invariant sequence layout requires dense strided tensors")
        if position_ids.dim() != 2:
            raise RuntimeError(
                "invariant sequence layout requires 2D position_ids, "
                f"got {tuple(position_ids.shape)}"
            )
        batch, sequence_length = position_ids.shape
        if sequence_length == 0:
            raise RuntimeError("invariant sequence layout does not accept empty rows")
        if batch == 1:
            lengths = packed_lengths_from_position_ids(
                position_ids,
                sequence_length,
                error_prefix="Gemma 4 invariant sequence layout",
            )
            if len(lengths) <= 1:
                return None
            offsets = [0]
            for length in lengths:
                offsets.append(offsets[-1] + int(length))
            return (tuple((s, e) for s, e in zip(offsets[:-1], offsets[1:])),)
        expected_positions = torch.arange(
            sequence_length, device=position_ids.device, dtype=position_ids.dtype
        )
        for row in range(batch):
            if not torch.equal(position_ids[row], expected_positions):
                raise RuntimeError(
                    "sequence packing and position resets require batch=1 "
                    f"(batch row {row})"
                )
        return None

    if not isinstance(attention_mask, torch.Tensor):
        return None
    if position_ids is None:
        if attention_mask.dim() != 2:
            return None
        position_ids = torch.arange(
            attention_mask.shape[1], device=attention_mask.device
        ).unsqueeze(0)
    if not isinstance(position_ids, torch.Tensor):
        return None
    if position_ids.layout != torch.strided or attention_mask.layout != torch.strided:
        raise RuntimeError("invariant sequence layout requires dense strided tensors")
    if position_ids.dim() != 2 or attention_mask.dim() != 2:
        raise RuntimeError(
            "invariant sequence layout requires 2D position_ids and attention_mask, "
            f"got {tuple(position_ids.shape)} and {tuple(attention_mask.shape)}"
        )

    batch, sequence_length = attention_mask.shape
    if position_ids.shape[1] != sequence_length:
        raise RuntimeError(
            "position_ids and attention_mask sequence lengths differ: "
            f"{position_ids.shape[1]} != {sequence_length}"
        )
    if position_ids.shape[0] == 1 and batch != 1:
        position_ids = position_ids.expand(batch, -1)
    elif position_ids.shape[0] != batch:
        raise RuntimeError(
            "position_ids and attention_mask batch sizes differ: "
            f"{position_ids.shape[0]} != {batch}"
        )
    if sequence_length == 0:
        raise RuntimeError("invariant sequence layout does not accept empty rows")

    is_binary = torch.logical_or(attention_mask == 0, attention_mask == 1)
    if not bool(is_binary.all().item()):
        raise RuntimeError("invariant sequence attention_mask must contain only 0/1")
    valid_mask = attention_mask.bool()
    if sequence_length > 1 and not bool(
        torch.logical_or(~valid_mask[:, 1:], valid_mask[:, :-1]).all().item()
    ):
        raise RuntimeError(
            "invariant sequence frontend supports valid-prefix/right-padding masks only"
        )

    valid_lengths = valid_mask.sum(dim=-1, dtype=torch.int64)
    if not bool((valid_lengths > 0).all().item()):
        raise RuntimeError("invariant sequence layout does not accept all-padding rows")
    valid_lengths_host = valid_lengths.detach().cpu().tolist()

    if batch == 1:
        valid_length = int(valid_lengths_host[0])
        lengths = packed_lengths_from_position_ids(
            position_ids[:, :valid_length],
            valid_length,
            error_prefix="Gemma 4 invariant sequence layout",
        )
        if len(lengths) == 1 and valid_length == sequence_length:
            return None
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + int(length))
        return (tuple((s, e) for s, e in zip(offsets[:-1], offsets[1:])),)

    layout_rows: list[tuple[tuple[int, int], ...]] = []
    needs_translation = False
    for row, valid_length_value in enumerate(valid_lengths_host):
        valid_length = int(valid_length_value)
        expected_positions = torch.arange(
            valid_length, device=position_ids.device, dtype=position_ids.dtype
        )
        if not torch.equal(position_ids[row, :valid_length], expected_positions):
            raise RuntimeError(
                "sequence packing and position resets require batch=1 "
                f"(batch row {row})"
            )
        layout_rows.append(((0, valid_length),))
        needs_translation |= valid_length != sequence_length

    if not needs_translation:
        return None
    return tuple(layout_rows)


def _load_shared_attention_api() -> tuple[AttentionForward, AttentionForward, type]:
    from invariant_kernel.kernels.gemma4.swa.triton import gemma4_swa_contiguous_forward
    from invariant_kernel.kernels.gemma4.attention.training_attention import FlashAttnGQAFunction
    from .attention_fa4 import gemma4_fa4_contiguous_forward

    return (
        gemma4_swa_contiguous_forward,
        gemma4_fa4_contiguous_forward,
        FlashAttnGQAFunction,
    )


class _InvariantFrontierAttention(torch.autograd.Function):
    """Canonical rollout forward plus the existing training attention bwd."""

    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        sliding_window: int,
        scale: float,
    ) -> torch.Tensor:
        swa_forward, full_forward, _ = _load_shared_attention_api()
        batch, query_heads, query_len, head_dim = query.shape
        output_bnhd = torch.empty(
            (batch, query_len, query_heads, head_dim),
            device=query.device,
            dtype=query.dtype,
        )
        output_bhnd = output_bnhd.permute(0, 2, 1, 3)
        lse = torch.empty(
            (batch, query_heads, query_len),
            device=query.device,
            dtype=torch.float32,
        )

        # The public frontier is deliberately forward-only.  Detaching here is
        # safe because this custom Function owns the autograd edge and saves the
        # original tensors for the existing mathematical attention backward.
        detached = (query.detach(), key.detach(), value.detach())
        if sliding_window:
            output, lse, _ = swa_forward(
                *detached,
                scale=scale,
                output=output_bhnd,
                lse=lse,
            )
        else:
            output, lse, _ = full_forward(
                *detached,
                scale=scale,
                output=output_bhnd,
                lse=lse,
            )
        if output.data_ptr() != output_bhnd.data_ptr():
            raise RuntimeError("shared attention did not honor the supplied output")

        ctx.save_for_backward(
            query,
            key,
            value,
            # The backward consumes only the output value. Saving this view
            # with its base's autograd history creates a reference cycle with
            # the returned B,N,H,D tensor when a forward is discarded.
            output_bhnd.detach(),
            lse,
        )
        ctx.causal = True
        ctx.slide_size = int(sliding_window)
        ctx.scale = float(scale)
        ctx.softmax_exp2 = True
        # Activation checkpointing permits each saved tensor to be unpacked
        # only once.  Record the branch discriminator as plain context state
        # so the normal kernel path can delegate without first touching
        # ``ctx.saved_tensors``; the shared backward then performs the sole
        # unpack.
        ctx.sequence_length = int(query.shape[2])
        # The HF registry consumes contiguous B,N,H,D, while the backward
        # kernel consumes the saved B,H,N,D view.
        ctx.output_layout_bnhd = True
        return output_bnhd

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, None, None]:
        if ctx.sequence_length < 16:
            query, key, value, _, _ = ctx.saved_tensors
            # Triton's dot contract requires K>=16.  Keep the shared frontier
            # forward even for tiny unit/smoke inputs, but use a mathematical
            # PyTorch backward instead of changing the qualified device DAG.
            # Pin SDPBackend.MATH so cuDNN (e.g. cuDNN 92400 on torch 2.14)
            # cannot return dQ=NaN on tiny BF16 scale=1.0 inputs.
            with (
                torch.enable_grad(),
                torch.nn.attention.sdpa_kernel([torch.nn.attention.SDPBackend.MATH]),
            ):
                query_ref = query.detach().requires_grad_(True)
                key_ref = key.detach().requires_grad_(True)
                value_ref = value.detach().requires_grad_(True)
                ratio = query.shape[1] // key.shape[1]
                key_expanded = key_ref.repeat_interleave(ratio, dim=1)
                value_expanded = value_ref.repeat_interleave(ratio, dim=1)
                index = torch.arange(query.shape[2], device=query.device)
                valid = index[None, :] <= index[:, None]
                if ctx.slide_size and ctx.slide_size < query.shape[2]:
                    valid = valid & (
                        index[:, None] - index[None, :] < ctx.slide_size
                    )
                valid = valid.unsqueeze(0).expand(query.shape[0], -1, -1)
                mask = torch.where(valid[:, None], 0.0, float("-inf")).to(query.dtype)
                reference = torch.nn.functional.scaled_dot_product_attention(
                    query_ref,
                    key_expanded,
                    value_expanded,
                    attn_mask=mask,
                    is_causal=False,
                    scale=ctx.scale,
                )
                gradients = torch.autograd.grad(
                    reference,
                    (query_ref, key_ref, value_ref),
                    grad_output.permute(0, 2, 1, 3),
                )
            return gradients[0], gradients[1], gradients[2], None, None
        _, _, backward_owner = _load_shared_attention_api()
        gradients = backward_owner.backward(ctx, grad_output)
        return gradients[0], gradients[1], gradients[2], None, None


def _segmented_frontier_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    layout: InvariantSequenceLayout,
    *,
    sliding_window: int,
    scale: float,
) -> torch.Tensor:
    """Run the qualified frontier on valid segments and exclude right padding."""
    batch, _, sequence_length, _ = query.shape
    if len(layout) != batch:
        raise RuntimeError(
            f"invariant sequence layout has {len(layout)} rows, expected {batch}"
        )

    output_rows = []
    for batch_index, segments in enumerate(layout):
        if not segments:
            raise RuntimeError(f"empty invariant sequence row at batch={batch_index}")
        output_segments = []
        cursor = 0
        for start, end in segments:
            start = int(start)
            end = int(end)
            if start != cursor or end <= start or end > sequence_length:
                raise RuntimeError(
                    "invalid invariant sequence boundary at "
                    f"batch={batch_index}: start={start}, end={end}, cursor={cursor}"
                )
            output_segments.append(
                _InvariantFrontierAttention.apply(
                    query[batch_index : batch_index + 1, :, start:end, :],
                    key[batch_index : batch_index + 1, :, start:end, :],
                    value[batch_index : batch_index + 1, :, start:end, :],
                    sliding_window,
                    scale,
                )
            )
            cursor = end
        if cursor < sequence_length:
            # Padded queries are outside the loss/old-prob domain and cannot
            # influence preceding valid causal tokens. Do not launch frontier
            # kernels for them or mistake repeated padded position IDs for
            # one-token sequences.
            output_segments.append(
                query.new_zeros(
                    (1, sequence_length - cursor, query.shape[1], query.shape[-1])
                )
            )
        output_rows.append(torch.cat(output_segments, dim=1))
    return torch.cat(output_rows, dim=0)


def _varlen_meta_from_layout(
    layout: InvariantSequenceLayout,
    sequence_length: int,
    device: torch.device,
) -> tuple[torch.Tensor, int] | None:
    """Build ``(cu_seqlens_int32, max_seqlen)`` when ``layout`` describes unpadded ``[1, T]`` packing."""
    if len(layout) != 1:
        return None
    segments = layout[0]
    if not segments:
        return None
    offsets = [0]
    max_len = 0
    cursor = 0
    for start, end in segments:
        start_i = int(start)
        end_i = int(end)
        if start_i != cursor or end_i <= start_i or end_i > sequence_length:
            return None
        seg_len = end_i - start_i
        if seg_len > max_len:
            max_len = seg_len
        offsets.append(end_i)
        cursor = end_i
    if cursor != sequence_length:
        return None
    cu = torch.tensor(offsets, device=device, dtype=torch.int32)
    return cu, max_len


def _extract_varlen_metadata(
    query: torch.Tensor,
    kwargs: dict[str, Any],
) -> tuple[torch.Tensor, torch.Tensor, int, int] | None:
    """Resolve ``(cu_seqlens_q, cu_seqlens_k, max_seqlen_q, max_seqlen_k)`` for packed ``B=1``."""
    cu_q = kwargs.get("cu_seq_lens_q")
    cu_k = kwargs.get("cu_seq_lens_k")
    if cu_q is not None or cu_k is not None:
        if cu_q is None or cu_k is None:
            raise RuntimeError("Gemma 4 varlen attention requires both cu_seq_lens_q and cu_seq_lens_k")
        if query.shape[0] != 1:
            raise RuntimeError(
                f"Gemma 4 varlen attention requires batch=1, got shape {tuple(query.shape)}"
            )
        if not isinstance(cu_q, torch.Tensor) or not isinstance(cu_k, torch.Tensor):
            raise RuntimeError("cu_seq_lens_q and cu_seq_lens_k must be torch.Tensor")
        if cu_q.ndim != 1 or cu_k.ndim != 1 or cu_q.shape != cu_k.shape or cu_q.shape[0] < 2:
            raise RuntimeError(
                "cu_seq_lens_q and cu_seq_lens_k must be matching 1D tensors of length >= 2, "
                f"got {tuple(cu_q.shape)} and {tuple(cu_k.shape)}"
            )
        if cu_q.dtype != torch.int32 or cu_q.device != query.device or not cu_q.is_contiguous():
            cu_q = cu_q.to(device=query.device, dtype=torch.int32).contiguous()
        if cu_k.dtype != torch.int32 or cu_k.device != query.device or not cu_k.is_contiguous():
            cu_k = cu_k.to(device=query.device, dtype=torch.int32).contiguous()

        def _resolve_max_len(val: Any, cu: torch.Tensor) -> int:
            if isinstance(val, int):
                return val
            if isinstance(val, torch.Tensor):
                return int(val.item())
            if val is not None:
                return int(val)
            return int((cu[1:] - cu[:-1]).max().item())

        max_q = _resolve_max_len(kwargs.get("max_length_q"), cu_q)
        max_k = _resolve_max_len(kwargs.get("max_length_k"), cu_k)
        return cu_q, cu_k, max_q, max_k

    prebuilt = kwargs.get("_gemma4_varlen_meta")
    if prebuilt is not None and query.shape[0] == 1:
        cu, max_len = prebuilt
        if cu.device != query.device or cu.dtype != torch.int32 or not cu.is_contiguous():
            cu = cu.to(device=query.device, dtype=torch.int32).contiguous()
        return cu, cu, int(max_len), int(max_len)

    sequence_layout = kwargs.get("_gemma4_invariant_sequence_layout")
    if sequence_layout is not None and query.shape[0] == 1:
        meta = _varlen_meta_from_layout(sequence_layout, int(query.shape[2]), query.device)
        if meta is not None:
            cu, max_len = meta
            return cu, cu, max_len, max_len
    return None


def _can_use_sm100_varlen_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    max_seqlen_q: int,
    max_seqlen_k: int,
    sliding_window: int,
    scale: float,
) -> bool:
    from invariant_kernel.kernels.common.arch import is_sm100

    return (
        query.is_cuda
        and query.dtype == torch.bfloat16
        and key.dtype == torch.bfloat16
        and value.dtype == torch.bfloat16
        and key.device == query.device
        and value.device == query.device
        and is_sm100(query.device)
        and query.ndim == 4
        and query.shape[0] == 1
        and query.shape[2] >= 1
        and key.shape[2] == query.shape[2]
        and value.shape == key.shape
        and scale == 1.0
        and sliding_window in (0, 1024)
        and (sliding_window == 0 or max_seqlen_q == max_seqlen_k)
        and cu_seqlens_q.shape[0] >= 2
        and cu_seqlens_q.shape == cu_seqlens_k.shape
        and max_seqlen_q >= 1
        and max_seqlen_k >= 1
    )


class _InvariantFrontierVarlenAttention(torch.autograd.Function):
    """Single-launch SM100 contiguous varlen forward (0-ULP) + varlen SM100 backward."""

    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        cu_seqlens_q: torch.Tensor,
        cu_seqlens_k: torch.Tensor,
        max_seqlen_q: int,
        max_seqlen_k: int,
        sliding_window: int,
        scale: float,
    ) -> torch.Tensor:
        _, query_heads, total_q, head_dim = query.shape
        output_bnhd = torch.empty(
            (1, total_q, query_heads, head_dim),
            device=query.device,
            dtype=query.dtype,
        )
        output_bhnd = output_bnhd.permute(0, 2, 1, 3)

        if sliding_window:
            from invariant_kernel.kernels.gemma4.swa.fa4 import (
                gemma4_swa_fa4_varlen_forward,
            )

            q_thd = query.detach().squeeze(0).transpose(0, 1)
            k_thd = key.detach().squeeze(0).transpose(0, 1)
            v_thd = value.detach().squeeze(0).transpose(0, 1)
            lse_th = torch.empty((total_q, query_heads), device=query.device, dtype=torch.float32)
            gemma4_swa_fa4_varlen_forward(
                q_thd,
                k_thd,
                v_thd,
                cu_seqlens=cu_seqlens_q,
                max_query_len=int(max_seqlen_q),
                output=output_bnhd[0],
                lse=lse_th,
            )
            lse_bh = lse_th.transpose(0, 1).unsqueeze(0).contiguous()
        else:
            from .attention_fa4 import gemma4_fa4_varlen_forward

            _, lse_bh = gemma4_fa4_varlen_forward(
                query.detach(),
                key.detach(),
                value.detach(),
                cu_seqlens_q,
                cu_seqlens_k,
                scale=scale,
                output=output_bhnd,
            )

        ctx.save_for_backward(
            query,
            key,
            value,
            output_bhnd.detach(),
            lse_bh,
            cu_seqlens_q,
            cu_seqlens_k,
        )
        ctx.max_seqlen_q = int(max_seqlen_q)
        ctx.max_seqlen_k = int(max_seqlen_k)
        ctx.slide_size = int(sliding_window)
        ctx.scale = float(scale)
        return output_bnhd

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[
        torch.Tensor | None,
        torch.Tensor | None,
        torch.Tensor | None,
        None,
        None,
        None,
        None,
        None,
        None,
    ]:
        query, key, value, output_bhnd, lse_bh, cu_seqlens_q, cu_seqlens_k = ctx.saved_tensors
        do_bhnd = grad_output.transpose(1, 2)
        if ctx.slide_size == 1024:
            from invariant_kernel.kernels.gemma4.swa.backward_cute import (
                gemma4_swa_backward_cute_varlen,
            )

            dq, dk, dv = gemma4_swa_backward_cute_varlen(
                query,
                key,
                value,
                output_bhnd,
                lse_bh,
                do_bhnd,
                cu_seqlens_q,
                cu_seqlens_k,
                ctx.max_seqlen_q,
                ctx.max_seqlen_k,
            )
        else:
            from invariant_kernel.kernels.gemma4.attention.bwd_sm100 import (
                gemma4_d512_backward_sm100_varlen,
            )

            dq, dk, dv = gemma4_d512_backward_sm100_varlen(
                query,
                key,
                value,
                output_bhnd,
                lse_bh,
                do_bhnd,
                cu_seqlens_q,
                cu_seqlens_k,
                ctx.max_seqlen_q,
                ctx.max_seqlen_k,
                scale=ctx.scale,
            )
        return dq, dk, dv, None, None, None, None, None, None


def gemma4_invariant_frontier_attention(
    module: torch.nn.Module,
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    attention_mask: torch.Tensor | None,
    dropout: float = 0.0,
    scaling: float | None = None,
    softcap: float | None = None,
    sliding_window: int | None = None,
    **kwargs: Any,
) -> tuple[torch.Tensor, None]:
    """Transformers registry frontend for the target causal text path."""
    del attention_mask
    if dropout != 0.0 or softcap is not None:
        raise NotImplementedError("invariant Gemma 4 attention has no dropout/softcap")
    sequence_layout = kwargs.get("_gemma4_invariant_sequence_layout")
    if not getattr(module, "is_causal", True):
        raise NotImplementedError("target Gemma 4 text attention must be causal")
    scale = float(scaling if scaling is not None else 1.0)
    if scale != 1.0:
        raise RuntimeError(f"target Gemma 4 attention scale must be 1.0, got {scale}")
    slide = int(sliding_window or 0)
    if slide not in (0, 1024):
        raise RuntimeError(f"unexpected Gemma 4 sliding window: {slide}")
    expected = (16, 8, 256) if slide else (16, 2, 512)
    actual = (query.shape[1], key.shape[1], query.shape[-1])
    if actual != expected or value.shape != key.shape:
        raise RuntimeError(
            f"unexpected Gemma 4 attention shape: {actual}, expected {expected}"
        )
    varlen = _extract_varlen_metadata(query, kwargs)
    if varlen is not None:
        cu_q, cu_k, max_q, max_k = varlen
        if _can_use_sm100_varlen_attention(
            query, key, value, cu_q, cu_k, max_q, max_k, slide, scale
        ):
            return (
                _InvariantFrontierVarlenAttention.apply(
                    query, key, value, cu_q, cu_k, max_q, max_k, slide, scale
                ),
                None,
            )
        if sequence_layout is None:
            offsets = cu_q.detach().cpu().tolist()
            sequence_layout = (
                tuple((int(s), int(e)) for s, e in zip(offsets[:-1], offsets[1:])),
            )
    if sequence_layout is not None:
        return (
            _segmented_frontier_attention(
                query,
                key,
                value,
                sequence_layout,
                sliding_window=slide,
                scale=scale,
            ),
            None,
        )
    return (
        _InvariantFrontierAttention.apply(query, key, value, slide, scale),
        None,
    )


def register_gemma4_invariant_frontier_attention() -> str:
    """Replace only the prepared Gemma 4 `triton_gqa` registry callable."""
    _load_shared_attention_api()
    from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    ALL_ATTENTION_FUNCTIONS[GEMMA4_INVARIANT_ATTENTION_BACKEND] = (
        gemma4_invariant_frontier_attention
    )
    ALL_MASK_ATTENTION_FUNCTIONS.register(
        GEMMA4_INVARIANT_ATTENTION_BACKEND,
        lambda *args, **kwargs: None,
    )
    return GEMMA4_INVARIANT_ATTENTION_BACKEND


__all__ = [
    "GEMMA4_INVARIANT_ATTENTION_BACKEND",
    "compute_gemma4_invariant_sequence_layout",
    "gemma4_invariant_frontier_attention",
    "register_gemma4_invariant_frontier_attention",
]
