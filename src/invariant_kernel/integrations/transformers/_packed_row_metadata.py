# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared invocation-owned dense and packed row metadata for HF decoders.

Supports both canonical dense right-padded ``[B, S]`` batches and packed
``[1, T_packed]`` (``use_remove_padding=True``) batches with deterministic
origin-zero subsequence ``cu_seqlens`` derived from text-axis ``position_ids``
resets. Metadata travels in layer kwargs so gradient checkpoint replay owns
the exact same validated inputs independently of subsequent invocations.
"""
from __future__ import annotations

from contextvars import ContextVar
from dataclasses import dataclass, field
from types import MethodType
from typing import Any, Callable, ClassVar

import torch

from ._gradient_checkpointing import (
    call_with_gradient_checkpointing,
    unwrap_gradient_checkpointing_forward,
)


@dataclass(frozen=True)
class DenseRowMetadata:
    """Shared frozen valid-row gather/scatter mapping for dense ``[B, S]`` decoders."""

    batch: int
    tokens: int
    indices: torch.Tensor

    _gather_error: ClassVar[str] = "Invariant valid rows received a different dense shape"
    _scatter_error: ClassVar[str] = "Invariant valid rows received a different token count"

    def gather(self, value: torch.Tensor) -> torch.Tensor:
        return gather_valid_rows(
            value,
            batch=self.batch,
            tokens=self.tokens,
            indices=self.indices,
            error_message=self._gather_error,
        )

    def scatter(self, value: torch.Tensor) -> torch.Tensor:
        return scatter_valid_rows(
            value,
            batch=self.batch,
            tokens=self.tokens,
            indices=self.indices,
            error_message=self._scatter_error,
        )


def gather_valid_rows(
    value: torch.Tensor,
    *,
    batch: int,
    tokens: int,
    indices: torch.Tensor,
    error_message: str,
    full_fast_path: bool = False,
) -> torch.Tensor:
    """Gather valid rows from a dense ``[B, S, ...]`` tensor by flat ``indices``."""
    if tuple(value.shape[:2]) != (batch, tokens):
        raise RuntimeError(error_message)
    flat = value.reshape(batch * tokens, *value.shape[2:])
    if full_fast_path and indices.numel() == batch * tokens:
        return flat
    return flat.index_select(0, indices)


def scatter_valid_rows(
    value: torch.Tensor,
    *,
    batch: int,
    tokens: int,
    indices: torch.Tensor,
    error_message: str,
    full_fast_path: bool = False,
) -> torch.Tensor:
    """Scatter valid rows back into a zero-padded ``[B, S, ...]`` tensor."""
    if value.shape[0] != indices.numel():
        raise RuntimeError(error_message)
    if full_fast_path and indices.numel() == batch * tokens:
        return value.reshape(batch, tokens, *value.shape[1:])
    dense = value.new_zeros((batch * tokens, *value.shape[1:]))
    return dense.index_copy(0, indices, value).view(batch, tokens, *value.shape[1:])


def _tensor_version(tensor: torch.Tensor | None) -> int | None:
    try:
        return None if tensor is None else tensor._version
    except RuntimeError:  # inference-mode inputs do not expose version counters
        return None


def extract_text_position_ids(position_ids: torch.Tensor | None) -> torch.Tensor | None:
    """Extract the 2-D text coordinate axis from 2-D or 4-axis MRoPE positions."""
    if position_ids is None:
        return None
    if position_ids.ndim == 3 and position_ids.shape[0] == 4:
        return position_ids[0]
    return position_ids


def packed_lengths_from_position_ids(
    position_ids: torch.Tensor | None,
    tokens: int,
    *,
    error_prefix: str = "Invariant HF forward",
) -> list[int]:
    """Derive contiguous origin-0 subsequence lengths from ``[1, T_packed]`` positions."""
    pos = extract_text_position_ids(position_ids)
    if pos is None:
        return [tokens] if tokens >= 0 else []
    if pos.ndim != 2 or tuple(pos.shape) != (1, tokens):
        raise RuntimeError(
            f"{error_prefix} received mismatched packed position_ids shape {tuple(pos.shape)}"
        )
    if tokens == 0:
        return []
    row = pos[0]
    if int(row[0].item()) != 0:
        raise RuntimeError(f"{error_prefix} requires packed sequences to start at position 0")
    if tokens > 1:
        diffs = row[1:] - row[:-1]
        if not bool(((diffs == 1) | (row[1:] == 0)).all()):
            raise RuntimeError(f"{error_prefix} rejects invalid packed position jumps")
    starts = torch.nonzero(row == 0, as_tuple=False).flatten().tolist()
    offsets = [*starts, tokens]
    return [b - a for a, b in zip(offsets, offsets[1:])]


def compression_mask_to_2d_padding(
    attention_mask: torch.Tensor,
    batch: int,
    tokens: int,
    *,
    error_prefix: str = "Invariant forward",
) -> torch.Tensor:
    """Convert a ``transformers>=5.26`` ``[B, S+1]`` compression mask to a ``[B, S]`` bool mask.

    ``create_compression_mask`` returns right-aligned cumulative valid-token
    counts starting at ``0`` for stateless forwards (e.g. ``[0, 1, 2, 3, 3, 3]``).
    Rejects non-zero prefixes (stateful/static cache), negative diffs, and packed
    jumps ``> 1``.
    """
    if (
        attention_mask.ndim != 2
        or tuple(attention_mask.shape) != (batch, tokens + 1)
        or attention_mask.is_floating_point()
        or attention_mask.dtype == torch.bool
    ):
        raise RuntimeError(
            f"{error_prefix} received invalid compression attention mask "
            f"(shape={tuple(attention_mask.shape)}, dtype={attention_mask.dtype})"
        )
    if not bool((attention_mask[:, 0] == 0).all()):
        raise RuntimeError(
            f"{error_prefix} rejects compression mask with non-zero cache prefix"
        )
    increments = attention_mask[:, 1:] - attention_mask[:, :-1]
    if not bool(((increments == 0) | (increments == 1)).all()):
        raise RuntimeError(
            f"{error_prefix} rejects packed or non-monotonic compression masks"
        )
    return increments.to(dtype=torch.bool)


def validate_right_padded_lengths(
    attention_mask: torch.Tensor | None,
    batch: int,
    tokens: int,
    *,
    error_prefix: str = "Invariant forward",
) -> list[int]:
    """Validate canonical dense/right-padded 2D, 2D compression ``[B, S+1]``, or 4D masks."""
    if attention_mask is None:
        return [tokens] * batch
    if attention_mask.ndim == 4:
        if (
            attention_mask.shape[0] != batch
            or attention_mask.shape[2] != tokens
            or attention_mask.shape[3] != tokens
        ):
            raise RuntimeError(f"{error_prefix} received mismatched 4D attention mask")
        allowed = (
            attention_mask.to(dtype=torch.bool)
            if attention_mask.dtype == torch.bool
            else (attention_mask == 0)
        )
        key_valid = allowed.any(dim=1).any(dim=-2)
        lengths = [int(value) for value in key_valid.sum(-1).cpu().tolist()]
        query = torch.arange(tokens, device=allowed.device)[None, None, :, None]
        key = torch.arange(tokens, device=allowed.device)[None, None, None, :]
        row_lengths = torch.tensor(lengths, device=allowed.device)[:, None, None, None]
        expected = ((key < row_lengths) & (key <= query)).expand(-1, allowed.shape[1], -1, -1)
        if not torch.equal(allowed, expected):
            raise RuntimeError(
                f"{error_prefix} rejects non-causal, packed, and non-right-padded 4D masks"
            )
        return lengths
    if (
        attention_mask.ndim == 2
        and tuple(attention_mask.shape) == (batch, tokens + 1)
        and not attention_mask.is_floating_point()
        and attention_mask.dtype != torch.bool
    ):
        mask = compression_mask_to_2d_padding(
            attention_mask, batch, tokens, error_prefix=error_prefix
        )
    elif attention_mask.ndim != 2 or tuple(attention_mask.shape) != (batch, tokens):
        raise RuntimeError(
            f"{error_prefix} accepts only a dense 2D right-padding mask"
        )
    else:
        mask = attention_mask.to(dtype=torch.bool)
    lengths = [int(value) for value in mask.sum(-1).cpu().tolist()]
    columns = torch.arange(tokens, device=mask.device)[None, :]
    canonical = columns < torch.tensor(lengths, device=mask.device)[:, None]
    if not torch.equal(mask, canonical):
        raise RuntimeError(
            f"{error_prefix} rejects left padding, holes, and packed resets"
        )
    return lengths


def validate_unpacked_positions(
    position_ids: torch.Tensor | None,
    lengths: list[int],
    tokens: int,
    *,
    error_prefix: str = "Invariant HF forward",
) -> None:
    """Reject packed position resets inside a dense/right-padded batch."""
    pos = extract_text_position_ids(position_ids)
    if pos is None or pos.ndim != 2:
        return
    differences = pos[:, 1:] - pos[:, :-1]
    columns = torch.arange(max(tokens - 1, 0), device=pos.device)[None, :]
    row_lengths = torch.tensor(lengths, device=pos.device)[:, None]
    if not bool(((differences == 1) | (columns >= row_lengths - 1)).all()):
        raise RuntimeError(f"{error_prefix} rejects packed position resets")


@dataclass
class PackedRowMetadata:
    """Per-invocation row/subsequence mapping shared across decoder layers."""

    lengths: list[int]
    tokens: int
    indices: torch.Tensor
    cu_seqlens: torch.Tensor
    # Retain identities as well as versions, never a shape-only cache.
    masks: list[tuple[torch.Tensor | None, int | None]] = field(default_factory=list)
    qsa_masks: list = field(default_factory=list)
    # Declared as a dataclass field so PyTorch FSDP2's ``_apply_to_tensors``
    # dataclass reconstruction preserves cached ``validate_explicit_cu_seqlens``
    # entries across decoder layers instead of forcing per-layer GPU->CPU syncs.
    _validated_cu_seqlens: list[tuple[torch.Tensor, int | None, torch.Tensor, int | None]] = field(
        default_factory=list, repr=False, compare=False
    )
    dense_batch: int | None = None
    packed: bool = False
    error_prefix: str = "Invariant"

    def __post_init__(self) -> None:
        if self.dense_batch is None:
            self.dense_batch = 1 if self.packed else len(self.lengths)

    @property
    def batch(self) -> int:
        assert self.dense_batch is not None
        return self.dense_batch

    @property
    def num_sequences(self) -> int:
        return len(self.lengths)

    @property
    def valid_tokens(self) -> int:
        return sum(self.lengths)

    def validate_mask(
        self,
        mask: torch.Tensor | None,
        validator: Callable[[torch.Tensor | None, int, int], list[int]],
    ) -> None:
        if self.packed:
            if self.masks and self.masks[0][0] is None:
                if mask is not None:
                    raise RuntimeError(
                        f"{self.error_prefix} layer mask differs from its invocation's validated packed rows"
                    )
                return
            version = _tensor_version(mask)
            if any(mask is previous and version == old for previous, old in self.masks):
                return
            if mask is None:
                if self.valid_tokens != self.tokens:
                    raise RuntimeError(
                        f"{self.error_prefix} layer mask differs from its invocation's validated packed rows"
                    )
                self.masks.append((None, None))
                return
            lengths = validator(mask, 1, self.tokens)
            if lengths != [self.valid_tokens]:
                raise RuntimeError(
                    f"{self.error_prefix} layer mask differs from its invocation's validated packed rows"
                )
            self.masks.append((mask, version))
            return
        version = _tensor_version(mask)
        if any(mask is previous and version == old for previous, old in self.masks):
            return
        lengths = validator(mask, self.batch, self.tokens)
        if lengths != self.lengths:
            raise RuntimeError(
                f"{self.error_prefix} layer mask differs from its invocation's validated rows"
            )
        self.masks.append((mask, version))

    def pack(self, value: torch.Tensor) -> torch.Tensor:
        return gather_valid_rows(
            value,
            batch=self.batch,
            tokens=self.tokens,
            indices=self.indices,
            error_message=f"{self.error_prefix} row mapping received a different dense shape",
            full_fast_path=True,
        )

    def scatter(self, value: torch.Tensor) -> torch.Tensor:
        return scatter_valid_rows(
            value,
            batch=self.batch,
            tokens=self.tokens,
            indices=self.indices,
            error_message=f"{self.error_prefix} row mapping received a different valid-row count",
            full_fast_path=True,
        )


def prepare_packed_rows(
    mask: torch.Tensor | None,
    batch: int,
    tokens: int,
    device: torch.device | str,
    *,
    validator: Callable[[torch.Tensor | None, int, int], list[int]],
    position_ids: torch.Tensor | None = None,
    error_prefix: str = "Invariant",
    row_cls: type[PackedRowMetadata] = PackedRowMetadata,
) -> PackedRowMetadata:
    """Build validated metadata for either dense ``[B, S]`` or packed ``[1, T]`` inputs."""
    pos = (
        extract_text_position_ids(position_ids)
        if batch == 1 and position_ids is not None
        else None
    )
    is_packed = batch == 1 and pos is not None
    valid_prefix = tokens
    initial_masks: list[tuple[torch.Tensor | None, int | None]] = [(None, None)]
    if is_packed and mask is not None:
        valid_prefix = validator(mask, 1, tokens)[0]
        if pos.ndim != 2 or tuple(pos.shape) != (1, tokens):
            raise RuntimeError(
                f"{error_prefix} invariant HF forward received mismatched packed position_ids shape {tuple(pos.shape)}"
            )
        pos_valid = pos[:, :valid_prefix]
        has_reset = valid_prefix > 1 and bool((pos_valid[0, 1:] == 0).any())
        starts_at_zero = valid_prefix == 0 or int(pos_valid[0, 0].item()) == 0
        if not has_reset and not starts_at_zero:
            is_packed = False
        else:
            initial_masks = [(mask, _tensor_version(mask))]
    if is_packed:
        if mask is None:
            lengths = packed_lengths_from_position_ids(
                pos,
                tokens,
                error_prefix=f"{error_prefix} invariant HF forward",
            )
        elif valid_prefix == 0:
            lengths = [0]
        else:
            lengths = packed_lengths_from_position_ids(
                pos[:, :valid_prefix],
                valid_prefix,
                error_prefix=f"{error_prefix} invariant HF forward",
            )
        offsets = [0]
        for length in lengths:
            offsets.append(offsets[-1] + length)
        indices = torch.arange(valid_prefix, dtype=torch.long, device=device)
        return row_cls(
            lengths=lengths,
            tokens=tokens,
            indices=indices,
            cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
            masks=initial_masks,
            dense_batch=1,
            packed=True,
            error_prefix=error_prefix,
        )

    lengths = validator(mask, batch, tokens)
    if position_ids is not None:
        validate_unpacked_positions(
            position_ids,
            lengths,
            tokens,
            error_prefix=f"{error_prefix} invariant HF forward",
        )
    offsets = [0]
    for length in lengths:
        offsets.append(offsets[-1] + length)
    indices = torch.tensor(
        [row * tokens + column for row, length in enumerate(lengths) for column in range(length)],
        dtype=torch.long,
        device=device,
    )
    return row_cls(
        lengths=lengths,
        tokens=tokens,
        indices=indices,
        cu_seqlens=torch.tensor(offsets, dtype=torch.int32, device=device),
        masks=[(mask, _tensor_version(mask))],
        dense_batch=batch,
        packed=False,
        error_prefix=error_prefix,
    )


_CONTEXT_VARS: dict[str, ContextVar[Any]] = {}


def _get_context_var(context_name: str) -> ContextVar[Any]:
    var = _CONTEXT_VARS.get(context_name)
    if var is None:
        var = ContextVar(context_name, default=None)
        _CONTEXT_VARS[context_name] = var
    return var


def create_row_context(context_name: str) -> tuple[ContextVar[Any], Callable[[], Any]]:
    """Return a named process-registry ``(ContextVar, current_rows)`` pair."""
    active_rows = _get_context_var(context_name)

    def current_rows() -> Any:
        return _get_context_var(context_name).get()

    return active_rows, current_rows


def dense_rows_from_layout(
    layout: Any,
    mask: Any,
    *,
    row_cls: type[DenseRowMetadata],
    error_prefix: str = "Invariant",
) -> DenseRowMetadata | None:
    """Build dense right-padded/packed valid-row indices from a validated layout."""
    if layout is None or mask is None or not isinstance(mask, torch.Tensor):
        return None
    batch, tokens = mask.shape
    if len(layout) != batch:
        raise RuntimeError(f"{error_prefix} valid rows received a different layout batch")
    indices: list[int] = []
    for row, segments in enumerate(layout):
        if not segments or (batch > 1 and len(segments) != 1):
            raise RuntimeError(
                f"{error_prefix} valid rows require nonempty right-padded or packed rows"
            )
        cursor = 0
        for start, end in segments:
            if start != cursor or not 0 <= start < end <= tokens:
                raise RuntimeError(
                    f"{error_prefix} valid rows require contiguous valid-prefix segments"
                )
            cursor = end
        indices.extend(range(row * tokens, row * tokens + cursor))
    if len(indices) == batch * tokens:
        return None
    return row_cls(batch, tokens, torch.tensor(indices, dtype=torch.long, device=mask.device))


def create_dense_row_metadata_bundle(
    *,
    error_prefix: str,
    context_name: str,
    module_name: str,
) -> tuple[type[DenseRowMetadata], ContextVar[Any], Callable[[], Any], Callable[[Any, Any], DenseRowMetadata | None]]:
    """Build per-model ``(RowMetadata, _ACTIVE_ROWS, current_rows, rows_from_layout)``."""
    gather_err = f"{error_prefix} valid rows received a different dense shape"
    scatter_err = f"{error_prefix} valid rows received a different token count"

    @dataclass(frozen=True)
    class RowMetadata(DenseRowMetadata):
        _gather_error: ClassVar[str] = gather_err
        _scatter_error: ClassVar[str] = scatter_err

    RowMetadata.__module__ = module_name
    RowMetadata.__qualname__ = "RowMetadata"

    active_rows, current_rows = create_row_context(context_name)
    current_rows.__module__ = module_name
    current_rows.__qualname__ = "current_rows"

    def rows_from_layout(layout: Any, mask: Any) -> DenseRowMetadata | None:
        return dense_rows_from_layout(
            layout,
            mask,
            row_cls=RowMetadata,
            error_prefix=error_prefix,
        )

    rows_from_layout.__module__ = module_name
    rows_from_layout.__qualname__ = "rows_from_layout"
    return RowMetadata, active_rows, current_rows, rows_from_layout


def create_model_row_metadata_bundle(
    *,
    model_slug: str,
    error_prefix: str,
    module_name: str,
    supports_compact_masks: bool = False,
):
    """Build per-model ``RowMetadata`` class and invocation-owned packed row helpers."""
    default_prefix = error_prefix

    @dataclass
    class RowMetadata(PackedRowMetadata):
        error_prefix: str = default_prefix

    RowMetadata.__module__ = module_name
    RowMetadata.__qualname__ = "RowMetadata"

    (
        active_rows,
        current_rows,
        decoder_forward,
        prepare_rows,
        rows_for_layer,
        install_row_metadata,
    ) = create_row_metadata_helpers(
        error_prefix=error_prefix,
        context_name=f"{model_slug}_dense_decoder_rows",
        kwarg_name=f"_{model_slug}_rows",
        decoder_forward_attr=f"_{model_slug}_dense_decoder_forward",
        installed_attr=f"_{model_slug}_row_metadata_installed",
        row_cls=RowMetadata,
        supports_compact_masks=supports_compact_masks,
    )
    for fn in (
        current_rows,
        decoder_forward,
        prepare_rows,
        rows_for_layer,
        install_row_metadata,
    ):
        fn.__module__ = module_name
        fn.__qualname__ = fn.__name__

    return (
        RowMetadata,
        active_rows,
        current_rows,
        decoder_forward,
        prepare_rows,
        rows_for_layer,
        install_row_metadata,
    )


def create_row_metadata_helpers(
    *,
    error_prefix: str,
    context_name: str,
    kwarg_name: str,
    decoder_forward_attr: str,
    installed_attr: str,
    row_cls: type[PackedRowMetadata],
    supports_compact_masks: bool = False,
):
    """Build per-model ``ContextVar``, layer wrapper, and ``install_row_metadata`` hooks."""
    active_rows, current_rows = create_row_context(context_name)

    def _decoder_body(self, *args, **kwargs):
        # Run row-metadata ContextVar binding inside the checkpointed callable so
        # both Pass 1 and Pass 2 (backward recomputation) observe the same rows.
        # Looking up the ContextVar by name keeps the closure cloudpickle-safe
        # on Python 3.12+.
        rows_var = _get_context_var(context_name)
        token = rows_var.set(kwargs.get(kwarg_name))
        try:
            return getattr(self, decoder_forward_attr)(*args, **kwargs)
        finally:
            rows_var.reset(token)

    def _decoder_forward(self, *args, **kwargs):
        return call_with_gradient_checkpointing(self, _decoder_body, *args, **kwargs)

    def prepare_rows(mask, batch, tokens, device, *, validator, position_ids=None):
        return prepare_packed_rows(
            mask,
            batch,
            tokens,
            device,
            validator=validator,
            position_ids=position_ids,
            error_prefix=error_prefix,
            row_cls=row_cls,
        )

    def rows_for_layer(hidden_states, mask, kwargs, *, validator):
        rows = kwargs.get(kwarg_name)
        if rows is None:
            return prepare_rows(
                mask, *hidden_states.shape[:2], hidden_states.device, validator=validator
            )
        if not isinstance(rows, row_cls) or (rows.batch, rows.tokens) != tuple(
            hidden_states.shape[:2]
        ):
            raise RuntimeError(f"{error_prefix} invalid invocation row metadata")
        rows.validate_mask(mask, validator)
        return rows

    def _install(text, *, validator, compact_masks: bool = False):
        if getattr(text, installed_attr, False):
            return
        original = text.forward
        for layer in getattr(text, "layers", ()):
            setattr(
                layer,
                decoder_forward_attr,
                unwrap_gradient_checkpointing_forward(layer.forward),
            )
            layer.forward = MethodType(_decoder_forward, layer)

        def forward(
            self,
            input_ids=None,
            attention_mask=None,
            position_ids=None,
            past_key_values=None,
            inputs_embeds=None,
            **kwargs,
        ):
            if past_key_values is not None or kwargs.get("use_cache", False):
                raise RuntimeError(f"{error_prefix} invariant HF forward is stateless")
            values = input_ids if input_ids is not None else inputs_embeds
            if values is None:
                raise ValueError(f"{error_prefix} requires input_ids or inputs_embeds")
            rows = prepare_rows(
                attention_mask,
                *values.shape[:2],
                values.device,
                validator=validator,
                position_ids=position_ids,
            )
            kwargs[kwarg_name] = rows
            if compact_masks:
                import inspect
                from transformers.masking_utils import create_recurrent_attention_mask

                # HF accepts a precomputed mask mapping. Keep its recurrent/PLE
                # mask semantics and attention backend; QSA reads padding/cu_seqlens
                # directly without materializing a dense 4D [B, 1, S, S] causal mask.
                raw_mask = attention_mask
                rec_params = inspect.signature(create_recurrent_attention_mask).parameters
                rec_kwargs: dict[str, Any] = {
                    "config": self.config,
                    "inputs_embeds": values,
                    "attention_mask": raw_mask,
                }
                if "cache" in rec_params:
                    rec_kwargs["cache"] = None
                else:
                    rec_kwargs["past_key_values"] = None
                recurrent_mask = create_recurrent_attention_mask(**rec_kwargs)
                attention_mask = {
                    "full_attention": raw_mask,
                    "indexed_attention": raw_mask,
                    "linear_attention": recurrent_mask,
                }
            return original(
                input_ids=input_ids,
                attention_mask=attention_mask,
                position_ids=position_ids,
                past_key_values=past_key_values,
                inputs_embeds=inputs_embeds,
                **kwargs,
            )

        text.forward = MethodType(forward, text)
        setattr(text, installed_attr, True)

    if supports_compact_masks:
        def install_row_metadata(text, *, validator, compact_masks: bool = False):
            return _install(text, validator=validator, compact_masks=compact_masks)
    else:
        def install_row_metadata(text, *, validator):
            return _install(text, validator=validator, compact_masks=False)

    return (
        active_rows,
        current_rows,
        _decoder_forward,
        prepare_rows,
        rows_for_layer,
        install_row_metadata,
    )
