# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared input contracts and workspace sizing for Qwen3.5 FA4 attention."""
from __future__ import annotations

from collections import OrderedDict
from typing import Any

import torch

from ..common.arch import is_sm100
from .attention_config import qwen35_attention_region_size

QWEN35_ATTENTION_WORKSPACE_BYTES = 3 << 30
_WORKSPACE_MIN_ALIGNMENT = 256 << 20
_WORKSPACE_MAX_BYTES = 64 << 30
# Process-local HF ragged frontend registry populated by
# integrations/transformers/qwen3_5/attention_fa4.py and cleared by
# integrations/verl/qwen3_5/patches/lifecycle.py.
_RAGGED: dict[tuple[int, int], object] = {}


def _device_hbm_workspace_cap(device: Any = None) -> int:
    if not torch.cuda.is_available():
        return QWEN35_ATTENTION_WORKSPACE_BYTES
    try:
        total_mem = int(torch.cuda.get_device_properties(device).total_memory)
    except Exception:
        return QWEN35_ATTENTION_WORKSPACE_BYTES
    scaled = (total_mem // 32) // _WORKSPACE_MIN_ALIGNMENT * _WORKSPACE_MIN_ALIGNMENT
    return max(_WORKSPACE_MIN_ALIGNMENT, min(QWEN35_ATTENTION_WORKSPACE_BYTES, scaled))


def qwen35_attention_workspace_bytes(
    batch: int | None = None,
    kv_capacity: int | None = None,
    *,
    region_size: int | None = None,
    queries: int = 1,
    device: Any = None,
) -> int:
    """Return auto-sized rollout FA4 decode workspace capacity in bytes.

    When ``(batch, kv_capacity)`` are supplied, sizes the exact split-decode
    partial buffer (aligned to 256 bytes and bounded against device HBM). When
    called at engine startup before batch extents are known, scales from device
    HBM up to ``QWEN35_ATTENTION_WORKSPACE_BYTES`` (3 GiB on 183 GiB B200).
    """
    resolved_region = qwen35_attention_region_size(region_size)
    if batch is not None and kv_capacity is not None:
        if any(type(x) is not int or x <= 0 for x in (batch, queries, kv_capacity)):
            raise ValueError("batch, queries, and kv_capacity must be positive integers")
        regions = (kv_capacity + resolved_region - 1) // resolved_region
        needed = regions * batch * queries * 16 * 257 * 4
        aligned = ((needed + 255) // 256) * 256
        if torch.cuda.is_available():
            try:
                max_hbm = min(_WORKSPACE_MAX_BYTES, int(torch.cuda.get_device_properties(device).total_memory) // 2)
            except Exception:
                max_hbm = _WORKSPACE_MAX_BYTES
        else:
            max_hbm = _WORKSPACE_MAX_BYTES
        if aligned > max_hbm:
            raise RuntimeError(
                f"Qwen3.5 decode workspace {aligned} exceeds HBM cap {max_hbm}"
            )
        return aligned
    return _device_hbm_workspace_cap(device)


def _attention_inputs(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor | None,
) -> None:
    expected = (
        query.ndim == 3
        and query.shape[1:] == (16, 256)
        and key.shape == (query.shape[0], 2, 256)
        and value.shape == key.shape
        and (gate is None or gate.shape == query.shape)
    )
    if not expected:
        raise RuntimeError(
            "Qwen3.5 gated attention requires Q[/G] [T,16,256], K/V [T,2,256]"
        )
    tensors = (query, key, value) if gate is None else (query, key, value, gate)
    if any(t.dtype is not torch.bfloat16 for t in tensors):
        raise RuntimeError("Qwen3.5 gated attention requires BF16 tensors")
    if not query.is_cuda or any(t.device != query.device for t in tensors[1:]):
        raise RuntimeError("Qwen3.5 gated attention requires one CUDA device")
    if not is_sm100(query.device):
        raise RuntimeError("Qwen3.5 gated attention supports only B200/SM100")


def _paged_attention_inputs(
    query: torch.Tensor,
    key_cache: torch.Tensor,
    value_cache: torch.Tensor,
    gate: torch.Tensor,
    page_size: int,
) -> None:
    """Validate the paged ABI without allocating dummy K/V tensors.

    The vLLM frontend calls this method from a CUDA-Graph captured forward.
    Keeping validation allocation-free prevents an otherwise useless tensor
    from becoming graph-pool state at every attention layer.
    """

    if (
        query.ndim != 3
        or query.shape[1:] != (16, 256)
        or gate.shape != query.shape
        or key_cache.shape != value_cache.shape
        or key_cache.ndim != 4
        or key_cache.shape[1:] != (page_size, 2, 256)
    ):
        raise RuntimeError(
            "Qwen3.5 paged attention requires Q/G [T,16,256] and "
            "NHD K/V cache [blocks,page,2,256]"
        )
    if any(
        tensor.dtype is not torch.bfloat16
        for tensor in (query, key_cache, value_cache, gate)
    ):
        raise RuntimeError("Qwen3.5 gated attention requires BF16 tensors")
    if not query.is_cuda or any(
        tensor.device != query.device
        for tensor in (key_cache, value_cache, gate)
    ):
        raise RuntimeError("Qwen3.5 gated attention requires one CUDA device")
    if not is_sm100(query.device):
        raise RuntimeError("Qwen3.5 gated attention supports only B200/SM100")


class Qwen35FA4RaggedRunner:
    """Pure-kernel contiguous ragged virtual-split FA4 runner (no persistent scratch).

    Each request runs one virtual-split launch over its full causal range: the
    regions fold inside the CTA, so there is no partial workspace to bound.
    No kernel arithmetic differs from paged rollout.
    """

    workspace_bytes = 0

    def __init__(self, device: Any, *, region_size: int | None = None):
        from .fa4.runtime import Config

        self.config = Config(region_size=qwen35_attention_region_size(region_size))
        self._plans: OrderedDict[Any, Any] = OrderedDict()

    def run(
        self,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        gate: torch.Tensor | None,
        indptr: torch.Tensor,
        *,
        output: torch.Tensor | None = None,
        lse: torch.Tensor | None = None,
        return_aux: bool = False,
        lengths: tuple[int, ...] | None = None,
    ):
        from .fa4.runtime import Attention, _signature

        _attention_inputs(query, key, value, gate)
        if indptr.dtype != torch.int32 or indptr.device != query.device:
            raise ValueError("HF FA4 requires device int32 indptr")
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError("HF ragged metadata extraction is outside CUDA Graph support")
        if lengths is None:
            starts = indptr.cpu().tolist()  # host-sync-ok: non-graph fallback when host lengths omitted
        else:
            # Package-owned RowMetadata already validated the mask and created
            # this cu_seqlens from these exact lengths. Reuse host metadata,
            # avoiding a redundant device-to-host sync in every layer/replay.
            if len(lengths) + 1 != indptr.numel() or any(
                type(n) is not int or n < 0 for n in lengths
            ):
                raise ValueError("HF FA4 lengths must match the validated row metadata")
            starts = [0]
            for length in lengths:
                starts.append(starts[-1] + length)
        if (
            len(starts) < 2
            or starts[0] != 0
            or starts[-1] != query.shape[0]
            or any(a > b for a, b in zip(starts, starts[1:]))
        ):
            raise ValueError("HF FA4 indptr must cover ordered contiguous requests")
        output = torch.empty_like(query) if output is None else output
        lse = (
            torch.empty((query.shape[0], 16), dtype=torch.float32, device=query.device)
            if lse is None
            else lse
        )
        # The backward's attention primal before the separately rounded BF16
        # sigmoid/product; the producer writes it, the gate epilogue reads it.
        # When gate is None, output is already ungated.
        ungated = torch.empty_like(query) if (return_aux and gate is not None) else None
        for start, end in zip(starts, starts[1:]):
            if start == end:
                continue
            lse_slice = lse[start:end].unsqueeze(0)
            tensors = (
                query[start:end].unsqueeze(0),
                key[start:end].unsqueeze(0),
                value[start:end].unsqueeze(0),
                None if gate is None else gate[start:end].unsqueeze(0),
                output[start:end].unsqueeze(0),
                None if ungated is None else ungated[start:end].unsqueeze(0),
            )
            signature = tuple(_signature(t) for t in (*tensors, lse_slice))
            plan = self._plans.get(signature)
            if plan is None:
                q, k, v, g, o, u = tensors
                plan = Attention(
                    q,
                    k,
                    v,
                    gate=g,
                    output=o,
                    ungated=u,
                    lse_rows=lse_slice,
                    config=self.config,
                    route="virtual",
                )
                self._plans[signature] = plan
                if len(self._plans) > 32:
                    self._plans.popitem(last=False)
            else:
                self._plans.move_to_end(signature)
                plan.bind(*tensors, lse_rows=lse_slice)
            plan.run()
            plan.release_bindings()
        if return_aux:
            return (
                output,
                lse,
                output if ungated is None else ungated,
                max((b - a for a, b in zip(starts, starts[1:])), default=0),
            )
        return output, lse


def qwen35_ragged_attention_forward(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    gate: torch.Tensor | None,
    indptr: torch.Tensor,
    *,
    return_aux: bool = False,
    lengths: tuple[int, ...] | None = None,
    region_size: int | None = None,
):
    resolved_region = qwen35_attention_region_size(region_size)
    key_id = (query.device.index or 0, resolved_region)
    frontend = _RAGGED.get(key_id)
    if frontend is None:
        frontend = Qwen35FA4RaggedRunner(query.device, region_size=resolved_region)
        _RAGGED[key_id] = frontend
    return frontend.run(query, key, value, gate, indptr, return_aux=return_aux, lengths=lengths)
