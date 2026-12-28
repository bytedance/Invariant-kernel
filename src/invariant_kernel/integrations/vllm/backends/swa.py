# Copyright contributors to the vLLM project
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at https://www.apache.org/licenses/LICENSE-2.0.
#
# This modified file is released under the same license.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma 4 invariant sliding-window attention backed by package kernels."""

from __future__ import annotations

from dataclasses import dataclass
from importlib import import_module
from inspect import signature

import torch

from vllm.v1.attention.backend import CommonAttentionMetadata
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

from ._triton_base import (
    BatchInvariantTritonBackend,
    BatchInvariantTritonImpl,
    BatchInvariantTritonMetadataBuilder,
    read_route_stats,
    record_route_hit,
    split_nhd_kv_cache,
)

_route_stats: dict[str, int] = {}
_PROVIDER = "invariant_kernel.gemma4.swa_paged_r128"


def get_batch_invariant_swa_stats(*, reset: bool = False) -> dict[str, int]:
    """Return observable adapter hits for integration qualification."""
    return read_route_stats(_route_stats, reset=reset)


def _resolve_swa_kernels():
    """Import the external package only on a real attention call."""
    try:
        kernels = import_module("invariant_kernel.kernels.gemma4.swa.triton")
        required = (
            "gemma4_swa_paged_forward",
            "gemma4_swa_paged_forward_vllm",
            "gemma4_swa_workspace_shapes",
            "get_gemma4_swa_route_stats",
        )
        if any(not hasattr(kernels, name) for name in required):
            raise AttributeError("missing Gemma 4 SWA paged entry points")
        return kernels
    except (ImportError, AttributeError) as exc:
        raise RuntimeError(
            "INVARIANT_GEMMA4_SWA requires invariant-kernel with the "
            "Gemma 4 paged SWA entry points"
        ) from exc


def preflight_batch_invariant_swa_backend() -> str:
    """Fail closed unless the installed package exposes the rollout ABI."""
    try:
        _resolve_swa_kernels()
        from .gemma4_swa_fused import gemma4_swa_paged_fused_forward_vllm

        parameters = signature(gemma4_swa_paged_fused_forward_vllm).parameters
        for parameter in (
            "query_start_loc",
            "seq_lens",
            "block_table",
            "max_query_len",
            "max_seq_len",
            "output",
        ):
            if parameter not in parameters:
                raise AttributeError(f"missing SWA paged parameter {parameter}")
    except (ImportError, AttributeError, TypeError) as exc:
        raise RuntimeError(
            "INVARIANT_GEMMA4_SWA package ABI preflight failed; install the "
            "Gemma 4 SWA paged invariant kernel package before engine startup"
        ) from exc
    return _PROVIDER


@dataclass
class BatchInvariantSwaMetadata(TritonAttentionMetadata):
    """Causal-only Triton attention metadata for Gemma 4 SWA."""


class BatchInvariantSwaMetadataBuilder(BatchInvariantTritonMetadataBuilder):
    """Reuse vLLM paged metadata for causal invariant sliding-window attention.

    The paged kernel supports changed-input CUDA Graph replay for ordinary
    one-token decode.  Mixed prefill/decode stays on vLLM's piecewise route.
    """

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> BatchInvariantSwaMetadata:
        # Common metadata is shared with other attention backends. Strip any
        # multimodal prefix ranges so causal SWA never allocates
        # mm_prefix_range_tensor while leaving the shared object intact.
        common_attn_metadata = common_attn_metadata.replace(
            mm_req_doc_ranges=None
        )
        metadata = super().build(
            common_prefix_len, common_attn_metadata, fast_build=fast_build
        )
        return BatchInvariantSwaMetadata(**metadata.__dict__)


class BatchInvariantSwaBackend(BatchInvariantTritonBackend):
    """SWA-only backend for the prepared Gemma 4 26B-A4B checkpoint."""

    @staticmethod
    def get_supported_kernel_block_sizes(*_args, **_kwargs) -> list[int]:
        return [16]

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size == 256

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return True

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        # Upstream vLLM rejects Gemma4ForConditionalGeneration backends with
        # supports_mm_prefix() == False; build() strips mm_req_doc_ranges=None
        # so the backend executes pure causal attention.
        return True

    @staticmethod
    def get_builder_cls() -> type[BatchInvariantSwaMetadataBuilder]:
        return BatchInvariantSwaMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[BatchInvariantSwaImpl]:
        return BatchInvariantSwaImpl


class BatchInvariantSwaImpl(BatchInvariantTritonImpl):
    """Adapt vLLM's Gemma 4 sliding paged cache to the SWA operator."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.validate_decoder_config(
            label="INVARIANT_GEMMA4_SWA",
            expected_heads=(16, 8, 256),
            expected_scale=1.0,
            expected_sliding_window=(1023, 0),
            sliding_window_mismatch_msg=(
                f"sliding window must be causal 1024, found {self.sliding_window}"
            ),
            require_sm100_platform=True,
        )
        # Match vLLM's native attention backends: validate and bind the
        # provider once during engine initialization, not on every layer call.
        _resolve_swa_kernels()
        from .gemma4_swa_fused import gemma4_swa_paged_fused_forward_vllm

        self._paged_forward = gemma4_swa_paged_fused_forward_vllm

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: BatchInvariantSwaMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_actual_tokens = self.check_forward_prologue(
            label="INVARIANT_GEMMA4_SWA",
            query=query,
            attn_metadata=attn_metadata,
            output=output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
            require_bf16_sm100=False,
        )
        if not num_actual_tokens:
            return output

        # The C++ cache writer above owns the preceding slot-mapped write. The
        # public vLLM 0.28 cache packs K/V in its content dimension; the
        # default NHD strides survive these zero-copy views and match the
        # package's paged reader.
        key_cache, value_cache = split_nhd_kv_cache(kv_cache, self.head_size)
        self._paged_forward(
            query[:num_actual_tokens],
            key_cache,
            value_cache,
            query_start_loc=attn_metadata.query_start_loc,
            seq_lens=attn_metadata.seq_lens,
            block_table=attn_metadata.block_table,
            max_query_len=attn_metadata.max_query_len,
            max_seq_len=attn_metadata.max_seq_len,
            scale=self.scale,
            output=output[:num_actual_tokens],
        )
        record_route_hit(_route_stats, "calls")
        return output


__all__ = [
    "BatchInvariantSwaBackend",
    "BatchInvariantSwaImpl",
    "BatchInvariantSwaMetadata",
    "BatchInvariantSwaMetadataBuilder",
    "get_batch_invariant_swa_stats",
    "preflight_batch_invariant_swa_backend",
]
