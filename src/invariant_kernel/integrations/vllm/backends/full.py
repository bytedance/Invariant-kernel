# Copyright contributors to the vLLM project
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-26.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at https://www.apache.org/licenses/LICENSE-2.0.
#
# This modified file is released under the same license.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Gemma 4 Full invariant attention backed by this package's kernels."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.v1.attention.backend import (
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

from ....kernels.gemma4.attention_config import GEMMA4_FULL_ATTENTION_REGION_SIZE
from .gemma4_fa4 import Gemma4FA4PagedAttention
from ._triton_base import (
    BatchInvariantTritonBackend,
    BatchInvariantTritonImpl,
    BatchInvariantTritonMetadataBuilder,
    read_route_stats,
    record_route_hit,
    split_nhd_kv_cache,
)

_route_stats: dict[str, int] = {}


def get_batch_invariant_attention_stats(*, reset: bool = False) -> dict[str, int]:
    """Return observable backend route hits for integration qualification."""
    return read_route_stats(_route_stats, reset=reset)


def preflight_batch_invariant_global_paged_backend() -> str:
    """Verify the default FA4 helper payload before engine startup."""
    from ....kernels.common.fa4.source_contract import verify_fa4_source

    verify_fa4_source()
    return f"invariant_kernel.gemma4.fa4_r{GEMMA4_FULL_ATTENTION_REGION_SIZE}_paged"


@dataclass
class BatchInvariantAttentionMetadata(TritonAttentionMetadata):
    """Triton metadata plus the builder-owned planned FA4 frontend."""

    fa4_frontend: object | None = None


class BatchInvariantAttentionMetadataBuilder(BatchInvariantTritonMetadataBuilder):
    """Reuse vLLM's paged-cache metadata for causal invariant Full attention.

    The paged kernel and its metadata buffers support changed-input CUDA Graph
    replay for ordinary one-token decode.  Mixed prefill/decode stays on
    vLLM's piecewise route.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        from .gemma4_fa4 import Gemma4FA4PagedAttention
        from .gemma4_fa4_workspace import plan_gemma4_fa4_workspace

        self.fa4_workspace_spec = plan_gemma4_fa4_workspace(
            max_num_seqs=self.vllm_config.scheduler_config.max_num_seqs,
            max_model_len=self.vllm_config.model_config.max_model_len,
            page_size=self.block_size,
            region_size=GEMMA4_FULL_ATTENTION_REGION_SIZE,
            cudagraph_capture_sizes=self.vllm_config.compilation_config.cudagraph_capture_sizes,
            num_query_heads=self.num_heads_q,
            tensor_parallel_size=self.vllm_config.parallel_config.tensor_parallel_size,
        )
        # Allocate once for the native scheduler bound. Captured buckets and
        # dynamic plans retain this same arena for the builder's lifetime.
        self.fa4_workspace = torch.empty(
            self.fa4_workspace_spec.bytes, device=self.device, dtype=torch.uint8
        )
        self.fa4_dynamic = Gemma4FA4PagedAttention(self.device, self.fa4_workspace)
        self.fa4_graph = {}

    def build_for_cudagraph_capture(
        self, common_attn_metadata: CommonAttentionMetadata
    ) -> BatchInvariantAttentionMetadata:
        metadata = super().build_for_cudagraph_capture(common_attn_metadata)
        if metadata.fa4_frontend is not None:
            num_reqs = int(common_attn_metadata.num_reqs)
            metadata.fa4_frontend.usedk.copy_(metadata.seq_lens[:num_reqs])
        return metadata

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> BatchInvariantAttentionMetadata:
        # Common metadata is shared with other attention backends. Strip any
        # multimodal prefix ranges so causal Full attention never allocates
        # mm_prefix_range_tensor while leaving the shared object intact.
        common_attn_metadata = common_attn_metadata.replace(
            mm_req_doc_ranges=None
        )
        metadata = super().build(
            common_prefix_len, common_attn_metadata, fast_build=fast_build
        )
        num_reqs = int(common_attn_metadata.num_reqs)
        starts = common_attn_metadata.query_start_loc_cpu[: num_reqs + 1].tolist()
        lengths = self.resolve_seq_lens_cpu(common_attn_metadata, num_reqs).tolist()
        batch = len(lengths)
        block_table = metadata.block_table[:num_reqs]
        seq_lens = metadata.seq_lens[:num_reqs]
        query_start_loc = metadata.query_start_loc[: num_reqs + 1]
        if metadata.max_query_len == 1:
            fa4_frontend = self.fa4_graph.get(batch)
            if fa4_frontend is None:
                # One capacity per capture bucket; row lengths remain live
                # integer metadata. Every bucket shares the builder scratch.
                cap = min(
                    self.vllm_config.model_config.max_model_len,
                    block_table.shape[1] * self.block_size,
                )
                fa4_frontend = Gemma4FA4PagedAttention(
                    self.device, self.fa4_workspace, graph_capacity=cap
                )
                self.fa4_graph[batch] = fa4_frontend
        else:
            fa4_frontend = self.fa4_dynamic
        fa4_frontend.plan(
            starts,
            lengths,
            block_table,
            self.block_size,
            lengths_device=seq_lens,
            query_starts_device=query_start_loc,
        )
        return BatchInvariantAttentionMetadata(
            **metadata.__dict__,
            fa4_frontend=fa4_frontend,
        )


class BatchInvariantAttentionBackend(BatchInvariantTritonBackend):
    """Full-attention-only backend for Gemma 4 26B-A4B on B200."""

    @staticmethod
    def get_supported_kernel_block_sizes(*_args, **_kwargs) -> list[int | MultipleOf]:
        return [32, 64, 128]

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size == 512

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        # Upstream vLLM rejects Gemma4ForConditionalGeneration backends with
        # supports_mm_prefix() == False; build() strips mm_req_doc_ranges=None
        # so the backend executes pure causal attention.
        return True

    @staticmethod
    def get_builder_cls() -> type[BatchInvariantAttentionMetadataBuilder]:
        return BatchInvariantAttentionMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type[BatchInvariantAttentionImpl]:
        return BatchInvariantAttentionImpl


class BatchInvariantAttentionImpl(BatchInvariantTritonImpl):
    """Adapt vLLM's paged Full cache to the external invariant operator."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.validate_decoder_config(
            label="INVARIANT_GEMMA4_FULL",
            expected_heads=(16, 2, 512),
            expected_scale=1.0,
            expected_sliding_window=(-1, -1),
            sliding_window_mismatch_msg="sliding-window layers require a separate backend",
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: BatchInvariantAttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_actual_tokens = self.check_forward_prologue(
            label="INVARIANT_GEMMA4_FULL",
            query=query,
            attn_metadata=attn_metadata,
            output=output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
            required_metadata_attr=(
                "fa4_frontend",
                "Gemma FA4 requires builder-owned planned metadata",
            ),
        )
        if not num_actual_tokens:
            return output

        # FA4 reads the native paged cache for both prefill and decode.
        key_cache, value_cache = split_nhd_kv_cache(kv_cache, self.head_size)
        attn_metadata.fa4_frontend.run(
            query[:num_actual_tokens],
            key_cache,
            value_cache,
            output=output[:num_actual_tokens],
        )
        route = 'fa4_decode_calls' if attn_metadata.max_query_len == 1 else 'fa4_prefill_calls'
        record_route_hit(_route_stats, route)
        record_route_hit(_route_stats, f"r{GEMMA4_FULL_ATTENTION_REGION_SIZE}_{route}")
        return output


__all__ = [
    "BatchInvariantAttentionBackend",
    "BatchInvariantAttentionImpl",
    "BatchInvariantAttentionMetadata",
    "BatchInvariantAttentionMetadataBuilder",
    "get_batch_invariant_attention_stats",
    "preflight_batch_invariant_global_paged_backend",
]
