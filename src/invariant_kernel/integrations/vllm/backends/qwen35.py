# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""vLLM paged-cache frontend for the Qwen3.5 gated attention candidate."""

from __future__ import annotations

from dataclasses import dataclass

import torch

from vllm.v1.attention.backend import (
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.attention.backends.triton_attn import TritonAttentionMetadata

from ....kernels.qwen35.attention import qwen35_attention_workspace_bytes
from ....kernels.qwen35.attention_config import qwen35_attention_region_size
from ._triton_base import (
    BatchInvariantTritonBackend,
    BatchInvariantTritonImpl,
    BatchInvariantTritonMetadataBuilder,
    read_route_stats,
    record_route_hit,
    split_nhd_kv_cache,
)
from .qwen35_fa4 import Qwen35FA4PagedAttention as Qwen35PagedAttention


_route_stats: dict[str, int] = {}


def get_qwen35_attention_stats(*, reset: bool = False) -> dict[str, int]:
    """Return builder/forward route hits for rollout qualification."""

    return read_route_stats(_route_stats, reset=reset)


@dataclass
class Qwen35AttentionMetadata(TritonAttentionMetadata):
    """vLLM cache metadata plus the already-planned native-table FA4 frontend."""

    frontend: Qwen35PagedAttention | None = None


class Qwen35AttentionMetadataBuilder(BatchInvariantTritonMetadataBuilder):
    """Prepare gated attention outside model forward and CUDA Graph replay.

    This follows IsoExec's Qwen3.5 lifecycle: scheduler-owned host truth is
    consumed once between replays, while the captured decode program reads
    fixed-address device buffers only.  All ten softmax layers in the KV group
    share one plan and one wrapper per capture batch size.
    """

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        if self.block_size != 64:
            raise RuntimeError(
                "Qwen3.5 invariant attention requires 64-token KV pages"
            )
        if qwen35_attention_region_size() % self.block_size:
            raise RuntimeError(
                "Qwen3.5 attention region must be divisible by KV page size"
            )

        scheduler = self.vllm_config.scheduler_config
        model = self.vllm_config.model_config
        self.max_num_reqs = int(scheduler.max_num_seqs)
        self.max_num_batched_tokens = int(scheduler.max_num_batched_tokens)
        self.max_pages_per_req = (
            int(model.max_model_len) + self.block_size - 1
        ) // self.block_size
        self.max_num_pages = self.max_num_reqs * self.max_pages_per_req

        # Match vLLM FlashInfer's ownership model: wrappers for every captured
        # batch size share one persistent workspace because graphs replay
        # serially.  Per-wrapper metadata/LSE buffers retain stable addresses.
        # Decode CUDA-graph batches are bounded strictly by scheduler
        # ``max_num_seqs`` (larger ``cudagraph_capture_sizes`` are piecewise
        # prefill token buckets, and ``build()`` rejects ``num_reqs >
        # self.max_num_reqs``), so ``self.max_num_reqs`` is the exact decode
        # upper bound for workspace sizing.
        self.kv_capacity = self.max_pages_per_req * self.block_size
        self.workspace_bytes = qwen35_attention_workspace_bytes(
            batch=self.max_num_reqs,
            kv_capacity=self.kv_capacity,
            device=self.device,
        )
        self.workspace = torch.empty(
            self.workspace_bytes,
            dtype=torch.uint8,
            device=self.device,
        )
        self.dynamic_frontend = Qwen35PagedAttention(
            self.device,
            self.block_size,
            workspace=self.workspace,
            max_num_tokens=self.max_num_batched_tokens,
            kv_capacity=self.kv_capacity,
        )
        self.graph_frontends: dict[int, Qwen35PagedAttention] = {}

    def _get_graph_frontend(self, batch_size: int) -> Qwen35PagedAttention:
        frontend = self.graph_frontends.get(batch_size)
        if frontend is not None:
            return frontend
        frontend = Qwen35PagedAttention(
            self.device, self.block_size, workspace=self.workspace,
            use_cuda_graph=True, max_num_tokens=batch_size,
            kv_capacity=self.kv_capacity,
        )
        self.graph_frontends[batch_size] = frontend
        record_route_hit(_route_stats, "graph_frontends_created")
        return frontend

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> Qwen35AttentionMetadata:
        if common_prefix_len != 0:
            raise RuntimeError(
                "Qwen3.5 invariant attention prefix caching is not admitted"
            )
        if common_attn_metadata.causal is not True:
            raise RuntimeError("Qwen3.5 invariant attention requires causal metadata")

        metadata = super().build(
            common_prefix_len,
            common_attn_metadata,
            fast_build=fast_build,
        )
        num_reqs = int(common_attn_metadata.num_reqs)
        if num_reqs <= 0 or num_reqs > self.max_num_reqs:
            raise RuntimeError(
                f"Qwen3.5 attention request count {num_reqs} is out of bounds"
            )

        seq_lens_cpu = self.resolve_seq_lens_cpu(common_attn_metadata, num_reqs)
        pure_decode = (
            metadata.max_query_len == 1
            and metadata.num_actual_tokens == num_reqs
        )
        frontend = (
            self._get_graph_frontend(num_reqs)
            if self.decode_cudagraph_enabled and pure_decode
            else self.dynamic_frontend
        )
        qsl_dev = getattr(common_attn_metadata, "query_start_loc", None)
        plan_kwargs = {
            "seq_lens_cpu": seq_lens_cpu,
            "seq_lens": common_attn_metadata.seq_lens[:num_reqs],
        }
        if qsl_dev is not None:
            plan_kwargs["qo_indptr_dev"] = qsl_dev[: num_reqs + 1]
        frontend.plan(
            common_attn_metadata.query_start_loc_cpu[: num_reqs + 1],
            common_attn_metadata.block_table_tensor[:num_reqs],
            **plan_kwargs,
        )
        route = "graph_plan_calls" if frontend.use_cuda_graph else "dynamic_plan_calls"
        record_route_hit(_route_stats, route)
        return Qwen35AttentionMetadata(
            **metadata.__dict__,
            frontend=frontend,
        )


class Qwen35AttentionBackend(BatchInvariantTritonBackend):
    """Metadata-compatible custom backend for D256/H16/Hkv2 attention."""

    @staticmethod
    def get_supported_kernel_block_sizes(*_args, **_kwargs) -> list[int | MultipleOf]:
        return [64]

    @classmethod
    def supports_head_size(cls, head_size: int) -> bool:
        return head_size == 256

    @classmethod
    def supports_sliding_window(cls) -> bool:
        return False

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return False

    @staticmethod
    def get_builder_cls() -> type[Qwen35AttentionMetadataBuilder]:
        return Qwen35AttentionMetadataBuilder

    @staticmethod
    def get_impl_cls() -> type["Qwen35AttentionImpl"]:
        return Qwen35AttentionImpl


class Qwen35AttentionImpl(BatchInvariantTritonImpl):
    """Adapt vLLM NHD cache storage to the shared FlashInfer frontend."""

    def __init__(self, *args, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.validate_decoder_config(
            label="Qwen3.5 attention",
            expected_heads=(16, 2, 256),
            expected_scale=256**-0.5,
            expected_sliding_window=(-1, -1),
            sliding_window_mismatch_msg="sliding window is unsupported",
        )

    def forward(
        self,
        layer: torch.nn.Module,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        attn_metadata: Qwen35AttentionMetadata,
        output: torch.Tensor,
        output_scale: torch.Tensor | None = None,
        output_block_scale: torch.Tensor | None = None,
    ) -> torch.Tensor:
        num_tokens = self.check_forward_prologue(
            label="Qwen3.5 attention",
            query=query,
            attn_metadata=attn_metadata,
            output=output,
            output_scale=output_scale,
            output_block_scale=output_block_scale,
            required_metadata_attr=(
                "frontend",
                "Qwen3.5 attention metadata was not planned before model forward",
            ),
        )
        if not num_tokens:
            return output
        gate = getattr(layer, "_qwen35_gate", None)
        if gate is None or gate.shape != query.shape:
            raise RuntimeError("Qwen3.5 attention layer did not publish its fused gate")

        key_cache, value_cache = split_nhd_kv_cache(kv_cache, self.head_size)
        attn_metadata.frontend.run(
            query[:num_tokens],
            key_cache,
            value_cache,
            gate[:num_tokens],
            output=output[:num_tokens],
            return_lse=False,
        )
        record_route_hit(_route_stats, "forward_capture_or_eager_calls")
        return output


__all__ = [
    "Qwen35AttentionBackend",
    "Qwen35AttentionImpl",
    "Qwen35AttentionMetadata",
    "Qwen35AttentionMetadataBuilder",
    "get_qwen35_attention_stats",
]
