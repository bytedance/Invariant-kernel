# Copyright contributors to the vLLM project
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-20.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at https://www.apache.org/licenses/LICENSE-2.0.
#
# This modified file is released under the same license.

# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Shared vLLM Triton-metadata backend base classes for SM100 invariant attention."""

from __future__ import annotations

from typing import Any, ClassVar

import torch

from invariant_kernel.kernels.common.arch import is_sm100
from vllm._custom_ops import reshape_and_cache_flash
from vllm.config.cache import CacheDType
from vllm.platforms.interface import DeviceCapability
from vllm.utils.gpu_sync_debug import gpu_sync_allowed
from vllm.v1.attention.backend import (
    AttentionCGSupport,
    AttentionType,
    CommonAttentionMetadata,
)
from vllm.v1.attention.backends.triton_attn import (
    TritonAttentionBackend,
    TritonAttentionImpl,
    TritonAttentionMetadataBuilder,
)
from vllm.v1.kv_cache_interface import KVCacheLayout


def read_route_stats(
    route_stats: dict[str, int],
    *,
    reset: bool = False,
) -> dict[str, int]:
    """Return a snapshot of backend route hits, optionally clearing counters."""
    stats = dict(route_stats)
    if reset:
        route_stats.clear()
    return stats


def record_route_hit(route_stats: dict[str, int], key: str) -> None:
    """Increment one observable route counter."""
    route_stats[key] = route_stats.get(key, 0) + 1


def split_nhd_kv_cache(
    kv_cache: torch.Tensor,
    head_size: int,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Expose vLLM 0.28 packed NHD KV storage as zero-copy ``[block, slot, head, dim]`` views."""
    return kv_cache.transpose(1, 2).split(head_size, dim=-1)


class BatchInvariantTritonMetadataBuilder(TritonAttentionMetadataBuilder):
    """Shared CUDA-graph and draft-update contract for invariant Triton-metadata builders."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = (
        AttentionCGSupport.UNIFORM_SINGLE_TOKEN_DECODE
    )
    # Inherited draft-update hooks do not know about custom package-owned fields.
    # Fail closed instead of replaying stale custom metadata.
    supports_draft_decode_metadata_update = False

    @classmethod
    def get_cudagraph_support(cls, vllm_config, kv_cache_spec):
        return cls._cudagraph_support

    def resolve_seq_lens_cpu(
        self,
        common_attn_metadata: CommonAttentionMetadata,
        num_reqs: int,
    ) -> torch.Tensor:
        """Resolve per-request CPU int32 KV lengths without GPU->CPU sync in steady state.

        vLLM 0.32 removed ``CommonAttentionMetadata.seq_lens_cpu`` in favor of
        ``seq_lens_cpu_upper_bound``, which is exact outside speculative
        decoding (both for live steps and CUDA Graph capture).
        """
        seq_lens_cpu = None
        if getattr(self.vllm_config, "speculative_config", None) is None:
            seq_lens_cpu = getattr(
                common_attn_metadata, "seq_lens_cpu_upper_bound", None
            )
        if seq_lens_cpu is None:
            seq_lens_cpu = getattr(common_attn_metadata, "_seq_lens_cpu", None)
        if seq_lens_cpu is None:
            seq_lens_cpu = getattr(common_attn_metadata, "seq_lens_cpu", None)
        if seq_lens_cpu is None:
            # Fallback outside model forward/capture when no CPU mirror exists
            # (or under speculative decoding where seq_lens_cpu_upper_bound is optimistic).
            with gpu_sync_allowed():
                seq_lens_cpu = common_attn_metadata.seq_lens[:num_reqs].cpu()
        return seq_lens_cpu[:num_reqs].to(device="cpu", dtype=torch.int32)


class BatchInvariantTritonBackend(TritonAttentionBackend):
    """Shared SM100 BF16 NHD decoder backend declarations for invariant attention."""

    supported_dtypes: ClassVar[list[torch.dtype]] = [torch.bfloat16]
    supported_kv_cache_dtypes: ClassVar[list[CacheDType]] = ["auto", "bfloat16"]

    @staticmethod
    def get_name() -> str:
        # Public vLLM accepts third-party classes through the existing CUSTOM
        # enum member; the Attention layer retains the concrete class separately.
        return "CUSTOM"

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBNHC,)

    @classmethod
    def supports_sink(cls) -> bool:
        return False

    @classmethod
    def supports_alibi_sqrt(cls) -> bool:
        return False

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supports_kv_connector(cls) -> bool:
        return False

    @classmethod
    def supports_attn_type(cls, attn_type: str) -> bool:
        return attn_type == AttentionType.DECODER

    @classmethod
    def supports_compute_capability(cls, capability: DeviceCapability) -> bool:
        return capability.to_int() in (100, 103)

    @staticmethod
    def use_cascade_attention(*args, **kwargs) -> bool:
        return False


class BatchInvariantTritonImpl(TritonAttentionImpl):
    """Shared NHD KV-cache update, config validation, and forward guards for SM100 backends."""

    def validate_decoder_config(
        self,
        *,
        label: str,
        expected_heads: tuple[int, int, int],
        expected_scale: float,
        expected_sliding_window: tuple[int, int] = (-1, -1),
        sliding_window_mismatch_msg: str | None = None,
        require_sm100_platform: bool = False,
    ) -> None:
        mismatches = []
        hq, hkv, d = expected_heads
        if (self.num_heads, self.num_kv_heads, self.head_size) != expected_heads:
            mismatches.append(
                f"Hq/Hkv/D must be {hq}/{hkv}/{d}, found "
                f"{self.num_heads}/{self.num_kv_heads}/{self.head_size}"
            )
        if self.scale != expected_scale:
            mismatches.append(
                f"attention scale must be {expected_scale}, found {self.scale}"
            )
        if self.sliding_window != expected_sliding_window:
            mismatches.append(
                sliding_window_mismatch_msg
                or f"sliding window must be {expected_sliding_window}, found {self.sliding_window}"
            )
        if self.kv_cache_dtype not in ("auto", "bfloat16"):
            mismatches.append(
                f"KV cache dtype must be auto/bfloat16, found {self.kv_cache_dtype}"
            )
        if self.logits_soft_cap != 0:
            mismatches.append("attention logits soft-cap is not supported")
        if self.alibi_slopes is not None or self.sinks is not None:
            mismatches.append("ALiBi and attention sinks are not supported")
        if self.attn_type != AttentionType.DECODER:
            mismatches.append("only decoder self-attention is supported")
        if require_sm100_platform:
            from vllm.platforms import current_platform

            capability = current_platform.get_device_capability()
            if capability is None or capability.to_int() not in (100, 103):
                mismatches.append("execution device must be Blackwell SM100/SM103 (B200/GB300)")
        if mismatches:
            raise RuntimeError(
                f"Unsupported {label} configuration:\n- " + "\n- ".join(mismatches)
            )

    def check_forward_prologue(
        self,
        *,
        label: str,
        query: torch.Tensor,
        attn_metadata: Any,
        output: torch.Tensor,
        output_scale: torch.Tensor | None,
        output_block_scale: torch.Tensor | None,
        require_bf16_sm100: bool = True,
        required_metadata_attr: tuple[str, str] | None = None,
    ) -> int | None:
        """Validate common forward preconditions; return active token count (0/None -> early return)."""
        if output_scale is not None or output_block_scale is not None:
            raise NotImplementedError(f"{label} has no fused output quantization")
        if attn_metadata is None:
            output.fill_(0)
            return None
        if getattr(attn_metadata, "use_cascade", False):
            raise RuntimeError(f"{label} does not support cascade attention")
        num_actual_tokens = int(attn_metadata.num_actual_tokens)
        if num_actual_tokens == 0:
            return 0
        if required_metadata_attr is not None:
            attr_name, error_message = required_metadata_attr
            if getattr(attn_metadata, attr_name, None) is None:
                raise RuntimeError(error_message)
        if require_bf16_sm100:
            if query.dtype is not torch.bfloat16:
                raise RuntimeError(f"{label} requires BF16 query tensors")
            if not query.is_cuda or not is_sm100(query.device):
                raise RuntimeError(f"{label} supports only B200/SM100")
        return num_actual_tokens

    def do_kv_cache_update(
        self,
        layer: torch.nn.Module,
        key: torch.Tensor,
        value: torch.Tensor,
        kv_cache: torch.Tensor,
        slot_mapping: torch.Tensor,
    ) -> None:
        if self.attn_type in (AttentionType.ENCODER_ONLY, AttentionType.ENCODER):
            return

        key_cache, value_cache = split_nhd_kv_cache(kv_cache, self.head_size)
        reshape_and_cache_flash(
            key,
            value,
            key_cache,
            value_cache,
            slot_mapping,
            self.kv_cache_dtype,
            layer._k_scale,
            layer._v_scale,
        )


__all__ = [
    "BatchInvariantTritonBackend",
    "BatchInvariantTritonImpl",
    "BatchInvariantTritonMetadataBuilder",
    "read_route_stats",
    "record_route_hit",
    "split_nhd_kv_cache",
]
