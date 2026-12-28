# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DeepSeek-V4.1 batch-invariant 0-ULP CSA2 Sparse MQA Attention, Paged Caches & Custom Ops.

Implements stateless, zero-host-sync, CUDA-Graph-safe vLLM 0.35 attention
backends, paged KV caches, dual interleaved RoPE, Softmax-Gated KV Compressor,
Two-Level Lightning Indexer, CSA2 Sparse MQA, and Grouped ``wo_a``:

* **Four Engine-Managed Paged Caches** (all ``AttentionCGSupport.ALWAYS``):
  1. :class:`DeepseekV41InvariantSWACache` (all 40 layers): BF16 paged
     sliding-window cache ``[num_blocks, block_size, 512]`` via
     ``SlidingWindowManager``.
  2. :class:`DeepseekV41InvariantCompressedKVCache` (``kv_source_layer_ids = (2,8,14,20)``):
     BF16 paged compressed KV cache ``[num_blocks, block_size // ratio, 512]``
     via ``FullAttentionManager`` with ``tokens_per_state=compress_ratio``.
  3. :class:`DeepseekV41InvariantIndexerKCache` (``kv_source_layer_ids = (2,8,14,20)``):
     BF16 paged indexer K cache ``[num_blocks, block_size // ratio, 128]``
     via ``FullAttentionManager`` with ``tokens_per_state=compress_ratio``.
  4. :class:`DeepseekV41InvariantCompressorStateCache` (``ratio=2`` sources ``(2,8,14)``):
     FP32 per-request circular state ``[num_blocks, 4, 512]`` via
     ``CircularBufferManager``, exposing zero-copy ``kv_state = [:, 0:2, :]``
     and ``score_state = [:, 2:4, :]`` for ``dsv41_compressor_decode_step`` and
     ``dsv41_compressor_chunked_prefill_step``.
* **Exact Dual Interleaved RoPE + Inverse RoPE**:
  Base ``10000`` for SWA-only layers (``compress_ratio == 0``), YaRN ``160000``
  (``original_seq_len=65536, factor=16, beta_fast=32, beta_slow=1``) for
  compressed layers, group-start position ``pos - (ratio - 1)`` for compressed
  KV and indexer K, and inverse RoPE on attention output ``o[..., -64:]`` before
  grouped ``wo_a``.
* **Opaque Splitting Op** ``vllm::deepseek_v41_invariant_attention`` protecting
  all paged cache mutations, compressor, indexer, and CSA2 Sparse MQA under
  ``VLLM_COMPILE (mode=3)`` + ``FULL_AND_PIECEWISE`` CUDA Graphs.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any, ClassVar

import torch
import torch.nn.functional as F
from torch import nn

from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImplBase,
    AttentionMetadata,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.core.single_type_kv_cache_manager import (
    CircularBufferManager,
    FullAttentionManager,
    SlidingWindowManager,
)
from vllm.v1.kv_cache_interface import (
    AttentionSpec,
    KVCacheLayerConfig,
    KVCacheLayout,
    KVCacheSpec,
    MLAAttentionSpec,
    get_kv_quant_mode,
)

from invariant_kernel.kernels.deepseek_v41.compressor import (
    dsv41_build_compressed_slot_mapping,
)
from invariant_kernel.kernels.deepseek_v41.sparse_mqa import (
    dsv41_build_window_topk_idxs,
    dsv41_grouped_wo_a_bf16,
    dsv41_grouped_wo_a_fp8_forward,
    dsv41_mqa_write_kv_cache,
    dsv41_sparse_mqa_forward_paged,
    dsv41_sparse_mqa_forward_paged_dual,
)
from invariant_kernel.kernels.deepseek_v41.spec import DeepseekV41ModelSpec

from ..fp8_weights import (
    alloc_fp8_weight_buffers,
    copy_fp8_slice,
    init_dummy_fp8_buffers,
    move_fp8_buffers,
    quantize_for_fp8_dst,
    register_discardable_weight_attrs,
)
from ..symm_p2p import (
    model_fp32_all_reduce_symm,
    model_tp_all_reduce_symm,
)
from .config import DEEPSEEK_V41_ATTN_SPLITTING_OP
from .moe import (
    DeepseekV41InvariantLinear,
    bf16_linear_f32out,
    bf16_linear_fixed,
    deepseek_v41_invariant_rms_norm,
    dequantize_fp8_32x32_to_bf16,
    dsv41_rms_norm_bf16,
)

_PAD_SLOT_ID: int = -1


def deepseek_v41_fp32_all_reduce_symm(tensor: torch.Tensor, tp_size: int) -> torch.Tensor:
    """Run canonical FP32 binary-tree AllReduce for indexer 8-leaf score reduction."""
    try:
        from invariant_kernel.kernels.deepseek_v41.indexer import (
            dsv41_fp32_p2p_allreduce,
        )
    except (ImportError, ModuleNotFoundError):
        dsv41_fp32_p2p_allreduce = None
    return model_fp32_all_reduce_symm(
        tensor,
        tp_size,
        p2p_fn=dsv41_fp32_p2p_allreduce,
        model_label="DeepSeek-V4.1",
    )


def _use_custom_op(tensor: torch.Tensor) -> bool:
    return bool(tensor.is_cuda or tensor.is_meta or torch.compiler.is_compiling())


# ---------------------------------------------------------------------------
# Exact Dual Interleaved RoPE (CPU-FP32 table, forward & inverse)
# ---------------------------------------------------------------------------


def precompute_dsv41_rope_cos_sin(
    *,
    rope_dim: int,
    max_seq_len: int,
    rope_theta: float,
    original_seq_len: int = 0,
    factor: float = 16.0,
    beta_fast: float = 32.0,
    beta_slow: float = 1.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build exact CPU-FP32 ``(cos, sin)`` ``[max_seq_len, rope_dim // 2]`` tables.

    Delegates directly to Stage-1 SSOT :func:`dsv41_build_rope_cos_sin_cache` so
    YaRN scaling applies unconditionally whenever ``original_seq_len > 0``
    (matching the official DeepSeek-V4.1 reference ``precompute_freqs_cis`` and
    Stage-2B even when ``max_seq_len <= original_seq_len``) and constructs
    strictly on CPU.
    """
    from invariant_kernel.kernels.deepseek_v41.router_rope import (
        dsv41_build_rope_cos_sin_cache,
    )

    dim = int(rope_dim)
    half = dim // 2
    orig_len = int(original_seq_len)
    with torch.device("cpu"):
        cache = dsv41_build_rope_cos_sin_cache(
            max_position_embeddings=int(max_seq_len),
            rotary_dim=dim,
            rope_theta=float(rope_theta),
            original_max_position_embeddings=orig_len,
            factor=float(factor) if orig_len > 0 else 1.0,
            beta_fast=float(beta_fast),
            beta_slow=float(beta_slow),
            device="cpu",
            dtype=torch.float32,
        )
    return cache[:, :half].contiguous(), cache[:, half:].contiguous()


def apply_dsv41_interleaved_rope(
    x: torch.Tensor,
    positions: torch.Tensor,
    cos_cache: torch.Tensor,
    sin_cache: torch.Tensor,
    *,
    rope_dim: int = 64,
    inverse: bool = False,
    cos_sin_cache: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply interleaved complex-pair RoPE to trailing ``rope_dim`` dims of ``x``."""
    if x.shape[0] == 0:
        return x
    if x.is_cuda:
        try:
            from invariant_kernel.kernels.deepseek_v41.router_rope import (
                dsv41_apply_trailing_rope,
            )

            packed = (
                cos_sin_cache
                if cos_sin_cache is not None
                else torch.cat((cos_cache, sin_cache), dim=-1)
            )
            return dsv41_apply_trailing_rope(
                x,
                positions,
                packed,
                inverse=bool(inverse),
                inplace=False,
            )
        except (ImportError, ModuleNotFoundError):
            pass

    pos_i64 = positions.reshape(-1).to(device=cos_cache.device, dtype=torch.int64)
    pos_clamped = pos_i64.clamp(min=0, max=int(cos_cache.shape[0]) - 1)
    c = cos_cache.index_select(0, pos_clamped)
    s = sin_cache.index_select(0, pos_clamped)
    if inverse:
        s = -s

    out = x.clone()
    tail = out[..., -int(rope_dim) :].to(torch.float32)
    pairs = tail.unflatten(-1, (-1, 2))
    x0, x1 = pairs[..., 0], pairs[..., 1]
    if x.ndim == 3:
        c_view = c.unsqueeze(1)
        s_view = s.unsqueeze(1)
    else:
        c_view = c
        s_view = s
    y0 = x0 * c_view - x1 * s_view
    y1 = x0 * s_view + x1 * c_view
    out[..., -int(rope_dim) :] = torch.stack((y0, y1), dim=-1).flatten(-2).to(x.dtype)
    return out


# ---------------------------------------------------------------------------
# Shared Step State (cross-layer topk_indices & candidate_blocks buffers)
# ---------------------------------------------------------------------------


class DeepseekV41AttentionSharedState:
    """Fixed-address cross-layer scratch holding ``topk_indices`` and ``candidate_blocks``.

    Owned by :class:`DeepseekV41InvariantModel` and shared across all 40
    attention layers so index-source layers publish ``topk_indices`` (and L20
    publishes ``candidate_blocks``) into fixed CUDA-Graph-safe addresses.
    """

    def __init__(
        self,
        *,
        max_num_tokens: int,
        index_topk: int,
        candidate_topk_blocks: int,
        device: torch.device | str | None = None,
    ) -> None:
        self.index_topk = int(index_topk)
        self.candidate_topk_blocks = int(candidate_topk_blocks)
        self.max_num_tokens = max(1, int(max_num_tokens))
        self.topk_indices: torch.Tensor | None = None
        self.candidate_blocks: torch.Tensor | None = None
        if device is not None:
            self.ensure_allocated(self.max_num_tokens, torch.device(device))

    def ensure_allocated(
        self, num_tokens: int, device: torch.device
    ) -> tuple[torch.Tensor, torch.Tensor]:
        need = max(int(num_tokens), self.max_num_tokens)
        if (
            self.topk_indices is None
            or self.topk_indices.device != device
            or int(self.topk_indices.shape[0]) < need
        ):
            self.max_num_tokens = need
            with torch.inference_mode(False), torch.no_grad():
                self.topk_indices = torch.full(
                    (need, self.index_topk), -1, dtype=torch.int32, device=device
                )
                self.candidate_blocks = torch.full(
                    (need, self.candidate_topk_blocks), -1, dtype=torch.int32, device=device
                )
        assert self.candidate_blocks is not None
        return self.topk_indices[:num_tokens], self.candidate_blocks[:num_tokens]

    def clear(self) -> None:
        self.topk_indices = None
        self.candidate_blocks = None


# ---------------------------------------------------------------------------
# Paged Metadata & Backends (FULL + PIECEWISE CUDA Graph safe, zero host sync)
# ---------------------------------------------------------------------------


@dataclass
class DeepseekV41InvariantAttentionMetadata(AttentionMetadata):
    """View-only per-step metadata for SWA, Compressed KV, Indexer K, and Compressor State."""

    num_actual_tokens: int
    num_reqs: int
    max_query_len: int
    max_seq_len: int
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    slot_mapping: torch.Tensor


class DeepseekV41InvariantMetadataBuilder(
    AttentionMetadataBuilder[DeepseekV41InvariantAttentionMetadata]
):
    """Stateless, zero-host-sync metadata builder supporting FULL & PIECEWISE CG."""

    _cudagraph_support: ClassVar[AttentionCGSupport] = AttentionCGSupport.ALWAYS

    def __init__(
        self,
        kv_cache_spec: KVCacheSpec,
        layer_names: list[str],
        vllm_config: VllmConfig,
        device: torch.device,
    ) -> None:
        super().__init__(kv_cache_spec, layer_names, vllm_config, device)

    def build(
        self,
        common_prefix_len: int,
        common_attn_metadata: CommonAttentionMetadata,
        fast_build: bool = False,
    ) -> DeepseekV41InvariantAttentionMetadata:
        del common_prefix_len, fast_build
        num_reqs = int(common_attn_metadata.num_reqs)
        return DeepseekV41InvariantAttentionMetadata(
            num_actual_tokens=int(common_attn_metadata.num_actual_tokens),
            num_reqs=num_reqs,
            max_query_len=int(common_attn_metadata.max_query_len),
            max_seq_len=int(common_attn_metadata.max_seq_len),
            block_table=common_attn_metadata.block_table_tensor[:num_reqs],
            seq_lens=common_attn_metadata.seq_lens[:num_reqs],
            query_start_loc=common_attn_metadata.query_start_loc[: num_reqs + 1],
            slot_mapping=common_attn_metadata.slot_mapping,
        )


class _DeepseekV41InvariantAttentionImpl(AttentionImplBase):
    """No-op backend impl placeholder; execution runs via opaque splitting op."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError(
            "DeepSeek-V4.1 invariant attention executes via "
            f"{DEEPSEEK_V41_ATTN_SPLITTING_OP}."
        )


class _DeepseekV41BasePagedBackend(AttentionBackend):
    supported_dtypes = [torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "bfloat16"]
    forward_includes_kv_cache_update = True

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        del kv_cache_spec
        return [MultipleOf(16)]

    @classmethod
    def supported_kv_cache_layouts(cls) -> tuple[KVCacheLayout, ...]:
        return (KVCacheLayout.LBHNC, KVCacheLayout.LBNHC)

    @classmethod
    def is_mla(cls) -> bool:
        return True

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type[AttentionImplBase]:
        return _DeepseekV41InvariantAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[DeepseekV41InvariantMetadataBuilder]:
        return DeepseekV41InvariantMetadataBuilder


class DeepseekV41InvariantSWABackend(_DeepseekV41BasePagedBackend):
    @staticmethod
    def get_name() -> str:
        return "DEEPSEEK_V41_INVARIANT_SWA"

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512]


class DeepseekV41InvariantCompressedKVBackend(_DeepseekV41BasePagedBackend):
    @staticmethod
    def get_name() -> str:
        return "DEEPSEEK_V41_INVARIANT_COMPRESSED_KV"

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512]

    @classmethod
    def is_sparse(cls) -> bool:
        return True


class DeepseekV41InvariantIndexerKBackend(_DeepseekV41BasePagedBackend):
    @staticmethod
    def get_name() -> str:
        return "DEEPSEEK_V41_INVARIANT_INDEXER_K"

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [128]


class DeepseekV41InvariantCompressorStateBackend(AttentionBackend):
    supported_dtypes = [torch.float32, torch.bfloat16]
    supported_kv_cache_dtypes = ["auto", "bfloat16"]
    forward_includes_kv_cache_update = True

    @staticmethod
    def get_name() -> str:
        return "DEEPSEEK_V41_INVARIANT_COMPRESSOR_STATE"

    @staticmethod
    def get_supported_kernel_block_sizes(
        kv_cache_spec: KVCacheSpec | None = None,
    ) -> list[int | MultipleOf]:
        del kv_cache_spec
        return [MultipleOf(1)]

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [512, 1024]

    @classmethod
    def supports_batch_invariance(cls) -> bool:
        return True

    @classmethod
    def supports_mm_prefix(cls) -> bool:
        return True

    @staticmethod
    def get_impl_cls() -> type[AttentionImplBase]:
        return _DeepseekV41InvariantAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[DeepseekV41InvariantMetadataBuilder]:
        return DeepseekV41InvariantMetadataBuilder


def _normalize_3d_cache(
    kv_cache: torch.Tensor,
    head_size: int,
    *,
    expected_dtype: torch.dtype,
    label: str,
) -> torch.Tensor:
    view = kv_cache
    if view.ndim == 4:
        if int(view.shape[1]) == 1:
            view = view.squeeze(1)
        elif int(view.shape[2]) == 1:
            view = view.squeeze(2)
    if view.ndim != 3 or int(view.shape[2]) != int(head_size):
        raise RuntimeError(
            f"{label}: expected [num_blocks, block_size, {head_size}], "
            f"got {tuple(kv_cache.shape)} (normalized {tuple(view.shape)})"
        )
    if view.dtype is not expected_dtype:
        raise RuntimeError(
            f"{label}: expected dtype {expected_dtype}, got {view.dtype}"
        )
    return view


# ---------------------------------------------------------------------------
# Engine-Managed Cache Modules (registered in static_forward_context)
# ---------------------------------------------------------------------------


class DeepseekV41InvariantSWACache(nn.Module, AttentionLayerBase):
    """Per-layer BF16 paged sliding-window cache (all 40 layers, ``W=128``)."""

    def __init__(
        self,
        *,
        head_dim: int,
        window_size: int,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.window_size = int(window_size)
        self.block_size = int(vllm_config.cache_config.block_size)
        self.prefix = prefix
        self.layer_name = prefix
        self.encoded_layer_name = _encode_layer_name(prefix)
        self.kv_cache = torch.tensor([])
        self.impl = _DeepseekV41InvariantAttentionImpl()
        self.num_heads = 1

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate DeepSeek-V4.1 SWA cache name: {prefix}")
        static_ctx[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = _normalize_3d_cache(
            kv_cache, self.head_dim, expected_dtype=torch.bfloat16, label="SWA cache"
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return DeepseekV41InvariantSWABackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        del vllm_config
        spec = MLAAttentionSpec(
            block_size=self.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=torch.bfloat16,
            cache_dtype_str="bfloat16",
            alignment=512,
            model_version="deepseek_v4",
            kv_quant_mode=get_kv_quant_mode("bfloat16"),
        )
        return SlidingWindowManager.layer_config(
            spec, sliding_window=self.window_size, bounded_replay=False
        )

    def forward(self) -> None:
        return None


class DeepseekV41InvariantCompressedKVCache(nn.Module, AttentionLayerBase):
    """BF16 paged compressed KV cache on ``kv_source_layer_ids = (2,8,14,20)``."""

    def __init__(
        self,
        *,
        head_dim: int,
        compress_ratio: int,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.compress_ratio = int(compress_ratio)
        self.block_size = int(vllm_config.cache_config.block_size)
        self.prefix = prefix
        self.layer_name = prefix
        self.encoded_layer_name = _encode_layer_name(prefix)
        self.kv_cache = torch.tensor([])
        self.impl = _DeepseekV41InvariantAttentionImpl()
        self.num_heads = 1

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate DeepSeek-V4.1 compressed KV cache name: {prefix}")
        static_ctx[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = _normalize_3d_cache(
            kv_cache,
            self.head_dim,
            expected_dtype=torch.bfloat16,
            label="Compressed KV cache",
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return DeepseekV41InvariantCompressedKVBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        del vllm_config
        spec = MLAAttentionSpec(
            block_size=self.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=torch.bfloat16,
            tokens_per_state=self.compress_ratio,
            cache_dtype_str="bfloat16",
            alignment=512,
            model_version="deepseek_v4",
            kv_quant_mode=get_kv_quant_mode("bfloat16"),
        )
        return FullAttentionManager.layer_config(spec)

    def forward(self) -> None:
        return None


class DeepseekV41InvariantIndexerKCache(nn.Module, AttentionLayerBase):
    """BF16 paged indexer K cache on ``kv_source_layer_ids = (2,8,14,20)``."""

    def __init__(
        self,
        *,
        index_head_dim: int,
        compress_ratio: int,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_dim = int(index_head_dim)
        self.compress_ratio = int(compress_ratio)
        self.block_size = int(vllm_config.cache_config.block_size)
        self.prefix = prefix
        self.layer_name = prefix
        self.encoded_layer_name = _encode_layer_name(prefix)
        self.kv_cache = torch.tensor([])
        self.impl = _DeepseekV41InvariantAttentionImpl()
        self.num_heads = 1

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate DeepSeek-V4.1 indexer K cache name: {prefix}")
        static_ctx[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = _normalize_3d_cache(
            kv_cache,
            self.head_dim,
            expected_dtype=torch.bfloat16,
            label="Indexer K cache",
        )

    def get_attn_backend(self) -> type[AttentionBackend]:
        return DeepseekV41InvariantIndexerKBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        del vllm_config
        spec = MLAAttentionSpec(
            block_size=self.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            dtype=torch.bfloat16,
            tokens_per_state=self.compress_ratio,
            cache_dtype_str="bfloat16",
            alignment=512,
            kv_quant_mode=get_kv_quant_mode("bfloat16"),
        )
        return FullAttentionManager.layer_config(spec)

    def forward(self) -> None:
        return None


class DeepseekV41InvariantCompressorStateCache(nn.Module, AttentionLayerBase):
    """Per-request FP32 partial-group state cache for ``compress_ratio > 1`` sources.

    Allocates ``[num_blocks, 2 * ratio, head_dim]`` FP32 via ``CircularBufferManager``
    so ``kv_state = kv_cache[:, :ratio, :]`` and
    ``score_state = kv_cache[:, ratio : 2 * ratio, :]`` are zero-copy views
    matching ``dsv41_compressor_decode_step`` / ``dsv41_compressor_chunked_prefill_step``.
    """

    def __init__(
        self,
        *,
        head_dim: int,
        compress_ratio: int,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.compress_ratio = int(compress_ratio)
        self.block_size = 2 * self.compress_ratio
        self.prefix = prefix
        self.layer_name = prefix
        self.encoded_layer_name = _encode_layer_name(prefix)
        self.kv_cache = torch.tensor([])
        self.impl = _DeepseekV41InvariantAttentionImpl()
        self.num_heads = 1

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate DeepSeek-V4.1 compressor state name: {prefix}")
        static_ctx[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = _normalize_3d_cache(
            kv_cache,
            self.head_dim,
            expected_dtype=torch.float32,
            label="Compressor state cache",
        )

    @property
    def kv_state(self) -> torch.Tensor:
        return self.kv_cache[:, : self.compress_ratio, :]

    @property
    def score_state(self) -> torch.Tensor:
        return self.kv_cache[:, self.compress_ratio : 2 * self.compress_ratio, :]

    def get_attn_backend(self) -> type[AttentionBackend]:
        return DeepseekV41InvariantCompressorStateBackend

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> KVCacheLayerConfig:
        del vllm_config
        spec = AttentionSpec(
            block_size=self.block_size,
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_dim,
            head_size_v=0,
            dtype=torch.float32,
        )
        return CircularBufferManager.layer_config(spec)

    def forward(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Grouped wo_a Module (uses kernels/deepseek_v41/sparse_mqa.py)
# ---------------------------------------------------------------------------


def _dsv41_grouped_wo_a_bf16_impl(
    attn_out: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    t_len = int(attn_out.shape[0])
    local_groups = int(weight.shape[0])
    o_lora_rank = int(weight.shape[1])
    in_per_group = int(weight.shape[2])
    if t_len == 0:
        return attn_out.new_empty((0, local_groups * o_lora_rank), dtype=torch.bfloat16)
    x_3d = attn_out.reshape(t_len, local_groups, in_per_group)
    out_3d = dsv41_grouped_wo_a_bf16(x_3d, weight)
    return out_3d.reshape(t_len, local_groups * o_lora_rank)


def _dsv41_grouped_wo_a_bf16_fake(
    attn_out: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    return attn_out.new_empty(
        (attn_out.shape[0], weight.shape[0] * weight.shape[1]), dtype=torch.bfloat16
    )


def _dsv41_grouped_wo_a_fp8_impl(
    attn_out: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    t_len = int(attn_out.shape[0])
    local_groups = int(w_fp8.shape[0])
    o_lora_rank = int(w_fp8.shape[1])
    in_per_group = int(w_fp8.shape[2])
    if t_len == 0:
        return attn_out.new_empty((0, local_groups * o_lora_rank), dtype=torch.bfloat16)
    x_3d = attn_out.reshape(t_len, local_groups, in_per_group)
    if x_3d.is_cuda:
        out_3d = dsv41_grouped_wo_a_fp8_forward(
            x_3d, w_fp8, w_scale, use_ue8m0=bool(use_ue8m0)
        )
        return out_3d.reshape(t_len, local_groups * o_lora_rank)
    from .moe import _dequant_deepgemm_fp8_cpu

    w_bf16 = _dequant_deepgemm_fp8_cpu(w_fp8, w_scale)
    out_3d = dsv41_grouped_wo_a_bf16(x_3d, w_bf16)
    return out_3d.reshape(t_len, local_groups * o_lora_rank)


def _dsv41_grouped_wo_a_fp8_fake(
    attn_out: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool,
) -> torch.Tensor:
    del w_scale, use_ue8m0
    return attn_out.new_empty(
        (attn_out.shape[0], w_fp8.shape[0] * w_fp8.shape[1]), dtype=torch.bfloat16
    )


class DeepseekV41InvariantGroupedWoA(nn.Module):
    """TP-sharded 0-ULP Grouped ``wo_a`` (``o_groups=8, o_lora_rank=1024, in=4096``)."""

    def __init__(
        self,
        *,
        o_groups: int,
        o_lora_rank: int,
        in_per_group: int,
        fp8_w8a8: bool = True,
        fp8_use_ue8m0: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.o_groups = int(o_groups)
        self.o_lora_rank = int(o_lora_rank)
        self.in_per_group = int(in_per_group)
        self.tp_size = max(1, int(tp_size))
        self.tp_rank = int(tp_rank) if self.tp_size > 1 else 0
        if self.o_groups % self.tp_size != 0:
            raise ValueError(
                f"o_groups={self.o_groups} not divisible by tp_size={self.tp_size}"
            )
        self.local_groups = self.o_groups // self.tp_size
        self._shape = (self.local_groups, self.o_lora_rank, self.in_per_group)
        self._fp8_w8a8 = bool(
            fp8_w8a8
            and (self.o_lora_rank % 128 == 0)
            and (self.in_per_group % 128 == 0)
        )
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._fp8_loaded = False
        self._pending: dict[str, torch.Tensor] = {}

        if self._fp8_w8a8:
            dev = torch.empty((), dtype=torch.bfloat16).device
            self._w_fp8, self._w_scale = alloc_fp8_weight_buffers(
                self._shape, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
            register_discardable_weight_attrs(self, ("_w_fp8", "_w_scale"))
            self.weight = None
        else:
            self.weight = nn.Parameter(
                torch.empty(self._shape, dtype=torch.bfloat16),
                requires_grad=False,
            )
            self._w_fp8 = None
            self._w_scale = None

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        if self._fp8_w8a8:
            move_fp8_buffers(
                self,
                (("_w_fp8", "_w_scale", self._shape),),
                fn,
                use_ue8m0=self._fp8_use_ue8m0,
                loaded=self._fp8_loaded,
            )
        return self

    def _to_local_3d(self, bf16_t: torch.Tensor) -> torch.Tensor:
        if bf16_t.ndim == 2 and int(bf16_t.shape[0]) == self.o_groups * self.o_lora_rank:
            w_3d = bf16_t.view(self.o_groups, self.o_lora_rank, self.in_per_group)
        elif bf16_t.ndim == 3 and int(bf16_t.shape[0]) == self.o_groups:
            w_3d = bf16_t
        elif bf16_t.ndim == 3 and int(bf16_t.shape[0]) == self.local_groups:
            return bf16_t
        elif bf16_t.ndim == 2 and int(bf16_t.shape[0]) == self.local_groups * self.o_lora_rank:
            return bf16_t.view(self.local_groups, self.o_lora_rank, self.in_per_group)
        else:
            raise ValueError(
                f"Unexpected grouped wo_a weight shape {tuple(bf16_t.shape)} "
                f"(expected [{self.o_groups * self.o_lora_rank}, {self.in_per_group}] "
                f"or [{self.o_groups}, {self.o_lora_rank}, {self.in_per_group}])"
            )
        start = self.tp_rank * self.local_groups
        return w_3d[start : start + self.local_groups].contiguous()

    @torch.no_grad()
    def _commit_bf16_3d(self, w_local: torch.Tensor) -> None:
        if self._fp8_w8a8:
            assert self._w_fp8 is not None and self._w_scale is not None
            if self._w_fp8.is_meta:
                return
            w_q, w_s = quantize_for_fp8_dst(
                w_local, self._w_fp8, use_ue8m0=self._fp8_use_ue8m0
            )
            copy_fp8_slice(self._w_fp8, self._w_scale, w_q, w_s)
            self._fp8_loaded = True
        else:
            assert self.weight is not None
            if not self.weight.is_meta:
                self.weight.data.copy_(
                    w_local.to(device=self.weight.device, dtype=torch.bfloat16)
                )

    @torch.no_grad()
    def load_tensor(self, leaf: str, tensor: torch.Tensor) -> None:
        dst = self._w_fp8 if self._fp8_w8a8 else self.weight
        dst_dev = None if (dst is None or dst.is_meta) else dst.device
        if leaf == "weight":
            if tensor.dtype is torch.float8_e4m3fn:
                self._pending["weight"] = tensor.contiguous()
                if "scale" in self._pending:
                    w_fp8 = self._pending.pop("weight")
                    w_s = self._pending.pop("scale")
                    bf16_2d = dequantize_fp8_32x32_to_bf16(w_fp8, w_s, device=dst_dev)
                    self._commit_bf16_3d(self._to_local_3d(bf16_2d))
            else:
                self._pending.clear()
                self._commit_bf16_3d(self._to_local_3d(tensor.to(torch.bfloat16)))
        elif leaf in ("scale", "weight_scale", "weight_scale_inv"):
            self._pending["scale"] = tensor.contiguous()
            if "weight" in self._pending:
                w_fp8 = self._pending.pop("weight")
                w_s = self._pending.pop("scale")
                bf16_2d = dequantize_fp8_32x32_to_bf16(w_fp8, w_s, device=dst_dev)
                self._commit_bf16_3d(self._to_local_3d(bf16_2d))
        else:
            raise KeyError(f"Unexpected grouped wo_a parameter leaf {leaf!r}")

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        if self._pending:
            missing = sorted(self._pending.keys())
            self._pending.clear()
            raise RuntimeError(f"Incomplete grouped wo_a FP8 pair remaining: {missing}")
        if self._fp8_w8a8 and not self._fp8_loaded:
            assert self._w_fp8 is not None and self._w_scale is not None
            init_dummy_fp8_buffers(self._w_fp8, self._w_scale)

    def forward(self, attn_out: torch.Tensor) -> torch.Tensor:
        """Project ``[T, H_local, D]`` -> ``[T, G_local * o_lora_rank]``."""
        if self._fp8_w8a8:
            assert self._w_fp8 is not None and self._w_scale is not None
            if _use_custom_op(attn_out):
                return torch.ops.vllm.deepseek_v41_invariant_grouped_wo_a_fp8(
                    attn_out, self._w_fp8, self._w_scale, self._fp8_use_ue8m0
                )
            return _dsv41_grouped_wo_a_fp8_impl(
                attn_out, self._w_fp8, self._w_scale, self._fp8_use_ue8m0
            )
        assert self.weight is not None
        if _use_custom_op(attn_out):
            return torch.ops.vllm.deepseek_v41_invariant_grouped_wo_a_bf16(
                attn_out, self.weight
            )
        return _dsv41_grouped_wo_a_bf16_impl(attn_out, self.weight)


# ---------------------------------------------------------------------------
# Compressor & Indexer Submodules
# ---------------------------------------------------------------------------


class DeepseekV41InvariantCompressor(nn.Module):
    """0-ULP Softmax-Gated KV Compressor (``ratio=2`` L2/8/14, ``ratio=1`` L20)."""

    def __init__(
        self,
        *,
        hidden_size: int,
        head_dim: int,
        compress_ratio: int,
        rms_norm_eps: float,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.head_dim = int(head_dim)
        self.compress_ratio = int(compress_ratio)
        self.rms_norm_eps = float(rms_norm_eps)

        self.wkv = nn.Parameter(
            torch.empty((self.head_dim, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.wgate: nn.Parameter | None = (
            nn.Parameter(
                torch.empty((self.head_dim, self.hidden_size), dtype=torch.bfloat16),
                requires_grad=False,
            )
            if self.compress_ratio > 1
            else None
        )
        self.norm_weight = nn.Parameter(
            torch.ones((self.head_dim,), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.state_cache: DeepseekV41InvariantCompressorStateCache | None = (
            DeepseekV41InvariantCompressorStateCache(
                head_dim=self.head_dim,
                compress_ratio=self.compress_ratio,
                vllm_config=vllm_config,
                prefix=f"{prefix}.state_cache",
            )
            if self.compress_ratio > 1
            else None
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name in ("wkv.weight", "wkv"):
                if not self.wkv.is_meta:
                    self.wkv.data.copy_(tensor.to(device=self.wkv.device, dtype=torch.bfloat16))
                loaded.add("wkv")
            elif name in ("wgate.weight", "wgate"):
                if self.wgate is not None:
                    if not self.wgate.is_meta:
                        self.wgate.data.copy_(
                            tensor.to(device=self.wgate.device, dtype=torch.bfloat16)
                        )
                    loaded.add("wgate")
            elif name in ("norm.weight", "norm_weight"):
                if not self.norm_weight.is_meta:
                    self.norm_weight.data.copy_(
                        tensor.to(device=self.norm_weight.device, dtype=torch.bfloat16)
                    )
                loaded.add("norm_weight")
            else:
                raise KeyError(f"Unexpected DeepSeek-V4.1 compressor weight {name!r}")
        return loaded

    def step(
        self,
        x_hidden: torch.Tensor,
        positions: torch.Tensor,
        query_start_loc: torch.Tensor,
        num_reqs: int,
        state_md: DeepseekV41InvariantAttentionMetadata | None,
        *,
        raw_slot_mapping: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run streaming compressor returning per-token ``(latent_full [T, 512], emit_mask [T])``.

        Emitting rows satisfy ``(positions + 1) % compress_ratio == 0`` on live
        non-null requests (block > 0, ``raw_slot_mapping >= 0``); dummy/padded
        CUDA Graph rows map to ``state_slot_id = -1`` so ``kv_state[0]``
        (vLLM's ``NULL_BLOCK_ID``) is never written.
        """
        t_len = int(x_hidden.shape[0])
        if t_len == 0:
            return (
                x_hidden.new_empty((0, self.head_dim), dtype=torch.bfloat16),
                torch.empty((0,), dtype=torch.bool, device=x_hidden.device),
            )

        raw_slots = raw_slot_mapping[:t_len] if raw_slot_mapping is not None else None

        if self.compress_ratio == 1:
            try:
                from invariant_kernel.kernels.deepseek_v41.compressor import (
                    dsv41_compressor_forward,
                )

                latent = dsv41_compressor_forward(
                    x_hidden, self.wkv, None, self.norm_weight, ratio=1, eps=self.rms_norm_eps
                )
            except (ImportError, ModuleNotFoundError):
                kv = bf16_linear_fixed(x_hidden, self.wkv)
                latent = dsv41_rms_norm_bf16(kv, self.norm_weight, self.rms_norm_eps)
            emit_mask = positions >= 0
            if raw_slots is not None:
                emit_mask = emit_mask & (raw_slots >= 0)
            return latent, emit_mask

        assert self.wgate is not None
        assert self.state_cache is not None
        kv_state = self.state_cache.kv_state
        score_state = self.state_cache.score_state
        if state_md is not None and state_md.block_table.numel() > 0:
            raw_blk = state_md.block_table[:num_reqs, 0].to(torch.int32)
            # Block 0 is vLLM's reserved NULL_BLOCK_ID for dummy/padded requests;
            # map <= 0 to -1 so compressor kernels skip it without racing on state[0].
            req_slot_ids = torch.where(raw_blk > 0, raw_blk, torch.full_like(raw_blk, -1))
        else:
            req_slot_ids = torch.arange(num_reqs, dtype=torch.int32, device=x_hidden.device)

        # Uniform 1-token decode fast path (including bucket-padded FULL CUDA Graph
        # replay where t_len >= num_reqs or dummy requests carry block=0 / slot=-1).
        is_uniform_decode = (
            num_reqs > 0
            and t_len >= num_reqs
            and state_md is not None
            and int(state_md.max_query_len) <= 1
        )
        if is_uniform_decode:
            if t_len == num_reqs:
                decode_slot_ids = req_slot_ids
            else:
                decode_slot_ids = torch.full(
                    (t_len,), -1, dtype=torch.int32, device=x_hidden.device
                )
                decode_slot_ids[:num_reqs].copy_(req_slot_ids)
            if raw_slots is not None:
                decode_slot_ids = torch.where(
                    raw_slots >= 0,
                    decode_slot_ids,
                    torch.full_like(decode_slot_ids, -1),
                )
            decode_slot_ids = torch.where(
                positions >= 0,
                decode_slot_ids,
                torch.full_like(decode_slot_ids, -1),
            )
            try:
                from invariant_kernel.kernels.deepseek_v41.compressor import (
                    dsv41_compressor_decode_step,
                )

                return dsv41_compressor_decode_step(
                    x_hidden,
                    self.wkv,
                    self.wgate,
                    self.norm_weight,
                    kv_state,
                    score_state,
                    positions,
                    state_slot_ids=decode_slot_ids,
                    ratio=self.compress_ratio,
                    eps=self.rms_norm_eps,
                )
            except (ImportError, ModuleNotFoundError):
                pass

        # General multi-request chunked prefill / mixed batch path.
        if x_hidden.is_cuda:
            try:
                from invariant_kernel.kernels.deepseek_v41.compressor import (
                    dsv41_compressor_chunked_prefill_step,
                )

                qsl_i64 = query_start_loc[: num_reqs + 1].to(torch.int64)
                req_starts = qsl_i64[:num_reqs].clamp(max=max(t_len - 1, 0))
                req_lens = (qsl_i64[1:] - qsl_i64[:num_reqs]).clamp_min(0)
                prefill_slots = req_slot_ids[:num_reqs]
                if raw_slots is not None and num_reqs > 0:
                    start_raw_ok = raw_slots.index_select(0, req_starts) >= 0
                    prefill_slots = torch.where(
                        (req_lens > 0) & start_raw_ok,
                        prefill_slots,
                        torch.full_like(prefill_slots, -1),
                    )
                start_positions = positions.index_select(0, req_starts)
                emitted_compact, _ = dsv41_compressor_chunked_prefill_step(
                    x_hidden,
                    self.wkv,
                    self.wgate,
                    self.norm_weight,
                    kv_state,
                    score_state,
                    start_positions,
                    cu_seqlens_q=query_start_loc[: num_reqs + 1],
                    state_slot_ids=prefill_slots,
                    ratio=self.compress_ratio,
                    eps=self.rms_norm_eps,
                )
                ar_tok = torch.arange(t_len, device=x_hidden.device, dtype=torch.int64)
                cu_last = qsl_i64[num_reqs]
                if num_reqs > 0:
                    req_of_tok = torch.searchsorted(
                        qsl_i64[1:], ar_tok, right=True
                    ).clamp(max=num_reqs - 1)
                    tok_slot_ok = prefill_slots.index_select(0, req_of_tok) >= 0
                else:
                    tok_slot_ok = torch.zeros((t_len,), dtype=torch.bool, device=x_hidden.device)
                emit_mask = (
                    (ar_tok < cu_last)
                    & tok_slot_ok
                    & (positions >= 0)
                    & (((positions + 1) % self.compress_ratio) == 0)
                )
                if raw_slots is not None:
                    emit_mask = emit_mask & (raw_slots >= 0)
                latent_out = torch.zeros(
                    (t_len, self.head_dim), dtype=torch.bfloat16, device=x_hidden.device
                )
                if emitted_compact.shape[0] > 0:
                    emit_indices = torch.nonzero(emit_mask, as_tuple=False).squeeze(-1)
                    n_copy = min(int(emit_indices.shape[0]), int(emitted_compact.shape[0]))
                    if n_copy > 0:
                        latent_out.index_copy_(
                            0, emit_indices[:n_copy], emitted_compact[:n_copy].to(torch.bfloat16)
                        )
                return latent_out, emit_mask
            except (ImportError, ModuleNotFoundError):
                pass

        r = self.compress_ratio
        kv_tok = bf16_linear_f32out(x_hidden, self.wkv)
        sc_tok = bf16_linear_f32out(x_hidden, self.wgate)
        latent_out = torch.zeros((t_len, self.head_dim), dtype=torch.bfloat16, device=x_hidden.device)
        emit_mask = torch.zeros((t_len,), dtype=torch.bool, device=x_hidden.device)

        qsl_list = query_start_loc[: num_reqs + 1].tolist()
        slot_list = req_slot_ids[:num_reqs].tolist()
        for req_idx in range(num_reqs):
            s_tok = int(qsl_list[req_idx])
            e_tok = min(int(qsl_list[req_idx + 1]), t_len)
            slot = int(slot_list[req_idx])
            if e_tok <= s_tok or slot < 0 or slot >= int(kv_state.shape[0]):
                continue
            for t in range(s_tok, e_tok):
                p = int(positions[t].item())
                if p < 0 or (raw_slots is not None and int(raw_slots[t].item()) < 0):
                    continue
                g_off = p % r
                kv_state[slot, g_off].copy_(kv_tok[t])
                score_state[slot, g_off].copy_(sc_tok[t])
                if g_off == r - 1:
                    s_pair = score_state[slot]  # [r, D]
                    m_s = s_pair.max(dim=0, keepdim=True).values
                    w_s = torch.exp(s_pair - m_s)
                    w_s = w_s / w_s.sum(dim=0, keepdim=True)
                    pooled = (kv_state[slot] * w_s).sum(dim=0, keepdim=True).to(torch.bfloat16)
                    latent_out[t] = dsv41_rms_norm_bf16(
                        pooled, self.norm_weight, self.rms_norm_eps
                    )[0]
                    emit_mask[t] = True
        return latent_out, emit_mask


class DeepseekV41InvariantIndexer(nn.Module):
    """0-ULP Two-Level Lightning Indexer (``index_n_heads=32, D=128, top_k=512``)."""

    def __init__(
        self,
        *,
        spec: DeepseekV41ModelSpec,
        compress_ratio: int,
        owns_k: bool,
        is_candidate_source: bool,
        uses_candidates: bool,
        fp8_w8a8: bool,
        fp8_use_ue8m0: bool,
        tp_rank: int,
        tp_size: int,
        vllm_config: VllmConfig,
        prefix: str,
        k_cache: DeepseekV41InvariantIndexerKCache,
    ) -> None:
        super().__init__()
        self.hidden_size = int(spec.hidden_size)
        self.q_lora_rank = int(spec.q_lora_rank)
        self.main_head_dim = int(spec.head_dim)
        self.index_n_heads = int(spec.index_n_heads)
        self.index_head_dim = int(spec.index_head_dim)
        self.rope_dim = int(spec.qk_rope_head_dim)
        self.index_topk = int(spec.index_topk)
        self.compress_ratio = int(compress_ratio)
        self.rms_norm_eps = float(spec.rms_norm_eps)
        self.softmax_scale = float(self.index_head_dim**-0.5)
        self.weight_scale = float(spec.index_softmax_scale)
        self.owns_k = bool(owns_k)
        self.is_candidate_source = bool(is_candidate_source)
        self.uses_candidates = bool(uses_candidates)
        self.candidate_topk_blocks = int(spec.candidate_topk_blocks)
        self.candidate_block_size = int(spec.candidate_block_size)
        self.tp_rank = int(tp_rank)
        self.tp_size = max(1, int(tp_size))
        if self.index_n_heads % self.tp_size != 0:
            raise ValueError(
                f"index_n_heads={self.index_n_heads} not divisible by tp_size={self.tp_size}"
            )
        self.local_heads = self.index_n_heads // self.tp_size
        self.k_cache = k_cache

        # TP-sharded indexer Q heads (canonical 8-leaf FP32 tree reduces across TP).
        self.wq_b = DeepseekV41InvariantLinear(
            self.q_lora_rank,
            self.index_n_heads * self.index_head_dim,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            tp_mode="col",
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
        )
        self.weights_proj = nn.Parameter(
            torch.empty((self.local_heads, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )
        if self.owns_k:
            self.wk = nn.Parameter(
                torch.empty((self.index_head_dim, self.main_head_dim), dtype=torch.bfloat16),
                requires_grad=False,
            )
            self.k_norm = nn.Parameter(
                torch.ones((self.index_head_dim,), dtype=torch.bfloat16),
                requires_grad=False,
            )
        else:
            self.wk = None
            self.k_norm = None

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name.startswith("wq_b."):
                self.wq_b.load_tensor(name[len("wq_b.") :], tensor)
                loaded.add("wq_b.weight")
            elif name in ("weights_proj.weight", "weights_proj"):
                local = tensor
                if self.tp_size > 1 and int(tensor.shape[0]) == self.index_n_heads:
                    s = self.tp_rank * self.local_heads
                    local = tensor[s : s + self.local_heads]
                if not self.weights_proj.is_meta:
                    self.weights_proj.data.copy_(
                        local.to(device=self.weights_proj.device, dtype=torch.bfloat16)
                    )
                loaded.add("weights_proj")
            elif name in ("wk.weight", "wk"):
                if self.wk is not None:
                    if not self.wk.is_meta:
                        self.wk.data.copy_(
                            tensor.to(device=self.wk.device, dtype=torch.bfloat16)
                        )
                    loaded.add("wk")
            elif name in ("k_norm.weight", "k_norm"):
                if self.k_norm is not None:
                    if not self.k_norm.is_meta:
                        self.k_norm.data.copy_(
                            tensor.to(device=self.k_norm.device, dtype=torch.bfloat16)
                        )
                    loaded.add("k_norm")
            else:
                raise KeyError(f"Unexpected DeepSeek-V4.1 indexer weight {name!r}")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        self.wq_b.refresh_runtime_buffers()

    def write_k_cache(
        self,
        latent: torch.Tensor,
        positions: torch.Tensor,
        compressed_slot_mapping: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        *,
        cos_sin_cache: torch.Tensor | None = None,
        enable_kv_round: bool = False,
    ) -> None:
        assert self.owns_k and self.wk is not None and self.k_norm is not None
        k_pre = bf16_linear_fixed(latent, self.wk)
        k_normed = dsv41_rms_norm_bf16(k_pre, self.k_norm, self.rms_norm_eps)
        rot_pos = (positions - (self.compress_ratio - 1)).clamp(min=0)
        k_rot = apply_dsv41_interleaved_rope(
            k_normed,
            rot_pos,
            cos_cache,
            sin_cache,
            rope_dim=self.rope_dim,
            inverse=False,
            cos_sin_cache=cos_sin_cache,
        )
        if enable_kv_round:
            try:
                from invariant_kernel.kernels.deepseek_v41.compressor import (
                    round_index_act_fp4,
                )

                k_rot = round_index_act_fp4(k_rot, enable_kv_round=True)
            except (ImportError, ModuleNotFoundError):
                pass
        try:
            from invariant_kernel.kernels.deepseek_v41.indexer import (
                dsv41_indexer_write_k_cache,
            )

            dsv41_indexer_write_k_cache(k_rot, self.k_cache.kv_cache, compressed_slot_mapping)
            return
        except (ImportError, ModuleNotFoundError):
            pass
        dsv41_mqa_write_kv_cache(k_rot, self.k_cache.kv_cache, compressed_slot_mapping)

    def run_topk(
        self,
        qr_normed: torch.Tensor,
        x_hidden: torch.Tensor,
        positions: torch.Tensor,
        cos_cache: torch.Tensor,
        sin_cache: torch.Tensor,
        *,
        cos_sin_cache: torch.Tensor | None = None,
        k_block_table: torch.Tensor,
        cmp_seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        topk_out: torch.Tensor,
        cand_buf: torch.Tensor | None,
        enable_kv_round: bool = False,
    ) -> None:
        """Compute canonical ascending ``topk_indices`` (and L20 ``candidate_blocks``)."""
        t_len = int(qr_normed.shape[0])
        if t_len == 0:
            return
        q_idx = self.wq_b(qr_normed).view(t_len, self.local_heads, self.index_head_dim)
        q_idx = apply_dsv41_interleaved_rope(
            q_idx,
            positions,
            cos_cache,
            sin_cache,
            rope_dim=self.rope_dim,
            inverse=False,
            cos_sin_cache=cos_sin_cache,
        )
        if enable_kv_round:
            try:
                from invariant_kernel.kernels.deepseek_v41.compressor import (
                    round_index_act_fp4,
                )

                q_idx = round_index_act_fp4(q_idx, enable_kv_round=True)
            except (ImportError, ModuleNotFoundError):
                pass
        if x_hidden.is_cuda:
            from invariant_kernel.kernels.deepseek_v41.router_rope import (
                dsv41_router_logits,
            )

            weights_f32 = dsv41_router_logits(x_hidden, self.weights_proj)
        else:
            weights_f32 = F.linear(
                x_hidden.to(torch.bfloat16).to(torch.float32),
                self.weights_proj.to(device=x_hidden.device, dtype=torch.bfloat16).to(
                    torch.float32
                ),
            )

        tp_group = None
        if self.tp_size > 1:
            try:
                from vllm.distributed import get_tp_group

                tp_group = get_tp_group().device_group
            except Exception:
                tp_group = None

        try:
            from invariant_kernel.kernels.deepseek_v41.indexer import (
                dsv41_indexer_topk_paged,
            )

            if q_idx.is_cuda:
                num_reqs_i = int(cmp_seq_lens.shape[0])
                topk_res, cand_res = dsv41_indexer_topk_paged(
                    q_idx,
                    self.k_cache.kv_cache,
                    weights_f32,
                    k_block_table,
                    cmp_seq_lens,
                    q_positions=positions,
                    top_k=self.index_topk,
                    sm_scale=1.0,
                    weight_scale=self.weight_scale,
                    compress_ratio=self.compress_ratio,
                    cu_seqlens_q=query_start_loc[: num_reqs_i + 1],
                    is_candidate_source=self.is_candidate_source,
                    candidate_topk_blocks=self.candidate_topk_blocks,
                    candidate_block_size=self.candidate_block_size,
                    candidate_blocks=cand_buf if self.uses_candidates else None,
                    tp_group=tp_group,
                    tp_size=self.tp_size,
                )
                topk_out[:t_len].copy_(topk_res)
                if self.is_candidate_source and cand_buf is not None and cand_res is not None:
                    cand_buf[:t_len].copy_(cand_res)
                return
        except (ImportError, ModuleNotFoundError):
            pass

        # Exact reference paged indexer fallback (CPU / pre-Stage-1-merge).
        self._run_topk_reference(
            q_idx,
            weights_f32,
            positions,
            k_block_table,
            cmp_seq_lens,
            query_start_loc,
            topk_out,
            cand_buf,
        )

    def _run_topk_reference(
        self,
        q_idx: torch.Tensor,
        weights_f32: torch.Tensor,
        positions: torch.Tensor,
        k_block_table: torch.Tensor,
        cmp_seq_lens: torch.Tensor,
        query_start_loc: torch.Tensor,
        topk_out: torch.Tensor,
        cand_buf: torch.Tensor | None,
    ) -> None:
        device = q_idx.device
        t_len = int(q_idx.shape[0])
        k_cache = self.k_cache.kv_cache
        cmp_bs = int(k_cache.shape[1])
        num_reqs = int(cmp_seq_lens.shape[0])
        qsl = query_start_loc[: num_reqs + 1].tolist()
        clens = cmp_seq_lens.tolist()
        w_scaled = weights_f32.to(torch.float32) * self.weight_scale

        topk_out[:t_len].fill_(-1)
        if self.is_candidate_source and cand_buf is not None:
            cand_buf[:t_len].fill_(-1)

        for r in range(num_reqs):
            s_tok, e_tok = int(qsl[r]), min(int(qsl[r + 1]), t_len)
            c_len = int(clens[r])
            if e_tok <= s_tok or c_len <= 0:
                continue
            # Gather request's compressed K vectors [c_len, 128].
            pos_c = torch.arange(c_len, dtype=torch.int64, device=device)
            blks = k_block_table[r, pos_c // cmp_bs].to(torch.int64)
            offs = pos_c % cmp_bs
            k_req = k_cache[blks, offs].to(torch.float32)  # [c_len, D]

            q_req = q_idx[s_tok:e_tok].to(torch.float32)  # [q_len, H_local, D]
            w_req = w_scaled[s_tok:e_tok]  # [q_len, H_local]
            # [q_len, H_local, c_len]
            raw = torch.einsum("qhd,cd->qhc", q_req, k_req)
            scores_local = (F.relu(raw) * w_req.unsqueeze(-1)).sum(dim=1)  # [q_len, c_len]
            if self.tp_size > 1 and q_idx.is_cuda:
                scores_local = deepseek_v41_fp32_all_reduce_symm(scores_local, self.tp_size)

            q_pos = positions[s_tok:e_tok].to(torch.int64)
            # Compressed slot c is visible iff query position >= (c + 1) * ratio - 1
            n_vis = ((q_pos + 1) // self.compress_ratio).clamp(min=0, max=c_len)
            vis_mask = pos_c.unsqueeze(0) < n_vis.unsqueeze(1)

            if self.uses_candidates and cand_buf is not None:
                cands = cand_buf[s_tok:e_tok].to(torch.int64)  # [q_len, topk_blocks]
                blk_ids = pos_c // self.candidate_block_size
                cand_mask = (cands.unsqueeze(-1) == blk_ids.view(1, 1, -1)).any(dim=1)
                vis_mask = vis_mask & cand_mask

            masked_scores = torch.where(
                vis_mask, scores_local, torch.full_like(scores_local, float("-inf"))
            )

            # Candidate block selection on L20 (pinning newest partial block with +inf).
            if self.is_candidate_source and cand_buf is not None:
                blk_sz = self.candidate_block_size
                n_blks = (c_len + blk_sz - 1) // blk_sz
                pad_c = n_blks * blk_sz - c_len
                s_pad = (
                    F.pad(masked_scores, (0, pad_c), value=float("-inf"))
                    if pad_c > 0
                    else masked_scores
                )
                blk_scores = s_pad.view(-1, n_blks, blk_sz).max(dim=-1).values
                for qi in range(e_tok - s_tok):
                    nv = int(n_vis[qi].item())
                    if nv > 0:
                        blk_scores[qi, (nv - 1) // blk_sz] = float("inf")
                k_blk = min(self.candidate_topk_blocks, n_blks)
                blk_top = torch.topk(blk_scores, k=k_blk, dim=-1).indices
                blk_vals = blk_scores.gather(-1, blk_top)
                blk_top = torch.where(torch.isfinite(blk_vals) | (blk_vals > 0), blk_top, -1)
                cand_buf[s_tok:e_tok, :k_blk] = blk_top.to(torch.int32)

            k_sel = min(self.index_topk, c_len)
            top_vals, top_idx = torch.topk(masked_scores, k=k_sel, dim=-1, largest=True, sorted=True)
            valid_top = torch.isfinite(top_vals)
            top_idx_clean = torch.where(valid_top, top_idx, torch.full_like(top_idx, -1))
            # Sort valid indices ascending with trailing -1s (canonical left-aligned order).
            sort_key = torch.where(valid_top, top_idx_clean, torch.full_like(top_idx_clean, 1 << 30))
            sorted_idx = sort_key.sort(dim=-1).values
            sorted_idx = torch.where(
                sorted_idx >= (1 << 30), torch.full_like(sorted_idx, -1), sorted_idx
            )
            topk_out[s_tok:e_tok, :k_sel] = sorted_idx.to(torch.int32)


# ---------------------------------------------------------------------------
# Opaque Attention Splitting Op (VLLM_COMPILE mode=3 + FULL_AND_PIECEWISE)
# ---------------------------------------------------------------------------


def _dsv41_invariant_attention_impl(
    q_raw: torch.Tensor,
    kv_raw: torch.Tensor,
    x_hidden: torch.Tensor,
    qr_normed: torch.Tensor,
    positions: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    forward_context = get_forward_context()
    resolved_name = _resolve_layer_name(layer_name)
    attn_layer: DeepseekV41InvariantAttention = forward_context.no_compile_layers[resolved_name]
    attn_md_map = forward_context.attn_metadata
    attn_layer.run_stateful_attention(
        q_raw,
        kv_raw,
        x_hidden,
        qr_normed,
        positions,
        output,
        attn_md_map=attn_md_map if isinstance(attn_md_map, dict) else None,
    )


def _dsv41_invariant_attention_fake(
    q_raw: torch.Tensor,
    kv_raw: torch.Tensor,
    x_hidden: torch.Tensor,
    qr_normed: torch.Tensor,
    positions: torch.Tensor,
    output: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    del q_raw, kv_raw, x_hidden, qr_normed, positions, output, layer_name
    return None


def _dsv41_tp_all_reduce_impl(hidden_states: torch.Tensor, tp_size: int) -> torch.Tensor:
    return model_tp_all_reduce_symm(
        hidden_states, int(tp_size), model_label="DeepSeek-V4.1"
    )


def _dsv41_tp_all_reduce_fake(hidden_states: torch.Tensor, tp_size: int) -> torch.Tensor:
    del tp_size
    return torch.empty_like(hidden_states)


def _register_attention_custom_ops() -> None:
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_grouped_wo_a_bf16"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_grouped_wo_a_bf16",
            op_func=_dsv41_grouped_wo_a_bf16_impl,
            fake_impl=_dsv41_grouped_wo_a_bf16_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_grouped_wo_a_fp8"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_grouped_wo_a_fp8",
            op_func=_dsv41_grouped_wo_a_fp8_impl,
            fake_impl=_dsv41_grouped_wo_a_fp8_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_attention"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_attention",
            op_func=_dsv41_invariant_attention_impl,
            mutates_args=["output"],
            fake_impl=_dsv41_invariant_attention_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_tp_all_reduce"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_tp_all_reduce",
            op_func=_dsv41_tp_all_reduce_impl,
            fake_impl=_dsv41_tp_all_reduce_fake,
        )


_register_attention_custom_ops()


def deepseek_v41_invariant_tp_all_reduce(
    hidden_states: torch.Tensor, tp_size: int
) -> torch.Tensor:
    if int(tp_size) <= 1:
        return hidden_states
    if _use_custom_op(hidden_states):
        return torch.ops.vllm.deepseek_v41_invariant_tp_all_reduce(
            hidden_states, int(tp_size)
        )
    return model_tp_all_reduce_symm(
        hidden_states, int(tp_size), model_label="DeepSeek-V4.1"
    )


# ---------------------------------------------------------------------------
# Complete DeepSeek-V4.1 Attention Layer
# ---------------------------------------------------------------------------


class DeepseekV41InvariantAttention(nn.Module):
    """Complete 0-ULP DeepSeek-V4.1 CSA2 Sparse MQA Attention layer for vLLM."""

    def __init__(
        self,
        spec: DeepseekV41ModelSpec,
        vllm_config: VllmConfig,
        *,
        layer_idx: int,
        fp8_w8a8: bool,
        fp8_use_ue8m0: bool,
        enable_kv_round: bool,
        tp_rank: int,
        tp_size: int,
        shared_state: DeepseekV41AttentionSharedState,
        prefix: str,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.layer_idx = int(layer_idx)
        self.prefix = prefix
        self.layer_name = prefix
        self.encoded_layer_name = _encode_layer_name(prefix)
        self.hidden_size = int(spec.hidden_size)
        self.n_heads = int(spec.num_attention_heads)
        self.tp_rank = int(tp_rank)
        self.tp_size = max(1, int(tp_size))
        self.n_local_heads = spec.local_heads(self.tp_size)
        self.head_dim = int(spec.head_dim)
        self.rope_dim = int(spec.qk_rope_head_dim)
        self.q_lora_rank = int(spec.q_lora_rank)
        self.o_lora_rank = int(spec.o_lora_rank)
        self.o_groups = int(spec.o_groups)
        self.n_local_groups = spec.local_o_groups(self.tp_size)
        self.window_size = int(spec.sliding_window)
        self.rms_norm_eps = float(spec.rms_norm_eps)
        self.scale = float(spec.softmax_scale)
        self.compress_ratio = spec.compress_ratio_for_layer(self.layer_idx)
        self.is_kv_source = spec.is_kv_source(self.layer_idx)
        self.is_index_source = spec.is_index_source(self.layer_idx)
        self.is_candidate_source = spec.is_candidate_source(self.layer_idx)
        self.uses_candidates = spec.uses_candidates(self.layer_idx)
        self.enable_kv_round = bool(enable_kv_round)
        self.shared_state = shared_state
        self._static_forward_context = vllm_config.compilation_config.static_forward_context

        # Register self in static_forward_context for opaque splitting op dispatch.
        if prefix in self._static_forward_context:
            raise ValueError(f"Duplicate DeepSeek-V4.1 attention layer name: {prefix}")
        self._static_forward_context[prefix] = self

        # Projections (all fixed-address BF16 or 128x128 UE8M0 FP8).
        self.wq_a = DeepseekV41InvariantLinear(
            self.hidden_size,
            self.q_lora_rank,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            tp_mode="replicated",
        )
        self.q_norm = nn.Parameter(
            torch.ones((self.q_lora_rank,), dtype=torch.bfloat16), requires_grad=False
        )
        self.wq_b = DeepseekV41InvariantLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            tp_mode="col",
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
        )
        self.wkv = DeepseekV41InvariantLinear(
            self.hidden_size,
            self.head_dim,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            tp_mode="replicated",
        )
        self.kv_norm = nn.Parameter(
            torch.ones((self.head_dim,), dtype=torch.bfloat16), requires_grad=False
        )
        self.attn_sink = nn.Parameter(
            torch.full((self.n_local_heads,), float("-inf"), dtype=torch.float32),
            requires_grad=False,
        )
        self.wo_a = DeepseekV41InvariantGroupedWoA(
            o_groups=self.o_groups,
            o_lora_rank=self.o_lora_rank,
            in_per_group=spec.o_in_features_per_group,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
        )
        wo_b_in = self.o_groups * self.o_lora_rank
        wo_b_virtual_leaves = 1
        if self.tp_size in (1, 2, 4) and (8 % self.tp_size) == 0:
            cand_leaves = 8 // self.tp_size
            local_in = wo_b_in // self.tp_size
            if (local_in % cand_leaves) == 0 and (
                (not fp8_w8a8) or ((local_in // cand_leaves) % 128 == 0)
            ):
                wo_b_virtual_leaves = cand_leaves
        self.wo_b = DeepseekV41InvariantLinear(
            wo_b_in,
            self.hidden_size,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            tp_mode="row",
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            virtual_tree_leaves=wo_b_virtual_leaves,
        )

        # Dual RoPE tables (CPU-FP32 precomputed, non-persistent buffers).
        max_len = int(getattr(vllm_config.model_config, "max_model_len", None) or 65536)
        max_len = max(max_len, 4096)
        self._rope_max_len = max_len
        cos_t, sin_t = self._compute_rope_tables_cpu()
        rope_dev = self.q_norm.device
        self.register_buffer("rope_cos", cos_t.to(device=rope_dev), persistent=False)
        self.register_buffer("rope_sin", sin_t.to(device=rope_dev), persistent=False)
        self.register_buffer(
            "rope_cos_sin",
            torch.cat((cos_t, sin_t), dim=-1).contiguous().to(device=rope_dev),
            persistent=False,
        )

        # Engine-managed SWA cache (all 40 layers).
        self.swa_cache = DeepseekV41InvariantSWACache(
            head_dim=self.head_dim,
            window_size=self.window_size,
            vllm_config=vllm_config,
            prefix=f"{prefix}.swa_cache",
        )

        # Compressed KV source caches & compressor (layers 2, 8, 14, 20).
        self.compressed_kv_cache: DeepseekV41InvariantCompressedKVCache | None = None
        self.indexer_k_cache: DeepseekV41InvariantIndexerKCache | None = None
        self.compressor: DeepseekV41InvariantCompressor | None = None
        self.kv_source_prefix: str | None = None

        if self.compress_ratio > 0:
            sources_below = [s for s in spec.kv_source_layer_ids if s <= self.layer_idx]
            if not sources_below:
                raise ValueError(
                    f"DeepSeek-V4.1 layer {self.layer_idx} has compress_ratio={self.compress_ratio} "
                    f"but no kv_source_layer_id <= {self.layer_idx}"
                )
            kv_src_idx = max(sources_below)
            self.kv_source_prefix = prefix.replace(
                f".layers.{self.layer_idx}.", f".layers.{kv_src_idx}."
            )
            if self.is_kv_source:
                self.compressed_kv_cache = DeepseekV41InvariantCompressedKVCache(
                    head_dim=self.head_dim,
                    compress_ratio=self.compress_ratio,
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.compressed_kv_cache",
                )
                self.indexer_k_cache = DeepseekV41InvariantIndexerKCache(
                    index_head_dim=spec.index_head_dim,
                    compress_ratio=self.compress_ratio,
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.indexer_k_cache",
                )
                self.compressor = DeepseekV41InvariantCompressor(
                    hidden_size=self.hidden_size,
                    head_dim=self.head_dim,
                    compress_ratio=self.compress_ratio,
                    rms_norm_eps=self.rms_norm_eps,
                    vllm_config=vllm_config,
                    prefix=f"{prefix}.compressor",
                )

        # Two-Level Indexer (layers 2, 8, 14, 20, 24, 28, 32, 36).
        self.indexer: DeepseekV41InvariantIndexer | None = None
        if self.is_index_source:
            assert self.kv_source_prefix is not None
            k_cache_owner = (
                self.indexer_k_cache
                if self.is_kv_source
                else self._static_forward_context[f"{self.kv_source_prefix}.indexer_k_cache"]
            )
            assert isinstance(k_cache_owner, DeepseekV41InvariantIndexerKCache)
            self.indexer = DeepseekV41InvariantIndexer(
                spec=spec,
                compress_ratio=self.compress_ratio,
                owns_k=self.is_kv_source,
                is_candidate_source=self.is_candidate_source,
                uses_candidates=self.uses_candidates,
                fp8_w8a8=fp8_w8a8,
                fp8_use_ue8m0=fp8_use_ue8m0,
                tp_rank=self.tp_rank,
                tp_size=self.tp_size,
                vllm_config=vllm_config,
                prefix=f"{prefix}.indexer",
                k_cache=k_cache_owner,
            )

    def _compute_rope_tables_cpu(self) -> tuple[torch.Tensor, torch.Tensor]:
        if self.compress_ratio > 0:
            return precompute_dsv41_rope_cos_sin(
                rope_dim=self.rope_dim,
                max_seq_len=self._rope_max_len,
                rope_theta=self.spec.compress_rope_theta,
                original_seq_len=self.spec.original_seq_len,
                factor=self.spec.rope_factor,
                beta_fast=self.spec.beta_fast,
                beta_slow=self.spec.beta_slow,
            )
        return precompute_dsv41_rope_cos_sin(
            rope_dim=self.rope_dim,
            max_seq_len=self._rope_max_len,
            rope_theta=self.spec.rope_theta,
            original_seq_len=0,
        )

    def _apply(self, fn, recurse: bool = True):
        prev_rope = {
            attr: getattr(self, attr, None)
            for attr in ("rope_cos", "rope_sin", "rope_cos_sin")
        }
        super()._apply(fn, recurse=recurse)
        # Keep RoPE cos/sin buffers strictly FP32 (without BF16 truncation) even
        # when ``model.to(dtype=torch.bfloat16)`` runs.
        need_refresh = False
        for attr in ("rope_cos", "rope_sin", "rope_cos_sin"):
            buf = getattr(self, attr, None)
            if (
                isinstance(buf, torch.Tensor)
                and not buf.is_meta
                and buf.dtype is not torch.float32
            ):
                prev = prev_rope.get(attr)
                if (
                    isinstance(prev, torch.Tensor)
                    and not prev.is_meta
                    and prev.dtype is torch.float32
                ):
                    setattr(
                        self,
                        attr,
                        prev if prev.device == buf.device else prev.to(device=buf.device),
                    )
                else:
                    need_refresh = True
        if need_refresh:
            self.refresh_rope_cache()
        return self

    @torch.no_grad()
    def refresh_rope_cache(self) -> None:
        """Restore CPU-FP32 RoPE tables in place (CUDA-Graph-safe across sleep(2)/wake_up)."""
        if self.rope_cos.is_meta:
            return
        cos_t, sin_t = self._compute_rope_tables_cpu()
        cos_sin_t = torch.cat((cos_t, sin_t), dim=-1).contiguous()
        dev = self.q_norm.device
        for attr, fresh in (
            ("rope_cos", cos_t),
            ("rope_sin", sin_t),
            ("rope_cos_sin", cos_sin_t),
        ):
            cur = getattr(self, attr)
            if cur.device == dev and cur.dtype is torch.float32 and tuple(cur.shape) == tuple(fresh.shape):
                cur.copy_(fresh.to(device=dev, dtype=torch.float32))
            else:
                setattr(self, attr, fresh.to(device=dev, dtype=torch.float32))

    def _resolve_compressed_kv_cache(self) -> DeepseekV41InvariantCompressedKVCache:
        if self.compressed_kv_cache is not None:
            return self.compressed_kv_cache
        assert self.kv_source_prefix is not None
        owner = self._static_forward_context[f"{self.kv_source_prefix}.compressed_kv_cache"]
        assert isinstance(owner, DeepseekV41InvariantCompressedKVCache)
        return owner

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name.startswith("wq_a."):
                self.wq_a.load_tensor(name[len("wq_a.") :], tensor)
                loaded.add("wq_a.weight")
            elif name.startswith("wq_b."):
                self.wq_b.load_tensor(name[len("wq_b.") :], tensor)
                loaded.add("wq_b.weight")
            elif name.startswith("wkv."):
                self.wkv.load_tensor(name[len("wkv.") :], tensor)
                loaded.add("wkv.weight")
            elif name.startswith("wo_a."):
                self.wo_a.load_tensor(name[len("wo_a.") :], tensor)
                loaded.add("wo_a.weight")
            elif name.startswith("wo_b."):
                self.wo_b.load_tensor(name[len("wo_b.") :], tensor)
                loaded.add("wo_b.weight")
            elif name in ("q_norm.weight", "q_norm"):
                if not self.q_norm.is_meta:
                    self.q_norm.data.copy_(
                        tensor.to(device=self.q_norm.device, dtype=torch.bfloat16)
                    )
                loaded.add("q_norm")
            elif name in ("kv_norm.weight", "kv_norm"):
                if not self.kv_norm.is_meta:
                    self.kv_norm.data.copy_(
                        tensor.to(device=self.kv_norm.device, dtype=torch.bfloat16)
                    )
                loaded.add("kv_norm")
            elif name == "attn_sink":
                local = tensor
                if self.tp_size > 1 and int(tensor.shape[0]) == self.n_heads:
                    s = self.tp_rank * self.n_local_heads
                    local = tensor[s : s + self.n_local_heads]
                if not self.attn_sink.is_meta:
                    self.attn_sink.data.copy_(
                        local.to(device=self.attn_sink.device, dtype=torch.float32)
                    )
                loaded.add("attn_sink")
            elif name.startswith("compressor."):
                if self.compressor is not None:
                    sub = name[len("compressor.") :]
                    for k in self.compressor.load_weights([(sub, tensor)]):
                        loaded.add(f"compressor.{k}")
            elif name.startswith("indexer."):
                if self.indexer is not None:
                    sub = name[len("indexer.") :]
                    for k in self.indexer.load_weights([(sub, tensor)]):
                        loaded.add(f"indexer.{k}")
            else:
                raise KeyError(f"Unexpected DeepSeek-V4.1 attention weight {name!r}")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        self.wq_a.refresh_runtime_buffers()
        self.wq_b.refresh_runtime_buffers()
        self.wkv.refresh_runtime_buffers()
        self.wo_a.refresh_runtime_buffers()
        self.wo_b.refresh_runtime_buffers()
        if self.indexer is not None:
            self.indexer.refresh_runtime_buffers()

    def clear_workspace(self) -> None:
        self.shared_state.clear()

    def run_stateful_attention(
        self,
        q_raw: torch.Tensor,
        kv_raw: torch.Tensor,
        x_hidden: torch.Tensor,
        qr_normed: torch.Tensor,
        positions: torch.Tensor,
        output: torch.Tensor,
        *,
        attn_md_map: dict[str, Any] | None,
    ) -> None:
        """Execute stateful paged KV writes, compressor, two-level indexer & CSA2 MQA."""
        t_len = int(q_raw.shape[0])
        if t_len == 0:
            return

        swa_md: DeepseekV41InvariantAttentionMetadata | None = (
            attn_md_map.get(self.swa_cache.layer_name)
            if isinstance(attn_md_map, dict)
            else None
        )
        if swa_md is None or self.swa_cache.kv_cache.numel() == 0:
            # Dummy vLLM profile run (unbound KV cache): write finite zeros.
            output.zero_()
            return

        pos_1d = positions.reshape(-1)
        q_rot = apply_dsv41_interleaved_rope(
            q_raw,
            pos_1d,
            self.rope_cos,
            self.rope_sin,
            rope_dim=self.rope_dim,
            inverse=False,
            cos_sin_cache=self.rope_cos_sin,
        )
        kv_rot = apply_dsv41_interleaved_rope(
            kv_raw,
            pos_1d,
            self.rope_cos,
            self.rope_sin,
            rope_dim=self.rope_dim,
            inverse=False,
            cos_sin_cache=self.rope_cos_sin,
        )
        if self.enable_kv_round:
            try:
                from invariant_kernel.kernels.deepseek_v41.compressor import (
                    round_window_kv_fp8,
                )

                kv_rot = round_window_kv_fp8(kv_rot, enable_kv_round=True)
            except (ImportError, ModuleNotFoundError):
                pass

        # 1. Write current tokens into paged SWA cache & build doc-local window topk.
        dsv41_mqa_write_kv_cache(kv_rot, self.swa_cache.kv_cache, swa_md.slot_mapping[:t_len])
        win_topk_idxs = dsv41_build_window_topk_idxs(
            pos_1d, window_size=self.window_size, doc_local=True
        )

        # 2. SWA-only layers (compress_ratio == 0: layers 0, 1).
        qsl_active = swa_md.query_start_loc[: swa_md.num_reqs + 1]
        if self.compress_ratio == 0:
            attn_out = dsv41_sparse_mqa_forward_paged(
                q_rot,
                self.swa_cache.kv_cache,
                swa_md.block_table,
                swa_md.seq_lens,
                self.attn_sink,
                win_topk_idxs,
                sm_scale=self.scale,
                query_start_loc=qsl_active,
            )
            attn_out = apply_dsv41_interleaved_rope(
                attn_out,
                pos_1d,
                self.rope_cos,
                self.rope_sin,
                rope_dim=self.rope_dim,
                inverse=True,
                cos_sin_cache=self.rope_cos_sin,
            )
            output.copy_(attn_out)
            return

        # 3. Compressed KV + Two-Level Indexer + CSA2 Dual Paged MQA (layers 2..39).
        assert attn_md_map is not None
        cmp_cache_owner = self._resolve_compressed_kv_cache()
        cmp_md: DeepseekV41InvariantAttentionMetadata = attn_md_map[cmp_cache_owner.layer_name]
        cmp_bs = int(cmp_cache_owner.kv_cache.shape[1])
        cmp_seq_lens = (swa_md.seq_lens // self.compress_ratio).to(torch.int32)

        # 3a. KV source layer: run compressor, write compressed KV & indexer K caches.
        if self.is_kv_source:
            assert self.compressor is not None
            state_md = (
                attn_md_map.get(self.compressor.state_cache.layer_name)
                if self.compressor.state_cache is not None
                else None
            )
            latent, _ = self.compressor.step(
                x_hidden,
                pos_1d,
                swa_md.query_start_loc,
                swa_md.num_reqs,
                state_md,
                raw_slot_mapping=swa_md.slot_mapping[:t_len],
            )
            cmp_slots = dsv41_build_compressed_slot_mapping(
                swa_md.slot_mapping[:t_len],
                swa_md.query_start_loc,
                pos_1d,
                cmp_md.block_table,
                cmp_bs,
                self.compress_ratio,
                swa_md.num_reqs,
            )
            rot_pos = (pos_1d - (self.compress_ratio - 1)).clamp(min=0)
            cmp_kv_rot = apply_dsv41_interleaved_rope(
                latent,
                rot_pos,
                self.rope_cos,
                self.rope_sin,
                rope_dim=self.rope_dim,
                inverse=False,
                cos_sin_cache=self.rope_cos_sin,
            )
            if self.enable_kv_round:
                try:
                    from invariant_kernel.kernels.deepseek_v41.compressor import (
                        round_compress_kv_fp4,
                    )

                    cmp_kv_rot = round_compress_kv_fp4(cmp_kv_rot, enable_kv_round=True)
                except (ImportError, ModuleNotFoundError):
                    pass
            dsv41_mqa_write_kv_cache(cmp_kv_rot, cmp_cache_owner.kv_cache, cmp_slots)

            if self.indexer is not None and self.indexer.owns_k:
                idx_write_md: DeepseekV41InvariantAttentionMetadata = attn_md_map[
                    self.indexer.k_cache.layer_name
                ]
                idx_bs = int(self.indexer.k_cache.kv_cache.shape[1])
                idx_slots = dsv41_build_compressed_slot_mapping(
                    swa_md.slot_mapping[:t_len],
                    swa_md.query_start_loc,
                    pos_1d,
                    idx_write_md.block_table,
                    idx_bs,
                    self.compress_ratio,
                    swa_md.num_reqs,
                )
                self.indexer.write_k_cache(
                    latent,
                    pos_1d,
                    idx_slots,
                    self.rope_cos,
                    self.rope_sin,
                    cos_sin_cache=self.rope_cos_sin,
                    enable_kv_round=self.enable_kv_round,
                )

        # 3b. Index source layer: compute topk_indices (& L20 candidate_blocks).
        topk_buf, cand_buf = self.shared_state.ensure_allocated(t_len, q_raw.device)
        if self.is_index_source and self.indexer is not None:
            idx_k_md: DeepseekV41InvariantAttentionMetadata = attn_md_map[
                self.indexer.k_cache.layer_name
            ]
            self.indexer.run_topk(
                qr_normed,
                x_hidden,
                pos_1d,
                self.rope_cos,
                self.rope_sin,
                cos_sin_cache=self.rope_cos_sin,
                k_block_table=idx_k_md.block_table,
                cmp_seq_lens=cmp_seq_lens,
                query_start_loc=swa_md.query_start_loc,
                topk_out=topk_buf,
                cand_buf=cand_buf,
                enable_kv_round=self.enable_kv_round,
            )

        # 3c. CSA2 Dual-Cache Sparse MQA (window 128 + compressed top-512).
        combined_topk = torch.cat((win_topk_idxs, topk_buf[:t_len]), dim=-1)
        attn_out = dsv41_sparse_mqa_forward_paged_dual(
            q_rot,
            self.swa_cache.kv_cache,
            swa_md.block_table,
            swa_md.seq_lens,
            cmp_cache_owner.kv_cache,
            cmp_md.block_table,
            cmp_seq_lens,
            self.attn_sink,
            combined_topk,
            win_k_slots=self.window_size,
            win_idx_offset=0,
            sm_scale=self.scale,
            query_start_loc=qsl_active,
        )
        attn_out = apply_dsv41_interleaved_rope(
            attn_out,
            pos_1d,
            self.rope_cos,
            self.rope_sin,
            rope_dim=self.rope_dim,
            inverse=True,
            cos_sin_cache=self.rope_cos_sin,
        )
        output.copy_(attn_out)

    def forward(
        self,
        positions: torch.Tensor,
        hidden_states: torch.Tensor,
        *,
        reduce_results: bool = True,
    ) -> torch.Tensor:
        t_len = hidden_states.shape[0]
        qr = deepseek_v41_invariant_rms_norm(
            self.wq_a(hidden_states), self.q_norm, self.rms_norm_eps
        )
        q_raw = self.wq_b(qr).view(t_len, self.n_local_heads, self.head_dim)
        kv_raw = deepseek_v41_invariant_rms_norm(
            self.wkv(hidden_states), self.kv_norm, self.rms_norm_eps
        )

        attn_out = hidden_states.new_empty(
            (t_len, self.n_local_heads, self.head_dim), dtype=torch.bfloat16
        )
        if (
            torch.compiler.is_compiling()
            or hidden_states.is_meta
            or (hidden_states.is_cuda and is_forward_context_available())
        ):
            torch.ops.vllm.deepseek_v41_invariant_attention(
                q_raw,
                kv_raw,
                hidden_states,
                qr,
                positions,
                attn_out,
                self.encoded_layer_name,
            )
        else:
            attn_md_map = (
                get_forward_context().attn_metadata
                if is_forward_context_available()
                else None
            )
            self.run_stateful_attention(
                q_raw,
                kv_raw,
                hidden_states,
                qr,
                positions,
                attn_out,
                attn_md_map=attn_md_map if isinstance(attn_md_map, dict) else None,
            )

        z = self.wo_a(attn_out)
        out = self.wo_b(z)
        if reduce_results and self.tp_size > 1:
            out = deepseek_v41_invariant_tp_all_reduce(out, self.tp_size)
        return out


__all__ = [
    "DeepseekV41AttentionSharedState",
    "DeepseekV41InvariantAttention",
    "DeepseekV41InvariantAttentionMetadata",
    "DeepseekV41InvariantCompressedKVBackend",
    "DeepseekV41InvariantCompressedKVCache",
    "DeepseekV41InvariantCompressor",
    "DeepseekV41InvariantCompressorStateBackend",
    "DeepseekV41InvariantCompressorStateCache",
    "DeepseekV41InvariantGroupedWoA",
    "DeepseekV41InvariantIndexer",
    "DeepseekV41InvariantIndexerKBackend",
    "DeepseekV41InvariantIndexerKCache",
    "DeepseekV41InvariantMetadataBuilder",
    "DeepseekV41InvariantSWABackend",
    "DeepseekV41InvariantSWACache",
    "apply_dsv41_interleaved_rope",
    "deepseek_v41_invariant_tp_all_reduce",
    "precompute_dsv41_rope_cos_sin",
]
