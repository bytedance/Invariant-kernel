# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""GLM-5.3 batch-invariant DSA Lightning Indexer & Sparse MLA attention for vLLM.

Implements stateless, zero-host-sync, 100% CUDA Graph-safe vLLM V1/V2 attention
backends and layer modules for GLM-5.3:

* ``Glm5InvariantIndexerBackend`` + ``Glm5InvariantIndexerKCache``:
  BF16 ``[num_blocks, block_size, 128]`` paged indexer K-cache via
  ``MLAAttentionSpec(..., cache_role=SparseCacheRole.INDEXER)``, writing keys via
  ``glm5_indexer_write_k_cache`` and selecting canonical ascending Top-K indices
  via ``glm5_indexer_topk_paged``.
* ``Glm5InvariantSparseMLABackend`` + ``Glm5InvariantMLACache``:
  BF16 ``[num_blocks, block_size, 576]`` paged MLA compressed KV cache via
  ``MLAAttentionSpec(..., cache_role=SparseCacheRole.SPARSE)``, writing
  ``(c_kv, k_pe)`` via ``glm5_mla_write_kv_cache`` and executing absorbed Sparse
  MLA via ``glm5_sparse_mla_forward_paged``.
* ``Glm5InvariantAttention``:
  Full GLM-5.3 MLA + IndexShare (``indexer_types[i] in {"full", "shared"}``),
  always-BF16 ``kv_a_proj_with_mqa`` / absorbed ``kv_b_proj`` (``W_UK``, ``W_UV``
  fixed-address GPU buffers refreshed in-place across ``load_weights`` and
  ``sleep(2)/wake_up``) / indexer projections, and FP8-or-BF16 ``q_a_proj``,
  ``q_b_proj``, ``o_proj``.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from typing import Any

import torch
from torch import nn

from vllm.config import VllmConfig
from vllm.model_executor.layers.attention_layer_base import AttentionLayerBase
from vllm.utils.torch_utils import _encode_layer_name
from vllm.v1.attention.backend import (
    AttentionBackend,
    AttentionCGSupport,
    AttentionImplBase,
    AttentionMetadataBuilder,
    CommonAttentionMetadata,
    MultipleOf,
)
from vllm.v1.kv_cache_interface import (
    KVCacheLayout,
    KVCacheSpec,
    MLAAttentionSpec,
    SparseCacheRole,
    get_kv_quant_mode,
)

from ..fp8_weights import register_discardable_weight_attrs
from .config import compute_glm5_mla_scale
from .moe import Glm5InvariantLinear
from .operators import (
    glm5_invariant_bf16_attn_prep_full,
    glm5_invariant_bf16_attn_prep_shared,
    glm5_invariant_fp8_attn_prep_full,
    glm5_invariant_fp8_attn_prep_shared,
    glm5_invariant_indexer,
    glm5_invariant_mla_project_v,
    glm5_invariant_sparse_mla,
)


@dataclass
class Glm5InvariantAttentionMetadata:
    """View-only per-step metadata for GLM-5.3 paged Indexer and Sparse MLA."""

    num_actual_tokens: int
    num_reqs: int
    max_query_len: int
    max_seq_len: int
    block_table: torch.Tensor
    seq_lens: torch.Tensor
    query_start_loc: torch.Tensor
    slot_mapping: torch.Tensor


class Glm5InvariantMetadataBuilder(
    AttentionMetadataBuilder[Glm5InvariantAttentionMetadata]
):
    """Stateless, zero-host-sync metadata builder supporting FULL & PIECEWISE CG."""

    _cudagraph_support = AttentionCGSupport.ALWAYS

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
    ) -> Glm5InvariantAttentionMetadata:
        del common_prefix_len, fast_build
        num_reqs = int(common_attn_metadata.num_reqs)
        return Glm5InvariantAttentionMetadata(
            num_actual_tokens=int(common_attn_metadata.num_actual_tokens),
            num_reqs=num_reqs,
            max_query_len=int(common_attn_metadata.max_query_len),
            max_seq_len=int(common_attn_metadata.max_seq_len),
            block_table=common_attn_metadata.block_table_tensor[:num_reqs],
            seq_lens=common_attn_metadata.seq_lens[:num_reqs],
            query_start_loc=common_attn_metadata.query_start_loc[: num_reqs + 1],
            slot_mapping=common_attn_metadata.slot_mapping,
        )


class _Glm5InvariantAttentionImpl(AttentionImplBase):
    """No-op backend impl placeholder; execution runs via custom splitting ops."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        del args, kwargs

    def forward(self, *args: Any, **kwargs: Any) -> torch.Tensor:
        raise RuntimeError(
            "GLM-5.3 invariant attention executes via vllm::glm5_invariant_indexer "
            "and vllm::glm5_invariant_sparse_mla custom ops."
        )


class _Glm5InvariantBaseBackend(AttentionBackend):
    """Shared vLLM AttentionBackend capabilities for GLM-5.3 BF16 paged caches."""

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

    @staticmethod
    def get_impl_cls() -> type[AttentionImplBase]:
        return _Glm5InvariantAttentionImpl

    @staticmethod
    def get_builder_cls() -> type[Glm5InvariantMetadataBuilder]:
        return Glm5InvariantMetadataBuilder


class Glm5InvariantIndexerBackend(_Glm5InvariantBaseBackend):
    """vLLM AttentionBackend for GLM-5.3 BF16 paged Lightning Indexer K-cache."""

    @staticmethod
    def get_name() -> str:
        return "GLM5_INVARIANT_INDEXER"

    @classmethod
    def get_supported_head_sizes(cls) -> list[int]:
        return [32, 64, 128]


class Glm5InvariantSparseMLABackend(_Glm5InvariantBaseBackend):
    """vLLM AttentionBackend for GLM-5.3 BF16 paged absorbed Sparse MLA cache."""

    @staticmethod
    def get_name() -> str:
        return "GLM5_INVARIANT_SPARSE_MLA"

    @classmethod
    def is_sparse(cls) -> bool:
        return True


def _squeeze_mla_kv_cache(kv_cache: torch.Tensor, head_size: int) -> torch.Tensor:
    """Normalize vLLM's ``[B, 1, N, D]`` or ``[B, N, 1, D]`` view to ``[B, N, D]``."""
    view = kv_cache
    if view.ndim == 4:
        if int(view.shape[1]) == 1:
            view = view.squeeze(1)
        elif int(view.shape[2]) == 1:
            view = view.squeeze(2)
    if view.ndim != 3 or int(view.shape[2]) != head_size:
        raise RuntimeError(
            f"Expected 3D [num_blocks, block_size, {head_size}] BF16 KV cache, "
            f"got shape {tuple(kv_cache.shape)} (normalized {tuple(view.shape)})"
        )
    if view.dtype is not torch.bfloat16:
        raise RuntimeError(
            f"GLM-5.3 batch-invariant KV cache must be torch.bfloat16, got {view.dtype}"
        )
    return view


class Glm5InvariantIndexerKCache(nn.Module, AttentionLayerBase):
    """Engine-owned paged BF16 K-cache for a ``full`` GLM-5.3 DSA Indexer layer."""

    def __init__(
        self,
        *,
        head_dim: int,
        index_topk: int,
        sm_scale: float,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_size = int(head_dim)
        self.index_topk = int(index_topk)
        self.sm_scale = float(sm_scale)
        self.layer_name = prefix
        self.encoded_layer_name = _encode_layer_name(prefix)
        self.kv_cache = torch.tensor([])
        self.impl = _Glm5InvariantAttentionImpl()
        self.num_heads = 1

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate GLM-5.3 indexer layer name: {prefix}")
        static_ctx[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = _squeeze_mla_kv_cache(kv_cache, self.head_size)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return MLAAttentionSpec(
            block_size=int(vllm_config.cache_config.block_size),
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_size,
            dtype=torch.bfloat16,
            cache_dtype_str="bfloat16",
            kv_quant_mode=get_kv_quant_mode("bfloat16"),
            cache_role=SparseCacheRole.INDEXER,
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> Any:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        spec = self.get_kv_cache_spec(vllm_config)
        layer_config = getattr(FullAttentionManager, "layer_config", None)
        if callable(layer_config):
            return layer_config(spec)
        return spec

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Glm5InvariantIndexerBackend

    def run_indexer(
        self,
        q: torch.Tensor,
        k: torch.Tensor,
        weights_fp32: torch.Tensor,
        topk_out: torch.Tensor,
        attn_metadata: Glm5InvariantAttentionMetadata,
        slot_mapping: torch.Tensor,
    ) -> None:
        from invariant_kernel.kernels.glm5.indexer import (
            glm5_indexer_topk_paged,
            glm5_indexer_write_k_cache,
        )

        total_tokens = int(q.shape[0])
        n_tok = min(total_tokens, int(attn_metadata.num_actual_tokens))
        if n_tok <= 0:
            topk_out.fill_(-1)
            return

        k_act = k[:n_tok] if n_tok < total_tokens else k
        q_act = q[:n_tok] if n_tok < total_tokens else q
        w_act = weights_fp32[:n_tok] if n_tok < total_tokens else weights_fp32
        slots_act = slot_mapping[:n_tok] if int(slot_mapping.shape[0]) > n_tok else slot_mapping

        glm5_indexer_write_k_cache(k_act, self.kv_cache, slots_act)

        is_uniform_decode = (
            attn_metadata.max_query_len == 1 and n_tok == attn_metadata.num_reqs
        )
        cu_q = None if is_uniform_decode else attn_metadata.query_start_loc
        indices = glm5_indexer_topk_paged(
            q_act,
            self.kv_cache,
            w_act,
            attn_metadata.block_table,
            attn_metadata.seq_lens,
            q_positions=None,
            top_k=self.index_topk,
            sm_scale=self.sm_scale,
            cu_seqlens_q=cu_q,
        )
        if n_tok < total_tokens:
            topk_out[:n_tok].copy_(indices)
            topk_out[n_tok:].fill_(-1)
        else:
            topk_out.copy_(indices)

    def forward(self) -> None:
        return None


class Glm5InvariantMLACache(nn.Module, AttentionLayerBase):
    """Engine-owned paged BF16 MLA latent KV cache ``[B, N, 576]``."""

    def __init__(
        self,
        *,
        head_size: int,
        num_local_heads: int,
        sm_scale: float,
        vllm_config: VllmConfig,
        prefix: str,
    ) -> None:
        super().__init__()
        self.head_size = int(head_size)
        self.num_heads = int(num_local_heads)
        self.sm_scale = float(sm_scale)
        self.layer_name = prefix
        self.encoded_layer_name = _encode_layer_name(prefix)
        self.kv_cache = torch.tensor([])
        self.impl = _Glm5InvariantAttentionImpl()

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate GLM-5.3 MLA layer name: {prefix}")
        static_ctx[prefix] = self

    def bind_kv_cache(self, kv_cache: torch.Tensor) -> None:
        self.kv_cache = _squeeze_mla_kv_cache(kv_cache, self.head_size)

    def get_kv_cache_spec(self, vllm_config: VllmConfig) -> KVCacheSpec:
        return MLAAttentionSpec(
            block_size=int(vllm_config.cache_config.block_size),
            num_kv_heads=1,
            max_tp_shards=1,
            head_size=self.head_size,
            dtype=torch.bfloat16,
            cache_dtype_str="bfloat16",
            kv_quant_mode=get_kv_quant_mode("bfloat16"),
            cache_role=SparseCacheRole.SPARSE,
            is_index_group_leader=False,
        )

    def get_kv_cache_config(self, vllm_config: VllmConfig) -> Any:
        from vllm.v1.core.single_type_kv_cache_manager import FullAttentionManager

        spec = self.get_kv_cache_spec(vllm_config)
        layer_config = getattr(FullAttentionManager, "layer_config", None)
        if callable(layer_config):
            return layer_config(spec)
        return spec

    def get_attn_backend(self) -> type[AttentionBackend]:
        return Glm5InvariantSparseMLABackend

    def run_sparse_mla(
        self,
        q_nope: torch.Tensor,
        q_pe: torch.Tensor,
        c_kv: torch.Tensor,
        k_pe: torch.Tensor,
        topk_indices: torch.Tensor,
        output: torch.Tensor,
        attn_metadata: Glm5InvariantAttentionMetadata,
        slot_mapping: torch.Tensor,
    ) -> None:
        from invariant_kernel.kernels.glm5.sparse_mla import (
            glm5_mla_write_kv_cache,
            glm5_sparse_mla_forward_paged,
        )

        total_tokens = int(q_nope.shape[0])
        n_tok = min(total_tokens, int(attn_metadata.num_actual_tokens))
        if n_tok <= 0:
            output.zero_()
            return

        if n_tok < total_tokens:
            q_nope_act = q_nope[:n_tok]
            q_pe_act = q_pe[:n_tok]
            c_kv_act = c_kv[:n_tok]
            k_pe_act = k_pe[:n_tok]
            topk_act = topk_indices[:n_tok]
        else:
            q_nope_act = q_nope
            q_pe_act = q_pe
            c_kv_act = c_kv
            k_pe_act = k_pe
            topk_act = topk_indices
        slots_act = slot_mapping[:n_tok] if int(slot_mapping.shape[0]) > n_tok else slot_mapping

        glm5_mla_write_kv_cache(c_kv_act, k_pe_act, self.kv_cache, slots_act)

        is_uniform_decode = (
            attn_metadata.max_query_len == 1 and n_tok == attn_metadata.num_reqs
        )
        q_start_loc = None if is_uniform_decode else attn_metadata.query_start_loc
        out = glm5_sparse_mla_forward_paged(
            q_nope_act,
            q_pe_act,
            self.kv_cache,
            attn_metadata.block_table,
            attn_metadata.seq_lens,
            topk_act,
            self.sm_scale,
            query_start_loc=q_start_loc,
        )
        if n_tok < total_tokens:
            output[:n_tok].copy_(out)
            output[n_tok:].zero_()
        else:
            output.copy_(out)

    def forward(self) -> None:
        return None


class Glm5InvariantIndexer(nn.Module):
    """Full-precision (BF16/FP32) GLM-5.3 DSA Lightning Indexer module."""

    def __init__(
        self,
        config: Any,
        vllm_config: VllmConfig,
        *,
        prefix: str,
    ) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.q_lora_rank = int(config.q_lora_rank)
        self.n_heads = int(config.index_n_heads)
        self.head_dim = int(config.index_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        self.index_topk = int(config.index_topk)
        self.softmax_scale = float(self.head_dim) ** -0.5
        self.weights_scale = float(self.n_heads) ** -0.5
        self.k_norm_eps = 1e-6

        # Indexer projections stay strictly high-precision (BF16/FP32) even in FP8 mode.
        self.wq_b = Glm5InvariantLinear(
            self.q_lora_rank,
            self.n_heads * self.head_dim,
            fp8_w8a8=False,
            shard_mode="replicated",
        )
        self.wk = Glm5InvariantLinear(
            self.hidden_size,
            self.head_dim,
            fp8_w8a8=False,
            shard_mode="replicated",
        )
        self.k_norm = nn.LayerNorm(self.head_dim, eps=self.k_norm_eps, dtype=torch.bfloat16)
        self.k_norm.weight.requires_grad_(False)
        self.k_norm.bias.requires_grad_(False)

        # Keep weights_proj in FP32 so FSDP2 FP32 master weights published during
        # RL never lose precision; BF16 checkpoint loads are lossless in FP32.
        self.weights_proj = nn.Linear(
            self.hidden_size, self.n_heads, bias=False, dtype=torch.float32
        )
        self.weights_proj.weight.requires_grad_(False)

        self.k_cache = Glm5InvariantIndexerKCache(
            head_dim=self.head_dim,
            index_topk=self.index_topk,
            sm_scale=self.softmax_scale,
            vllm_config=vllm_config,
            prefix=f"{prefix}.k_cache",
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name == "wq_b.weight":
                self.wq_b.load_weight_tensor(tensor)
                loaded.add(name)
            elif name == "wk.weight":
                self.wk.load_weight_tensor(tensor)
                loaded.add(name)
            elif name == "k_norm.weight":
                if not self.k_norm.weight.is_meta:
                    self.k_norm.weight.data.copy_(
                        tensor.to(device=self.k_norm.weight.device, dtype=self.k_norm.weight.dtype)
                    )
                loaded.add(name)
            elif name == "k_norm.bias":
                if not self.k_norm.bias.is_meta:
                    self.k_norm.bias.data.copy_(
                        tensor.to(device=self.k_norm.bias.device, dtype=self.k_norm.bias.dtype)
                    )
                loaded.add(name)
            elif name == "weights_proj.weight":
                if not self.weights_proj.weight.is_meta:
                    self.weights_proj.weight.data.copy_(
                        tensor.to(device=self.weights_proj.weight.device, dtype=torch.float32)
                    )
                loaded.add(name)
            else:
                raise KeyError(f"Unexpected GLM-5.3 indexer weight name {name!r}")
        return loaded


class Glm5InvariantAttention(nn.Module):
    """GLM-5.3 absorbed Sparse MLA attention with IndexShare & FP8/BF16 split."""

    def __init__(
        self,
        config: Any,
        vllm_config: VllmConfig,
        *,
        layer_idx: int,
        has_indexer: bool,
        fp8_w8a8: bool = False,
        fp8_use_ue8m0: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
        prefix: str = "",
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.has_indexer = bool(has_indexer)
        self.hidden_size = int(config.hidden_size)
        self.num_heads = int(config.num_attention_heads)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.num_local_heads = self.num_heads // self.tp_size
        self.q_lora_rank = int(config.q_lora_rank)
        self.kv_lora_rank = int(config.kv_lora_rank)
        self.qk_nope_head_dim = int(config.qk_nope_head_dim)
        self.qk_rope_head_dim = int(config.qk_rope_head_dim)
        self.qk_head_dim = self.qk_nope_head_dim + self.qk_rope_head_dim
        self.v_head_dim = int(config.v_head_dim)
        # Official HF/VeOmni GlmMoeDsaAttention constructs q_a_layernorm and
        # kv_a_layernorm with GlmMoeDsaRMSNorm's default eps=1e-6 (whereas
        # input_layernorm, post_attention_layernorm, and model.norm pass
        # config.rms_norm_eps=1e-5).
        self.mla_norm_eps = 1e-6
        self.sm_scale = compute_glm5_mla_scale(config)
        self._fp8_w8a8 = bool(fp8_w8a8)
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)

        # 128-aligned MLA projections follow FP8 W8A8 policy when enabled.
        self.q_a_proj = Glm5InvariantLinear(
            self.hidden_size,
            self.q_lora_rank,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            shard_mode="replicated",
        )
        self.q_a_layernorm = nn.Module()
        self.q_a_layernorm.weight = nn.Parameter(
            torch.ones(self.q_lora_rank, dtype=torch.bfloat16), requires_grad=False
        )
        self.q_b_proj = Glm5InvariantLinear(
            self.q_lora_rank,
            self.num_heads * self.qk_head_dim,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            shard_mode="column",
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
        )

        # kv_a_proj_with_mqa (576 non-128 aligned) & absorbed kv_b_proj stay BF16.
        self.kv_a_proj_with_mqa = Glm5InvariantLinear(
            self.hidden_size,
            self.kv_lora_rank + self.qk_rope_head_dim,
            fp8_w8a8=False,
            shard_mode="replicated",
        )
        self.kv_a_layernorm = nn.Module()
        self.kv_a_layernorm.weight = nn.Parameter(
            torch.ones(self.kv_lora_rank, dtype=torch.bfloat16), requires_grad=False
        )
        self._kv_b_local_out = self.num_local_heads * (
            self.qk_nope_head_dim + self.v_head_dim
        )
        self.kv_b_proj = nn.Linear(
            self.kv_lora_rank,
            self._kv_b_local_out,
            bias=False,
            dtype=torch.bfloat16,
        )
        self.kv_b_proj.weight.requires_grad_(False)

        # Fixed-address absorbed projection tensors refreshed in-place on load/wake.
        self.register_buffer(
            "_w_uk",
            torch.empty(
                (self.num_local_heads, self.qk_nope_head_dim, self.kv_lora_rank),
                dtype=torch.bfloat16,
            ),
            persistent=False,
        )
        self.register_buffer(
            "_w_uv",
            torch.empty(
                (self.num_local_heads, self.kv_lora_rank, self.v_head_dim),
                dtype=torch.bfloat16,
            ),
            persistent=False,
        )
        register_discardable_weight_attrs(
            self,
            ("_w_uk", "_w_uv"),
            depends_on_params=("kv_b_proj.weight",),
        )
        self._kv_b_ready = False

        self.o_proj = Glm5InvariantLinear(
            self.num_heads * self.v_head_dim,
            self.hidden_size,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            shard_mode="row",
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            reduce_results=True,
        )

        self.indexer: Glm5InvariantIndexer | None = (
            Glm5InvariantIndexer(config, vllm_config, prefix=f"{prefix}.indexer")
            if self.has_indexer
            else None
        )
        self.mla_cache = Glm5InvariantMLACache(
            head_size=self.kv_lora_rank + self.qk_rope_head_dim,
            num_local_heads=self.num_local_heads,
            sm_scale=self.sm_scale,
            vllm_config=vllm_config,
            prefix=f"{prefix}.mla",
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name == "q_a_proj.weight":
                self.q_a_proj.load_weight_tensor(tensor)
                loaded.add(name)
            elif name == "q_a_layernorm.weight":
                if not self.q_a_layernorm.weight.is_meta:
                    self.q_a_layernorm.weight.data.copy_(
                        tensor.to(
                            device=self.q_a_layernorm.weight.device,
                            dtype=self.q_a_layernorm.weight.dtype,
                        )
                    )
                loaded.add(name)
            elif name == "q_b_proj.weight":
                self.q_b_proj.load_weight_tensor(tensor)
                loaded.add(name)
            elif name == "kv_a_proj_with_mqa.weight":
                self.kv_a_proj_with_mqa.load_weight_tensor(tensor)
                loaded.add(name)
            elif name == "kv_a_layernorm.weight":
                if not self.kv_a_layernorm.weight.is_meta:
                    self.kv_a_layernorm.weight.data.copy_(
                        tensor.to(
                            device=self.kv_a_layernorm.weight.device,
                            dtype=self.kv_a_layernorm.weight.dtype,
                        )
                    )
                loaded.add(name)
            elif name == "kv_b_proj.weight":
                local = tensor
                if self.tp_size > 1 and int(tensor.shape[0]) != self._kv_b_local_out:
                    start = self.tp_rank * self._kv_b_local_out
                    local = tensor[start : start + self._kv_b_local_out, :]
                if not self.kv_b_proj.weight.is_meta:
                    self.kv_b_proj.weight.data.copy_(
                        local.to(
                            device=self.kv_b_proj.weight.device,
                            dtype=self.kv_b_proj.weight.dtype,
                        )
                    )
                self._kv_b_ready = False
                loaded.add(name)
            elif name == "o_proj.weight":
                self.o_proj.load_weight_tensor(tensor)
                loaded.add(name)
            elif name.startswith("indexer."):
                if self.indexer is None:
                    # Shared IndexShare layers safely ignore unused indexer weights if present.
                    loaded.add(name)
                    continue
                sub = name[len("indexer.") :]
                for key in self.indexer.load_weights([(sub, tensor)]):
                    loaded.add(f"indexer.{key}")
            else:
                raise KeyError(f"Unexpected GLM-5.3 attention weight name {name!r}")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        self.q_a_proj.refresh_runtime_buffers()
        self.q_b_proj.refresh_runtime_buffers()
        self.kv_a_proj_with_mqa.refresh_runtime_buffers()
        self.o_proj.refresh_runtime_buffers()
        if not self.kv_b_proj.weight.is_meta:
            w = self.kv_b_proj.weight.detach().view(
                self.num_local_heads,
                self.qk_nope_head_dim + self.v_head_dim,
                self.kv_lora_rank,
            )
            w_uk_src = w[:, : self.qk_nope_head_dim, :].contiguous()
            w_uv_src = w[:, self.qk_nope_head_dim :, :].transpose(1, 2).contiguous()
            if self._w_uk.is_meta or self._w_uk.device != w.device:
                self._w_uk = w_uk_src.clone()
                self._w_uv = w_uv_src.clone()
            else:
                self._w_uk.copy_(w_uk_src)
                self._w_uv.copy_(w_uv_src)
            self._kv_b_ready = True

    def mark_weights_updated(self) -> None:
        self._kv_b_ready = False

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        prev_topk_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if not self._kv_b_ready:
            if torch.compiler.is_compiling():
                raise RuntimeError(
                    f"GLM-5.3 layer {self.layer_idx} absorbed attention buffers (_w_uk/_w_uv) "
                    "are not ready during torch.compile; call process_weights_after_loading() "
                    "or refresh_runtime_buffers() first."
                )
            self.refresh_runtime_buffers()
            if not self._kv_b_ready:
                raise RuntimeError(
                    f"GLM-5.3 layer {self.layer_idx} absorbed attention buffers (_w_uk/_w_uv) "
                    "could not be initialized before forward()."
                )
        num_tokens = hidden_states.shape[0]
        if self.indexer is not None:
            idx = self.indexer
            if self._fp8_w8a8:
                assert (
                    self.q_a_proj._fp8_weight is not None
                    and self.q_a_proj._fp8_scale is not None
                    and self.q_b_proj._fp8_weight is not None
                    and self.q_b_proj._fp8_scale is not None
                )
                (
                    q_nope_absorbed,
                    q_pe,
                    c_kv,
                    k_pe,
                    idx_q,
                    idx_k,
                    idx_weights,
                ) = glm5_invariant_fp8_attn_prep_full(
                    hidden_states,
                    positions,
                    cos_sin_cache,
                    self.q_a_proj._fp8_weight,
                    self.q_a_proj._fp8_scale,
                    self.q_a_layernorm.weight,
                    self.q_b_proj._fp8_weight,
                    self.q_b_proj._fp8_scale,
                    self.kv_a_proj_with_mqa.weight,
                    self.kv_a_layernorm.weight,
                    self._w_uk,
                    idx.wq_b.weight,
                    idx.wk.weight,
                    idx.k_norm.weight,
                    idx.k_norm.bias,
                    idx.weights_proj.weight,
                    num_local_heads=self.num_local_heads,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    kv_lora_rank=self.kv_lora_rank,
                    mla_norm_eps=self.mla_norm_eps,
                    use_ue8m0=self._fp8_use_ue8m0,
                    idx_n_heads=idx.n_heads,
                    idx_head_dim=idx.head_dim,
                    idx_k_norm_eps=idx.k_norm_eps,
                    idx_weights_scale=idx.weights_scale,
                )
            else:
                (
                    q_nope_absorbed,
                    q_pe,
                    c_kv,
                    k_pe,
                    idx_q,
                    idx_k,
                    idx_weights,
                ) = glm5_invariant_bf16_attn_prep_full(
                    hidden_states,
                    positions,
                    cos_sin_cache,
                    self.q_a_proj.weight,
                    self.q_a_layernorm.weight,
                    self.q_b_proj.weight,
                    self.kv_a_proj_with_mqa.weight,
                    self.kv_a_layernorm.weight,
                    self._w_uk,
                    idx.wq_b.weight,
                    idx.wk.weight,
                    idx.k_norm.weight,
                    idx.k_norm.bias,
                    idx.weights_proj.weight,
                    num_local_heads=self.num_local_heads,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    kv_lora_rank=self.kv_lora_rank,
                    mla_norm_eps=self.mla_norm_eps,
                    idx_n_heads=idx.n_heads,
                    idx_head_dim=idx.head_dim,
                    idx_k_norm_eps=idx.k_norm_eps,
                    idx_weights_scale=idx.weights_scale,
                )
            topk_indices = glm5_invariant_indexer(
                idx_q,
                idx_k,
                idx_weights,
                idx.index_topk,
                idx.k_cache.encoded_layer_name,
            )
        else:
            if prev_topk_indices is None:
                raise RuntimeError(
                    f"GLM-5.3 layer {self.layer_idx} has indexer_type='shared' "
                    "but received no topk_indices from a preceding 'full' layer."
                )
            if self._fp8_w8a8:
                assert (
                    self.q_a_proj._fp8_weight is not None
                    and self.q_a_proj._fp8_scale is not None
                    and self.q_b_proj._fp8_weight is not None
                    and self.q_b_proj._fp8_scale is not None
                )
                q_nope_absorbed, q_pe, c_kv, k_pe = glm5_invariant_fp8_attn_prep_shared(
                    hidden_states,
                    positions,
                    cos_sin_cache,
                    self.q_a_proj._fp8_weight,
                    self.q_a_proj._fp8_scale,
                    self.q_a_layernorm.weight,
                    self.q_b_proj._fp8_weight,
                    self.q_b_proj._fp8_scale,
                    self.kv_a_proj_with_mqa.weight,
                    self.kv_a_layernorm.weight,
                    self._w_uk,
                    num_local_heads=self.num_local_heads,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    kv_lora_rank=self.kv_lora_rank,
                    mla_norm_eps=self.mla_norm_eps,
                    use_ue8m0=self._fp8_use_ue8m0,
                )
            else:
                q_nope_absorbed, q_pe, c_kv, k_pe = glm5_invariant_bf16_attn_prep_shared(
                    hidden_states,
                    positions,
                    cos_sin_cache,
                    self.q_a_proj.weight,
                    self.q_a_layernorm.weight,
                    self.q_b_proj.weight,
                    self.kv_a_proj_with_mqa.weight,
                    self.kv_a_layernorm.weight,
                    self._w_uk,
                    num_local_heads=self.num_local_heads,
                    qk_nope_head_dim=self.qk_nope_head_dim,
                    qk_rope_head_dim=self.qk_rope_head_dim,
                    kv_lora_rank=self.kv_lora_rank,
                    mla_norm_eps=self.mla_norm_eps,
                )
            topk_indices = prev_topk_indices

        attn_latent = glm5_invariant_sparse_mla(
            q_nope_absorbed,
            q_pe,
            c_kv,
            k_pe,
            topk_indices,
            self.mla_cache.encoded_layer_name,
        )
        attn_v = glm5_invariant_mla_project_v(attn_latent, self._w_uv)
        attn_out = self.o_proj(
            attn_v.reshape(num_tokens, self.num_local_heads * self.v_head_dim)
        )
        return attn_out, topk_indices


__all__ = [
    "Glm5InvariantAttention",
    "Glm5InvariantAttentionMetadata",
    "Glm5InvariantIndexer",
    "Glm5InvariantIndexerBackend",
    "Glm5InvariantIndexerKCache",
    "Glm5InvariantMLACache",
    "Glm5InvariantMetadataBuilder",
    "Glm5InvariantSparseMLABackend",
]
