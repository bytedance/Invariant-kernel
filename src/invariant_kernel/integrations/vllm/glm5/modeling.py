# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Batch-invariant vLLM 0.32.0 ``GlmMoeDsaForCausalLM`` model for GLM-5.3.

Implements exact 0-ULP ``P == D == F`` parity with the VeOmni/HF GLM-5.3
training stack in both BF16-control and FP8 W8A8 primary modes:

* Enforces ``kv_cache_dtype="bfloat16"`` (fail-closed on FP8/quantized KV cache).
* Supports ``IndexShare`` (``indexer_types[i] in {"full", "shared"}``),
  forwarding ``topk_indices`` from each ``full`` layer to subsequent ``shared``
  layers through ``VLLM_COMPILE (mode=3)`` + ``FULL_AND_PIECEWISE`` CUDA Graphs.
* Loads both split 2D per-expert HF safetensors and canonical fused 3D
  VeOmni/FSDP2 expert weights (and supports ``sleep(2)`` / ``wake_up`` reloads
  with fixed-address FP8, ``W_UK``/``W_UV``, and FP32 RoPE cache buffers).
* Supports ``TP >= 1`` and ``EP >= 1`` cleanly.
"""

from __future__ import annotations

from collections.abc import Iterable
import re
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.models.utils import maybe_prefix

from .attention import Glm5InvariantAttention
from ..symm_p2p import init_model_tp_comm, model_tp_all_gather_fast
from .config import (
    glm5_fp8_policy,
    resolve_glm5_layer_types,
    resolve_glm5_rope_theta,
    validate_glm5_contract,
)
from .moe import (
    Glm5InvariantLinear,
    Glm5InvariantMLP,
    Glm5InvariantMoE,
    get_ep_rank_and_size,
    get_tp_rank_and_size,
    tp_all_reduce,
)
from .operators import glm5_invariant_add_rms_norm, glm5_invariant_rms_norm

_LAYER_KEY_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")


class Glm5InvariantEmbedding(nn.Module):
    """Vocab embedding supporting ``TP=1`` and ``TP>1`` with exact BF16 lookup."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.full_vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        if self.full_vocab_size % self.tp_size != 0:
            raise ValueError(
                f"vocab_size={self.full_vocab_size} not divisible by tp_size={self.tp_size}"
            )
        self.local_vocab_size = self.full_vocab_size // self.tp_size
        self.vocab_start = self.tp_rank * self.local_vocab_size
        self.vocab_end = self.vocab_start + self.local_vocab_size
        self.weight = nn.Parameter(
            torch.empty((self.local_vocab_size, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )

    @torch.no_grad()
    def load_weight_tensor(self, tensor: torch.Tensor) -> None:
        local = tensor
        if self.tp_size > 1 and int(tensor.shape[0]) == self.full_vocab_size:
            local = tensor[self.vocab_start : self.vocab_end, :]
        if not self.weight.is_meta:
            self.weight.data.copy_(
                local.to(device=self.weight.device, dtype=self.weight.dtype)
            )

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.tp_size <= 1:
            return F.embedding(input_ids, self.weight)
        mask = (input_ids >= self.vocab_start) & (input_ids < self.vocab_end)
        local_ids = torch.where(
            mask, input_ids - self.vocab_start, torch.zeros_like(input_ids)
        )
        out = F.embedding(local_ids, self.weight)
        out = out * mask.unsqueeze(-1).to(out.dtype)
        return tp_all_reduce(out, self.tp_size)


class GlmMoeDsaDecoderLayer(nn.Module):
    """Single GLM-5.3 decoder layer (MLA + IndexShare, Dense MLP or MoE)."""

    def __init__(
        self,
        config: Any,
        vllm_config: VllmConfig,
        *,
        layer_idx: int,
        indexer_type: str,
        mlp_layer_type: str,
        fp8_w8a8: bool,
        fp8_use_ue8m0: bool,
        tp_rank: int,
        tp_size: int,
        ep_rank: int,
        ep_size: int,
        enable_ep: bool,
        prefix: str,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.indexer_type = str(indexer_type)
        self.mlp_layer_type = str(mlp_layer_type)
        self.hidden_size = int(config.hidden_size)
        self.rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-5))

        self.input_layernorm = nn.Module()
        self.input_layernorm.weight = nn.Parameter(
            torch.ones(self.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.self_attn = Glm5InvariantAttention(
            config,
            vllm_config,
            layer_idx=self.layer_idx,
            has_indexer=(self.indexer_type == "full"),
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            tp_rank=tp_rank,
            tp_size=tp_size,
            prefix=f"{prefix}.self_attn",
        )
        self.post_attention_layernorm = nn.Module()
        self.post_attention_layernorm.weight = nn.Parameter(
            torch.ones(self.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )
        self.mlp: Glm5InvariantMLP | Glm5InvariantMoE
        if self.mlp_layer_type == "sparse":
            self.mlp = Glm5InvariantMoE(
                config,
                fp8_w8a8=fp8_w8a8,
                fp8_use_ue8m0=fp8_use_ue8m0,
                tp_rank=tp_rank,
                tp_size=tp_size,
                ep_rank=ep_rank,
                ep_size=ep_size,
                enable_ep=enable_ep,
            )
        else:
            self.mlp = Glm5InvariantMLP(
                self.hidden_size,
                int(config.intermediate_size),
                fp8_w8a8=fp8_w8a8,
                fp8_use_ue8m0=fp8_use_ue8m0,
                tp_rank=tp_rank,
                tp_size=tp_size,
                reduce_results=True,
            )

    def forward(
        self,
        hidden_states: torch.Tensor,
        positions: torch.Tensor,
        cos_sin_cache: torch.Tensor,
        prev_topk_indices: torch.Tensor | None = None,
        residual: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if residual is None:
            residual = hidden_states
            normed = glm5_invariant_rms_norm(
                hidden_states, self.input_layernorm.weight, self.rms_norm_eps
            )
        else:
            normed, residual = glm5_invariant_add_rms_norm(
                hidden_states, residual, self.input_layernorm.weight, self.rms_norm_eps
            )
        attn_out, topk_indices = self.self_attn(
            normed, positions, cos_sin_cache, prev_topk_indices
        )
        normed, residual = glm5_invariant_add_rms_norm(
            attn_out, residual, self.post_attention_layernorm.weight, self.rms_norm_eps
        )
        mlp_out = self.mlp(normed)
        return mlp_out, residual, topk_indices


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "inputs_embeds": 0,
    }
)
class GlmMoeDsaModel(nn.Module):
    """Compiled GLM-5.3 transformer backbone with shared FP32 RoPE cache and IndexShare."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        super().__init__()
        config = (
            getattr(vllm_config.model_config, "hf_text_config", None)
            or vllm_config.model_config.hf_config
        )
        self.config = config
        self.vllm_config = vllm_config
        self.hidden_size = int(config.hidden_size)
        self.vocab_size = int(config.vocab_size)
        self.num_hidden_layers = int(config.num_hidden_layers)
        self.rms_norm_eps = float(getattr(config, "rms_norm_eps", 1e-5))
        self.rotary_dim = int(config.qk_rope_head_dim)
        self.rope_theta = resolve_glm5_rope_theta(config)

        max_pos_cfg = int(getattr(config, "max_position_embeddings", 8192) or 8192)
        max_model_len = int(
            getattr(vllm_config.model_config, "max_model_len", None) or max_pos_cfg
        )
        self._rope_cache_len = min(max(max_model_len, 4096), max(max_pos_cfg, max_model_len))

        fp8_w8a8, fp8_use_ue8m0 = glm5_fp8_policy(vllm_config)
        self._fp8_w8a8 = fp8_w8a8
        self._fp8_use_ue8m0 = fp8_use_ue8m0

        tp_rank, tp_size = get_tp_rank_and_size(vllm_config)
        ep_rank, ep_size, enable_ep = get_ep_rank_and_size(vllm_config)
        self.tp_rank = tp_rank
        self.tp_size = tp_size

        indexer_types, mlp_layer_types = resolve_glm5_layer_types(config)
        self.indexer_types = indexer_types
        self.mlp_layer_types = mlp_layer_types

        self.embed_tokens = Glm5InvariantEmbedding(
            self.vocab_size,
            self.hidden_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        self.layers = nn.ModuleList(
            [
                GlmMoeDsaDecoderLayer(
                    config,
                    vllm_config,
                    layer_idx=idx,
                    indexer_type=indexer_types[idx],
                    mlp_layer_type=mlp_layer_types[idx],
                    fp8_w8a8=fp8_w8a8,
                    fp8_use_ue8m0=fp8_use_ue8m0,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    ep_rank=ep_rank,
                    ep_size=ep_size,
                    enable_ep=enable_ep,
                    prefix=f"{prefix}.layers.{idx}",
                )
                for idx in range(self.num_hidden_layers)
            ]
        )
        self.norm = nn.Module()
        self.norm.weight = nn.Parameter(
            torch.ones(self.hidden_size, dtype=torch.bfloat16), requires_grad=False
        )

        # Deterministic FP32 RoPE cos/sin table built on-device; refreshed in-place
        # after device moves / sleep(2)/wake_up to keep fixed CUDA Graph address.
        self.register_buffer(
            "_rope_cos_sin_cache",
            torch.empty((self._rope_cache_len, self.rotary_dim), dtype=torch.float32),
            persistent=False,
        )
        self._rope_cache_ready = False

    @torch.no_grad()
    def refresh_rope_cache(self) -> None:
        target_dev = self.norm.weight.device
        if target_dev.type == "meta":
            return
        from invariant_kernel.kernels.glm5.router_rope import (
            glm5_build_rope_cos_sin_cache,
        )

        fresh = glm5_build_rope_cos_sin_cache(
            max_position_embeddings=self._rope_cache_len,
            rotary_dim=self.rotary_dim,
            rope_theta=self.rope_theta,
            device=target_dev,
            dtype=torch.float32,
        )
        if (
            self._rope_cos_sin_cache.is_meta
            or self._rope_cos_sin_cache.device != target_dev
            or tuple(self._rope_cos_sin_cache.shape) != tuple(fresh.shape)
        ):
            self._rope_cos_sin_cache = fresh
        else:
            self._rope_cos_sin_cache.copy_(fresh)
        self._rope_cache_ready = True

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        # Keep _rope_cos_sin_cache strictly FP32 even if model.to(dtype=bfloat16) runs.
        if (
            isinstance(self._rope_cos_sin_cache, torch.Tensor)
            and not self._rope_cos_sin_cache.is_meta
            and self._rope_cos_sin_cache.dtype is not torch.float32
        ):
            self._rope_cos_sin_cache = self._rope_cos_sin_cache.to(torch.float32)
            self._rope_cache_ready = False
        return self

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if not self._rope_cache_ready:
            if torch.compiler.is_compiling():
                raise RuntimeError(
                    "GLM-5.3 FP32 RoPE cache is not ready during torch.compile; "
                    "call process_weights_after_loading() or refresh_rope_cache() first."
                )
            self.refresh_rope_cache()
        if inputs_embeds is not None:
            hidden_states = inputs_embeds
        else:
            assert input_ids is not None
            hidden_states = self.embed_tokens(input_ids)

        pos_1d = positions.reshape(-1)
        topk_indices: torch.Tensor | None = None
        residual: torch.Tensor | None = None
        for layer in self.layers:
            hidden_states, residual, topk_indices = layer(
                hidden_states, pos_1d, self._rope_cos_sin_cache, topk_indices, residual
            )
        if residual is not None:
            hidden_states, _ = glm5_invariant_add_rms_norm(
                hidden_states, residual, self.norm.weight, self.rms_norm_eps
            )
            return hidden_states
        return glm5_invariant_rms_norm(
            hidden_states, self.norm.weight, self.rms_norm_eps
        )


class GlmMoeDsaForCausalLM(nn.Module):
    """Top-level batch-invariant vLLM causal LM for GLM-5.3 (``glm_moe_dsa``)."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        validate_glm5_contract(vllm_config)
        super().__init__()
        config = (
            getattr(vllm_config.model_config, "hf_text_config", None)
            or vllm_config.model_config.hf_config
        )
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.config = config
        self.quant_config = None
        self.num_hidden_layers = int(config.num_hidden_layers)

        tp_rank, tp_size = get_tp_rank_and_size(vllm_config)
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        # Defer TP SymmP2P / copy-only NCCL communicator init until the first
        # forward() outside CuMemAllocator(tag="weights") so vLLM sleep(level=2)
        # never discards communicator device buffers or peer pointer tables.
        self._tp_comm_initialized = False

        self.model = GlmMoeDsaModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        # lm_head stays strictly BF16 (high precision) even in FP8 W8A8 mode.
        self.lm_head = Glm5InvariantLinear(
            int(config.hidden_size),
            int(config.vocab_size),
            fp8_w8a8=False,
            shard_mode="column" if tp_size > 1 else "replicated",
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.embed_input_ids(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if intermediate_tensors is not None:
            raise RuntimeError(
                "GLM-5.3 batch-invariant rollout does not support pipeline parallelism "
                "(received non-None intermediate_tensors)."
            )
        if self.tp_size > 1 and not self._tp_comm_initialized:
            init_model_tp_comm(self.tp_size)
            self._tp_comm_initialized = True
        return self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        logits = self.lm_head(hidden_states)
        if self.tp_size > 1:
            logits = model_tp_all_gather_fast(logits, self.tp_size, dim=-1)
        return logits

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load HF split 2D OR VeOmni/FSDP2 canonical 3D expert weights in place."""
        loaded: set[str] = set()
        touched_attn_layers: set[int] = set()
        touched_mlp_layers: set[int] = set()

        for raw_name, tensor in weights:
            name = raw_name
            if (
                name.startswith("mtp.")
                or name.endswith(".rotary_emb.inv_freq")
                or name.endswith(".rotary_emb.original_inv_freq")
            ):
                continue

            if name == "model.embed_tokens.weight":
                self.model.embed_tokens.load_weight_tensor(tensor)
                loaded.add(name)
                continue
            if name == "model.norm.weight":
                if not self.model.norm.weight.is_meta:
                    self.model.norm.weight.data.copy_(
                        tensor.to(
                            device=self.model.norm.weight.device,
                            dtype=self.model.norm.weight.dtype,
                        )
                    )
                loaded.add(name)
                continue
            if name == "lm_head.weight":
                self.lm_head.load_weight_tensor(tensor)
                loaded.add(name)
                continue

            match = _LAYER_KEY_RE.match(name)
            if match is None:
                raise KeyError(f"Unexpected GLM-5.3 checkpoint parameter {name!r}")

            layer_idx = int(match.group(1))
            rest = match.group(2)
            # Safely ignore trailing MTP decoder layers (e.g. model.layers.78.* in 744B).
            if layer_idx >= self.num_hidden_layers:
                continue

            layer: GlmMoeDsaDecoderLayer = self.model.layers[layer_idx]  # type: ignore[assignment]
            if rest == "input_layernorm.weight":
                if not layer.input_layernorm.weight.is_meta:
                    layer.input_layernorm.weight.data.copy_(
                        tensor.to(
                            device=layer.input_layernorm.weight.device,
                            dtype=layer.input_layernorm.weight.dtype,
                        )
                    )
                loaded.add(name)
            elif rest == "post_attention_layernorm.weight":
                if not layer.post_attention_layernorm.weight.is_meta:
                    layer.post_attention_layernorm.weight.data.copy_(
                        tensor.to(
                            device=layer.post_attention_layernorm.weight.device,
                            dtype=layer.post_attention_layernorm.weight.dtype,
                        )
                    )
                loaded.add(name)
            elif rest.startswith("self_attn."):
                sub = rest[len("self_attn.") :]
                sub_loaded = layer.self_attn.load_weights([(sub, tensor)])
                for key in sub_loaded:
                    loaded.add(f"model.layers.{layer_idx}.self_attn.{key}")
                if sub == "kv_b_proj.weight":
                    touched_attn_layers.add(layer_idx)
            elif rest.startswith("mlp."):
                sub = rest[len("mlp.") :]
                sub_loaded = layer.mlp.load_weights([(sub, tensor)])
                for key in sub_loaded:
                    loaded.add(f"model.layers.{layer_idx}.mlp.{key}")
                if sub_loaded:
                    touched_mlp_layers.add(layer_idx)
            else:
                raise KeyError(
                    f"Unexpected GLM-5.3 layer {layer_idx} parameter {rest!r}"
                )

        # Immediately refresh absorbed W_UK / W_UV, MoE runtime buffers, and FP32
        # RoPE cos/sin table in place so direct weight reload paths after
        # sleep(level=2) / wake_up() (without process_weights_after_loading) stay 0-ULP safe.
        for layer_idx in touched_attn_layers:
            self.model.layers[layer_idx].self_attn.refresh_runtime_buffers()  # type: ignore[union-attr]
        for layer_idx in touched_mlp_layers:
            self.model.layers[layer_idx].mlp.refresh_runtime_buffers()  # type: ignore[union-attr]
        if (
            "model.norm.weight" in loaded
            or "model.embed_tokens.weight" in loaded
            or not self.model._rope_cache_ready
        ):
            self.model.refresh_rope_cache()

        return loaded

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        """Finalize initial load, dummy profile init, RL weight publication, and wake_up."""
        self.model.refresh_rope_cache()
        self.lm_head.refresh_runtime_buffers()
        for layer in self.model.layers:
            layer.self_attn.refresh_runtime_buffers()
            layer.mlp.refresh_runtime_buffers()


__all__ = [
    "Glm5InvariantEmbedding",
    "GlmMoeDsaDecoderLayer",
    "GlmMoeDsaForCausalLM",
    "GlmMoeDsaModel",
]
