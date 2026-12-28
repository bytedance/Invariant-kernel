# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Batch-invariant vLLM ``Inkling2ForConditionalGeneration`` and ``Inkling2ForCausalLM``.

Implements exact ``0-ULP`` ``P == D == F`` parity with the HF/VeOmni Inkling-2
training stack in both BF16-control and FP8 W8A8 UE8M0 / MXFP8 modes:

* Enforces ``kv_cache_dtype="bfloat16"``, ``VLLM_COMPILE (mode=3)`` +
  ``FULL_AND_PIECEWISE`` CUDA Graphs, and ``seq_parallel_paths=False``.
* Block Attention Residuals (``n_layers_per_attn_res_block=6``, fixed 5-slice
  ordered 1024-wide FP32 reduction, ``+1`` offset ``attn_queries``) with zero
  in-place stack mutations (pure SSA under ``@support_torch_compile``).
* ``embed_norm`` runs on text embeddings **before** multimodal vision feature
  scattering (vision features bypass ``embed_norm``).
* FP32 ``lm_head`` over ``[:unpadded_vocab_size]`` (``[:200058]``) + exact FP32
  ``final_logit_softcapping=30.0`` (NO ``logits_mup_width_multiplier``).
* Streaming ``load_weights`` supporting both Thinking Machines MXFP8 checkpoint
  keys (skipping ``mtp.*``) and HF/VeOmni RL ``update_weights`` keys in-place
  into fixed CUDA-Graph-safe addresses.
* ``sleep(level=2)`` / ``wake_up()`` lifecycle hooks preserving frozen
  Perception Encoder ViT weights (``0.61 GiB``) in place.
"""

from __future__ import annotations

from collections.abc import Iterable
import math
import re
from typing import Any, Optional

import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
)
from vllm.model_executor.models.utils import (
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.utils.torch_utils import direct_register_custom_op

from .attention import (
    ATTN_STREAM,
    MLP_STREAM,
    Inkling2InvariantAttention,
    Inkling2InvariantConvState,
    Inkling2InvariantShortConv,
    inkling2_invariant_log_scaling_tau,
    inkling2_invariant_tp_all_reduce,
)
from ..symm_p2p import init_model_tp_comm, model_tp_all_gather_fast
from .config import (
    INKLING2_FINAL_LOGIT_SOFTCAP,
    _cfg_get,
    inkling2_fp8_policy,
    resolve_inkling2_layer_types,
    resolve_inkling2_text_config,
    resolve_inkling2_vision_config,
    resolve_inkling2_vocab_sizes,
    validate_inkling2_contract,
)
from .moe import Inkling2InvariantMoE, get_tp_rank_and_size
from .vision import (
    IMAGE_PLACEHOLDER,
    Inkling2InvariantDummyInputsBuilder,
    Inkling2InvariantMultiModalProcessor,
    Inkling2InvariantProcessingInfo,
    Inkling2InvariantVisionEncoder,
)

_CKPT_LAYER_RE = re.compile(r"^model\.llm\.layers\.(\d+)\.(.+)$")
_HF_MM_LAYER_RE = re.compile(r"^model\.language_model\.layers\.(\d+)\.(.+)$")
_HF_TEXT_LAYER_RE = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
_CKPT_ATTN_QUERY_RE = re.compile(
    r"^(?:model\.llm|model\.language_model|model)\.attn_res\.attn_queries\.(\d+)$"
)
_CKPT_MLP_QUERY_RE = re.compile(
    r"^(?:model\.llm|model\.language_model|model)\.attn_res\.mlp_queries\.(\d+)$"
)


def _use_custom_op(tensor: torch.Tensor) -> bool:
    return bool(tensor.is_cuda or tensor.is_meta or torch.compiler.is_compiling())


# ---------------------------------------------------------------------------
# CPU Reference Fallback for RMSNorm (sm100_rms_norm_forward is SM100-only)
# ---------------------------------------------------------------------------


def _cpu_ordered_1024_sum(x: torch.Tensor) -> torch.Tensor:
    """Exact 5-slice ordered 1024-wide FP32 reduction matching SM100 RMSNorm."""
    width = int(x.shape[-1])
    acc = torch.zeros(x.shape[:-1], dtype=torch.float32, device=x.device)
    for start in range(0, width, 1024):
        acc = acc + x[..., start : min(start + 1024, width)].sum(dim=-1)
    return acc


def _cpu_rms_norm(x: torch.Tensor, weight: torch.Tensor, eps: float) -> torch.Tensor:
    xf = x.to(torch.float32)
    sum_sq = _cpu_ordered_1024_sum(xf * xf).unsqueeze(-1)
    rstd = torch.rsqrt(sum_sq / float(x.shape[-1]) + float(eps))
    return (xf * rstd * weight.to(torch.float32)).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Opaque Custom Ops for RMSNorm, Block AttnRes, FP32 LM Head & Softcap
# ---------------------------------------------------------------------------


def _inkling2_rms_norm_impl(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states)
    if not hidden_states.is_cuda:
        return _cpu_rms_norm(hidden_states, weight, float(eps))

    from invariant_kernel.kernels.common.rms_norm import sm100_rms_norm_forward

    w = weight if weight.is_contiguous() else weight.contiguous()
    return sm100_rms_norm_forward(
        hidden_states,
        w,
        float(eps),
        zero_centered=False,
        use_rsqrt=True,
        use_gemma_sum=True,
    )


def _inkling2_rms_norm_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del weight, eps
    return torch.empty_like(hidden_states)


def _inkling2_attn_res_impl(
    stack: torch.Tensor,
    last: torch.Tensor,
    addend: Optional[torch.Tensor],
    queries: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    normalize_values: bool,
    query_prescaled: bool,
) -> torch.Tensor:
    if last.shape[0] == 0:
        q_cnt = 1 if queries.ndim == 1 else int(queries.shape[0])
        return last.new_empty((q_cnt, 0, int(last.shape[1])), dtype=torch.bfloat16)
    from invariant_kernel.kernels.inkling2.attn_res import inkling2_attn_res_stacked

    out = inkling2_attn_res_stacked(
        stack,
        last,
        addend,
        queries,
        norm_weight,
        norm_eps=float(norm_eps),
        normalize_values=bool(normalize_values),
        eps=float(norm_eps),
        query_prescaled=bool(query_prescaled),
        out_dtype=torch.bfloat16,
    )
    return out.unsqueeze(0) if out.ndim == 2 else out


def _inkling2_attn_res_fake(
    stack: torch.Tensor,
    last: torch.Tensor,
    addend: Optional[torch.Tensor],
    queries: torch.Tensor,
    norm_weight: torch.Tensor,
    norm_eps: float,
    normalize_values: bool,
    query_prescaled: bool,
) -> torch.Tensor:
    del stack, addend, norm_weight, norm_eps, normalize_values, query_prescaled
    q_cnt = 1 if queries.ndim == 1 else queries.shape[0]
    return last.new_empty((q_cnt, last.shape[0], last.shape[1]), dtype=torch.bfloat16)


def _register_modeling_custom_ops() -> None:
    if not hasattr(torch.ops.vllm, "inkling2_invariant_rms_norm"):
        direct_register_custom_op(
            op_name="inkling2_invariant_rms_norm",
            op_func=_inkling2_rms_norm_impl,
            fake_impl=_inkling2_rms_norm_fake,
        )
    if not hasattr(torch.ops.vllm, "inkling2_invariant_attn_res"):
        direct_register_custom_op(
            op_name="inkling2_invariant_attn_res",
            op_func=_inkling2_attn_res_impl,
            fake_impl=_inkling2_attn_res_fake,
        )


_register_modeling_custom_ops()


def inkling2_invariant_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    if _use_custom_op(hidden_states):
        return torch.ops.vllm.inkling2_invariant_rms_norm(hidden_states, weight, float(eps))
    return _inkling2_rms_norm_impl(hidden_states, weight, float(eps))


def inkling2_invariant_attn_res(
    stack: torch.Tensor,
    last: torch.Tensor,
    addend: torch.Tensor | None,
    queries: torch.Tensor,
    norm_weight: torch.Tensor,
    *,
    norm_eps: float = 1e-6,
    normalize_values: bool = True,
    query_prescaled: bool = False,
) -> torch.Tensor:
    if _use_custom_op(last):
        return torch.ops.vllm.inkling2_invariant_attn_res(
            stack,
            last,
            addend,
            queries,
            norm_weight,
            float(norm_eps),
            bool(normalize_values),
            bool(query_prescaled),
        )
    return _inkling2_attn_res_impl(
        stack,
        last,
        addend,
        queries,
        norm_weight,
        float(norm_eps),
        bool(normalize_values),
        bool(query_prescaled),
    )


def apply_inkling2_fp32_logit_softcap(
    logits: torch.Tensor,
    softcap: float | None = INKLING2_FINAL_LOGIT_SOFTCAP,
) -> torch.Tensor:
    """Apply exact FP32 ``mul_rn(softcap, tanh.approx.f32(div_rn(z, softcap)))``."""
    from invariant_kernel.kernels.common.logprob.sm100_selected import (
        apply_sm100_fp32_softcap,
    )

    z = logits if logits.dtype is torch.float32 else logits.to(torch.float32)
    if softcap is None or float(softcap) <= 0.0:
        return z
    if z.numel() == 0:
        return z
    return apply_sm100_fp32_softcap(z, float(softcap))


def _bf16_linear_f32out(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Single-K-chain BF16 x BF16 -> FP32 LM head (zero intermediate BF16 cast)."""
    out_shape = (*hidden_states.shape[:-1], int(weight.shape[0]))
    if hidden_states.numel() == 0:
        return hidden_states.new_empty(out_shape, dtype=torch.float32)
    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    if not x_2d.is_cuda:
        return F.linear(
            x_2d.to(torch.bfloat16).to(torch.float32),
            weight.to(torch.bfloat16).to(torch.float32),
        ).view(out_shape)

    from invariant_kernel.kernels.inkling2.router import inkling2_router_logits

    x_c = x_2d if (x_2d.dtype is torch.bfloat16 and x_2d.is_contiguous()) else x_2d.to(torch.bfloat16).contiguous()
    w_c = weight if (weight.dtype is torch.bfloat16 and weight.is_contiguous()) else weight.to(torch.bfloat16).contiguous()
    return inkling2_router_logits(x_c, w_c).view(out_shape)


# ---------------------------------------------------------------------------
# Embedding, AttnRes, LM Head & Decoder Layer Modules
# ---------------------------------------------------------------------------


class Inkling2InvariantEmbedding(nn.Module):
    """Vocab embedding supporting ``TP=1`` and ``TP in {2,4,8}`` with canonical binary-tree reduce."""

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
                f"Inkling-2 padded_vocab_size={self.full_vocab_size} not divisible by tp_size={self.tp_size}"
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
                local.to(device=self.weight.device, dtype=torch.bfloat16)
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
        return inkling2_invariant_tp_all_reduce(out, self.tp_size)


class Inkling2InvariantLMHead(nn.Module):
    """Column-parallel BF16 LM head computing exact FP32 logits over ``[:unpadded_vocab_size]``."""

    def __init__(
        self,
        padded_vocab_size: int,
        unpadded_vocab_size: int,
        hidden_size: int,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
        final_logit_softcapping: float | None = INKLING2_FINAL_LOGIT_SOFTCAP,
    ) -> None:
        super().__init__()
        self.padded_vocab_size = int(padded_vocab_size)
        self.unpadded_vocab_size = int(unpadded_vocab_size)
        self.hidden_size = int(hidden_size)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.final_logit_softcapping = (
            None if final_logit_softcapping is None else float(final_logit_softcapping)
        )
        if self.padded_vocab_size % self.tp_size != 0:
            raise ValueError(
                f"Inkling-2 padded_vocab_size={self.padded_vocab_size} not divisible by tp_size={self.tp_size}"
            )
        self.local_vocab_size = self.padded_vocab_size // self.tp_size
        self.vocab_start = self.tp_rank * self.local_vocab_size
        self.vocab_end = self.vocab_start + self.local_vocab_size
        self.weight = nn.Parameter(
            torch.zeros((self.local_vocab_size, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )

    @torch.no_grad()
    def load_weight_tensor(self, tensor: torch.Tensor) -> None:
        """Load either ``[padded_vocab_size, H]`` (checkpoint) or ``[unpadded_vocab_size, H]`` (HF/RL)."""
        rows = int(tensor.shape[0])
        if self.weight.is_meta:
            return
        if rows == self.local_vocab_size and self.tp_size > 1:
            self.weight.data.copy_(tensor.to(device=self.weight.device, dtype=torch.bfloat16))
            return
        if rows == self.padded_vocab_size:
            local = tensor[self.vocab_start : self.vocab_end, :]
            self.weight.data.copy_(local.to(device=self.weight.device, dtype=torch.bfloat16))
            return
        if rows == self.unpadded_vocab_size:
            self.weight.data.zero_()
            valid_end = min(self.vocab_end, self.unpadded_vocab_size)
            if valid_end > self.vocab_start:
                n_valid = valid_end - self.vocab_start
                src = tensor[self.vocab_start : valid_end, :]
                self.weight.data[:n_valid].copy_(
                    src.to(device=self.weight.device, dtype=torch.bfloat16)
                )
            return
        raise ValueError(
            f"Inkling-2 lm_head weight rows={rows} does not match padded={self.padded_vocab_size}, "
            f"unpadded={self.unpadded_vocab_size}, or local={self.local_vocab_size}"
        )

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        local_logits = _bf16_linear_f32out(hidden_states, self.weight)
        if self.tp_size > 1:
            full_logits = model_tp_all_gather_fast(local_logits, self.tp_size, dim=-1)
        else:
            full_logits = local_logits
        unpadded = full_logits[..., : self.unpadded_vocab_size]
        return apply_inkling2_fp32_logit_softcap(unpadded, self.final_logit_softcapping)


class Inkling2InvariantRMSNorm(nn.Module):
    """BF16 RMSNorm supporting stacked ``[Q, H]`` weights (``Q=1`` local, ``Q=3`` full)."""

    def __init__(self, hidden_size: int, eps: float, num_inputs: int = 1) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.eps = float(eps)
        self.num_inputs = int(num_inputs)
        self.weight = nn.Parameter(
            torch.ones((self.num_inputs, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )

    @torch.no_grad()
    def load_shard(self, tensor: torch.Tensor, shard_idx: int = 0) -> None:
        if not self.weight.is_meta:
            self.weight.data[shard_idx].copy_(
                tensor.reshape(self.hidden_size).to(
                    device=self.weight.device, dtype=torch.bfloat16
                )
            )

    def forward(self, x: torch.Tensor, index: int = 0) -> torch.Tensor:
        return inkling2_invariant_rms_norm(x, self.weight[index], self.eps)


class Inkling2InvariantAttnRes(nn.Module):
    """Block Attention Residuals FP32 pseudo-queries (``+1`` offset ``attn_queries``)."""

    def __init__(
        self,
        hidden_size: int,
        num_hidden_layers: int,
        is_local_flags: list[bool],
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_hidden_layers = int(num_hidden_layers)
        # attn_queries[i - 1] belongs to decoder layer i (i = 1..num_hidden_layers - 1).
        self.attn_queries = nn.ParameterList(
            nn.Parameter(
                torch.zeros(
                    (1, self.hidden_size) if is_local_flags[layer_idx] else (3, self.hidden_size),
                    dtype=torch.float32,
                ),
                requires_grad=False,
            )
            for layer_idx in range(1, self.num_hidden_layers)
        )
        self.mlp_queries = nn.ParameterList(
            nn.Parameter(
                torch.zeros((1, self.hidden_size), dtype=torch.float32),
                requires_grad=False,
            )
            for _ in range(self.num_hidden_layers)
        )
        self.output_query = nn.Parameter(
            torch.zeros((1, self.hidden_size), dtype=torch.float32),
            requires_grad=False,
        )

    @staticmethod
    @torch.no_grad()
    def _copy_query(param: nn.Parameter, tensor: torch.Tensor) -> None:
        if not param.is_meta:
            param.data.copy_(
                tensor.reshape(param.shape).to(device=param.device, dtype=torch.float32)
            )

    def load_attn_query(self, query_idx: int, tensor: torch.Tensor) -> None:
        self._copy_query(self.attn_queries[query_idx], tensor)

    def load_mlp_query(self, layer_idx: int, tensor: torch.Tensor) -> None:
        self._copy_query(self.mlp_queries[layer_idx], tensor)

    def load_output_query(self, tensor: torch.Tensor) -> None:
        self._copy_query(self.output_query, tensor)


class Inkling2InvariantDecoderLayer(nn.Module):
    """Single Inkling-2 decoder layer (Local SWA or Global Full + ShortConv + MoE)."""

    def __init__(
        self,
        text_config: Any,
        vllm_config: VllmConfig,
        *,
        layer_idx: int,
        is_local: bool,
        fp8_w8a8: bool,
        fp8_use_ue8m0: bool,
        tp_rank: int,
        tp_size: int,
        prefix: str,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.is_local = bool(is_local)
        self.hidden_size = int(_cfg_get(text_config, "hidden_size", 4608))
        self.rms_norm_eps = float(_cfg_get(text_config, "rms_norm_eps", 1e-6))
        self.sconv_kernel_size = int(
            _cfg_get(
                text_config,
                "sconv_kernel_size",
                _cfg_get(text_config, "conv_kernel_size", 4),
            )
        )
        num_kv_heads = int(
            _cfg_get(text_config, "swa_num_key_value_heads")
            if self.is_local and _cfg_get(text_config, "swa_num_key_value_heads") is not None
            else _cfg_get(text_config, "num_key_value_heads", 8)
        )
        head_dim = int(
            _cfg_get(text_config, "swa_head_dim")
            if self.is_local and _cfg_get(text_config, "swa_head_dim") is not None
            else _cfg_get(text_config, "head_dim", 128)
        )

        self.conv_state = Inkling2InvariantConvState(
            num_kv_heads=num_kv_heads,
            head_dim=head_dim,
            hidden_size=self.hidden_size,
            kernel_size=self.sconv_kernel_size,
            tp_size=tp_size,
            vllm_config=vllm_config,
            prefix=f"{prefix}.conv_state",
            replicate_hidden=True,
        )
        self.num_attn_inputs = 1 if self.is_local else 3
        self.attn_norm = Inkling2InvariantRMSNorm(
            self.hidden_size, self.rms_norm_eps, num_inputs=self.num_attn_inputs
        )
        self.mlp_norm = Inkling2InvariantRMSNorm(
            self.hidden_size, self.rms_norm_eps, num_inputs=1
        )
        self.attn = Inkling2InvariantAttention(
            text_config,
            vllm_config,
            layer_idx=self.layer_idx,
            is_local=self.is_local,
            conv_state=self.conv_state,
            tp_rank=tp_rank,
            tp_size=tp_size,
            prefix=f"{prefix}.attn",
        )
        self.attn_sconv = Inkling2InvariantShortConv(
            self.hidden_size,
            self.sconv_kernel_size,
            self.conv_state,
            ATTN_STREAM,
            sharded=False,
        )
        self.mlp = Inkling2InvariantMoE(
            text_config,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        self.mlp_sconv = Inkling2InvariantShortConv(
            self.hidden_size,
            self.sconv_kernel_size,
            self.conv_state,
            MLP_STREAM,
            sharded=False,
        )


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "inputs_embeds": 0,
    }
)
class Inkling2InvariantModel(nn.Module):
    """Compiled Inkling-2 transformer backbone with Block AttnRes & ``seq_parallel_paths=False``."""

    seq_parallel_paths: bool = False

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "model") -> None:
        super().__init__()
        hf_cfg = vllm_config.model_config.hf_config
        text_config = resolve_inkling2_text_config(
            getattr(vllm_config.model_config, "hf_text_config", None) or hf_cfg
        )
        self.config = text_config
        self.vllm_config = vllm_config
        self.hidden_size = int(_cfg_get(text_config, "hidden_size", 4608))
        self.num_hidden_layers = int(_cfg_get(text_config, "num_hidden_layers", 48))
        self.block_size = int(_cfg_get(text_config, "n_layers_per_attn_res_block", 6))
        self.normalize_values = bool(_cfg_get(text_config, "attn_res_normalize_values", True))
        self.rms_norm_eps = float(_cfg_get(text_config, "rms_norm_eps", 1e-6))
        self.log_scaling_n_floor = _cfg_get(text_config, "log_scaling_n_floor", 8192)
        self.log_scaling_alpha = float(_cfg_get(text_config, "log_scaling_alpha", 0.1))

        padded_vocab, unpadded_vocab = resolve_inkling2_vocab_sizes(text_config)
        self.padded_vocab_size = padded_vocab
        self.unpadded_vocab_size = unpadded_vocab

        fp8_w8a8, fp8_use_ue8m0 = inkling2_fp8_policy(vllm_config)
        self._fp8_w8a8 = fp8_w8a8
        self._fp8_use_ue8m0 = fp8_use_ue8m0

        tp_rank, tp_size = get_tp_rank_and_size(vllm_config)
        self.tp_rank = tp_rank
        self.tp_size = tp_size

        is_local_flags, local_ids, full_ids = resolve_inkling2_layer_types(text_config)
        self.is_local_flags = is_local_flags
        self.local_layer_ids = local_ids
        self.full_layer_ids = full_ids

        self.embed_tokens = Inkling2InvariantEmbedding(
            self.padded_vocab_size,
            self.hidden_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )
        self.embed_norm = Inkling2InvariantRMSNorm(
            self.hidden_size, self.rms_norm_eps, num_inputs=1
        )
        self.layers = nn.ModuleList(
            [
                Inkling2InvariantDecoderLayer(
                    text_config,
                    vllm_config,
                    layer_idx=idx,
                    is_local=is_local_flags[idx],
                    fp8_w8a8=fp8_w8a8,
                    fp8_use_ue8m0=fp8_use_ue8m0,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    prefix=f"{prefix}.layers.{idx}",
                )
                for idx in range(self.num_hidden_layers)
            ]
        )
        self.attn_res = Inkling2InvariantAttnRes(
            self.hidden_size, self.num_hidden_layers, is_local_flags
        )
        self.norm = Inkling2InvariantRMSNorm(
            self.hidden_size, self.rms_norm_eps, num_inputs=1
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Apply ``embed_tokens`` + ``embed_norm`` (strictly before vision ``masked_scatter``)."""
        return self.embed_norm(self.embed_tokens(input_ids), 0)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            partial = inputs_embeds
        else:
            assert input_ids is not None
            partial = self.embed_input_ids(input_ids)

        pos_1d = positions.reshape(-1)
        tau: torch.Tensor | None = None
        if self.full_layer_ids and self.log_scaling_n_floor is not None:
            tau = inkling2_invariant_log_scaling_tau(
                pos_1d, int(self.log_scaling_n_floor), self.log_scaling_alpha
            )

        blocks: list[torch.Tensor] = []
        blocks_stack: torch.Tensor | None = None
        for idx, layer in enumerate(self.layers):
            is_boundary = (idx % self.block_size) == 0

            # 1. Attention input via Block AttnRes (+1 offset attn_queries; none for layer 0).
            if idx == 0:
                if layer.is_local:
                    x_q = layer.attn_norm(partial, 0)
                    x_k = x_v = x_q
                else:
                    x_q = layer.attn_norm(partial, 0)
                    x_k = layer.attn_norm(partial, 1)
                    x_v = layer.attn_norm(partial, 2)
            else:
                assert blocks_stack is not None
                attn_inputs = inkling2_invariant_attn_res(
                    blocks_stack,
                    partial,
                    None,
                    self.attn_res.attn_queries[idx - 1],
                    layer.attn_norm.weight,
                    norm_eps=layer.attn_norm.eps,
                    normalize_values=self.normalize_values,
                    query_prescaled=False,
                )
                if layer.is_local:
                    x_q = attn_inputs[0]
                    x_k = x_v = x_q
                else:
                    x_q, x_k, x_v = attn_inputs[0], attn_inputs[1], attn_inputs[2]

            # 2. Attention + canonical TP binary-tree reduce + attn_sconv.
            attn_reduced = layer.attn(
                pos_1d,
                x_q,
                x_k,
                x_v,
                tau=None if layer.is_local else tau,
                reduce_results=True,
            )
            attn_out = layer.attn_sconv(attn_reduced, pos_1d)

            # 3. Block commit & MLP input via Block AttnRes.
            #    Cache blocks_stack across each block_size window (7 stacks vs 96 for 48L).
            mlp_query = self.attn_res.mlp_queries[idx]
            if is_boundary:
                blocks.append(partial)
                blocks_stack = (
                    partial.unsqueeze(0)
                    if len(blocks) == 1
                    else torch.stack(blocks, dim=0)
                )
                mlp_in = inkling2_invariant_attn_res(
                    blocks_stack,
                    attn_out,
                    None,
                    mlp_query,
                    layer.mlp_norm.weight,
                    norm_eps=layer.mlp_norm.eps,
                    normalize_values=self.normalize_values,
                    query_prescaled=False,
                )[0]
                residual: torch.Tensor | None = None
            else:
                assert blocks_stack is not None
                mlp_in = inkling2_invariant_attn_res(
                    blocks_stack,
                    partial,
                    attn_out,
                    mlp_query,
                    layer.mlp_norm.weight,
                    norm_eps=layer.mlp_norm.eps,
                    normalize_values=self.normalize_values,
                    query_prescaled=False,
                )[0]
                residual = partial

            # 4. MoE + canonical EP binary-tree reduce + mlp_sconv + FP32 residual update -> BF16.
            moe_out = layer.mlp(mlp_in)
            partial = layer.mlp_sconv(
                moe_out,
                pos_1d,
                addend=attn_out,
                residual=residual,
            )

        # 5. Final Block AttnRes over all committed blocks + final partial -> final RMSNorm.
        assert blocks_stack is not None
        return inkling2_invariant_attn_res(
            blocks_stack,
            partial,
            None,
            self.attn_res.output_query,
            self.norm.weight,
            norm_eps=self.norm.eps,
            normalize_values=self.normalize_values,
            query_prescaled=False,
        )[0]


# ---------------------------------------------------------------------------
# Top-Level CausalLM & Multimodal ConditionalGeneration Models
# ---------------------------------------------------------------------------


class _Inkling2ForLMBase(nn.Module):
    """Shared implementation for ``Inkling2ForCausalLM`` and ``Inkling2ForConditionalGeneration``."""

    def __init__(
        self,
        *,
        vllm_config: VllmConfig,
        prefix: str = "",
        enable_vision: bool = False,
    ) -> None:
        validate_inkling2_contract(vllm_config)
        super().__init__()
        hf_config = vllm_config.model_config.hf_config
        text_config = resolve_inkling2_text_config(
            getattr(vllm_config.model_config, "hf_text_config", None) or hf_config
        )
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.config = hf_config
        self.text_config = text_config
        self.quant_config = getattr(vllm_config, "quant_config", None)
        self.num_hidden_layers = int(_cfg_get(text_config, "num_hidden_layers", 48))

        tp_rank, tp_size = get_tp_rank_and_size(vllm_config)
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        # Defer SymmP2P / copy-only NCCL communicator init outside CuMemAllocator(tag="weights").
        self._tp_comm_initialized = False

        vision_cfg = resolve_inkling2_vision_config(hf_config) if enable_vision else None
        mm_cfg = getattr(vllm_config.model_config, "multimodal_config", None)
        vision_allowed = True
        if mm_cfg is not None and hasattr(mm_cfg, "get_limit_per_prompt"):
            limit = mm_cfg.get_limit_per_prompt("image")
            vision_allowed = bool(limit is None or limit > 0)
        self.visual: Inkling2InvariantVisionEncoder | None = (
            Inkling2InvariantVisionEncoder(
                vision_cfg, int(_cfg_get(text_config, "hidden_size", 4608))
            )
            if (enable_vision and vision_cfg is not None and vision_allowed)
            else None
        )

        self.model = Inkling2InvariantModel(
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        padded_vocab, unpadded_vocab = resolve_inkling2_vocab_sizes(text_config)
        self.lm_head = Inkling2InvariantLMHead(
            padded_vocab,
            unpadded_vocab,
            int(_cfg_get(text_config, "hidden_size", 4608)),
            tp_rank=tp_rank,
            tp_size=tp_size,
            final_logit_softcapping=_cfg_get(
                text_config, "final_logit_softcapping", INKLING2_FINAL_LOGIT_SOFTCAP
            ),
        )

    def get_language_model(self) -> nn.Module:
        return self

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # Apply embed_norm strictly BEFORE scattering vision features (vision bypasses embed_norm).
        inputs_embeds = self.model.embed_input_ids(input_ids)
        if not multimodal_embeddings:
            return inputs_embeds
        assert is_multimodal is not None
        return _merge_multimodal_embeddings(
            inputs_embeds=inputs_embeds,
            multimodal_embeddings=multimodal_embeddings,
            is_multimodal=is_multimodal,
        )

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        intermediate_tensors: Any = None,
        inputs_embeds: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs
        if intermediate_tensors is not None:
            raise RuntimeError(
                "Inkling-2 batch-invariant rollout does not support pipeline parallelism "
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
        return self.lm_head(hidden_states)

    @torch.no_grad()
    def on_before_sleep(self, level: int = 1) -> None:
        """Clear decode workspaces and snapshot frozen ViT weights before ``sleep(level=2)``."""
        for layer in self.model.layers:
            layer.attn.clear_workspace()
        if self.visual is not None and int(level) >= 2:
            self.visual.snapshot_frozen_weights_to_cpu(force=False)

    @torch.no_grad()
    def on_after_wake_up(self, tags: list[str] | None = None) -> None:
        """Restore frozen ViT weights in-place into fixed GPU addresses after ``wake_up()``."""
        if self.visual is not None and (tags is None or "weights" in tags):
            self.visual.restore_frozen_weights_from_cpu()

    @torch.no_grad()
    def _load_single_layer_weight(
        self,
        layer_idx: int,
        rest: str,
        tensor: torch.Tensor,
    ) -> set[str]:
        layer: Inkling2InvariantDecoderLayer = self.model.layers[layer_idx]  # type: ignore[assignment]
        layer_prefix = f"model.layers.{layer_idx}"

        # AttnRes HF/VeOmni per-layer queries
        if rest == "attention_input.query":
            if layer_idx == 0:
                return set()
            self.model.attn_res.load_attn_query(layer_idx - 1, tensor)
            return {f"model.attn_res.attn_queries.{layer_idx - 1}"}
        if rest == "mlp_input.query":
            self.model.attn_res.load_mlp_query(layer_idx, tensor)
            return {f"model.attn_res.mlp_queries.{layer_idx}"}

        # Norms (checkpoint & HF/VeOmni names)
        if rest in ("attn_norm.weight", "input_layernorm.weight"):
            layer.attn_norm.load_shard(tensor, 0)
            return {f"{layer_prefix}.attn_norm.weight"}
        if rest in ("q_input_norm.weight", "q_input_layernorm.weight"):
            layer.attn_norm.load_shard(tensor, 0)
            return {f"{layer_prefix}.attn_norm.weight"}
        if rest in ("k_input_norm.weight", "k_input_layernorm.weight"):
            layer.attn_norm.load_shard(tensor, 1)
            return {f"{layer_prefix}.attn_norm.weight"}
        if rest in ("v_input_norm.weight", "v_input_layernorm.weight"):
            layer.attn_norm.load_shard(tensor, 2)
            return {f"{layer_prefix}.attn_norm.weight"}
        if rest in ("mlp_norm.weight", "post_attention_layernorm.weight"):
            layer.mlp_norm.load_shard(tensor, 0)
            return {f"{layer_prefix}.mlp_norm.weight"}

        # Post-attention and post-MLP static ShortConvs
        if rest in ("attn_sconv.weight", "post_attention_convolution.conv1d.weight"):
            layer.attn_sconv.load_weights([("weight", tensor)])
            return {f"{layer_prefix}.attn_sconv.weight"}
        if rest in ("mlp_sconv.weight", "post_mlp_convolution.conv1d.weight"):
            layer.mlp_sconv.load_weights([("weight", tensor)])
            return {f"{layer_prefix}.mlp_sconv.weight"}

        # Attention sublayer
        if rest.startswith("attn."):
            sub = rest[len("attn.") :]
            return {
                f"{layer_prefix}.attn.{k}"
                for k in layer.attn.load_weights([(sub, tensor)])
            }
        if rest.startswith("self_attn."):
            sub = rest[len("self_attn.") :]
            return {
                f"{layer_prefix}.attn.{k}"
                for k in layer.attn.load_weights([(sub, tensor)])
            }

        # MoE sublayer
        if rest.startswith("mlp."):
            sub = rest[len("mlp.") :]
            return {
                f"{layer_prefix}.mlp.{k}"
                for k in layer.mlp.load_weights([(sub, tensor)])
            }

        raise KeyError(f"Unexpected Inkling-2 layer {layer_idx} parameter {rest!r}")

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Stream-load Thinking Machines MXFP8 checkpoint OR HF/VeOmni RL weights in place."""
        loaded: set[str] = set()
        touched_mlp_layers: set[int] = set()
        visual_weights: list[tuple[str, torch.Tensor]] = []

        for raw_name, tensor in weights:
            name = raw_name

            # Skip MTP / DSpark draft tensors and unused rotary buffers.
            if (
                name.startswith("mtp.")
                or ".mtp." in name
                or name.endswith(".rotary_emb.inv_freq")
            ):
                continue

            # Frozen Perception Encoder ViT weights (checkpoint or HF naming).
            if name.startswith("model.visual."):
                if self.visual is not None:
                    visual_weights.append((name[len("model.visual.") :], tensor))
                continue
            if name.startswith("model.vision_tower."):
                if self.visual is not None:
                    visual_weights.append((name[len("model.vision_tower.") :], tensor))
                continue
            if name.startswith("visual."):
                if self.visual is not None:
                    visual_weights.append((name[len("visual.") :], tensor))
                continue

            # Top-level embeddings, norms, and LM head.
            if name in (
                "model.llm.embed.weight",
                "model.language_model.embed.weight",
                "model.language_model.embed_tokens.weight",
                "model.embed_tokens.weight",
            ):
                self.model.embed_tokens.load_weight_tensor(tensor)
                loaded.add("model.embed_tokens.weight")
                continue
            if name in (
                "model.llm.embed_norm.weight",
                "model.language_model.embed_norm.weight",
                "model.language_model.embed_tokens.embed_norm.weight",
                "model.embed_tokens.embed_norm.weight",
                "model.embed_norm.weight",
            ):
                self.model.embed_norm.load_shard(tensor, 0)
                loaded.add("model.embed_norm.weight")
                continue
            if name in (
                "model.llm.norm.weight",
                "model.language_model.norm.weight",
                "model.norm.weight",
            ):
                self.model.norm.load_shard(tensor, 0)
                loaded.add("model.norm.weight")
                continue
            if name in (
                "model.llm.unembed.weight",
                "model.language_model.unembed.weight",
                "lm_head.weight",
            ):
                self.lm_head.load_weight_tensor(tensor)
                loaded.add("lm_head.weight")
                continue

            # AttnRes queries (checkpoint global block & HF/VeOmni naming).
            if name in (
                "model.llm.attn_res.output_query",
                "model.language_model.attn_res.output_query",
                "model.attn_res.output_query",
                "model.language_model.final_input.query",
                "model.final_input.query",
            ):
                self.model.attn_res.load_output_query(tensor)
                loaded.add("model.attn_res.output_query")
                continue
            if (m_aq := _CKPT_ATTN_QUERY_RE.match(name)) is not None:
                q_idx = int(m_aq.group(1))
                if q_idx >= self.num_hidden_layers - 1:
                    continue
                self.model.attn_res.load_attn_query(q_idx, tensor)
                loaded.add(f"model.attn_res.attn_queries.{q_idx}")
                continue
            if (m_mq := _CKPT_MLP_QUERY_RE.match(name)) is not None:
                q_idx = int(m_mq.group(1))
                if q_idx >= self.num_hidden_layers:
                    continue
                self.model.attn_res.load_mlp_query(q_idx, tensor)
                loaded.add(f"model.attn_res.mlp_queries.{q_idx}")
                continue

            # Per-layer text parameters.
            match = (
                _CKPT_LAYER_RE.match(name)
                or _HF_MM_LAYER_RE.match(name)
                or _HF_TEXT_LAYER_RE.match(name)
            )
            if match is None:
                raise KeyError(f"Unexpected Inkling-2 checkpoint parameter {name!r}")

            layer_idx = int(match.group(1))
            rest = match.group(2)
            if layer_idx >= self.num_hidden_layers:
                continue

            loaded |= self._load_single_layer_weight(layer_idx, rest, tensor)
            if rest.startswith("mlp."):
                touched_mlp_layers.add(layer_idx)

        if self.visual is not None and visual_weights:
            visual_loaded = self.visual.load_weights(visual_weights)
            for vkey in visual_loaded:
                loaded.add(f"visual.{vkey}")
            # Inkling2InvariantVisionEncoder.load_weights only refreshes its CPU backup
            # when `visual_loaded` is non-empty; force-refresh here as well when bucketed
            # RL refit delivers partial Q/K/V shards (empty `visual_loaded`) so
            # sleep(level=2) -> wake_up never reverts to DummyModelLoader weights.
            if not visual_loaded:
                self.visual.snapshot_frozen_weights_to_cpu(force=True)

        for layer_idx in touched_mlp_layers:
            self.model.layers[layer_idx].mlp.refresh_runtime_buffers()  # type: ignore[union-attr]

        return loaded

    @torch.no_grad()
    def update_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """RL weight-publication alias refreshing BF16/FP8 buffers in place at fixed addresses."""
        return self.load_weights(weights)

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        """Finalize initial load, dummy profile init, RL publication, and wake_up."""
        for layer in self.model.layers:
            layer.attn.refresh_runtime_buffers()
            layer.mlp.refresh_runtime_buffers()
        if self.visual is not None:
            self.visual.snapshot_frozen_weights_to_cpu(force=False)


class Inkling2ForCausalLM(_Inkling2ForLMBase):
    """Top-level batch-invariant vLLM causal LM for text-only Inkling-2."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix, enable_vision=False)


@MULTIMODAL_REGISTRY.register_processor(
    Inkling2InvariantMultiModalProcessor,
    info=Inkling2InvariantProcessingInfo,
    dummy_inputs=Inkling2InvariantDummyInputsBuilder,
)
class Inkling2ForConditionalGeneration(_Inkling2ForLMBase, SupportsMultiModal):
    """Top-level batch-invariant vLLM multimodal model for Inkling-2-Small."""

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        super().__init__(vllm_config=vllm_config, prefix=prefix, enable_vision=True)

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        del i
        if modality.startswith("image"):
            return IMAGE_PLACEHOLDER
        raise ValueError(f"Inkling-2 only supports image modality, got {modality!r}")

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        patches = kwargs.get("vision_pixels")
        grid_thw = kwargs.get("vision_grid_thw")
        if patches is None or grid_thw is None:
            return ()
        assert isinstance(patches, torch.Tensor)
        assert isinstance(grid_thw, torch.Tensor)
        assert self.visual is not None
        embeds = self.visual(patches, grid_thw, pixels_are_raw=True)
        return embeds.split(grid_thw.prod(-1).tolist())


__all__ = [
    "Inkling2ForCausalLM",
    "Inkling2ForConditionalGeneration",
    "Inkling2InvariantAttnRes",
    "Inkling2InvariantDecoderLayer",
    "Inkling2InvariantEmbedding",
    "Inkling2InvariantLMHead",
    "Inkling2InvariantModel",
    "Inkling2InvariantRMSNorm",
    "apply_inkling2_fp32_logit_softcap",
    "inkling2_invariant_attn_res",
    "inkling2_invariant_rms_norm",
]
