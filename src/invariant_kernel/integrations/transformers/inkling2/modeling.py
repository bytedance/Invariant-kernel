# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Install the 0-ULP Inkling-2-Small (``inkling2``) forward & autograd operators.

Binds every Inkling-2 device operator onto an official Hugging Face or VeOmni
``Inkling2ForConditionalGeneration`` / ``Inkling2ForCausalLM`` before FSDP2
sharding without replacing any ``nn.Parameter`` or mutating checkpoint keys:

- **High-precision BF16 / FP32 operators** (unchanged across BF16 and MXFP8/FP8 modes):
  - ``embed_tokens`` + ``embed_tokens.embed_norm`` (SM100 ordered-1024 RMSNorm)
  - All RMSNorms (``sm100_rms_norm_forward(..., zero_centered=False, use_rsqrt=True,
    use_gemma_sum=True)`` + ``sm100_rms_norm_backward``, 5 ordered 1024-wide slices
    at ``H=4608``)
  - Block Attention Residuals (``kernels.inkling2.attn_res.inkling2_attn_res``) with
    fused sublayer RMSNorm (FP32 mix, NO intermediate BF16 round) and tuple-unpacked
    gradient checkpointing (passing ``<= 8`` unique ``[B, S, H]`` block tensors
    instead of per-layer ``torch.cat`` copies)
  - Hybrid 5:1 Local-SWA / Global-Full attention (``attention.py`` -> Stage 1
    ``kernels.inkling2.{sconv,prologue,attention}``) with static ``k=4`` local and
    dynamic ``k=4`` global K/V short convolutions and canonical ``tp_tree_leaves``
    binary-tree RowParallel ``o_proj.linear``
  - Post-attention & post-MLP static ``k=4`` short convolutions with fused unrounded
    FP32 residual accumulation (``kernels.inkling2.sconv.inkling2_static_sconv_varlen``)
  - Frozen Perception Encoder ViT (``model.vision_tower``, ``requires_grad=False``,
    ``@torch.no_grad()`` -> ``integrations.transformers.inkling2.vision.inkling2_vit_forward_from_hf_module``)
  - FP32 MoE Router (``E=384, K=8``, sigmoid + FP32 bias, deterministic lower-ID
    tie-break, log-space ``_sum8`` renorm ``* 8.0``)
  - FP32-output ``lm_head`` (``V=200,058``, NO intermediate BF16 cast) + FP32
    ``30.0 * tanh(z / 30.0)`` softcap + 196-tile selected-logprob reduction
- **Dual-precision MoE experts (BF16 or MXFP8/FP8 W8A8 UE8M0)**:
  - Softcapped SwiGLU ("SiTU": ``4*tanh(g/4) * sigmoid(g) * 25*tanh(u/25)``)
  - Topology-invariant EP All-to-All with canonical ``ep_tree_leaves in {0,1,2,4,8}``
    binary-tree leaf reduction

Acyclic boundary: imports strictly from ``invariant_kernel.kernels`` and
sibling ``integrations.transformers`` modules (never ``veomni``/``verl``/``vllm``).
"""

from __future__ import annotations

from functools import partial
from types import MethodType
from typing import Any, Sequence

import torch
import torch.nn.functional as F

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.common.dist_p2p import launch_tree_reduce
from invariant_kernel.kernels.common.fp8.backward import (
    sm100_fp8_dgrad_eligible,
    sm100_fp8_linear_backward,
    sm100_fp8_wgrad_eligible,
)
from invariant_kernel.kernels.common.linear.deep_gemm_loader import (
    make_deep_gemm_loader,
)
from invariant_kernel.kernels.common.linear.sm100_core import (
    run_sm100_spec_into,
    select_bucket_spec,
)
from invariant_kernel.kernels.inkling2.attn_res import inkling2_attn_res
from invariant_kernel.kernels.inkling2.moe import (
    inkling2_ep_all2all_moe,
    inkling2_moe_autograd,
)
from invariant_kernel.kernels.inkling2.router import (
    inkling2_bf16_linear,
    inkling2_moe_router,
    inkling2_router_logits,
)
from invariant_kernel.kernels.inkling2.sconv import (
    inkling2_dynamic_sconv_with_proj,
    inkling2_static_sconv_varlen,
)
from invariant_kernel.kernels.inkling2.vision import (
    inkling2_vit_projector_forward,
)

from .._fp32_preserve import preserve_fp32_state_across_module_to
from .._moe_ep_base import Fp32WeightCarrier, resolve_ep_state
from .._packed_row_metadata import validate_right_padded_lengths
from .._rms_norm_base import make_sm100_rms_norm_fns
from ..controlled_linear import controlled_linear
from .attention import (
    inkling2_full_attention_forward,
    inkling2_sliding_attention_forward,
)
from .invariant_logprob import (
    INKLING2_FINAL_LOGIT_SOFTCAP,
    INKLING2_VOCAB_SIZE,
    apply_inkling2_logit_softcap_fp32,
)
from .row_metadata import RowMetadata, current_rows
from .vision import (
    inkling2_vit_backbone_forward_from_hf_module,
    inkling2_vit_forward_from_hf_module,
)

INKLING2_FULL_LAYERS: int = 48
INKLING2_FULL_LOCAL_LAYERS: int = 40
INKLING2_FULL_GLOBAL_LAYERS: int = 8
INKLING2_FULL_ROUTED_EXPERTS: int = 384
INKLING2_HIDDEN_SIZE: int = 4608
INKLING2_INTERMEDIATE_SIZE: int = 2304
INKLING2_TOP_K: int = 8
INKLING2_PADDED_VOCAB_SIZE: int = 201_024
INKLING2_GATE_SOFTCAP: float = 4.0
INKLING2_UP_SOFTCAP: float = 25.0
INKLING2_ROUTE_SCALE: float = 8.0
INKLING2_ATTN_RES_BLOCK_SIZE: int = 6

SUPPORTED_INKLING2_TP_TREE_LEAVES: tuple[int, ...] = (1, 2, 4, 8)
SUPPORTED_INKLING2_EP_TREE_LEAVES: tuple[int, ...] = (0, 1, 2, 4, 8)

_FP32_PARAM_SUFFIXES: tuple[str, ...] = (
    ".attention_input.query",
    ".mlp_input.query",
    ".final_input.query",
    ".mlp.gate.weight",
    ".post_attention_convolution.conv1d.weight",
    ".post_mlp_convolution.conv1d.weight",
    ".sconv.conv1d.weight",
)

_FP32_BUFFER_LEAVES: frozenset[str] = frozenset(
    {"e_score_correction_bias", "inv_freq", "original_inv_freq"}
)


# ---------------------------------------------------------------------------
# Precision Classification & FP32 Parameter / Buffer Preservation
# ---------------------------------------------------------------------------


def _normalize_module_name(name: str) -> str:
    cleaned = name
    for prefix in ("_fsdp_wrapped_module.", "module."):
        while cleaned.startswith(prefix):
            cleaned = cleaned[len(prefix) :]
    return cleaned


def is_inkling2_fp32_param_name(name: str) -> bool:
    """Return True for Inkling-2 Parameters kept in FP32 under FSDP2."""
    cleaned = _normalize_module_name(name)
    prefixed = f".{cleaned}"
    return prefixed.endswith(_FP32_PARAM_SUFFIXES)


def is_inkling2_fp32_buffer_name(name: str) -> bool:
    """Return True for Inkling-2 Buffers kept in FP32 across ``.to()``."""
    cleaned = _normalize_module_name(name)
    leaf = cleaned.rsplit(".", 1)[-1]
    return leaf in _FP32_BUFFER_LEAVES


def is_inkling2_fp32_state_name(name: str) -> bool:
    """Return True for any Inkling-2 Parameter or Buffer kept in FP32."""
    return is_inkling2_fp32_param_name(name) or is_inkling2_fp32_buffer_name(name)


def inkling2_fp32_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return all FP32-contract Parameters on an Inkling-2 model."""
    return [
        param
        for name, param in model.named_parameters()
        if is_inkling2_fp32_param_name(name)
    ]


def ensure_meta_inkling2_fp32_params(model: torch.nn.Module) -> None:
    """Keep meta-initialized Inkling-2 FP32 Parameters and Buffers in FP32."""
    with torch.no_grad():
        for param in inkling2_fp32_parameters(model):
            if param.is_meta and param.dtype is not torch.float32:
                param.data = param.data.to(dtype=torch.float32)
        for name, buf in model.named_buffers():
            if is_inkling2_fp32_buffer_name(name) and buf.is_meta and buf.dtype is not torch.float32:
                buf.data = buf.data.to(dtype=torch.float32)


def preserve_inkling2_fp32_params(model: torch.nn.Module) -> torch.nn.Module:
    """Preserve Inkling-2 FP32 AttnRes, router, sconv, and RoPE state across ``model.to()``."""
    return preserve_fp32_state_across_module_to(
        model,
        is_param=is_inkling2_fp32_param_name,
        is_buffer=is_inkling2_fp32_buffer_name,
        guard_attr="_inkling2_preserve_fp32_across_to",
    )


def inkling2_text_model(model: torch.nn.Module) -> torch.nn.Module:
    """Return the ``Inkling2TextModel`` backbone from VLM, CausalLM, or bare text model."""
    inner = getattr(model, "model", None)
    if inner is not None:
        lm = getattr(inner, "language_model", None)
        if lm is not None and hasattr(lm, "layers"):
            return lm
        if hasattr(inner, "layers"):
            return inner
    lm = getattr(model, "language_model", None)
    if lm is not None and hasattr(lm, "layers"):
        return lm
    if hasattr(model, "layers"):
        return model
    raise RuntimeError("Inkling-2 model requires a .model.language_model.layers or .model.layers backbone")


def inkling2_vision_tower(model: torch.nn.Module) -> torch.nn.Module | None:
    """Return the ``Inkling2VisionModel`` submodule if present, else ``None``."""
    inner = getattr(model, "model", None)
    if inner is not None and getattr(inner, "vision_tower", None) is not None:
        return inner.vision_tower
    return getattr(model, "vision_tower", None)


def inkling2_vision_projector(model: torch.nn.Module) -> torch.nn.Module | None:
    """Return the ``vision_tower.merger`` 2-layer projector if present, else ``None``."""
    vision_tower = inkling2_vision_tower(model)
    if vision_tower is None:
        return None
    return getattr(vision_tower, "merger", None)


def inkling2_frozen_vit_backbone_modules(model: torch.nn.Module) -> list[torch.nn.Module]:
    """Return frozen ViT backbone child modules of ``vision_tower``, excluding ``merger``.

    Excluding the frozen ``0.328B`` ViT backbone (~0.6 GiB BF16) from FSDP2
    sharding replicates it per GPU so mixed text-only vs multimodal ranks
    never enter asymmetric FSDP2 ``unshard()`` collectives on ViT encoder layers.
    """
    vision_tower = inkling2_vision_tower(model)
    if vision_tower is None:
        return []
    merger = getattr(vision_tower, "merger", None)
    children = [child for name, child in vision_tower.named_children() if child is not merger and name != "merger"]
    if not children and merger is None:
        return [vision_tower]
    return children


def inkling2_frozen_vit_backbone_parameters(model: torch.nn.Module) -> list[torch.nn.Parameter]:
    """Return all ViT backbone ``nn.Parameter`` objects excluding ``vision_tower.merger``."""
    vision_tower = inkling2_vision_tower(model)
    if vision_tower is None:
        return []
    merger = getattr(vision_tower, "merger", None)
    merger_param_ids = {id(p) for p in merger.parameters()} if merger is not None else set()
    return [p for p in vision_tower.parameters() if id(p) not in merger_param_ids]


def _merger_has_trainable_params(merger: torch.nn.Module | None) -> bool:
    if merger is None:
        return False
    return any(p.requires_grad for p in merger.parameters())


def _merger_input_dim(merger: torch.nn.Module) -> int:
    lin1 = getattr(merger, "linear_1", None)
    if lin1 is not None:
        if hasattr(lin1, "in_features"):
            return int(lin1.in_features)
        w = getattr(lin1, "weight", None)
        if isinstance(w, torch.Tensor) and w.ndim == 2:
            return int(w.shape[1])
    for p in merger.parameters():
        if p.ndim == 2:
            return int(p.shape[1])
    raise RuntimeError("Could not infer input dimension of Inkling-2 vision_tower.merger")


def _inkling2_is_config_like(value: Any) -> bool:
    if value is None:
        return False
    if getattr(value, "model_type", None) in ("inkling2", "inkling2_text"):
        return True
    text_cfg = getattr(value, "text_config", None)
    return getattr(text_cfg, "model_type", None) in ("inkling2", "inkling2_text")


def _inkling2_text_config_from(config: Any) -> Any:
    if config is None:
        return None
    if hasattr(config, "get_text_config"):
        try:
            return config.get_text_config()
        except Exception:
            pass
    text_cfg = getattr(config, "text_config", None)
    return text_cfg if text_cfg is not None else config


def normalize_inkling2_tokenizer_special_tokens(
    tokenizer: Any,
    *,
    config: Any | None = None,
    name_or_path: Any | None = None,
) -> Any:
    """Resolve missing ``eos_token`` / ``pad_token`` on Inkling-2 checkpoints cleanly.

    Some released Inkling-2 checkpoints ship ``tokenizer_config.json`` with
    ``eos_token=None`` and ``pad_token=None`` while declaring
    ``eos_token_id=200006`` (``<|content_model_end_sampling|>``) in
    ``config.json`` and ``<|endoftext|>`` (id ``199999``) in
    ``special_tokens_map.json``. Populates both cleanly without mutating
    checkpoints that already specify them.
    """
    if tokenizer is None:
        return tokenizer
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    if eos_id is not None and pad_id is not None:
        return tokenizer

    cfg = config
    if cfg is None and name_or_path is not None:
        try:
            from transformers import AutoConfig

            cfg = AutoConfig.from_pretrained(name_or_path)
        except Exception:
            cfg = None
    if cfg is not None and not _inkling2_is_config_like(cfg):
        return tokenizer

    if eos_id is None and cfg is not None:
        cfg_eos = getattr(cfg, "eos_token_id", None)
        if cfg_eos is None:
            tcfg = _inkling2_text_config_from(cfg)
            cfg_eos = getattr(tcfg, "eos_token_id", None) if tcfg is not None else None
        if isinstance(cfg_eos, (list, tuple)):
            cfg_eos = cfg_eos[0] if cfg_eos else None
        if isinstance(cfg_eos, int):
            eos_tok = None
            conv_id = getattr(tokenizer, "convert_ids_to_tokens", None)
            if callable(conv_id):
                try:
                    eos_tok = conv_id(int(cfg_eos))
                except Exception:
                    eos_tok = None
            if isinstance(eos_tok, str) and eos_tok:
                try:
                    tokenizer.eos_token = eos_tok
                except Exception:
                    pass
            if getattr(tokenizer, "eos_token_id", None) is None:
                try:
                    tokenizer.eos_token_id = int(cfg_eos)
                except Exception:
                    pass
            eos_id = getattr(tokenizer, "eos_token_id", None)

    if getattr(tokenizer, "pad_token_id", None) is None:
        preferred_pad = "<|endoftext|>"
        conv_tok = getattr(tokenizer, "convert_tokens_to_ids", None)
        unk_id = getattr(tokenizer, "unk_token_id", None)
        resolved_pad_id = None
        if callable(conv_tok):
            try:
                cand_id = conv_tok(preferred_pad)
                if isinstance(cand_id, int) and cand_id >= 0 and cand_id != unk_id:
                    resolved_pad_id = cand_id
            except Exception:
                resolved_pad_id = None
        if resolved_pad_id is not None:
            try:
                tokenizer.pad_token = preferred_pad
            except Exception:
                pass
            if getattr(tokenizer, "pad_token_id", None) is None:
                try:
                    tokenizer.pad_token_id = int(resolved_pad_id)
                except Exception:
                    pass
        elif eos_id is not None:
            eos_str = getattr(tokenizer, "eos_token", None)
            if isinstance(eos_str, str) and eos_str:
                try:
                    tokenizer.pad_token = eos_str
                except Exception:
                    pass
            if getattr(tokenizer, "pad_token_id", None) is None:
                try:
                    tokenizer.pad_token_id = int(eos_id)
                except Exception:
                    pass
    return tokenizer


def _merger_input_dtype(merger: torch.nn.Module) -> torch.dtype:
    """Resolve input dtype matching ``merger``'s live parameter dtype (BF16 or FP32)."""
    lin1 = getattr(merger, "linear_1", None)
    w = getattr(lin1, "weight", None) if lin1 is not None else None
    if isinstance(w, torch.Tensor) and w.is_floating_point():
        return w.dtype
    for p in merger.parameters():
        if p.is_floating_point():
            return p.dtype
    return torch.bfloat16


def inkling2_dummy_vision_projector_loss(
    model: torch.nn.Module,
    device: torch.device | str | None = None,
) -> torch.Tensor:
    """Compute a 0-weighted dummy loss touching ``vision_tower.merger`` on text-only ranks.

    When ``train_vision_projector=True`` and a rank receives a text-only batch
    (``pixel_values is None``), invoking ``merger(zero_1tok)`` ensures FSDP2's
    forward/backward hooks and ReduceScatter run symmetrically across mixed
    text/multimodal ranks while contributing exact ``0.0`` loss and ``0.0`` gradients.
    """
    merger = inkling2_vision_projector(model)
    if not _merger_has_trainable_params(merger):
        target_dev = torch.device(device) if device is not None else torch.device("cpu")
        return torch.zeros((), device=target_dev, dtype=torch.float32)
    assert merger is not None
    if device is None:
        first_param = next(merger.parameters())
        target_dev = first_param.device
    else:
        target_dev = torch.device(device)
    in_dim = _merger_input_dim(merger)
    in_dtype = _merger_input_dtype(merger)
    dummy_in = torch.zeros((1, in_dim), device=target_dev, dtype=in_dtype)
    dummy_out = merger(dummy_in)
    return dummy_out.float().sum() * 0.0


def inkling2_right_padded_lengths(
    attention_mask: torch.Tensor | None,
    batch: int,
    tokens: int,
) -> list[int]:
    """Validate and return right-padded sequence lengths for Inkling-2."""
    return validate_right_padded_lengths(
        attention_mask, batch, tokens, error_prefix="Inkling-2"
    )


_text_model = inkling2_text_model
_right_padded_lengths = inkling2_right_padded_lengths


# ---------------------------------------------------------------------------
# 0-ULP Fixed-Order BF16 Linears, FP32-Out Linear, & Canonical TP Tree Linear
# ---------------------------------------------------------------------------

_INF_M: int = 1 << 60
_INKLING2_TP_TREE_MAX_LEAF_BYTES: int = 576 * 1024 * 1024  # 8 leaves * 8192 * 4608 * 2B

_load_inkling2_sm100_deep_gemm = make_deep_gemm_loader(
    required_version=None,
    consumer_label="Inkling-2 SM100 BF16 linear",
    allow_vllm_vendored=True,
    require_bf16_gemm_nt=True,
    track_sys_modules=False,
)

# Calibrated B200 SM100 0-ULP BF16 linear dispatch table for Inkling-2-Small
# (all specs use sequential UMMA_K=16 BF16->FP32 accumulation and single FP32->BF16
# rounding, producing 0-ULP bitwise identical outputs to deep_gemm.bf16_gemm_nt).
_INKLING2_SM100_DISPATCH_BY_NK: dict[tuple[int, int], tuple[tuple[int, str], ...]] = {
    # q_proj.linear & o_proj.gate_proj
    (6144, 4608): (
        (8, "L_64x8_s12_t2_wFirst"),
        (64, "L_sw_128x64_c21_wFirst_xLast"),
        (128, "L_128x64_c21_s9_t8"),
        (256, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (1024, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (8192, "dg_nk"),
        (16384, "Q_256x192_c21_clc_z8N_s7e1_wLast"),
        (32768, "dg_nk"),
        (_INF_M, "Q_sw_256x256_c21_clc_z16H_s6e2"),
    ),
    # o_proj.linear (leaves=1)
    (4608, 6144): (
        (8, "L_64x8_s12_t2_wFirst"),
        (64, "L_64x48_k64_c11_occ2"),
        (128, "L_128x64_c21_s9_t8"),
        (256, "L_128x128_c21_s8_t1_wLast"),
        (512, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (1024, "Q_256x256_c21_clc_z8N_s6e2"),
        (8192, "dg_nk"),
        (16384, "Q_sw_256x256_c21_clc_z16H_s6e2"),
        (32768, "Q_256x256_c21_clc_z16N"),
        (_INF_M, "Q_256x256_c21_clc_z16H"),
    ),
    # k_proj.linear & v_proj.linear
    (1024, 4608): (
        (64, "L_64x16_s11_t1"),
        (128, "L_128x64_c21_s9_t8"),
        (512, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (1024, "L_128x128_c21_s8_t1_wLast"),
        (2048, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (4096, "Q_256x256_c21_clc_z8N_s6e2"),
        (16384, "dg_nk"),
        (_INF_M, "Q_256x256_c21_clc_z16H"),
    ),
    # relative_position_bias.linear (r_proj)
    (768, 4608): (
        (16, "L_64x8_s12_t2_wFirst"),
        (128, "L_64x16_s11_t1"),
        (1024, "L_sw_128x64_c21_wFirst_xLast"),
        (2048, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (32768, "dg_nk"),
        (_INF_M, "Q_256x256_c21_clc_z16H"),
    ),
    # sink_proj (N=48, 8-aligned — eliminates N->64 zero-padding and copy)
    (48, 4608): (
        (16, "L_64x8_s12_t2_wFirst"),
        (128, "L_64x16_s11_t1"),
        (1024, "L_64x48_k64_c11_occ2"),
        (2048, "LT_128x64_k128_c21_e64_es2_t4_xLwF"),
        (8192, "LT_128x96_k64_c21_e32_es3_t8"),
        (_INF_M, "Q_256x128_c21_clc_s8e2_wLast"),
    ),
    # o_proj leaf slices for tp_tree_leaves in {8, 4, 2}
    (4608, 768): (
        (64, "L_64x48_k64_c11_occ2"),
        (128, "L_sw_128x64_c21_wFirst_xLast"),
        (256, "L_128x128_c21_s8_t1_wLast"),
        (512, "LT_256x128_k64_c21_e64_es2_t8_xFwL"),
        (2048, "Q_256x128_c21_clc_s8e2_wLast"),
        (_INF_M, "Q_256x256_c21_clc_z4M_s6e2_wLast"),
    ),
    (4608, 1536): (
        (64, "L_64x48_k64_c11_occ2"),
        (256, "L_128x128_c21_s8_t1_wLast"),
        (1024, "Q_256x128_c21_clc_s8e2_wLast"),
        (_INF_M, "Q_sw_256x256_c21_clc_z16H_s6e2"),
    ),
    (4608, 3072): (
        (64, "L_64x48_k64_c11_occ2"),
        (256, "L_128x128_c21_s8_t1_wLast"),
        (1024, "Q_256x128_c21_clc_s8e2_wLast"),
        (_INF_M, "Q_sw_256x256_c21_clc_z16H_s6e2"),
    ),
}


def _ensure_sm100_bf16_aligned_2d(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    t = (
        tensor
        if (tensor.dtype is torch.bfloat16 and tensor.device == device and tensor.is_contiguous())
        else tensor.to(device=device, dtype=torch.bfloat16).contiguous()
    )
    if (t.data_ptr() & 15) != 0:
        t = t.clone(memory_format=torch.contiguous_format)
    return t


def inkling2_bf16_linear_into(
    x: torch.Tensor,
    weight: torch.Tensor,
    out: torch.Tensor,
) -> torch.Tensor:
    """Write 0-ULP BF16 ``x @ weight.T`` into ``out`` via SM100 CuTe/DeepGEMM dispatch."""
    if x.ndim != 2 or weight.ndim != 2 or out.ndim != 2:
        raise ValueError(
            f"inkling2_bf16_linear_into expects 2D tensors, got x={tuple(x.shape)} "
            f"w={tuple(weight.shape)} out={tuple(out.shape)}"
        )
    m, k = int(x.shape[0]), int(x.shape[1])
    n, k_w = int(weight.shape[0]), int(weight.shape[1])
    if k != k_w or tuple(out.shape) != (m, n):
        raise ValueError(
            f"inkling2_bf16_linear_into shape mismatch: x={tuple(x.shape)}, "
            f"w={tuple(weight.shape)}, out={tuple(out.shape)}"
        )
    if m == 0 or n == 0:
        return out
    if not x.is_cuda or not is_sm100(x.device):
        raise RuntimeError("Inkling-2 BF16 linear requires NVIDIA B200/SM100 CUDA tensors")
    if (
        (n, k) in _INKLING2_SM100_DISPATCH_BY_NK
        and out.dtype is torch.bfloat16
        and out.device == x.device
        and out.is_contiguous()
        and (out.data_ptr() & 15) == 0
    ):
        x_c = _ensure_sm100_bf16_aligned_2d(x, x.device)
        w_c = _ensure_sm100_bf16_aligned_2d(weight, x.device)
        spec = select_bucket_spec(m, n, k, _INKLING2_SM100_DISPATCH_BY_NK)
        run_sm100_spec_into(
            x_c,
            w_c,
            out,
            spec=spec,
            load_deep_gemm_fn=_load_inkling2_sm100_deep_gemm,
        )
        return out
    return inkling2_bf16_linear(x, weight, out=out)


def inkling2_bf16_linear_forward(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Compute 0-ULP BF16 ``x @ weight.T`` on SM100."""
    m = int(x.shape[0])
    n = int(weight.shape[0])
    out = torch.empty((m, n), device=x.device, dtype=torch.bfloat16)
    return inkling2_bf16_linear_into(x, weight, out)


def inkling2_bf16_linear_f32out(
    x: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Compute 0-ULP BF16-input FP32-output ``x @ weight.T`` (NO intermediate BF16 cast)."""
    if x.ndim != 2 or weight.ndim != 2:
        raise ValueError(
            f"inkling2_bf16_linear_f32out expects 2D tensors, got x={tuple(x.shape)} w={tuple(weight.shape)}"
        )
    m, k = int(x.shape[0]), int(x.shape[1])
    n, k_w = int(weight.shape[0]), int(weight.shape[1])
    if k != k_w:
        raise ValueError(f"inkling2_bf16_linear_f32out K mismatch: {k} != {k_w}")
    if m == 0 or n == 0:
        return torch.empty((m, n), device=x.device, dtype=torch.float32)

    if not x.is_cuda:
        x_b = x.to(torch.bfloat16) if x.dtype is not torch.bfloat16 else x
        w_b = weight.to(device=x.device, dtype=torch.bfloat16)
        return F.linear(x_b.float(), w_b.float())

    if not is_sm100(x.device):
        raise RuntimeError("Inkling-2 FP32-out BF16 linear requires NVIDIA B200/SM100 CUDA tensors")

    x_c = x if (x.dtype is torch.bfloat16 and x.is_contiguous()) else x.to(torch.bfloat16).contiguous()
    w_c = (
        weight
        if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
        else weight.to(device=x.device, dtype=torch.bfloat16).contiguous()
    )
    return inkling2_router_logits(x_c, w_c)


class _Inkling2Fp32OutLinearFn(torch.autograd.Function):
    """0-ULP BF16->FP32 ``lm_head`` forward with dtype-safe BF16 STE backward."""

    @staticmethod
    def forward(ctx: Any, hidden_states: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
        orig_shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, int(orig_shape[-1])).contiguous()
        out_2d = inkling2_bf16_linear_f32out(x_2d, weight)
        ctx.x_shape = orig_shape
        ctx.x_dtype = hidden_states.dtype
        ctx.w_dtype = weight.dtype
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_2d, weight)
        return out_2d.view(*orig_shape[:-1], int(out_2d.shape[-1]))

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        if not (need_x or need_w):
            return None, None
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        x_2d, weight = ctx.saved_tensors
        compute_dtype = x_2d.dtype if x_2d.dtype in (torch.bfloat16, torch.float32) else torch.bfloat16
        g_2d = grad_output.reshape(-1, int(grad_output.shape[-1]))
        if g_2d.dtype is not compute_dtype or not g_2d.is_contiguous():
            g_2d = g_2d.to(compute_dtype).contiguous()
        x_c = x_2d if x_2d.dtype is compute_dtype else x_2d.to(compute_dtype)
        dx = None
        dw = None
        if need_x:
            w_c = weight if weight.dtype is compute_dtype else weight.to(device=x_c.device, dtype=compute_dtype)
            dx_2d = torch.mm(g_2d, w_c)
            if dx_2d.dtype is not ctx.x_dtype:
                dx_2d = dx_2d.to(ctx.x_dtype)
            dx = dx_2d.view(ctx.x_shape)
        if need_w:
            dw = torch.mm(g_2d.t(), x_c)
            if dw.dtype is not ctx.w_dtype:
                dw = dw.to(ctx.w_dtype)
        return dx, dw


def inkling2_fp32_out_linear_autograd(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Run Inkling-2 BF16->FP32 linear (``lm_head``) with autograd backward."""
    return _Inkling2Fp32OutLinearFn.apply(hidden_states, weight)


def _canonical_bf16_tree_reduce_list(leaves: list[torch.Tensor]) -> torch.Tensor:
    n = len(leaves)
    if n == 1:
        return leaves[0]
    if n == 2:
        return (leaves[0].float() + leaves[1].float()).to(torch.bfloat16)
    if n == 4:
        lo = (leaves[0].float() + leaves[1].float()).to(torch.bfloat16)
        hi = (leaves[2].float() + leaves[3].float()).to(torch.bfloat16)
        return (lo.float() + hi.float()).to(torch.bfloat16)
    if n == 8:
        a = _canonical_bf16_tree_reduce_list(leaves[:4])
        b = _canonical_bf16_tree_reduce_list(leaves[4:])
        return (a.float() + b.float()).to(torch.bfloat16)
    raise ValueError(f"Canonical BF16 binary tree requires 1, 2, 4, or 8 leaves, got {n}")


def _inkling2_bf16_row_parallel_tree_forward(
    x_2d: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_tree_leaves: int,
) -> torch.Tensor:
    """Compute 0-ULP BF16 row-parallel linear replaying ``tp_tree_leaves`` TP ranks."""
    leaves = int(tp_tree_leaves)
    if leaves not in SUPPORTED_INKLING2_TP_TREE_LEAVES:
        raise ValueError(
            f"Inkling-2 tp_tree_leaves must be in {SUPPORTED_INKLING2_TP_TREE_LEAVES}, got {leaves}"
        )
    if leaves == 1:
        if not x_2d.is_cuda:
            return F.linear(
                x_2d.to(torch.bfloat16),
                weight.to(device=x_2d.device, dtype=torch.bfloat16),
            )
        w_bf16 = (
            weight
            if (weight.dtype is torch.bfloat16 and weight.is_contiguous() and weight.device == x_2d.device)
            else weight.to(device=x_2d.device, dtype=torch.bfloat16).contiguous()
        )
        return inkling2_bf16_linear_forward(x_2d, w_bf16)

    m, k = int(x_2d.shape[0]), int(x_2d.shape[1])
    n = int(weight.shape[0])
    if k % leaves != 0:
        raise ValueError(f"Inkling-2 row-parallel tree requires K={k} divisible by {leaves}")
    k_leaf = k // leaves

    x_bf16 = (
        x_2d
        if (x_2d.dtype is torch.bfloat16 and x_2d.is_contiguous())
        else x_2d.to(torch.bfloat16).contiguous()
    )
    w_bf16 = (
        weight
        if (weight.dtype is torch.bfloat16 and weight.is_contiguous() and weight.device == x_bf16.device)
        else weight.to(device=x_bf16.device, dtype=torch.bfloat16).contiguous()
    )

    if x_bf16.is_cuda and is_sm100(x_bf16.device) and k_leaf % 64 == 0 and n >= 64 and n % 64 == 0:
        if (x_bf16.data_ptr() & 15) != 0:
            x_bf16 = x_bf16.clone(memory_format=torch.contiguous_format)
        if (w_bf16.data_ptr() & 15) != 0:
            w_bf16 = w_bf16.clone(memory_format=torch.contiguous_format)
        if (n, k_leaf) in _INKLING2_SM100_DISPATCH_BY_NK and m > 0:
            leaf_row_bytes = leaves * n * 2
            max_rows = max(256, _INKLING2_TP_TREE_MAX_LEAF_BYTES // max(1, leaf_row_bytes))
            chunk_rows = m if m <= max_rows else min(m, max(256, (max_rows // 256) * 256))
            output = torch.empty((m, n), dtype=torch.bfloat16, device=x_bf16.device)
            leaves_buf = torch.empty(
                (leaves, chunk_rows, n), dtype=torch.bfloat16, device=x_bf16.device
            )
            w_slices = [w_bf16[:, l * k_leaf : (l + 1) * k_leaf] for l in range(leaves)]
            for r0 in range(0, m, chunk_rows):
                r1 = min(m, r0 + chunk_rows)
                cm = r1 - r0
                spec = select_bucket_spec(cm, n, k_leaf, _INKLING2_SM100_DISPATCH_BY_NK)
                chunk_leaves = leaves_buf if cm == chunk_rows else leaves_buf[:, :cm]
                for l in range(leaves):
                    run_sm100_spec_into(
                        x_bf16[r0:r1, l * k_leaf : (l + 1) * k_leaf],
                        w_slices[l],
                        chunk_leaves[l],
                        spec=spec,
                        load_deep_gemm_fn=_load_inkling2_sm100_deep_gemm,
                    )
                launch_tree_reduce(chunk_leaves, output[r0:r1])
            return output

        from invariant_kernel.kernels.common.linear.tp_tree import (
            tp_row_parallel_linear_local_forward,
        )

        return tp_row_parallel_linear_local_forward(
            x_bf16,
            w_bf16,
            num_leaves=leaves,
            tp_size=1,
        )

    leaf_outs: list[torch.Tensor] = []
    for idx in range(leaves):
        s0, s1 = idx * k_leaf, (idx + 1) * k_leaf
        xl = x_bf16[:, s0:s1].contiguous()
        wl = w_bf16[:, s0:s1].contiguous()
        if x_bf16.is_cuda:
            leaf_outs.append(inkling2_bf16_linear_forward(xl, wl))
        else:
            leaf_outs.append(F.linear(xl.float(), wl.float()).to(torch.bfloat16))
    return _canonical_bf16_tree_reduce_list(leaf_outs)


class _Inkling2RowParallelTreeLinearFn(torch.autograd.Function):
    """0-ULP BF16 linear (optional ``tp_tree_leaves``) with BF16 STE or pure-FP8 backward."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        weight: torch.Tensor,
        tp_tree_leaves: int,
        fp8_backward: bool,
        force_fp8_backward: bool,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_2d = (
            x
            if (x.ndim == 2 and x.is_contiguous() and x.dtype is torch.bfloat16)
            else x.reshape(-1, int(orig_shape[-1])).to(torch.bfloat16).contiguous()
        )
        out_2d = _inkling2_bf16_row_parallel_tree_forward(
            x_2d, weight, tp_tree_leaves=int(tp_tree_leaves)
        )
        ctx.x_shape = orig_shape
        ctx.x_dtype = x.dtype
        ctx.w_dtype = weight.dtype
        ctx.fp8_backward = bool(fp8_backward)
        ctx.force_fp8_backward = bool(force_fp8_backward)
        if ctx.needs_input_grad[0] or ctx.needs_input_grad[1]:
            ctx.save_for_backward(x_2d, weight)
        out = out_2d.view(*orig_shape[:-1], int(out_2d.shape[-1]))
        return out if out.dtype is x.dtype else out.to(x.dtype)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        need_x = bool(ctx.needs_input_grad[0])
        need_w = bool(ctx.needs_input_grad[1])
        if not (need_x or need_w):
            return None, None, None, None, None
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)
        x_2d, weight = ctx.saved_tensors
        g_2d = grad_output.reshape(-1, int(grad_output.shape[-1]))
        if g_2d.dtype is not torch.bfloat16 or not g_2d.is_contiguous():
            g_2d = g_2d.to(torch.bfloat16).contiguous()
        if ctx.fp8_backward:
            w_arg = weight if weight.device == x_2d.device else weight.to(device=x_2d.device)
            dx_2d, dw = sm100_fp8_linear_backward(
                g_2d,
                x_2d,
                w_arg,
                need_x=need_x,
                need_w=need_w,
                x_dtype=ctx.x_dtype,
                w_dtype=ctx.w_dtype,
                force_fp8=ctx.force_fp8_backward,
            )
            dx = dx_2d.view(ctx.x_shape) if dx_2d is not None else None
            return dx, dw, None, None, None
        dx = None
        dw = None
        if need_x:
            w_b = weight if weight.dtype is torch.bfloat16 else weight.to(device=x_2d.device, dtype=torch.bfloat16)
            dx_2d = torch.mm(g_2d, w_b)
            if ctx.x_dtype is not torch.bfloat16:
                dx_2d = dx_2d.to(ctx.x_dtype)
            dx = dx_2d.view(ctx.x_shape)
        if need_w:
            dw = torch.mm(g_2d.t(), x_2d)
            if ctx.w_dtype is not torch.bfloat16:
                dw = dw.to(ctx.w_dtype)
        return dx, dw, None, None, None


def inkling2_row_parallel_linear_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    tp_tree_leaves: int = 1,
    fp8_backward: bool = False,
    force_fp8_backward: bool = False,
) -> torch.Tensor:
    """Compute Inkling-2 BF16 linear with optional TP tree replay & pure-FP8 backward."""
    leaves = int(tp_tree_leaves)
    if leaves > 1 or fp8_backward:
        return _Inkling2RowParallelTreeLinearFn.apply(
            hidden_states,
            weight,
            leaves,
            bool(fp8_backward),
            bool(force_fp8_backward),
        )
    return controlled_linear(
        hidden_states,
        weight,
        inkling2_bf16_linear_forward,
        allow_cpu_reference=not hidden_states.is_cuda,
    )


def _inkling2_bf16_linear_forward(
    self: torch.nn.Linear,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    if self.bias is not None:
        raise RuntimeError("Inkling-2 invariant text BF16 linear does not admit biases")
    tp_leaves = int(getattr(self, "_inkling2_tp_tree_leaves", 1) or 1)
    fp8_bwd = bool(getattr(self, "_inkling2_fp8_backward", False))
    return inkling2_row_parallel_linear_forward(
        hidden_states,
        self.weight,
        tp_tree_leaves=tp_leaves,
        fp8_backward=fp8_bwd,
    )


def _inkling2_fp32_out_linear_forward(
    self: torch.nn.Linear,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    if self.bias is not None:
        raise RuntimeError("Inkling-2 invariant lm_head linear does not admit biases")
    return inkling2_fp32_out_linear_autograd(hidden_states, self.weight)


def _inkling2_logit_softcap_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    softcap = getattr(self, "softcap", INKLING2_FINAL_LOGIT_SOFTCAP)
    return apply_inkling2_logit_softcap_fp32(hidden_states, softcap)


# ---------------------------------------------------------------------------
# 0-ULP RMSNorm (zero_centered=False, use_rsqrt=True, use_gemma_sum=True)
# ---------------------------------------------------------------------------


_Inkling2RMSNormFn, _Inkling2FusedAddRMSNormFn = make_sm100_rms_norm_fns(
    zero_centered=False,
    use_rsqrt=True,
    use_gemma_sum=True,
    error_prefix="Inkling-2",
    required_widths=(4608,),
)


def _inkling2_rms_norm_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    eps = float(getattr(self, "variance_epsilon", getattr(self, "eps", 1e-6)))
    return _Inkling2RMSNormFn.apply(hidden_states, self.weight, eps)


# ---------------------------------------------------------------------------
# 0-ULP Block AttnRes, Post-Sublayer Static ShortConv, & Tuple-Unpacked Layers
# ---------------------------------------------------------------------------


def _inkling2_attn_res_call(
    sources: Sequence[torch.Tensor],
    queries: torch.Tensor,
    norm_weight: torch.Tensor | None,
    *,
    last_addend: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    return inkling2_attn_res(
        sources,
        queries,
        norm_weight,
        last_addend=last_addend,
        eps=eps,
        norm_eps=norm_eps,
        normalize_values=True,
        query_prescaled=False,
    )


def _inkling2_static_sconv_call(
    x: torch.Tensor,
    weight: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    return inkling2_static_sconv_varlen(
        x,
        weight,
        cu_seqlens=cu_seqlens,
        addend=addend,
        residual=residual,
    )


class _ZeroCopyNonViewFn(torch.autograd.Function):
    """Detach PyTorch view metadata (``_base``) with zero HBM copy for FSDP2 boundaries.

    PyTorch FSDP2 (``_fsdp_state._register_pre_backward_hook``) warns whenever an
    FSDP2-wrapped module returns a grad-requiring view tensor (``t._base is not None``)
    because downstream in-place operations on a view drop pre-backward hooks. Sharing
    the underlying contiguous storage via a fresh autograd-node tensor yields
    ``_base is None`` with zero extra memory allocation, zero data copy, and bit-exact
    ``0-ULP`` forward/backward parity.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor) -> torch.Tensor:
        ctx.orig_shape = x.shape
        if not x.is_contiguous() or x.is_meta:
            return x.contiguous()
        out = torch.empty((0,), dtype=x.dtype, device=x.device)
        out.set_(x.untyped_storage(), x.storage_offset(), x.shape, x.stride())
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> torch.Tensor:
        return grad_output.reshape(ctx.orig_shape)


def _ensure_fsdp_non_view(tensor: torch.Tensor) -> torch.Tensor:
    """Return a bit-identical non-view tensor (``_base is None``) for FSDP2 outputs."""
    if (
        not isinstance(tensor, torch.Tensor)
        or getattr(tensor, "_base", None) is None
        or not torch.is_grad_enabled()
        or not tensor.requires_grad
    ):
        return tensor
    if type(tensor) is not torch.Tensor:
        return tensor.clone()
    return _ZeroCopyNonViewFn.apply(tensor)


def _inkling2_attn_res_module_forward(
    self: torch.nn.Module,
    sources: Sequence[torch.Tensor],
    norm_weight: torch.Tensor | None,
    *,
    last_addend: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    """FSDP2-safe ``Inkling2BlockAttentionResidual.forward`` invoked via ``mod(...)``."""
    return _ensure_fsdp_non_view(
        _inkling2_attn_res_call(
            sources,
            self.query,
            norm_weight,
            last_addend=last_addend,
            eps=eps,
            norm_eps=norm_eps,
        )
    )


def _inkling2_static_sconv_module_forward(
    self: torch.nn.Module,
    x: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    """FSDP2-safe ``Inkling2ShortConvolution.forward`` invoked via ``mod(...)``."""
    return _ensure_fsdp_non_view(
        _inkling2_static_sconv_call(
            x,
            self.conv1d.weight,
            cu_seqlens=cu_seqlens,
            addend=addend,
            residual=residual,
        )
    )


def _inkling2_dynamic_sconv_module_forward(
    self: torch.nn.Module,
    x: torch.Tensor,
    x_in: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    head_dim: int,
) -> torch.Tensor:
    """FSDP2-safe ``Inkling2DynamicShortConvolution.forward`` invoked via ``mod(...)``."""
    return _ensure_fsdp_non_view(
        inkling2_dynamic_sconv_with_proj(
            x,
            x_in,
            self.static_weight,
            self.weight_proj.weight,
            cu_seqlens=cu_seqlens,
            head_dim=head_dim,
        )
    )


def _call_inkling2_attn_res(
    mod: torch.nn.Module,
    sources: Sequence[torch.Tensor],
    norm_weight: torch.Tensor | None,
    *,
    last_addend: torch.Tensor | None = None,
    eps: float = 1e-6,
    norm_eps: float = 1e-6,
) -> torch.Tensor:
    if getattr(mod, "_inkling2_invariant_attn_res", False):
        return mod(
            sources,
            norm_weight,
            last_addend=last_addend,
            eps=eps,
            norm_eps=norm_eps,
        )
    return _inkling2_attn_res_call(
        sources,
        mod.query,
        norm_weight,
        last_addend=last_addend,
        eps=eps,
        norm_eps=norm_eps,
    )


def _call_inkling2_static_sconv(
    mod: torch.nn.Module,
    x: torch.Tensor,
    *,
    cu_seqlens: torch.Tensor,
    addend: torch.Tensor | None = None,
    residual: torch.Tensor | None = None,
) -> torch.Tensor:
    if getattr(mod, "_inkling2_invariant_sconv", False):
        return mod(
            x,
            cu_seqlens=cu_seqlens,
            addend=addend,
            residual=residual,
        )
    return _inkling2_static_sconv_call(
        x,
        mod.conv1d.weight,
        cu_seqlens=cu_seqlens,
        addend=addend,
        residual=residual,
    )


def _unpack_block_states(
    hidden_states: torch.Tensor,
    block_states_args: tuple[torch.Tensor, ...],
) -> tuple[torch.Tensor, ...]:
    """Normalize unpacked ``*block_states`` or legacy 4D ``[B, S, N_blk, H]`` tensor."""
    if not block_states_args:
        return ()
    if (
        len(block_states_args) == 1
        and block_states_args[0].ndim == hidden_states.ndim + 1
    ):
        legacy = block_states_args[0]
        if int(legacy.shape[-2]) == 0:
            return ()
        return tuple(legacy.unbind(dim=-2))
    return block_states_args


def _resolve_cu_seqlens_for_hidden(
    hidden_states: torch.Tensor,
    rows: RowMetadata | None,
) -> torch.Tensor:
    device = hidden_states.device
    if rows is not None:
        return rows.cu_seqlens.to(device=device, dtype=torch.int32)
    batch, seq_len = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    return torch.arange(0, (batch + 1) * seq_len, seq_len, device=device, dtype=torch.int32)


def _flatten_hidden(tensor: torch.Tensor, rows: RowMetadata | None) -> torch.Tensor:
    if rows is not None:
        return rows.pack(tensor)
    return tensor.reshape(-1, int(tensor.shape[-1]))


def _unflatten_hidden(
    flat: torch.Tensor,
    orig_shape: torch.Size,
    rows: RowMetadata | None,
) -> torch.Tensor:
    if rows is not None:
        return rows.scatter(flat)
    return flat.view(*orig_shape)


def _inkling2_decoder_layer_impl(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    *block_states: torch.Tensor,
    attention_mask: torch.Tensor | None = None,
    relative_distance: torch.Tensor | None = None,
    conv_mask: torch.Tensor | None = None,
    cache: Any | None = None,
    position_ids: torch.Tensor | None = None,
    **kwargs: Any,
) -> torch.Tensor:
    """0-ULP Inkling-2 decoder layer body (both Sliding and Full) with tuple-unpacked AttnRes."""
    del attention_mask, relative_distance, conv_mask
    if cache is not None or kwargs.get("past_key_values") is not None:
        raise RuntimeError("Inkling-2 invariant decoder layer is stateless (cache must be None)")

    orig_shape = hidden_states.shape
    rows: RowMetadata | None = kwargs.get("_inkling2_rows")
    if rows is None:
        rows = current_rows()
    cu_seqlens = _resolve_cu_seqlens_for_hidden(hidden_states, rows)

    flat_h = _flatten_hidden(hidden_states, rows)
    flat_blocks = tuple(_flatten_hidden(b, rows) for b in block_states)
    is_full_layer = hasattr(self, "q_input_layernorm")

    # 1. Pre-Attention AttnRes + fused sublayer RMSNorm
    if self.attention_input is None:
        if is_full_layer:
            x_q = self.q_input_layernorm(flat_h)
            x_k = self.k_input_layernorm(flat_h)
            x_v = self.v_input_layernorm(flat_h)
        else:
            x_q = self.input_layernorm(flat_h)
            x_k = x_v = None
    else:
        attn_sources = (*flat_blocks, flat_h)
        attn_eps = float(getattr(self.attention_input.norm, "variance_epsilon", 1e-6))
        if is_full_layer:
            norm_eps = float(getattr(self.q_input_layernorm, "variance_epsilon", 1e-6))
            nw_qkv = torch.stack(
                (
                    self.q_input_layernorm.weight,
                    self.k_input_layernorm.weight,
                    self.v_input_layernorm.weight,
                ),
                dim=0,
            )
            qkv_normed = _call_inkling2_attn_res(
                self.attention_input,
                attn_sources,
                nw_qkv,
                eps=attn_eps,
                norm_eps=norm_eps,
            )
            x_q, x_k, x_v = qkv_normed[0], qkv_normed[1], qkv_normed[2]
        else:
            norm_eps = float(getattr(self.input_layernorm, "variance_epsilon", 1e-6))
            x_q = _call_inkling2_attn_res(
                self.attention_input,
                attn_sources,
                self.input_layernorm.weight,
                eps=attn_eps,
                norm_eps=norm_eps,
            )
            x_k = x_v = None

    # 2. Self-Attention (Sliding or Full)
    if is_full_layer:
        assert x_k is not None and x_v is not None
        attn_out_3d, _ = self.self_attn(
            hidden_states=_unflatten_hidden(x_q, orig_shape, rows),
            key_hidden_states=_unflatten_hidden(x_k, orig_shape, rows),
            value_hidden_states=_unflatten_hidden(x_v, orig_shape, rows),
            attention_mask=None,
            relative_distance=None,
            conv_mask=None,
            cache=None,
            position_ids=position_ids,
            **kwargs,
        )
    else:
        attn_out_3d, _ = self.self_attn(
            hidden_states=_unflatten_hidden(x_q, orig_shape, rows),
            attention_mask=None,
            relative_distance=None,
            conv_mask=None,
            cache=None,
            position_ids=position_ids,
            **kwargs,
        )

    # 3. Post-Attention Static k=4 ShortConv (invoked via mod(...) for FSDP2 FP32 leaf hooks)
    attn_flat = _flatten_hidden(attn_out_3d, rows)
    attn_conv = _call_inkling2_static_sconv(
        self.post_attention_convolution,
        attn_flat,
        cu_seqlens=cu_seqlens,
    )

    # 4. Pre-MLP AttnRes + fused post_attention_layernorm (invoked via mod(...) for FSDP2 hooks)
    mlp_attn_eps = float(getattr(self.mlp_input.norm, "variance_epsilon", 1e-6))
    mlp_norm_eps = float(getattr(self.post_attention_layernorm, "variance_epsilon", 1e-6))
    if self.is_block_boundary:
        mlp_sources = (*flat_blocks, flat_h, attn_conv)
        mlp_in = _call_inkling2_attn_res(
            self.mlp_input,
            mlp_sources,
            self.post_attention_layernorm.weight,
            last_addend=None,
            eps=mlp_attn_eps,
            norm_eps=mlp_norm_eps,
        )
    else:
        mlp_sources = (*flat_blocks, flat_h)
        mlp_in = _call_inkling2_attn_res(
            self.mlp_input,
            mlp_sources,
            self.post_attention_layernorm.weight,
            last_addend=attn_conv,
            eps=mlp_attn_eps,
            norm_eps=mlp_norm_eps,
        )

    # 5. MoE over valid tokens only [T, H] + Post-MLP Static k=4 ShortConv + fused FP32 residual
    mlp_raw = self.mlp(mlp_in.unsqueeze(0)).squeeze(0)
    if self.is_block_boundary:
        out_flat = _call_inkling2_static_sconv(
            self.post_mlp_convolution,
            mlp_raw,
            cu_seqlens=cu_seqlens,
            addend=attn_conv,
            residual=None,
        )
    else:
        out_flat = _call_inkling2_static_sconv(
            self.post_mlp_convolution,
            mlp_raw,
            cu_seqlens=cu_seqlens,
            addend=attn_conv,
            residual=flat_h,
        )
    return _ensure_fsdp_non_view(_unflatten_hidden(out_flat, orig_shape, rows))


def _inkling2_decoder_layer_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
    *block_states_args: torch.Tensor,
    **kwargs: Any,
) -> torch.Tensor:
    """Gradient-checkpointing-aware wrapper preserving tuple-unpacked ``*block_states``."""
    from .._gradient_checkpointing import call_with_gradient_checkpointing

    unpacked = _unpack_block_states(hidden_states, block_states_args)
    return call_with_gradient_checkpointing(
        self, _inkling2_decoder_layer_impl, hidden_states, *unpacked, **kwargs
    )


def _inkling2_text_model_forward(
    self: torch.nn.Module,
    input_ids: torch.LongTensor | None = None,
    attention_mask: torch.Tensor | None = None,
    position_ids: torch.LongTensor | None = None,
    cache: Any | None = None,
    inputs_embeds: torch.Tensor | None = None,
    use_cache: bool | None = None,
    **kwargs: Any,
):
    """Stateless 0-ULP ``Inkling2TextModel.forward`` with zero-copy tuple-unpacked Block AttnRes."""
    del attention_mask
    if cache is not None or kwargs.get("past_key_values") is not None or bool(use_cache):
        raise RuntimeError("Inkling-2 invariant TextModel is stateless (use_cache/cache disabled)")
    if (input_ids is None) ^ (inputs_embeds is not None):
        raise ValueError("You must specify exactly one of input_ids or inputs_embeds")

    if inputs_embeds is None:
        inputs_embeds = self.embed_tokens(input_ids)

    if position_ids is None:
        position_ids = torch.arange(
            inputs_embeds.shape[1], device=inputs_embeds.device
        ).unsqueeze(0)

    hidden_states = inputs_embeds
    block_states: tuple[torch.Tensor, ...] = ()
    for decoder_layer in self.layers:
        new_hidden_states = decoder_layer(
            hidden_states,
            *block_states,
            position_ids=position_ids,
            **kwargs,
        )
        if getattr(decoder_layer, "is_block_boundary", False):
            block_states = (*block_states, hidden_states)
        hidden_states = new_hidden_states

    rows: RowMetadata | None = kwargs.get("_inkling2_rows")
    if rows is None:
        rows = current_rows()
    orig_shape = hidden_states.shape
    flat_h = _flatten_hidden(hidden_states, rows)
    flat_blocks = tuple(_flatten_hidden(b, rows) for b in block_states)
    final_eps = float(getattr(self.final_input.norm, "variance_epsilon", 1e-6))
    norm_eps = float(getattr(self.norm, "variance_epsilon", 1e-6))
    final_flat = _call_inkling2_attn_res(
        self.final_input,
        (*flat_blocks, flat_h),
        self.norm.weight,
        eps=final_eps,
        norm_eps=norm_eps,
    )
    last_hidden_state = _ensure_fsdp_non_view(_unflatten_hidden(final_flat, orig_shape, rows))

    try:
        from transformers.modeling_outputs import MoeModelOutputWithPast

        return MoeModelOutputWithPast(last_hidden_state=last_hidden_state)
    except Exception:
        from transformers.modeling_outputs import BaseModelOutputWithPast

        return BaseModelOutputWithPast(last_hidden_state=last_hidden_state)


# ---------------------------------------------------------------------------
# 0-ULP MoE Router (E=384, K=8, Sigmoid + Bias, Log-Space _sum8 Renorm * 8.0)
# ---------------------------------------------------------------------------


def _inkling2_router_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor | None, torch.Tensor, torch.Tensor]:
    if self.weight.dtype not in (torch.float32, torch.bfloat16):
        raise RuntimeError(
            f"Inkling-2 MoE router weight must be FP32 or BF16, got {self.weight.dtype}"
        )
    if self.e_score_correction_bias.dtype is not torch.float32:
        raise RuntimeError(
            f"Inkling-2 e_score_correction_bias must remain FP32, got {self.e_score_correction_bias.dtype}"
        )
    top_k = int(getattr(self, "top_k", INKLING2_TOP_K))
    route_scale = float(getattr(self, "routed_scaling_factor", INKLING2_ROUTE_SCALE))
    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    topk_weights, topk_ids = inkling2_moe_router(
        x_2d,
        self.weight,
        self.e_score_correction_bias,
        top_k=top_k,
        route_scale=route_scale,
    )
    return None, topk_weights, topk_ids


# ---------------------------------------------------------------------------
# 0-ULP MoE Experts (SiTU, BF16 & MXFP8/FP8 W8A8 UE8M0, Topology-Invariant EP)
# ---------------------------------------------------------------------------


def _inkling2_experts_forward(
    self: torch.nn.Module,
    x_flat: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: Any,
    *,
    ep_group: Any | None = None,
) -> torch.Tensor:
    """FSDP2-native routed expert forward invoked via ``module.experts(...)``."""
    weights = topk_weights.tensor if isinstance(topk_weights, Fp32WeightCarrier) else topk_weights
    if weights.dtype is not torch.float32:
        raise RuntimeError(
            f"Inkling-2 routed experts require FP32 routing weights, got {weights.dtype}"
        )

    num_experts = int(getattr(self, "num_experts", int(self.gate_up_proj.shape[0])))
    ep_size, _, resolved_group = resolve_ep_state(
        self,
        attr_name="_inkling2_ep_state_fn",
        num_experts=num_experts,
        label="Inkling-2",
    )
    active_group = resolved_group if ep_group is None else ep_group
    use_fp8 = bool(getattr(self, "_inkling2_fp8_w8a8", False))
    use_fp8_bwd = bool(getattr(self, "_inkling2_fp8_backward", use_fp8))
    use_ue8m0 = bool(getattr(self, "_inkling2_fp8_use_ue8m0", True))
    ep_tree_leaves = int(getattr(self, "_inkling2_ep_tree_leaves", 0) or 0)

    act_fn = getattr(self, "act_fn", None)
    gate_softcap = float(
        getattr(getattr(act_fn, "gate_softcap", None), "softcap", INKLING2_GATE_SOFTCAP)
    )
    up_softcap = float(
        getattr(getattr(act_fn, "up_softcap", None), "softcap", INKLING2_UP_SOFTCAP)
    )

    w13 = self.gate_up_proj.to_local() if hasattr(self.gate_up_proj, "to_local") else self.gate_up_proj
    w2 = self.down_proj.to_local() if hasattr(self.down_proj, "to_local") else self.down_proj

    if ep_size > 1:
        if not x_flat.is_cuda:
            raise RuntimeError("Inkling-2 EP routed MoE requires SM100 CUDA")
        if active_group is None:
            raise RuntimeError(f"Inkling-2 EP={ep_size} requires non-None ep_group")
        return inkling2_ep_all2all_moe(
            x_flat,
            w13,
            w2,
            weights,
            topk_ids,
            ep_group=active_group,
            fp8_w8a8=use_fp8,
            fp8_backward=use_fp8_bwd,
            use_ue8m0=use_ue8m0,
            ep_tree_leaves=ep_tree_leaves,
            use_symm_p2p=True,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
        )

    return inkling2_moe_autograd(
        x_flat,
        w13,
        w2,
        weights,
        topk_ids,
        fp8_w8a8=use_fp8,
        fp8_backward=use_fp8_bwd,
        use_ue8m0=use_ue8m0,
        ep_group=None,
        ep_tree_leaves=ep_tree_leaves,
        use_symm_p2p=True,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
    )


def _inkling2_moe_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    orig_shape = hidden_states.shape
    x_flat = hidden_states.reshape(-1, int(orig_shape[-1])).contiguous()
    _, topk_weights, topk_indices = self.gate(x_flat)
    routed = self.experts(
        x_flat,
        topk_indices,
        Fp32WeightCarrier(topk_weights),
    )
    return _ensure_fsdp_non_view(routed.view(orig_shape))


# ---------------------------------------------------------------------------
# Perception Encoder ViT (Frozen Backbone + Optional Trainable Merger)
# ---------------------------------------------------------------------------


class _AttachZeroGradTermFn(torch.autograd.Function):
    """Attach a 0-grad scalar dependency onto ``x`` with 0-ULP bit-identical forward.

    Returns a non-view tensor (``_base is None``) so FSDP2 output hooks accept
    it directly while propagating exact ``0.0`` gradients back into ``zero_dep``.
    """

    @staticmethod
    def forward(ctx: Any, x: torch.Tensor, zero_dep: torch.Tensor) -> torch.Tensor:
        del zero_dep
        ctx.x_shape = x.shape
        if type(x) is torch.Tensor:
            out = torch.empty((0,), dtype=x.dtype, device=x.device)
            out.set_(x.untyped_storage(), x.storage_offset(), x.shape, x.stride())
            return out
        return x.clone()

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor):
        return grad_output.reshape(ctx.x_shape), grad_output.new_zeros((), dtype=torch.float32)


def _inkling2_merger_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    """0-ULP autograd-aware ``vision_tower.merger`` forward invoked via ``merger(...)``."""
    out = inkling2_vit_projector_forward(
        hidden_states,
        self.linear_1.weight,
        self.linear_1.bias,
        self.linear_2.weight,
        self.linear_2.bias,
    )
    return _ensure_fsdp_non_view(out)


def _inkling2_vision_forward(
    self: torch.nn.Module,
    pixel_values: torch.Tensor,
    image_grid_thw: torch.Tensor,
    **kwargs: Any,
):
    """0-ULP Perception Encoder ViT forward (frozen backbone + optional trainable merger)."""
    del kwargs
    merger = getattr(self, "merger", None)
    merger_trainable = torch.is_grad_enabled() and _merger_has_trainable_params(merger)

    if not merger_trainable:
        fsdp_submodules = [
            mod
            for mod in self.modules()
            if mod is not self and callable(getattr(mod, "unshard", None))
        ]
        unsharded: list[torch.nn.Module] = []
        try:
            handles = []
            for mod in fsdp_submodules:
                handles.append(mod.unshard(async_op=True))
                unsharded.append(mod)
            for handle in handles:
                if handle is not None:
                    handle.wait()
            with torch.no_grad(), torch.autocast(
                device_type=pixel_values.device.type, enabled=False
            ):
                pooler_output, last_hidden_state = inkling2_vit_forward_from_hf_module(
                    self,
                    pixel_values,
                    image_grid_thw,
                    pixels_are_raw=False,
                    return_last_hidden_state=True,
                )
        finally:
            for mod in unsharded:
                reshard_fn = getattr(mod, "reshard", None)
                if callable(reshard_fn):
                    reshard_fn()
    else:
        assert merger is not None
        merger_subtree_ids = {id(m) for m in merger.modules()}
        backbone_fsdp_submodules = [
            mod
            for mod in self.modules()
            if mod is not self
            and id(mod) not in merger_subtree_ids
            and callable(getattr(mod, "unshard", None))
        ]
        unsharded = []
        try:
            handles = []
            for mod in backbone_fsdp_submodules:
                handles.append(mod.unshard(async_op=True))
                unsharded.append(mod)
            for handle in handles:
                if handle is not None:
                    handle.wait()
            with torch.no_grad(), torch.autocast(
                device_type=pixel_values.device.type, enabled=False
            ):
                pooled, last_hidden_state = inkling2_vit_backbone_forward_from_hf_module(
                    self,
                    pixel_values,
                    image_grid_thw,
                    pixels_are_raw=False,
                )
        finally:
            for mod in unsharded:
                reshard_fn = getattr(mod, "reshard", None)
                if callable(reshard_fn):
                    reshard_fn()

        # Run trainable merger natively via ``self.merger(...)`` so FSDP2 hooks fire.
        if int(pooled.shape[0]) == 0:
            dummy_in = torch.zeros(
                (1, _merger_input_dim(merger)),
                device=pooled.device,
                dtype=torch.bfloat16,
            )
            pooler_output = merger(dummy_in)[:0]
        else:
            pooler_output = merger(pooled)

    from transformers.modeling_outputs import BaseModelOutputWithPooling

    return BaseModelOutputWithPooling(
        last_hidden_state=last_hidden_state,
        pooler_output=pooler_output,
    )


def _install_inkling2_projector_text_only_guard(model: torch.nn.Module) -> bool:
    """Touch trainable ``vision_tower.merger`` on text-only steps inside ``model.model.forward``.

    Executes while root FSDP2 is unsharded so mixed text-only vs multimodal
    ranks run identical FSDP2 ReduceScatter collectives on ``merger`` without
    modifying a single forward activation bit.
    """
    inner = getattr(model, "model", None)
    if inner is None or getattr(inner, "vision_tower", None) is None:
        return False
    if getattr(inner, "_inkling2_projector_text_guard_installed", False):
        return True

    original = inner.forward

    def _guarded_inner_forward(self, *args, **kwargs):
        outputs = original(*args, **kwargs)
        pixel_values = kwargs.get("pixel_values")
        if pixel_values is None and len(args) >= 2:
            pixel_values = args[1]
        mm_encoder_outputs = kwargs.get("mm_encoder_outputs")
        has_image = pixel_values is not None or (
            isinstance(mm_encoder_outputs, dict) and mm_encoder_outputs.get("image") is not None
        )
        if not has_image and torch.is_grad_enabled():
            vt = getattr(self, "vision_tower", None)
            merger = getattr(vt, "merger", None) if vt is not None else None
            if _merger_has_trainable_params(merger):
                assert merger is not None
                hidden = getattr(outputs, "last_hidden_state", None)
                if isinstance(hidden, torch.Tensor):
                    dummy_in = torch.zeros(
                        (1, _merger_input_dim(merger)),
                        device=hidden.device,
                        dtype=_merger_input_dtype(merger),
                    )
                    dummy_dep = merger(dummy_in).float().sum()
                    outputs.last_hidden_state = _AttachZeroGradTermFn.apply(hidden, dummy_dep)
        return outputs

    inner._inkling2_orig_inner_forward = original
    inner.forward = MethodType(_guarded_inner_forward, inner)
    inner._inkling2_projector_text_guard_installed = True
    return True


def _freeze_and_patch_inkling2_vision_tower(
    model: torch.nn.Module,
    *,
    train_vision_projector: bool = False,
) -> bool:
    vision_tower = inkling2_vision_tower(model)
    if vision_tower is None:
        return False
    vision_tower.requires_grad_(False)
    vision_tower.eval()
    merger = getattr(vision_tower, "merger", None)
    if train_vision_projector:
        if merger is None:
            raise RuntimeError(
                "Inkling-2 train_vision_projector=True requires model.vision_tower.merger"
            )
        merger.requires_grad_(True)
        merger.train()
        if getattr(merger.forward, "__func__", None) is not _inkling2_merger_forward:
            merger._inkling2_orig_merger_forward = merger.forward
            merger.forward = MethodType(_inkling2_merger_forward, merger)
        merger._inkling2_invariant_merger = True
        _install_inkling2_projector_text_only_guard(model)
    if getattr(vision_tower.forward, "__func__", None) is not _inkling2_vision_forward:
        vision_tower._inkling2_orig_vision_forward = vision_tower.forward
        vision_tower.forward = MethodType(_inkling2_vision_forward, vision_tower)
    vision_tower._inkling2_invariant_vision = True
    vision_tower._inkling2_train_vision_projector = bool(train_vision_projector)
    return True


# ---------------------------------------------------------------------------
# Installer (HF & Shared Core for VeOmni)
# ---------------------------------------------------------------------------


def _is_inkling2_text_bf16_linear(name: str, module: torch.nn.Module) -> bool:
    if not isinstance(module, torch.nn.Linear):
        return False
    cleaned = _normalize_module_name(name)
    if cleaned == "lm_head" or cleaned.endswith(".lm_head"):
        return False
    if "vision_tower" in cleaned.split("."):
        return False
    return True


def install_inkling2_hf_forward(
    model: torch.nn.Module,
    *,
    strict: bool = False,
    fp8_w8a8: bool = False,
    fp8_backward: bool | None = None,
    fp8_use_ue8m0: bool = True,
    ep_state_fn: Any | None = None,
    install_hf_row_metadata: bool = True,
    install_output_hooks: bool = True,
    tp_tree_leaves: int = 1,
    ep_tree_leaves: int = 0,
    train_vision_projector: bool = False,
) -> dict[str, Any]:
    """Bind 0-ULP Inkling-2 operators onto an HF or VeOmni Inkling-2 model.

    Never replaces any ``nn.Parameter`` or mutates checkpoint keys. Works on
    both full 48-layer Inkling-2-Small (``strict=True``) and Tier-A/Tier-B
    checkpoints (``strict=False``).
    """
    tp_leaves = int(tp_tree_leaves)
    ep_leaves = int(ep_tree_leaves)
    resolved_fp8_backward = bool(fp8_w8a8) if fp8_backward is None else bool(fp8_backward)
    if resolved_fp8_backward and not fp8_w8a8:
        raise ValueError("Inkling-2 fp8_backward=True requires fp8_w8a8=True")
    if tp_leaves not in SUPPORTED_INKLING2_TP_TREE_LEAVES:
        raise ValueError(
            f"Inkling-2 tp_tree_leaves must be in {SUPPORTED_INKLING2_TP_TREE_LEAVES}, got {tp_leaves}"
        )
    if ep_leaves not in SUPPORTED_INKLING2_EP_TREE_LEAVES:
        raise ValueError(
            f"Inkling-2 ep_tree_leaves must be in {SUPPORTED_INKLING2_EP_TREE_LEAVES}, got {ep_leaves}"
        )

    from .chunked_output import install_chunked_output
    from .row_metadata import install_row_metadata

    text = inkling2_text_model(model)
    layers = list(getattr(text, "layers", ()))

    bad_fp32_params = [
        name
        for name, param in model.named_parameters()
        if is_inkling2_fp32_param_name(name) and param.dtype is not torch.float32
    ]
    bad_fp32_buffers = [
        name
        for name, buf in model.named_buffers()
        if name.endswith("e_score_correction_bias") and buf.dtype is not torch.float32
    ]
    if bad_fp32_params or bad_fp32_buffers:
        raise RuntimeError(
            "Inkling-2 invariant forward requires FP32 AttnRes queries, router weights, "
            "static sconv weights, and e_score_correction_bias; non-FP32 tensors: "
            f"params={bad_fp32_params[:8]}, buffers={bad_fp32_buffers[:8]}"
        )

    rms_norms: list[torch.nn.Module] = [
        module for module in text.modules() if module.__class__.__name__ == "Inkling2RMSNorm"
    ]
    for norm in rms_norms:
        norm.forward = MethodType(_inkling2_rms_norm_forward, norm)
        norm._inkling2_invariant_norm = True

    bf16_linear_count = 0
    for name, module in model.named_modules():
        if _is_inkling2_text_bf16_linear(name, module):
            module.forward = MethodType(_inkling2_bf16_linear_forward, module)
            module._inkling2_invariant_linear = True
            module._inkling2_tp_tree_leaves = 1
            module._inkling2_fp8_backward = False
            bf16_linear_count += 1

    lm_head = getattr(model, "lm_head", None)
    if lm_head is not None and isinstance(lm_head, torch.nn.Linear):
        lm_head.forward = MethodType(_inkling2_fp32_out_linear_forward, lm_head)
        lm_head._inkling2_invariant_lm_head = True

    logit_softcap = getattr(model, "logit_softcap", None)
    if logit_softcap is not None:
        logit_softcap.forward = MethodType(_inkling2_logit_softcap_forward, logit_softcap)
        logit_softcap._inkling2_invariant_softcap = True

    sliding_layers = 0
    full_layers = 0
    moes: list[torch.nn.Module] = []
    attn_res_queries = 0
    sconv_modules = 0
    fp8_bwd_attn_linears = 0

    def _patch_attn_res(mod: torch.nn.Module | None) -> int:
        if mod is None:
            return 0
        mod.forward = MethodType(_inkling2_attn_res_module_forward, mod)
        mod._inkling2_invariant_attn_res = True
        return 1

    def _patch_sconv(mod: torch.nn.Module | None) -> int:
        if mod is None:
            return 0
        if hasattr(mod, "weight_proj"):
            mod.forward = MethodType(_inkling2_dynamic_sconv_module_forward, mod)
        elif hasattr(mod, "conv1d"):
            mod.forward = MethodType(_inkling2_static_sconv_module_forward, mod)
        else:
            return 0
        mod._inkling2_invariant_sconv = True
        return 1

    for layer in layers:
        attn = getattr(layer, "self_attn", None)
        is_full_layer = hasattr(layer, "q_input_layernorm")
        if is_full_layer:
            full_layers += 1
        else:
            sliding_layers += 1

        attn_res_queries += _patch_attn_res(getattr(layer, "attention_input", None))
        attn_res_queries += _patch_attn_res(getattr(layer, "mlp_input", None))
        sconv_modules += _patch_sconv(getattr(layer, "post_attention_convolution", None))
        sconv_modules += _patch_sconv(getattr(layer, "post_mlp_convolution", None))

        if attn is not None:
            if is_full_layer:
                attn.forward = MethodType(inkling2_full_attention_forward, attn)
            else:
                attn.forward = MethodType(inkling2_sliding_attention_forward, attn)
            attn._inkling2_invariant_attention = True
            attn._inkling2_tp_tree_leaves = tp_leaves
            k_proj = getattr(attn, "k_proj", None)
            v_proj = getattr(attn, "v_proj", None)
            sconv_modules += _patch_sconv(getattr(k_proj, "sconv", None))
            sconv_modules += _patch_sconv(getattr(v_proj, "sconv", None))
            o_proj = getattr(attn, "o_proj", None)
            if o_proj is not None and hasattr(o_proj, "linear"):
                o_proj.linear._inkling2_tp_tree_leaves = tp_leaves
            if resolved_fp8_backward:
                q_proj = getattr(attn, "q_proj", None)
                for proj_mod in (
                    getattr(q_proj, "linear", None),
                    getattr(k_proj, "linear", None),
                    getattr(v_proj, "linear", None),
                    getattr(o_proj, "gate_proj", None),
                    getattr(o_proj, "linear", None),
                ):
                    if (
                        isinstance(proj_mod, torch.nn.Linear)
                        and getattr(proj_mod, "_inkling2_invariant_linear", False)
                        and sm100_fp8_dgrad_eligible(
                            int(proj_mod.out_features), int(proj_mod.in_features)
                        )
                        and sm100_fp8_wgrad_eligible(
                            int(proj_mod.out_features), int(proj_mod.in_features)
                        )
                    ):
                        proj_mod._inkling2_fp8_backward = True
                        fp8_bwd_attn_linears += 1

        mlp = getattr(layer, "mlp", None)
        if mlp is not None and hasattr(mlp, "experts") and hasattr(mlp, "gate"):
            moes.append(mlp)
            mlp.gate.forward = MethodType(_inkling2_router_forward, mlp.gate)
            mlp.gate._inkling2_invariant_router = True
            mlp.experts.forward = MethodType(_inkling2_experts_forward, mlp.experts)
            mlp.experts._inkling2_invariant_experts = True
            mlp.experts._inkling2_fp8_w8a8 = bool(fp8_w8a8)
            mlp.experts._inkling2_fp8_backward = resolved_fp8_backward
            mlp.experts._inkling2_fp8_use_ue8m0 = bool(fp8_use_ue8m0)
            mlp.experts._inkling2_ep_tree_leaves = ep_leaves
            if ep_state_fn is not None:
                mlp.experts._inkling2_ep_state_fn = ep_state_fn
            mlp.forward = MethodType(_inkling2_moe_forward, mlp)
            mlp._inkling2_invariant_moe = True
            mlp._inkling2_fp8_w8a8 = bool(fp8_w8a8)
            mlp._inkling2_fp8_backward = resolved_fp8_backward

        if not getattr(layer, "_inkling2_invariant_decoder_layer", False):
            layer.forward = MethodType(_inkling2_decoder_layer_forward, layer)
            layer._inkling2_invariant_decoder_layer = True

    attn_res_queries += _patch_attn_res(getattr(text, "final_input", None))
    if not getattr(text, "_inkling2_invariant_text_model", False):
        text.forward = MethodType(_inkling2_text_model_forward, text)
        text._inkling2_invariant_text_model = True

    vision_frozen = _freeze_and_patch_inkling2_vision_tower(
        model, train_vision_projector=bool(train_vision_projector)
    )

    census: dict[str, Any] = {
        "layers": len(layers),
        "sliding_layers": sliding_layers,
        "full_layers": full_layers,
        "sparse_moe_layers": len(moes),
        "rms_norms": len(rms_norms),
        "bf16_linears": bf16_linear_count,
        "sconv_modules": sconv_modules,
        "fp8_w8a8_experts": bool(fp8_w8a8),
        "fp8_backward_experts": resolved_fp8_backward,
        "fp8_backward_attn_linears": fp8_bwd_attn_linears,
        "tp_tree_leaves": tp_leaves,
        "ep_tree_leaves": ep_leaves,
        "attn_res_queries": attn_res_queries,
        "vision_frozen": vision_frozen,
        "train_vision_projector": bool(train_vision_projector),
        "fp32_router_weights": sum(
            moe.gate.weight.dtype is torch.float32 for moe in moes
        ),
        "fp32_e_score_correction_bias": sum(
            moe.gate.e_score_correction_bias.dtype is torch.float32 for moe in moes
        ),
    }

    if strict:
        if (
            census["layers"] != INKLING2_FULL_LAYERS
            or census["sliding_layers"] != INKLING2_FULL_LOCAL_LAYERS
            or census["full_layers"] != INKLING2_FULL_GLOBAL_LAYERS
            or census["sparse_moe_layers"] != INKLING2_FULL_LAYERS
            or census["sconv_modules"] != (4 * INKLING2_FULL_LAYERS)
            or census["fp32_router_weights"] != INKLING2_FULL_LAYERS
            or census["fp32_e_score_correction_bias"] != INKLING2_FULL_LAYERS
            or census["attn_res_queries"] != (2 * INKLING2_FULL_LAYERS)
            or (
                resolved_fp8_backward
                and census["fp8_backward_attn_linears"] != (5 * INKLING2_FULL_LAYERS)
            )
        ):
            raise RuntimeError(
                f"Inkling-2 strict 48-layer operator census mismatch: {census}"
            )

    if install_hf_row_metadata:
        install_row_metadata(text, validator=inkling2_right_padded_lengths)
    if install_output_hooks and lm_head is not None:
        install_chunked_output(model)
    preserve_inkling2_fp32_params(model)

    if hasattr(model, "config"):
        model.config.use_cache = False
        text_cfg = getattr(model.config, "text_config", None)
        if text_cfg is not None:
            text_cfg.use_cache = False

    model._inkling2_invariant_installed = True
    model._inkling2_fp8_w8a8 = bool(fp8_w8a8)
    model._inkling2_fp8_backward = resolved_fp8_backward
    model._inkling2_operator_census = dict(census)
    return census


__all__ = [
    "INKLING2_ATTN_RES_BLOCK_SIZE",
    "INKLING2_FINAL_LOGIT_SOFTCAP",
    "INKLING2_FULL_GLOBAL_LAYERS",
    "INKLING2_FULL_LAYERS",
    "INKLING2_FULL_LOCAL_LAYERS",
    "INKLING2_FULL_ROUTED_EXPERTS",
    "INKLING2_GATE_SOFTCAP",
    "INKLING2_HIDDEN_SIZE",
    "INKLING2_INTERMEDIATE_SIZE",
    "INKLING2_PADDED_VOCAB_SIZE",
    "INKLING2_ROUTE_SCALE",
    "INKLING2_TOP_K",
    "INKLING2_UP_SOFTCAP",
    "INKLING2_VOCAB_SIZE",
    "SUPPORTED_INKLING2_EP_TREE_LEAVES",
    "SUPPORTED_INKLING2_TP_TREE_LEAVES",
    "_inkling2_bf16_linear_forward",
    "_inkling2_decoder_layer_forward",
    "_inkling2_experts_forward",
    "_inkling2_fp32_out_linear_forward",
    "_inkling2_merger_forward",
    "_inkling2_moe_forward",
    "_inkling2_rms_norm_forward",
    "_inkling2_router_forward",
    "_inkling2_text_model_forward",
    "_inkling2_vision_forward",
    "_install_inkling2_projector_text_only_guard",
    "_right_padded_lengths",
    "_text_model",
    "ensure_meta_inkling2_fp32_params",
    "inkling2_bf16_linear_f32out",
    "inkling2_bf16_linear_forward",
    "inkling2_bf16_linear_into",
    "inkling2_dummy_vision_projector_loss",
    "inkling2_fp32_out_linear_autograd",
    "inkling2_fp32_parameters",
    "inkling2_frozen_vit_backbone_modules",
    "inkling2_frozen_vit_backbone_parameters",
    "inkling2_right_padded_lengths",
    "inkling2_row_parallel_linear_forward",
    "inkling2_text_model",
    "inkling2_vision_projector",
    "inkling2_vision_tower",
    "install_inkling2_hf_forward",
    "is_inkling2_fp32_buffer_name",
    "is_inkling2_fp32_param_name",
    "is_inkling2_fp32_state_name",
    "normalize_inkling2_tokenizer_special_tokens",
    "preserve_inkling2_fp32_params",
]
