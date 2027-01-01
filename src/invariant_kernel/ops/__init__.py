# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Functional and autograd-enabled SM100 0-ULP batch-invariant kernel primitives (`invariant_kernel.ops`).

Uses PEP 562 lazy attribute loading so ``import invariant_kernel.ops`` stays zero-CUDA at
import time while keeping every Tier-1 operator and Tier-2 model-specialized submodule
(``gemma4``, ``qwen38``, ``glm5``) directly importable.
"""

from __future__ import annotations

import importlib
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from invariant_kernel.ops import (
        attention,
        gdn,
        gemma4,
        glm5,
        linear,
        logprob,
        moe,
        norm,
        qwen38,
        rope,
    )
    from invariant_kernel.ops.attention import (
        absorbed_sparse_mla,
        absorbed_sparse_mla_paged,
        fixed_region_attention_varlen,
        gated_fixed_region_attention_paged_decode,
        gated_fixed_region_attention_paged_prefill,
        gated_fixed_region_attention_varlen,
        mla_absorb_q,
        mla_project_v,
    )
    from invariant_kernel.ops.gdn import (
        CAUSAL_WY_CHUNK,
        CAUSAL_WY_HEAD_DIM,
        CausalWyDecodeState,
        causal_conv1d,
        causal_wy_gdn,
        causal_wy_gdn_decode_step,
        causal_wy_gdn_prefill,
        gdn_l2norm,
        rms_norm_gated,
    )
    from invariant_kernel.ops.rope import (
        interleaved_qk_rope_tables,
        neox_qk_rope,
    )
    from invariant_kernel.ops.linear import (
        bf16_linear,
        fp8_linear,
        fp8_quantize_act_1x128,
        fp8_quantize_weight_128x128,
        tp_row_parallel_linear,
    )
    from invariant_kernel.ops.logprob import (
        chunked_selected_lm_head,
        selected_logprobs,
        tempered_selected_logprobs,
    )
    from invariant_kernel.ops.moe import (
        ep_all2all_swiglu_moe,
        fp8_prepare_moe_weights,
        fp8_swiglu_moe,
        ordered_topk,
        swiglu_moe,
    )
    from invariant_kernel.ops.norm import (
        SM100_RMS_NORM_WIDTHS,
        fused_add_rms_norm,
        rms_norm,
    )

# Full dotted module targets are required by Hard Gate C2 (_DOTTED_MOD_RE) for strict
# runtime reachability analysis without importing torch/CUDA at package import time.
_LAZY_SUBMODULES: dict[str, str] = {
    "attention": "invariant_kernel.ops.attention",
    "gdn": "invariant_kernel.ops.gdn",
    "gemma4": "invariant_kernel.ops.gemma4",
    "glm5": "invariant_kernel.ops.glm5",
    "linear": "invariant_kernel.ops.linear",
    "logprob": "invariant_kernel.ops.logprob",
    "moe": "invariant_kernel.ops.moe",
    "norm": "invariant_kernel.ops.norm",
    "qwen38": "invariant_kernel.ops.qwen38",
    "rope": "invariant_kernel.ops.rope",
}

_LAZY_EXPORTS: dict[str, tuple[str, str]] = {
    # Linear / GEMM (BF16, TP Binary-Tree, & FP8 W8A8)
    "bf16_linear": ("invariant_kernel.ops.linear", "bf16_linear"),
    "tp_row_parallel_linear": ("invariant_kernel.ops.linear", "tp_row_parallel_linear"),
    "fp8_linear": ("invariant_kernel.ops.linear", "fp8_linear"),
    "fp8_quantize_act_1x128": ("invariant_kernel.ops.linear", "fp8_quantize_act_1x128"),
    "fp8_quantize_weight_128x128": (
        "invariant_kernel.ops.linear",
        "fp8_quantize_weight_128x128",
    ),
    # RMSNorm & Fused Add+RMSNorm
    "SM100_RMS_NORM_WIDTHS": ("invariant_kernel.ops.norm", "SM100_RMS_NORM_WIDTHS"),
    "rms_norm": ("invariant_kernel.ops.norm", "rms_norm"),
    "fused_add_rms_norm": ("invariant_kernel.ops.norm", "fused_add_rms_norm"),
    # Causal-WY GDN (C=64) & Short Conv1d
    "CAUSAL_WY_CHUNK": ("invariant_kernel.ops.gdn", "CAUSAL_WY_CHUNK"),
    "CAUSAL_WY_HEAD_DIM": ("invariant_kernel.ops.gdn", "CAUSAL_WY_HEAD_DIM"),
    "CausalWyDecodeState": ("invariant_kernel.ops.gdn", "CausalWyDecodeState"),
    "causal_wy_gdn": ("invariant_kernel.ops.gdn", "causal_wy_gdn"),
    "causal_wy_gdn_prefill": ("invariant_kernel.ops.gdn", "causal_wy_gdn_prefill"),
    "causal_wy_gdn_decode_step": ("invariant_kernel.ops.gdn", "causal_wy_gdn_decode_step"),
    "causal_conv1d": ("invariant_kernel.ops.gdn", "causal_conv1d"),
    "gdn_l2norm": ("invariant_kernel.ops.gdn", "gdn_l2norm"),
    "rms_norm_gated": ("invariant_kernel.ops.gdn", "rms_norm_gated"),
    # Rotary Position Embeddings (NeoX full/partial & interleaved tables)
    "neox_qk_rope": ("invariant_kernel.ops.rope", "neox_qk_rope"),
    "interleaved_qk_rope_tables": (
        "invariant_kernel.ops.rope",
        "interleaved_qk_rope_tables",
    ),
    # Fixed-Region Attention (FA4 & Absorbed Sparse MLA)
    "fixed_region_attention_varlen": (
        "invariant_kernel.ops.attention",
        "fixed_region_attention_varlen",
    ),
    "gated_fixed_region_attention_varlen": (
        "invariant_kernel.ops.attention",
        "gated_fixed_region_attention_varlen",
    ),
    "gated_fixed_region_attention_paged_prefill": (
        "invariant_kernel.ops.attention",
        "gated_fixed_region_attention_paged_prefill",
    ),
    "gated_fixed_region_attention_paged_decode": (
        "invariant_kernel.ops.attention",
        "gated_fixed_region_attention_paged_decode",
    ),
    "absorbed_sparse_mla": ("invariant_kernel.ops.attention", "absorbed_sparse_mla"),
    "absorbed_sparse_mla_paged": (
        "invariant_kernel.ops.attention",
        "absorbed_sparse_mla_paged",
    ),
    "mla_absorb_q": ("invariant_kernel.ops.attention", "mla_absorb_q"),
    "mla_project_v": ("invariant_kernel.ops.attention", "mla_project_v"),
    # Routed SwiGLU MoE (BF16, FP8 W8A8, & SymmP2P EP)
    "ordered_topk": ("invariant_kernel.ops.moe", "ordered_topk"),
    "swiglu_moe": ("invariant_kernel.ops.moe", "swiglu_moe"),
    "fp8_prepare_moe_weights": ("invariant_kernel.ops.moe", "fp8_prepare_moe_weights"),
    "fp8_swiglu_moe": ("invariant_kernel.ops.moe", "fp8_swiglu_moe"),
    "ep_all2all_swiglu_moe": ("invariant_kernel.ops.moe", "ep_all2all_swiglu_moe"),
    # Selected Log-Probs & Chunked LM Head
    "selected_logprobs": ("invariant_kernel.ops.logprob", "selected_logprobs"),
    "tempered_selected_logprobs": (
        "invariant_kernel.ops.logprob",
        "tempered_selected_logprobs",
    ),
    "chunked_selected_lm_head": (
        "invariant_kernel.ops.logprob",
        "chunked_selected_lm_head",
    ),
}

__all__ = [
    "CAUSAL_WY_CHUNK",
    "CAUSAL_WY_HEAD_DIM",
    "CausalWyDecodeState",
    "SM100_RMS_NORM_WIDTHS",
    "absorbed_sparse_mla",
    "absorbed_sparse_mla_paged",
    "attention",
    "bf16_linear",
    "causal_conv1d",
    "causal_wy_gdn",
    "causal_wy_gdn_decode_step",
    "causal_wy_gdn_prefill",
    "chunked_selected_lm_head",
    "ep_all2all_swiglu_moe",
    "fixed_region_attention_varlen",
    "fp8_linear",
    "fp8_prepare_moe_weights",
    "fp8_quantize_act_1x128",
    "fp8_quantize_weight_128x128",
    "fp8_swiglu_moe",
    "fused_add_rms_norm",
    "gated_fixed_region_attention_paged_decode",
    "gated_fixed_region_attention_paged_prefill",
    "gated_fixed_region_attention_varlen",
    "gdn",
    "gdn_l2norm",
    "gemma4",
    "glm5",
    "interleaved_qk_rope_tables",
    "linear",
    "logprob",
    "mla_absorb_q",
    "mla_project_v",
    "moe",
    "neox_qk_rope",
    "norm",
    "ordered_topk",
    "qwen38",
    "rms_norm",
    "rms_norm_gated",
    "rope",
    "selected_logprobs",
    "swiglu_moe",
    "tempered_selected_logprobs",
    "tp_row_parallel_linear",
]


def __getattr__(name: str) -> Any:
    target = _LAZY_EXPORTS.get(name)
    if target is not None:
        mod_name, attr_name = target
        mod = importlib.import_module(mod_name)
        val = getattr(mod, attr_name)
        globals()[name] = val
        return val
    submod_name = _LAZY_SUBMODULES.get(name)
    if submod_name is not None:
        submod = importlib.import_module(submod_name)
        globals()[name] = submod
        return submod
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


def __dir__() -> list[str]:
    return sorted(set(globals()) | set(__all__))
