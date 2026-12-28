# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Batch-invariant vLLM ``DeepseekV41ForCausalLM`` (text + vision + Engram + mHC).

Implements exact ``0-ULP`` ``P == D == F`` parity with the DeepSeek-V4.1-Flash-1214
reference & VeOmni training stack:

* Enforces ``kv_cache_dtype="bfloat16"``, ``VLLM_COMPILE (mode=3)`` +
  ``FULL_AND_PIECEWISE`` CUDA Graphs, FP32 LM head (``V=129280``), and
  deferred ``sleep(level=2)``-safe ``SymmP2PAllReduce``.
* **mHC** (``hc_mult=4, sinkhorn_iters=20, hc_eps=1e-6``) via opaque custom ops
  dispatching to ``kernels/deepseek_v41/mhc.py`` with pure-SSA residual streams
  under ``@support_torch_compile``.
* **Engram** on ``engram_layer_ids = (1, 14)``: stateless zero-host-sync GPU
  n-gram rolling hash driven by ``DeepseekV41ModelState``'s ``lookback_token_ids``
  (``token_lookback_depth = 3``), TP-sharded ``1x32`` UE8M0 FP8 tables
  (``~23.6 GiB/GPU`` at ``TP=8``) preserved across ``sleep(level=2)`` and
  ``export_trainable_only=True`` VeRL refits, and ``engram_mask = ~image_mask``.
* **Multimodal Vision + Aligner**: reuses ``vllm.models.deepseek_v41.common.mm_preprocess``
  (``DeepseekV4VLMultiModalProcessor``, ``IMAGE_SENTINEL_BASE_ID = 129264``),
  declares ``requires_raw_input_tokens = True`` so the MoE router applies
  ``bias_vl`` on image tokens and Engram masks image spans, preserves frozen
  32L ViT ``vision.*`` across ``sleep(level=2)`` while updating trainable
  ``aligner.*`` and ``image_{start,newline,end}`` in place on RL refit.
* **Dual-mode ``load_weights``**: streams both official HF DeepSeek-V4.1-Flash
  (``32x32`` FP8 + ``1x32`` MXFP4 + ``1x32`` FP8 Engram + BF16 ViT/Aligner,
  skipping ``mtp.*``) AND VeRL/VeOmni live BF16 publication refits into fixed
  CUDA-Graph-safe GPU addresses.
"""

from __future__ import annotations

from collections.abc import Iterable
import re
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from vllm.compilation.decorators import support_torch_compile
from vllm.config import VllmConfig
from vllm.forward_context import get_forward_context, is_forward_context_available
from vllm.model_executor.models.interfaces import (
    MultiModalEmbeddings,
    SupportsMultiModal,
)
from vllm.model_executor.models.module_mapping import MultiModelKeys
from vllm.model_executor.models.utils import (
    _merge_multimodal_embeddings,
    maybe_prefix,
)
from vllm.multimodal import MULTIMODAL_REGISTRY
from vllm.utils.torch_utils import (
    LayerNameType,
    _encode_layer_name,
    _resolve_layer_name,
    direct_register_custom_op,
)
from vllm.v1.worker.gpu.model_states.default import DefaultModelState

from invariant_kernel.kernels.common.fp8.mxfp8 import ue8m0_to_fp32
from invariant_kernel.kernels.deepseek_v41.engram import (
    dsv41_gather_engram_lookback,
    dsv41_vllm_engram_hash,
)
from invariant_kernel.kernels.deepseek_v41.spec import DeepseekV41ModelSpec

from .attention import (
    DeepseekV41AttentionSharedState,
    DeepseekV41InvariantAttention,
    deepseek_v41_invariant_tp_all_reduce,
)
from ..symm_p2p import (
    get_tp_rank_and_size,
    init_model_tp_comm,
    model_tp_all_gather_fast,
)
from .config import (
    deepseek_v41_fp8_policy,
    deepseek_v41_kv_round_policy,
    validate_deepseek_v41_contract,
)
from .moe import (
    DeepseekV41InvariantLinear,
    DeepseekV41InvariantMoE,
    bf16_linear_fixed,
    deepseek_v41_invariant_rms_norm,
)
from .vision import (
    IMAGE_PLACEHOLDER,
    DeepseekV41InvariantAligner,
    DeepseekV41InvariantVisionTower,
    DeepseekV41VLImagePixelInputs,
    DeepseekV4VLDummyInputsBuilder,
    DeepseekV4VLMultiModalProcessor,
    DeepseekV4VLProcessingInfo,
    build_deepseek_v41_image_span,
    encode_deepseek_v41_images,
    image_sentinel_mask,
    num_image_tokens,
)

_LAYER_KEY_RE = re.compile(
    r"^(?:language_model\.)?(?:model\.)?layers\.(\d+)\.(.+)$"
)
_DEAD_ID: int = -1
_ENGRAM_PYTHON_BACKUP_MAX_BYTES: int = 64 * 1024 * 1024


def _use_custom_op(tensor: torch.Tensor) -> bool:
    return bool(tensor.is_cuda or tensor.is_meta or torch.compiler.is_compiling())


# ---------------------------------------------------------------------------
# Opaque Custom Ops for mHC, Engram & TP AllGather (VLLM_COMPILE mode=3 safe)
# ---------------------------------------------------------------------------


def _dsv41_mhc_mixes_impl(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    if x.shape[0] == 0:
        k = int(hc_mult)
        return (
            x.new_empty((0, k), dtype=torch.float32),
            x.new_empty((0, k), dtype=torch.float32),
            x.new_empty((0, k, k), dtype=torch.float32),
        )
    try:
        from invariant_kernel.kernels.deepseek_v41.mhc import mhc_mixes

        return mhc_mixes(
            x,
            hc_fn,
            hc_scale,
            hc_base,
            norm_eps=float(norm_eps),
            hc_mult=int(hc_mult),
            sinkhorn_iters=int(sinkhorn_iters),
            hc_eps=float(hc_eps),
        )
    except (ImportError, ModuleNotFoundError):
        pass

    k = int(hc_mult)
    flat = x.flatten(-2).to(torch.float32)
    rstd = torch.rsqrt((flat * flat).mean(dim=-1, keepdim=True) + float(norm_eps))
    x_norm = flat * rstd
    mixes = F.linear(x_norm, hc_fn.to(torch.float32))
    pre_raw, post_raw, comb_raw = mixes.split([k, k, k * k], dim=-1)
    pre = torch.sigmoid(pre_raw * hc_scale[0] + hc_base[:k])
    post = 2.0 * torch.sigmoid(post_raw * hc_scale[1] + hc_base[k : 2 * k])
    comb = (comb_raw * hc_scale[2] + hc_base[2 * k :]).unflatten(-1, (k, k))
    comb = comb - comb.amax(dim=(-2, -1), keepdim=True)
    comb = torch.exp(comb)
    for _ in range(int(sinkhorn_iters)):
        comb = comb / (comb.sum(dim=-1, keepdim=True) + float(hc_eps))
        comb = comb / (comb.sum(dim=-2, keepdim=True) + float(hc_eps))
    return pre.contiguous(), post.contiguous(), comb.contiguous()


def _dsv41_mhc_mixes_fake(
    x: torch.Tensor,
    hc_fn: torch.Tensor,
    hc_scale: torch.Tensor,
    hc_base: torch.Tensor,
    norm_eps: float,
    hc_mult: int,
    sinkhorn_iters: int,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    del hc_fn, hc_scale, hc_base, norm_eps, sinkhorn_iters, hc_eps
    t = x.shape[0]
    k = int(hc_mult)
    return (
        x.new_empty((t, k), dtype=torch.float32),
        x.new_empty((t, k), dtype=torch.float32),
        x.new_empty((t, k, k), dtype=torch.float32),
    )


def _dsv41_mhc_pre_collapse_impl(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    if x.shape[0] == 0:
        return x.new_empty((0, int(x.shape[-1])), dtype=x.dtype)
    try:
        from invariant_kernel.kernels.deepseek_v41.mhc import mhc_pre_collapse

        return mhc_pre_collapse(x, pre_mix)
    except (ImportError, ModuleNotFoundError):
        pass
    out = (x.to(torch.float32) * pre_mix.to(torch.float32).unsqueeze(-1)).sum(dim=1)
    return out.to(x.dtype)


def _dsv41_mhc_pre_collapse_fake(x: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
    del pre_mix
    return x.new_empty((x.shape[0], x.shape[-1]), dtype=x.dtype)


def _dsv41_mhc_post_expand_impl(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    if x.shape[0] == 0:
        return torch.empty_like(residual)
    try:
        from invariant_kernel.kernels.deepseek_v41.mhc import mhc_post_expand

        return mhc_post_expand(x, residual, post, comb)
    except (ImportError, ModuleNotFoundError):
        pass
    # comb[t, k_out, k_in] mixes residual[t, k_in, H] -> [t, k_out, H]
    mixed = torch.einsum("tij,tjd->tid", comb.to(torch.float32), residual.to(torch.float32))
    added = post.to(torch.float32).unsqueeze(-1) * x.to(torch.float32).unsqueeze(1)
    return (mixed + added).to(residual.dtype)


def _dsv41_mhc_post_expand_fake(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
) -> torch.Tensor:
    del x, post, comb
    return torch.empty_like(residual)


def _dsv41_engram_gate_impl(
    h: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor | None,
    eps: float,
    clamp_min: float,
) -> torch.Tensor:
    if h.shape[0] == 0:
        return torch.empty_like(h)
    try:
        from invariant_kernel.kernels.deepseek_v41.engram import engram_gate

        return engram_gate(
            h,
            key,
            value,
            q_weight,
            k_weight,
            token_mask=token_mask,
            eps=float(eps),
            clamp_min=float(clamp_min),
        )
    except (ImportError, ModuleNotFoundError):
        pass

    hf = h.to(torch.float32)
    kf = key.to(torch.float32)
    vf = value.to(torch.float32)
    qf = q_weight.to(torch.float32).unsqueeze(0)
    kwf = k_weight.to(torch.float32).unsqueeze(0)
    dim = float(hf.shape[-1])
    h_rstd = torch.rsqrt((hf * hf).mean(dim=-1, keepdim=True) + float(eps))
    k_rstd = torch.rsqrt((kf * kf).mean(dim=-1, keepdim=True) + float(eps))
    dot = (hf * qf * kwf * kf).sum(dim=-1, keepdim=True) * h_rstd * k_rstd * (dim**-0.5)
    gate_in = torch.sqrt(torch.clamp(dot.abs(), min=float(clamp_min)))
    gate_in = torch.where(dot < 0.0, -gate_in, gate_in)
    gate = torch.sigmoid(gate_in)
    if token_mask is not None:
        gate = torch.where(token_mask.view(-1, 1, 1), gate, torch.zeros_like(gate))
    if vf.ndim == 2:
        vf = vf.unsqueeze(1)
    return (hf + gate * vf).to(h.dtype)


def _dsv41_engram_gate_fake(
    h: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    q_weight: torch.Tensor,
    k_weight: torch.Tensor,
    token_mask: torch.Tensor | None,
    eps: float,
    clamp_min: float,
) -> torch.Tensor:
    del key, value, q_weight, k_weight, token_mask, eps, clamp_min
    return torch.empty_like(h)


def _dsv41_engram_hash_impl(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    lookback_token_ids: torch.Tensor | None,
    hashes_out: torch.Tensor,
    mask_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    forward_context = get_forward_context()
    resolved_name = _resolve_layer_name(layer_name)
    hasher: DeepseekV41InvariantNgramHashState = forward_context.no_compile_layers[resolved_name]
    attn_md_map = forward_context.attn_metadata
    hasher.run_hash(
        input_ids,
        positions,
        lookback_token_ids,
        hashes_out,
        mask_out,
        attn_md_map=attn_md_map if isinstance(attn_md_map, dict) else None,
    )


def _dsv41_engram_hash_fake(
    input_ids: torch.Tensor,
    positions: torch.Tensor,
    lookback_token_ids: torch.Tensor | None,
    hashes_out: torch.Tensor,
    mask_out: torch.Tensor,
    layer_name: LayerNameType,
) -> None:
    del input_ids, positions, lookback_token_ids, hashes_out, mask_out, layer_name
    return None


def _dsv41_engram_embed_impl(
    hashes_2d: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    col_start: int,
    col_end: int,
    vocab_start: int,
    local_rows: int,
    n_hash_cols: int,
    head_dim: int,
    block_size: int,
    tp_size: int,
) -> torch.Tensor:
    t_len = int(hashes_2d.shape[0])
    out_dim = int(n_hash_cols) * int(head_dim)
    if t_len == 0:
        return torch.empty((0, out_dim), dtype=torch.bfloat16, device=hashes_2d.device)
    c_start = int(col_start)
    c_end = int(col_end)
    v_start = int(vocab_start)
    l_rows = int(local_rows)
    h_dim = int(head_dim)
    blk_sz = int(block_size)
    local_cols = c_end - c_start
    local_ids = hashes_2d[:, c_start:c_end]
    try:
        from invariant_kernel.kernels.deepseek_v41.engram import (
            engram_fp8_lookup_dequant,
        )

        local_emb = engram_fp8_lookup_dequant(
            local_ids,
            weight,
            scale,
            vocab_start_idx=v_start,
            vocab_end_idx=v_start + l_rows,
            block_size=blk_sz,
            canonicalize_zero=True,
        )
    except (ImportError, ModuleNotFoundError):
        rel = local_ids.to(torch.int64) - v_start
        valid = (rel >= 0) & (rel < l_rows)
        safe = torch.where(valid, rel, torch.zeros_like(rel))
        w_rows = weight[safe].to(torch.float32)
        s_rows = ue8m0_to_fp32(scale[safe])
        deq = (
            w_rows.view(t_len, local_cols, h_dim // blk_sz, blk_sz)
            * s_rows.unsqueeze(-1)
        ).reshape(t_len, local_cols, h_dim)
        deq = torch.where(valid.unsqueeze(-1), deq, torch.zeros_like(deq))
        deq = torch.where(deq == 0.0, torch.zeros_like(deq), deq)
        local_emb = deq.to(torch.bfloat16)

    if int(tp_size) > 1:
        full_emb = model_tp_all_gather_fast(local_emb, int(tp_size), dim=1)
    else:
        full_emb = local_emb
    return full_emb.reshape(t_len, out_dim)


def _dsv41_engram_embed_fake(
    hashes_2d: torch.Tensor,
    weight: torch.Tensor,
    scale: torch.Tensor,
    col_start: int,
    col_end: int,
    vocab_start: int,
    local_rows: int,
    n_hash_cols: int,
    head_dim: int,
    block_size: int,
    tp_size: int,
) -> torch.Tensor:
    del weight, scale, col_start, col_end, vocab_start, local_rows, block_size, tp_size
    return torch.empty(
        (hashes_2d.shape[0], int(n_hash_cols) * int(head_dim)),
        dtype=torch.bfloat16,
        device=hashes_2d.device,
    )


def _dsv41_tp_all_gather_impl(x: torch.Tensor, tp_size: int, dim: int) -> torch.Tensor:
    return model_tp_all_gather_fast(x, int(tp_size), dim=int(dim))


def _dsv41_tp_all_gather_fake(x: torch.Tensor, tp_size: int, dim: int) -> torch.Tensor:
    shape = list(x.shape)
    d = int(dim) if int(dim) >= 0 else len(shape) + int(dim)
    shape[d] = shape[d] * int(tp_size)
    return x.new_empty(tuple(shape))


def _register_modeling_custom_ops() -> None:
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_mhc_mixes"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_mhc_mixes",
            op_func=_dsv41_mhc_mixes_impl,
            fake_impl=_dsv41_mhc_mixes_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_mhc_pre_collapse"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_mhc_pre_collapse",
            op_func=_dsv41_mhc_pre_collapse_impl,
            fake_impl=_dsv41_mhc_pre_collapse_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_mhc_post_expand"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_mhc_post_expand",
            op_func=_dsv41_mhc_post_expand_impl,
            fake_impl=_dsv41_mhc_post_expand_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_engram_embed"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_engram_embed",
            op_func=_dsv41_engram_embed_impl,
            fake_impl=_dsv41_engram_embed_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_engram_gate"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_engram_gate",
            op_func=_dsv41_engram_gate_impl,
            fake_impl=_dsv41_engram_gate_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_engram_hash"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_engram_hash",
            op_func=_dsv41_engram_hash_impl,
            mutates_args=["hashes_out", "mask_out"],
            fake_impl=_dsv41_engram_hash_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_tp_all_gather"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_tp_all_gather",
            op_func=_dsv41_tp_all_gather_impl,
            fake_impl=_dsv41_tp_all_gather_fake,
        )


_register_modeling_custom_ops()


# ---------------------------------------------------------------------------
# Stateless CUDA-Graph-Safe Engram Rolling Hash & TP-Sharded FP8 Engram Layer
# ---------------------------------------------------------------------------


def _build_engram_layout_and_map(
    spec: DeepseekV41ModelSpec,
    vllm_config: VllmConfig,
) -> tuple[list[int], torch.Tensor, torch.Tensor, torch.Tensor, tuple[tuple[int, ...], ...], int]:
    """Resolve ``(token_map, multipliers, primes, offsets, flat_primes_per_layer, pad_id)``."""
    with torch.device("cpu"):
        try:
            from invariant_kernel.kernels.deepseek_v41.engram import (
                EngramLayout as _KLayout,
                build_compressed_token_map as _build_map,
                compute_hash_multipliers as _compute_mults,
            )

            k_layout = _KLayout.build(
                layer_ids=spec.engram_layer_ids,
                max_ngram_size=spec.engram_max_ngram_size,
                n_heads=spec.engram_n_heads,
                head_dim=spec.engram_head_dim,
                vocab_size=spec.engram_vocab_size,
                num_embeddings=spec.engram_num_embeddings,
            )
            primes_t = k_layout.primes_tensor("cpu").to(torch.int64)
            offsets_t = k_layout.offsets_tensor("cpu").to(torch.int64)
            flat_primes = tuple(
                tuple(int(p) for per_ng in layer for p in per_ng) for layer in k_layout.primes
            )
        except (ImportError, ModuleNotFoundError):
            from vllm.models.deepseek_v41.common.engram import (
                build_compressed_token_map as _build_map,
                compute_hash_multipliers as _compute_mults,
                find_next_prime as _next_prime,
            )

            primes_nested: list[list[list[int]]] = []
            seen: set[int] = set()
            for _ in spec.engram_layer_ids:
                per_layer: list[list[int]] = []
                for _ in range(spec.engram_max_ngram_size - 1):
                    sizes: list[int] = []
                    cur = int(spec.engram_vocab_size) - 1
                    for _ in range(spec.engram_n_heads):
                        cur = _next_prime(cur, seen)
                        seen.add(cur)
                        sizes.append(cur)
                    per_layer.append(sizes)
                primes_nested.append(per_layer)
            flat_primes = tuple(
                tuple(p for per_ng in layer for p in per_ng) for layer in primes_nested
            )
            primes_t = torch.tensor(primes_nested, dtype=torch.int64)
            offsets_list = [np.cumsum([0, *sizes[:-1]]) for sizes in flat_primes]
            offsets_t = torch.tensor(np.array(offsets_list), dtype=torch.int64)

        # Fail closed whenever a tokenizer path is configured: never silently fall
        # back to a synthetic identity map on real checkpoints (which would corrupt
        # every Engram lookup). Synthetic identity map is allowed ONLY when
        # tokenizer_path is None/empty (synthetic tiny unit tests).
        tokenizer_path = getattr(vllm_config.model_config, "tokenizer", None)
        comp_vocab_size = int(spec.engram_compressed_vocab_size)
        if tokenizer_path is not None and str(tokenizer_path).strip() != "":
            try:
                from transformers import AutoTokenizer

                tok = AutoTokenizer.from_pretrained(
                    tokenizer_path,
                    trust_remote_code=getattr(
                        vllm_config.model_config, "trust_remote_code", False
                    ),
                    revision=getattr(vllm_config.model_config, "revision", None),
                )
                tmap, cvocab = _build_map(tok)
            except Exception as exc:
                raise RuntimeError(
                    f"Failed to build DeepSeek-V4.1 Engram compressed token map from "
                    f"tokenizer={tokenizer_path!r}: {exc}"
                ) from exc
            if int(cvocab) != comp_vocab_size:
                raise RuntimeError(
                    f"DeepSeek-V4.1 Engram compressed vocab mismatch for "
                    f"tokenizer={tokenizer_path!r}: got {int(cvocab)}, expected {comp_vocab_size}"
                )
            token_map = tmap
        else:
            token_map = [i % comp_vocab_size for i in range(int(spec.vocab_size))]

        pad_idx = min(int(spec.engram_pad_id), len(token_map) - 1)
        pad_id = int(token_map[pad_idx])
        mults = _compute_mults(
            spec.engram_layer_ids, spec.engram_max_ngram_size, comp_vocab_size
        ).to(torch.int64)
        return token_map, mults, primes_t, offsets_t, flat_primes, pad_id


class DeepseekV41InvariantNgramHashState(nn.Module):
    """Stateless GPU Engram n-gram hasher consuming runner ``lookback_token_ids``."""

    def __init__(
        self,
        spec: DeepseekV41ModelSpec,
        vllm_config: VllmConfig,
        *,
        swa_layer_name: str,
        prefix: str,
    ) -> None:
        super().__init__()
        self.spec = spec
        self.prefix = prefix
        self.layer_name = prefix
        self.encoded_layer_name = _encode_layer_name(prefix)
        self.swa_layer_name = swa_layer_name
        self.num_engram_layers = len(spec.engram_layer_ids)
        self.max_ngram_size = int(spec.engram_max_ngram_size)
        self.n_heads = int(spec.engram_n_heads)
        self.n_hash_cols = int(spec.engram_n_hash_cols)
        self.lookback_depth = self.max_ngram_size - 1

        token_map, mults, primes_t, offsets_t, flat_primes, pad_id = (
            _build_engram_layout_and_map(spec, vllm_config)
        )
        self.flat_primes = flat_primes
        self.pad_id = int(pad_id)
        token_map_t = torch.tensor(token_map, dtype=torch.int64, device="cpu")
        mults_cpu = mults.to(device="cpu", dtype=torch.int64).contiguous()
        primes_cpu = primes_t.reshape(self.num_engram_layers, -1).to(
            device="cpu", dtype=torch.int64
        ).contiguous()
        offsets_cpu = offsets_t.reshape(self.num_engram_layers, -1).to(
            device="cpu", dtype=torch.int64
        ).contiguous()
        # Keep tiny (~1 MiB) CPU backups so sleep(level=2) -> wake_up() restores
        # non-persistent lookup tables in place into fixed CUDA Graph addresses.
        self._cpu_token_map = token_map_t.clone()
        self._cpu_multipliers = mults_cpu.clone()
        self._cpu_primes = primes_cpu.clone()
        self._cpu_offsets = offsets_cpu.clone()

        target_dev = torch.get_default_device()
        self.register_buffer("token_map", token_map_t.to(device=target_dev), persistent=False)
        self.register_buffer("multipliers", mults_cpu.to(device=target_dev), persistent=False)
        self.register_buffer("primes", primes_cpu.to(device=target_dev), persistent=False)
        self.register_buffer("offsets", offsets_cpu.to(device=target_dev), persistent=False)

        static_ctx = vllm_config.compilation_config.static_forward_context
        if prefix in static_ctx:
            raise ValueError(f"Duplicate DeepSeek-V4.1 engram hash layer name: {prefix}")
        static_ctx[prefix] = self

    @torch.no_grad()
    def refresh_hash_buffers(self, device: torch.device | None = None) -> None:
        """Restore non-persistent GPU hash tables in place after ``sleep(2)/wake_up``."""
        if self.token_map.is_meta:
            return
        for attr, src in (
            ("token_map", self._cpu_token_map),
            ("multipliers", self._cpu_multipliers),
            ("primes", self._cpu_primes),
            ("offsets", self._cpu_offsets),
        ):
            cur = getattr(self, attr)
            dst_dev = device if device is not None else cur.device
            if cur.device == dst_dev and cur.dtype is torch.int64 and tuple(cur.shape) == tuple(src.shape):
                cur.copy_(src.to(device=dst_dev, dtype=torch.int64))
            else:
                setattr(self, attr, src.to(device=dst_dev, dtype=torch.int64))

    def run_hash(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        lookback_token_ids: torch.Tensor | None,
        hashes_out: torch.Tensor,
        mask_out: torch.Tensor,
        *,
        attn_md_map: dict[str, Any] | None,
    ) -> None:
        t_len = int(input_ids.shape[0])
        if t_len == 0:
            return
        ids_1d = input_ids.reshape(-1)
        pos_1d = positions.reshape(-1)
        dead_mask = image_sentinel_mask(ids_1d)
        mask_out.copy_(~dead_mask)

        swa_md = attn_md_map.get(self.swa_layer_name) if isinstance(attn_md_map, dict) else None
        if swa_md is None:
            # Direct / profile run: treat batch as single sequence [0, T].
            query_start_loc = torch.tensor([0, t_len], dtype=torch.int32, device=ids_1d.device)
            num_reqs = 1
        else:
            query_start_loc = swa_md.query_start_loc
            num_reqs = int(swa_md.num_reqs)

        lb_dead = (
            image_sentinel_mask(lookback_token_ids)
            if (lookback_token_ids is not None and lookback_token_ids.numel() > 0)
            else None
        )
        dsv41_vllm_engram_hash(
            ids_1d,
            pos_1d,
            query_start_loc,
            dead_mask,
            self.token_map,
            self.multipliers,
            self.primes,
            self.offsets,
            hashes_out,
            num_reqs=num_reqs,
            pad_id=self.pad_id,
            num_engram_layers=self.num_engram_layers,
            max_ngram_size=self.max_ngram_size,
            n_heads=self.n_heads,
            lookback_token_ids=lookback_token_ids,
            lookback_dead_mask=lb_dead,
        )

    def forward(
        self,
        input_ids: torch.Tensor,
        positions: torch.Tensor,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        t_len = input_ids.shape[0]
        hashes = input_ids.new_empty(
            (t_len, self.num_engram_layers, self.n_hash_cols), dtype=torch.int64
        )
        mask = torch.empty((t_len,), dtype=torch.bool, device=input_ids.device)
        if (
            torch.compiler.is_compiling()
            or input_ids.is_meta
            or (input_ids.is_cuda and is_forward_context_available())
        ):
            torch.ops.vllm.deepseek_v41_invariant_engram_hash(
                input_ids,
                positions,
                lookback_token_ids,
                hashes,
                mask,
                self.encoded_layer_name,
            )
        else:
            attn_md_map = (
                get_forward_context().attn_metadata
                if is_forward_context_available()
                else None
            )
            self.run_hash(
                input_ids,
                positions,
                lookback_token_ids,
                hashes,
                mask,
                attn_md_map=attn_md_map if isinstance(attn_md_map, dict) else None,
            )
        return hashes, mask


class DeepseekV41InvariantEngramEmbed(nn.Module):
    """TP-sharded frozen ``1x32`` UE8M0 FP8 Engram embedding table (``~11.8 GiB/layer`` @ TP=8).

    Parameters are named ``weight`` and ``scale`` so
    ``sleep_preserve_parameter_names`` (``*.engram.embed.weight``,
    ``*.engram.embed.scale``) preserves them natively across ``sleep(level=2)``.
    """

    def __init__(
        self,
        *,
        num_embeddings: int,
        head_dim: int,
        head_sizes: tuple[int, ...],
        block_size: int = 32,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.num_embeddings = int(num_embeddings)
        self.head_dim = int(head_dim)
        self.block_size = int(block_size)
        self.n_hash_cols = len(head_sizes)
        self.tp_size = max(1, int(tp_size))
        self.tp_rank = int(tp_rank) if self.tp_size > 1 else 0
        if self.n_hash_cols % self.tp_size != 0:
            raise ValueError(
                f"Engram n_hash_cols={self.n_hash_cols} not divisible by tp_size={self.tp_size}"
            )
        self.local_cols = self.n_hash_cols // self.tp_size
        self.col_start = self.tp_rank * self.local_cols
        self.col_end = self.col_start + self.local_cols

        # Determine exact global row range owned by this TP rank.
        if sum(head_sizes) <= self.num_embeddings:
            self.vocab_start = sum(head_sizes[: self.col_start])
            self.vocab_end = sum(head_sizes[: self.col_end])
        else:
            # Tiny unit-test configs where num_embeddings < full prime sum: partition rows evenly.
            per_rank = (self.num_embeddings + self.tp_size - 1) // self.tp_size
            self.vocab_start = min(self.tp_rank * per_rank, self.num_embeddings)
            self.vocab_end = min(self.vocab_start + per_rank, self.num_embeddings)
        self.local_rows = max(1, self.vocab_end - self.vocab_start)

        self.weight = nn.Parameter(
            torch.zeros((self.local_rows, self.head_dim), dtype=torch.float8_e4m3fn),
            requires_grad=False,
        )
        self.scale = nn.Parameter(
            torch.full((self.local_rows, self.head_dim // self.block_size), 127, dtype=torch.uint8),
            requires_grad=False,
        )
        self._small_cpu_backup: tuple[torch.Tensor, torch.Tensor] | None = None

    @torch.no_grad()
    def snapshot_small_backup(self, *, force: bool = False) -> bool:
        """Snapshot tiny tables (<64 MiB) for non-CuMem test sleep(2) cycles."""
        if self._small_cpu_backup is not None and not force:
            return True
        if self.weight.is_meta:
            return False
        total_bytes = self.weight.nbytes + self.scale.nbytes
        if total_bytes > _ENGRAM_PYTHON_BACKUP_MAX_BYTES:
            return False
        self._small_cpu_backup = (
            self.weight.detach().to("cpu").clone(),
            self.scale.detach().to("cpu").clone(),
        )
        return True

    @torch.no_grad()
    def restore_small_backup(self) -> bool:
        if self._small_cpu_backup is None or self.weight.is_meta:
            return False
        w_cpu, s_cpu = self._small_cpu_backup
        self.weight.data.copy_(w_cpu.to(device=self.weight.device, dtype=self.weight.dtype))
        self.scale.data.copy_(s_cpu.to(device=self.scale.device, dtype=self.scale.dtype))
        return True

    @torch.no_grad()
    def load_tensor(self, leaf: str, tensor: torch.Tensor) -> None:
        if leaf == "weight":
            local = tensor
            if int(tensor.shape[0]) == self.num_embeddings and self.local_rows <= self.num_embeddings:
                local = tensor[self.vocab_start : self.vocab_start + self.local_rows]
            if not self.weight.is_meta:
                self.weight.data.copy_(
                    local.to(device=self.weight.device, dtype=torch.float8_e4m3fn)
                )
        elif leaf in ("scale", "weight_scale", "weight_scale_inv"):
            raw = tensor
            if hasattr(torch, "float8_e8m0fnu") and raw.dtype is torch.float8_e8m0fnu:
                raw = raw.view(torch.uint8)
            local = raw
            if int(raw.shape[0]) == self.num_embeddings and self.local_rows <= self.num_embeddings:
                local = raw[self.vocab_start : self.vocab_start + self.local_rows]
            if not self.scale.is_meta:
                self.scale.data.copy_(local.to(device=self.scale.device, dtype=torch.uint8))
        else:
            raise KeyError(f"Unexpected Engram embed parameter leaf {leaf!r}")

    def forward(self, hashes_2d: torch.Tensor) -> torch.Tensor:
        """Lookup ``[T, n_hash_cols]`` -> ``[T, n_hash_cols * head_dim]`` BF16."""
        if _use_custom_op(hashes_2d):
            return torch.ops.vllm.deepseek_v41_invariant_engram_embed(
                hashes_2d,
                self.weight,
                self.scale,
                self.col_start,
                self.col_end,
                self.vocab_start,
                self.local_rows,
                self.n_hash_cols,
                self.head_dim,
                self.block_size,
                self.tp_size,
            )
        return _dsv41_engram_embed_impl(
            hashes_2d,
            self.weight,
            self.scale,
            self.col_start,
            self.col_end,
            self.vocab_start,
            self.local_rows,
            self.n_hash_cols,
            self.head_dim,
            self.block_size,
            self.tp_size,
        )


class DeepseekV41InvariantEngram(nn.Module):
    """Complete 0-ULP DeepSeek-V4.1 Engram layer (``layers.{1,14}.engram``)."""

    def __init__(
        self,
        *,
        spec: DeepseekV41ModelSpec,
        engram_slot_idx: int,
        head_sizes: tuple[int, ...],
        fp8_w8a8: bool,
        fp8_use_ue8m0: bool,
        tp_rank: int,
        tp_size: int,
    ) -> None:
        super().__init__()
        self.engram_slot_idx = int(engram_slot_idx)
        self.hidden_size = int(spec.hidden_size)
        self.hc_mult = int(spec.hc_mult)
        self.rms_norm_eps = float(spec.rms_norm_eps)
        self.hc_eps = float(spec.hc_eps)
        self.tp_rank = int(tp_rank)
        self.tp_size = max(1, int(tp_size))

        in_dim = spec.engram_n_hash_cols * spec.engram_head_dim  # 6144
        out_dim = (self.hc_mult + 1) * self.hidden_size  # 25600
        self.embed = DeepseekV41InvariantEngramEmbed(
            num_embeddings=spec.engram_num_embeddings[engram_slot_idx],
            head_dim=spec.engram_head_dim,
            head_sizes=head_sizes,
            block_size=32,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
        )
        self.wkv = DeepseekV41InvariantLinear(
            in_dim,
            out_dim,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            tp_mode="col" if (out_dim % self.tp_size == 0) else "replicated",
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
        )
        self.q_weight = nn.Parameter(
            torch.ones((self.hc_mult, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.k_weight = nn.Parameter(
            torch.ones((self.hc_mult, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name.startswith("embed."):
                leaf = name[len("embed.") :]
                self.embed.load_tensor(leaf, tensor)
                loaded.add(f"embed.{leaf}")
            elif name.startswith("embed_tokens."):
                leaf = name[len("embed_tokens.") :]
                self.embed.load_tensor(leaf, tensor)
                loaded.add(f"embed.{leaf}")
            elif name.startswith("wkv."):
                self.wkv.load_tensor(name[len("wkv.") :], tensor)
                loaded.add("wkv.weight")
            elif name == "q_weight":
                if not self.q_weight.is_meta:
                    self.q_weight.data.copy_(
                        tensor.to(device=self.q_weight.device, dtype=torch.bfloat16)
                    )
                loaded.add("q_weight")
            elif name == "k_weight":
                if not self.k_weight.is_meta:
                    self.k_weight.data.copy_(
                        tensor.to(device=self.k_weight.device, dtype=torch.bfloat16)
                    )
                loaded.add("k_weight")
            else:
                raise KeyError(f"Unexpected DeepSeek-V4.1 engram weight {name!r}")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        self.wkv.refresh_runtime_buffers()

    def forward(
        self,
        h_streams: torch.Tensor,
        hashes_2d: torch.Tensor,
        engram_mask: torch.Tensor | None,
    ) -> torch.Tensor:
        emb = self.embed(hashes_2d)
        kv_local = self.wkv(emb)
        if self.wkv.tp_mode == "col" and self.tp_size > 1:
            if _use_custom_op(kv_local):
                kv = torch.ops.vllm.deepseek_v41_invariant_tp_all_gather(
                    kv_local, self.tp_size, -1
                )
            else:
                kv = model_tp_all_gather_fast(kv_local, self.tp_size, dim=-1)
        else:
            kv = kv_local
        kv_split = kv.view(h_streams.shape[0], self.hc_mult + 1, self.hidden_size)
        key = kv_split[:, : self.hc_mult, :].contiguous()
        value = kv_split[:, self.hc_mult, :].contiguous()
        if _use_custom_op(h_streams):
            return torch.ops.vllm.deepseek_v41_invariant_engram_gate(
                h_streams,
                key,
                value,
                self.q_weight,
                self.k_weight,
                engram_mask,
                self.rms_norm_eps,
                self.hc_eps,
            )
        return _dsv41_engram_gate_impl(
            h_streams,
            key,
            value,
            self.q_weight,
            self.k_weight,
            engram_mask,
            self.rms_norm_eps,
            self.hc_eps,
        )


# ---------------------------------------------------------------------------
# Embedding, LM Head & Decoder Layer Modules
# ---------------------------------------------------------------------------


class DeepseekV41InvariantEmbedding(nn.Module):
    """TP-sharded vocab embedding (``V=129280``) with canonical ``SymmP2P`` AllReduce."""

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.tp_rank = int(tp_rank)
        self.tp_size = max(1, int(tp_size))
        if self.vocab_size % self.tp_size != 0:
            raise ValueError(
                f"DeepSeek-V4.1 vocab_size={self.vocab_size} not divisible by tp_size={self.tp_size}"
            )
        self.local_vocab_size = self.vocab_size // self.tp_size
        self.vocab_start = self.tp_rank * self.local_vocab_size
        self.vocab_end = self.vocab_start + self.local_vocab_size
        self.weight = nn.Parameter(
            torch.empty((self.local_vocab_size, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )

    @torch.no_grad()
    def load_weight_tensor(self, tensor: torch.Tensor) -> None:
        local = tensor
        if self.tp_size > 1 and int(tensor.shape[0]) == self.vocab_size:
            local = tensor[self.vocab_start : self.vocab_end, :]
        if not self.weight.is_meta:
            self.weight.data.copy_(local.to(device=self.weight.device, dtype=torch.bfloat16))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        if self.tp_size <= 1:
            return F.embedding(input_ids, self.weight)
        mask = (input_ids >= self.vocab_start) & (input_ids < self.vocab_end)
        local_ids = torch.where(
            mask, input_ids - self.vocab_start, torch.zeros_like(input_ids)
        )
        out = F.embedding(local_ids, self.weight)
        out = torch.where(mask.unsqueeze(-1), out, torch.zeros_like(out))
        return deepseek_v41_invariant_tp_all_reduce(out, self.tp_size)


class DeepseekV41InvariantLMHead(nn.Module):
    """Column-parallel BF16 LM head computing exact BF16 logits (``V=129280``).

    Uses :func:`bf16_linear_fixed` (SM100 ``deep_gemm.bf16_gemm_nt`` with 64-align
    N-padding at ``TP=8``) so logits match Stage-2B ``chunked_output.py`` and
    ``FusedSelectedHeadSpec`` / V2 0-ULP sampler at exact 0-ULP while halving
    AllGather bandwidth.
    """

    def __init__(
        self,
        vocab_size: int,
        hidden_size: int,
        *,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.vocab_size = int(vocab_size)
        self.hidden_size = int(hidden_size)
        self.tp_rank = int(tp_rank)
        self.tp_size = max(1, int(tp_size))
        if self.vocab_size % self.tp_size != 0:
            raise ValueError(
                f"DeepSeek-V4.1 vocab_size={self.vocab_size} not divisible by tp_size={self.tp_size}"
            )
        self.local_vocab_size = self.vocab_size // self.tp_size
        self.vocab_start = self.tp_rank * self.local_vocab_size
        self.vocab_end = self.vocab_start + self.local_vocab_size
        self.weight = nn.Parameter(
            torch.zeros((self.local_vocab_size, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )

    @torch.no_grad()
    def load_weight_tensor(self, tensor: torch.Tensor) -> None:
        local = tensor
        if self.tp_size > 1 and int(tensor.shape[0]) == self.vocab_size:
            local = tensor[self.vocab_start : self.vocab_end, :]
        if not self.weight.is_meta:
            self.weight.data.copy_(local.to(device=self.weight.device, dtype=torch.bfloat16))

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        local_logits = bf16_linear_fixed(hidden_states, self.weight)
        if self.tp_size > 1:
            return model_tp_all_gather_fast(local_logits, self.tp_size, dim=-1)
        return local_logits


class DeepseekV41InvariantDecoderLayer(nn.Module):
    """Single DeepSeek-V4.1 decoder layer: optional Engram + mHC-wrapped Attention & MoE."""

    def __init__(
        self,
        spec: DeepseekV41ModelSpec,
        vllm_config: VllmConfig,
        *,
        layer_idx: int,
        engram_head_sizes: tuple[int, ...] | None,
        fp8_w8a8: bool,
        fp8_use_ue8m0: bool,
        enable_kv_round: bool,
        tp_rank: int,
        tp_size: int,
        shared_state: DeepseekV41AttentionSharedState,
        prefix: str,
    ) -> None:
        super().__init__()
        self.layer_idx = int(layer_idx)
        self.hidden_size = int(spec.hidden_size)
        self.rms_norm_eps = float(spec.rms_norm_eps)
        self.hc_mult = int(spec.hc_mult)
        self.hc_sinkhorn_iters = int(spec.hc_sinkhorn_iters)
        self.hc_eps = float(spec.hc_eps)
        hc_dim = spec.hc_dim
        hc_mix_dim = spec.hc_mix_dim

        self.attn_norm_weight = nn.Parameter(
            torch.ones((self.hidden_size,), dtype=torch.bfloat16), requires_grad=False
        )
        self.ffn_norm_weight = nn.Parameter(
            torch.ones((self.hidden_size,), dtype=torch.bfloat16), requires_grad=False
        )

        # FP32 mHC parameters matching official checkpoint names.
        self.hc_attn_fn = nn.Parameter(
            torch.zeros((hc_mix_dim, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_base = nn.Parameter(
            torch.zeros((hc_mix_dim,), dtype=torch.float32), requires_grad=False
        )
        self.hc_attn_scale = nn.Parameter(
            torch.ones((3,), dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_fn = nn.Parameter(
            torch.zeros((hc_mix_dim, hc_dim), dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_base = nn.Parameter(
            torch.zeros((hc_mix_dim,), dtype=torch.float32), requires_grad=False
        )
        self.hc_ffn_scale = nn.Parameter(
            torch.ones((3,), dtype=torch.float32), requires_grad=False
        )

        self.engram: DeepseekV41InvariantEngram | None = None
        if spec.is_engram_layer(self.layer_idx) and engram_head_sizes is not None:
            slot_idx = spec.engram_layer_ids.index(self.layer_idx)
            self.engram = DeepseekV41InvariantEngram(
                spec=spec,
                engram_slot_idx=slot_idx,
                head_sizes=engram_head_sizes,
                fp8_w8a8=fp8_w8a8,
                fp8_use_ue8m0=fp8_use_ue8m0,
                tp_rank=tp_rank,
                tp_size=tp_size,
            )

        self.attn = DeepseekV41InvariantAttention(
            spec,
            vllm_config,
            layer_idx=self.layer_idx,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            enable_kv_round=enable_kv_round,
            tp_rank=tp_rank,
            tp_size=tp_size,
            shared_state=shared_state,
            prefix=f"{prefix}.attn",
        )
        self.ffn = DeepseekV41InvariantMoE(
            spec,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

    def _run_mhc_mixes(
        self,
        h: torch.Tensor,
        hc_fn: torch.Tensor,
        hc_scale: torch.Tensor,
        hc_base: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        if _use_custom_op(h):
            return torch.ops.vllm.deepseek_v41_invariant_mhc_mixes(
                h,
                hc_fn,
                hc_scale,
                hc_base,
                self.rms_norm_eps,
                self.hc_mult,
                self.hc_sinkhorn_iters,
                self.hc_eps,
            )
        return _dsv41_mhc_mixes_impl(
            h,
            hc_fn,
            hc_scale,
            hc_base,
            self.rms_norm_eps,
            self.hc_mult,
            self.hc_sinkhorn_iters,
            self.hc_eps,
        )

    def _run_mhc_pre(self, h: torch.Tensor, pre_mix: torch.Tensor) -> torch.Tensor:
        if _use_custom_op(h):
            return torch.ops.vllm.deepseek_v41_invariant_mhc_pre_collapse(h, pre_mix)
        return _dsv41_mhc_pre_collapse_impl(h, pre_mix)

    def _run_mhc_post(
        self,
        y: torch.Tensor,
        residual: torch.Tensor,
        post: torch.Tensor,
        comb: torch.Tensor,
    ) -> torch.Tensor:
        if _use_custom_op(y):
            return torch.ops.vllm.deepseek_v41_invariant_mhc_post_expand(
                y, residual, post, comb
            )
        return _dsv41_mhc_post_expand_impl(y, residual, post, comb)

    def forward(
        self,
        h_streams: torch.Tensor,
        pre_mix: torch.Tensor,
        positions: torch.Tensor,
        input_ids: torch.Tensor | None,
        engram_hashes: torch.Tensor | None,
        engram_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        # 1. Optional Engram gate BEFORE hc_attn (layers 1, 14).
        if self.engram is not None and engram_hashes is not None:
            h_streams = self.engram(
                h_streams, engram_hashes[:, self.engram.engram_slot_idx, :], engram_mask
            )

        # 2. Attention sublayer wrapped by mHC.
        next_pre, post_attn, comb_attn = self._run_mhc_mixes(
            h_streams, self.hc_attn_fn, self.hc_attn_scale, self.hc_attn_base
        )
        x_attn = self._run_mhc_pre(h_streams, pre_mix)
        x_attn_norm = deepseek_v41_invariant_rms_norm(
            x_attn, self.attn_norm_weight, self.rms_norm_eps
        )
        y_attn = self.attn(positions, x_attn_norm, reduce_results=True)
        h_streams = self._run_mhc_post(y_attn, h_streams, post_attn, comb_attn)
        pre_mix = next_pre

        # 3. MoE FFN sublayer wrapped by mHC.
        next_pre, post_ffn, comb_ffn = self._run_mhc_mixes(
            h_streams, self.hc_ffn_fn, self.hc_ffn_scale, self.hc_ffn_base
        )
        x_ffn = self._run_mhc_pre(h_streams, pre_mix)
        x_ffn_norm = deepseek_v41_invariant_rms_norm(
            x_ffn, self.ffn_norm_weight, self.rms_norm_eps
        )
        y_ffn = self.ffn(x_ffn_norm, input_ids)
        h_streams = self._run_mhc_post(y_ffn, h_streams, post_ffn, comb_ffn)
        return h_streams, next_pre


@support_torch_compile(
    dynamic_arg_dims={
        "input_ids": 0,
        "positions": -1,
        "inputs_embeds": 0,
        "lookback_token_ids": 0,
    }
)
class DeepseekV41InvariantModel(nn.Module):
    """Compiled DeepSeek-V4.1 transformer backbone with mHC, Engram & CSA2."""

    def __init__(
        self,
        *,
        spec: DeepseekV41ModelSpec,
        vllm_config: VllmConfig,
        prefix: str = "model",
    ) -> None:
        super().__init__()
        self.spec = spec
        self.vllm_config = vllm_config
        self.hidden_size = int(spec.hidden_size)
        self.num_hidden_layers = int(spec.num_hidden_layers)
        self.hc_mult = int(spec.hc_mult)
        self.rms_norm_eps = float(spec.rms_norm_eps)

        fp8_w8a8, fp8_use_ue8m0 = deepseek_v41_fp8_policy(vllm_config)
        enable_kv_round = deepseek_v41_kv_round_policy(vllm_config)
        self._fp8_w8a8 = fp8_w8a8
        self._fp8_use_ue8m0 = fp8_use_ue8m0
        self._enable_kv_round = enable_kv_round

        tp_rank, tp_size = get_tp_rank_and_size(vllm_config)
        self.tp_rank = tp_rank
        self.tp_size = tp_size

        max_tokens = int(
            getattr(
                getattr(vllm_config, "scheduler_config", None),
                "max_num_batched_tokens",
                8192,
            )
            or 8192
        )
        self.shared_attn_state = DeepseekV41AttentionSharedState(
            max_num_tokens=max_tokens,
            index_topk=spec.index_topk,
            candidate_topk_blocks=spec.candidate_topk_blocks,
        )

        self.embed_tokens = DeepseekV41InvariantEmbedding(
            spec.vocab_size,
            self.hidden_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

        # Engram n-gram hasher (references layer 0's SWA metadata for query_start_loc).
        self.engram_hash: DeepseekV41InvariantNgramHashState | None = (
            DeepseekV41InvariantNgramHashState(
                spec,
                vllm_config,
                swa_layer_name=f"{prefix}.layers.0.attn.swa_cache",
                prefix=f"{prefix}.engram_hash",
            )
            if spec.engram_layer_ids
            else None
        )

        layers: list[DeepseekV41InvariantDecoderLayer] = []
        for idx in range(self.num_hidden_layers):
            head_sizes = None
            if self.engram_hash is not None and spec.is_engram_layer(idx):
                slot_idx = spec.engram_layer_ids.index(idx)
                head_sizes = self.engram_hash.flat_primes[slot_idx]
            layers.append(
                DeepseekV41InvariantDecoderLayer(
                    spec,
                    vllm_config,
                    layer_idx=idx,
                    engram_head_sizes=head_sizes,
                    fp8_w8a8=fp8_w8a8,
                    fp8_use_ue8m0=fp8_use_ue8m0,
                    enable_kv_round=enable_kv_round,
                    tp_rank=tp_rank,
                    tp_size=tp_size,
                    shared_state=self.shared_attn_state,
                    prefix=f"{prefix}.layers.{idx}",
                )
            )
        self.layers = nn.ModuleList(layers)
        self.norm_weight = nn.Parameter(
            torch.ones((self.hidden_size,), dtype=torch.bfloat16), requires_grad=False
        )

    def embed_input_ids(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.embed_tokens(input_ids)

    def forward(
        self,
        input_ids: torch.Tensor | None,
        positions: torch.Tensor,
        inputs_embeds: torch.Tensor | None = None,
        lookback_token_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if inputs_embeds is not None:
            x = inputs_embeds
        else:
            assert input_ids is not None
            x = self.embed_tokens(input_ids)

        t_len = x.shape[0]
        # Expand to hc_mult=4 parallel residual streams with one-hot initial pre_mix [1,0,0,0].
        h_streams = x.unsqueeze(1).expand(-1, self.hc_mult, -1).contiguous()
        pre_mix = x.new_zeros((t_len, self.hc_mult), dtype=torch.float32)
        pre_mix[:, 0] = 1.0

        engram_hashes: torch.Tensor | None = None
        engram_mask: torch.Tensor | None = None
        if self.engram_hash is not None and input_ids is not None:
            engram_hashes, engram_mask = self.engram_hash(
                input_ids, positions, lookback_token_ids=lookback_token_ids
            )

        for layer in self.layers:
            h_streams, pre_mix = layer(
                h_streams,
                pre_mix,
                positions,
                input_ids,
                engram_hashes,
                engram_mask,
            )

        # Final mHC collapse using the last FFN's pre_mix -> final RMSNorm.
        if _use_custom_op(h_streams):
            collapsed = torch.ops.vllm.deepseek_v41_invariant_mhc_pre_collapse(
                h_streams, pre_mix
            )
        else:
            collapsed = _dsv41_mhc_pre_collapse_impl(h_streams, pre_mix)
        return deepseek_v41_invariant_rms_norm(
            collapsed, self.norm_weight, self.rms_norm_eps
        )


# ---------------------------------------------------------------------------
# Persistent Engram Lookback ModelState (vLLM V1 GPUModelRunner hook)
# ---------------------------------------------------------------------------


class DeepseekV41InvariantModelState(DefaultModelState):
    """``DefaultModelState`` plus persistent CUDA-Graph-safe Engram lookback buffer.

    Populates ``lookback_token_ids: [max_num_reqs, token_lookback_depth]`` every
    step from ``req_states.all_token_ids.gpu`` so Engram layers 1 & 14 maintain
    exact ``0-ULP`` full-prefill == chunked-prefill == decode parity under both
    eager and ``FULL_AND_PIECEWISE`` CUDA Graph replay.
    """

    def __init__(
        self,
        vllm_config: VllmConfig,
        model: nn.Module,
        encoder_cache: Any,
        device: torch.device,
    ) -> None:
        super().__init__(vllm_config, model, encoder_cache, device)
        depth = int(getattr(model, "token_lookback_depth", 0))
        self.lookback_token_ids: torch.Tensor | None = (
            torch.full((self.max_num_reqs, depth), -1, dtype=torch.int32, device=device)
            if depth > 0
            else None
        )

    def _fill_lookback(self, input_batch: Any, req_states: Any) -> None:
        window = self.lookback_token_ids
        if window is None:
            return
        dsv41_gather_engram_lookback(
            window,
            input_batch.idx_mapping,
            input_batch.query_start_loc,
            input_batch.positions,
            req_states.all_token_ids.gpu,
        )

    def prepare_inputs(
        self, input_batch: Any, req_states: Any
    ) -> dict[str, torch.Tensor | None]:
        model_inputs = super().prepare_inputs(input_batch, req_states)
        if self.lookback_token_ids is None:
            return model_inputs
        self._fill_lookback(input_batch, req_states)
        model_inputs["lookback_token_ids"] = self.lookback_token_ids
        return model_inputs

    def prepare_dummy_inputs(self, num_reqs: int, num_tokens: int) -> dict[str, Any]:
        model_inputs = super().prepare_dummy_inputs(num_reqs, num_tokens)
        if self.lookback_token_ids is not None:
            # Persistent fixed-address tensor read by captured CUDA Graphs; replays refill in place.
            self.lookback_token_ids.fill_(-1)
            model_inputs["lookback_token_ids"] = self.lookback_token_ids
        return model_inputs


# ---------------------------------------------------------------------------
# Top-Level Multimodal + Text DeepseekV41ForCausalLM Entrypoint
# ---------------------------------------------------------------------------


@MULTIMODAL_REGISTRY.register_processor(
    DeepseekV4VLMultiModalProcessor,
    info=DeepseekV4VLProcessingInfo,
    dummy_inputs=DeepseekV4VLDummyInputsBuilder,
)
class DeepseekV41ForCausalLM(nn.Module, SupportsMultiModal):
    """Top-level batch-invariant vLLM DeepSeek-V4.1-Flash model (text + vision + Engram)."""

    requires_raw_input_tokens: bool = True

    @classmethod
    def get_model_state_cls(cls) -> type[DefaultModelState]:
        return DeepseekV41InvariantModelState

    @property
    def token_lookback_depth(self) -> int:
        if self.model.engram_hash is None:
            return 0
        return max(0, int(self.spec.engram_max_ngram_size) - 1)

    def __init__(self, *, vllm_config: VllmConfig, prefix: str = "") -> None:
        spec = validate_deepseek_v41_contract(vllm_config)
        super().__init__()
        self.spec = spec
        self.vllm_config = vllm_config
        self.model_config = vllm_config.model_config
        self.config = vllm_config.model_config.hf_config
        self.multimodal_config = getattr(vllm_config.model_config, "multimodal_config", None)
        self.num_hidden_layers = int(spec.num_hidden_layers)

        tp_rank, tp_size = get_tp_rank_and_size(vllm_config)
        self.tp_rank = tp_rank
        self.tp_size = tp_size
        # Defer SymmP2P / copy-only NCCL communicator init outside CuMemAllocator(tag="weights").
        self._tp_comm_initialized = False

        # Vision tower (frozen) + Aligner & image delimiters (trainable).
        vision_allowed = spec.vision_layers > 0
        if self.multimodal_config is not None and hasattr(
            self.multimodal_config, "get_limit_per_prompt"
        ):
            limit = self.multimodal_config.get_limit_per_prompt("image")
            vision_allowed = vision_allowed and bool(limit is None or limit > 0)

        self.vision: DeepseekV41InvariantVisionTower | None = (
            DeepseekV41InvariantVisionTower(spec) if vision_allowed else None
        )
        self.aligner: DeepseekV41InvariantAligner | None = (
            DeepseekV41InvariantAligner(spec) if vision_allowed else None
        )
        self.image_start: nn.Parameter | None = (
            nn.Parameter(torch.zeros((spec.hidden_size,), dtype=torch.bfloat16), requires_grad=False)
            if vision_allowed
            else None
        )
        self.image_newline: nn.Parameter | None = (
            nn.Parameter(torch.zeros((spec.hidden_size,), dtype=torch.bfloat16), requires_grad=False)
            if vision_allowed
            else None
        )
        self.image_end: nn.Parameter | None = (
            nn.Parameter(torch.zeros((spec.hidden_size,), dtype=torch.bfloat16), requires_grad=False)
            if vision_allowed
            else None
        )

        self.model = DeepseekV41InvariantModel(
            spec=spec,
            vllm_config=vllm_config,
            prefix=maybe_prefix(prefix, "model"),
        )
        self.lm_head = DeepseekV41InvariantLMHead(
            spec.vocab_size,
            spec.hidden_size,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

    @classmethod
    def get_placeholder_str(cls, modality: str, i: int) -> str | None:
        del i
        if modality.startswith("image"):
            return IMAGE_PLACEHOLDER
        raise ValueError(f"DeepSeek-V4.1 only supports image modality, got {modality!r}")

    def get_language_model(self) -> nn.Module:
        return self

    def get_mm_mapping(self) -> MultiModelKeys:
        return MultiModelKeys.from_string_field(
            language_model="model",
            connector="aligner",
            tower_model="vision.",
        )

    @property
    def decoder_replay_layers(self) -> None:
        return None

    def embed_multimodal(self, **kwargs: object) -> MultiModalEmbeddings:
        image_embeds = kwargs.get("image_embeds")
        if image_embeds is not None:
            llm_grid = kwargs["llm_grid"]
            assert isinstance(image_embeds, torch.Tensor)
            assert isinstance(llm_grid, torch.Tensor)
            sizes = [num_image_tokens(int(h), int(w)) for h, w in llm_grid.tolist()]
            return image_embeds.split(sizes)

        patches = kwargs.get("patches")
        if patches is None:
            return ()
        assert self.vision is not None and self.aligner is not None
        assert (
            self.image_start is not None
            and self.image_newline is not None
            and self.image_end is not None
        )
        parsed = DeepseekV41VLImagePixelInputs(
            patches=patches,
            vit_grid=kwargs["vit_grid"],
            llm_grid=kwargs["llm_grid"],
            types=kwargs["types"],
            resolve_bindings={"p": self.spec.patch_size},
        )
        vit_grid = parsed.vit_grid.tolist()
        llm_grid = parsed.llm_grid.tolist()
        image_embeds_list = encode_deepseek_v41_images(
            self.vision, self.aligner, parsed.patches, vit_grid
        )
        spans: list[torch.Tensor] = []
        span_offset = 0
        for img_emb, (lh, lw) in zip(image_embeds_list, llm_grid, strict=True):
            span_len = int(lh) * (int(lw) + 1) + 2
            spans.append(
                build_deepseek_v41_image_span(
                    img_emb,
                    parsed.types[span_offset : span_offset + span_len],
                    self.image_start,
                    self.image_newline,
                    self.image_end,
                )
            )
            span_offset += span_len
        return tuple(spans)

    def embed_input_ids(
        self,
        input_ids: torch.Tensor,
        multimodal_embeddings: MultiModalEmbeddings | None = None,
        *,
        is_multimodal: torch.Tensor | None = None,
    ) -> torch.Tensor:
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
        lookback_token_ids: torch.Tensor | None = None,
        **kwargs: object,
    ) -> torch.Tensor:
        del kwargs
        if intermediate_tensors is not None:
            raise RuntimeError(
                "DeepSeek-V4.1 batch-invariant rollout does not support pipeline parallelism."
            )
        if self.tp_size > 1 and not self._tp_comm_initialized:
            init_model_tp_comm(self.tp_size)
            self._tp_comm_initialized = True
        return self.model(
            input_ids=input_ids,
            positions=positions,
            inputs_embeds=inputs_embeds,
            lookback_token_ids=lookback_token_ids,
        )

    def compute_logits(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.lm_head(hidden_states)

    @torch.no_grad()
    def on_before_sleep(self, level: int = 1) -> None:
        """Snapshot frozen ViT (and tiny Engram) before ``sleep(2)`` without freeing CG buffers."""
        if int(level) >= 2:
            if self.vision is not None:
                self.vision.snapshot_frozen_weights_to_cpu(force=False)
            for layer in self.model.layers:
                if layer.engram is not None:
                    layer.engram.embed.snapshot_small_backup(force=False)

    @torch.no_grad()
    def on_after_wake_up(self, tags: list[str] | None = None) -> None:
        """Restore frozen ViT/Engram & non-persistent RoPE/hash buffers in place after ``wake_up``."""
        if tags is None or "weights" in tags:
            if self.vision is not None:
                self.vision.restore_frozen_weights_from_cpu()
            if self.model.engram_hash is not None:
                self.model.engram_hash.refresh_hash_buffers(device=self.model.norm_weight.device)
            for layer in self.model.layers:
                layer.attn.refresh_rope_cache()
                if layer.engram is not None:
                    layer.engram.embed.restore_small_backup()
            if self.model.shared_attn_state.topk_indices is not None:
                self.model.shared_attn_state.topk_indices.fill_(-1)
            if self.model.shared_attn_state.candidate_blocks is not None:
                self.model.shared_attn_state.candidate_blocks.fill_(-1)

    @torch.no_grad()
    def _load_layer_weight(
        self, layer_idx: int, rest: str, tensor: torch.Tensor
    ) -> set[str]:
        layer: DeepseekV41InvariantDecoderLayer = self.model.layers[layer_idx]  # type: ignore[assignment]
        prefix = f"model.layers.{layer_idx}"

        # Layer norms
        if rest in ("attn_norm.weight", "input_layernorm.weight"):
            if not layer.attn_norm_weight.is_meta:
                layer.attn_norm_weight.data.copy_(
                    tensor.to(device=layer.attn_norm_weight.device, dtype=torch.bfloat16)
                )
            return {f"{prefix}.attn_norm_weight"}
        if rest in ("ffn_norm.weight", "post_attention_layernorm.weight"):
            if not layer.ffn_norm_weight.is_meta:
                layer.ffn_norm_weight.data.copy_(
                    tensor.to(device=layer.ffn_norm_weight.device, dtype=torch.bfloat16)
                )
            return {f"{prefix}.ffn_norm_weight"}

        # FP32 mHC weights
        if rest in (
            "hc_attn_fn",
            "hc_attn_base",
            "hc_attn_scale",
            "hc_ffn_fn",
            "hc_ffn_base",
            "hc_ffn_scale",
        ):
            param = getattr(layer, rest)
            if not param.is_meta:
                param.data.copy_(tensor.to(device=param.device, dtype=torch.float32))
            return {f"{prefix}.{rest}"}

        # Attention (official `attn.*` or HF/VeOmni `self_attn.*`)
        if rest.startswith("attn."):
            sub = rest[len("attn.") :]
            return {f"{prefix}.attn.{k}" for k in layer.attn.load_weights([(sub, tensor)])}
        if rest.startswith("self_attn."):
            sub = rest[len("self_attn.") :]
            return {f"{prefix}.attn.{k}" for k in layer.attn.load_weights([(sub, tensor)])}

        # MoE FFN (official `ffn.*` or HF/VeOmni `mlp.*`)
        if rest.startswith("ffn."):
            sub = rest[len("ffn.") :]
            return {f"{prefix}.ffn.{k}" for k in layer.ffn.load_weights([(sub, tensor)])}
        if rest.startswith("mlp."):
            sub = rest[len("mlp.") :]
            return {f"{prefix}.ffn.{k}" for k in layer.ffn.load_weights([(sub, tensor)])}

        # Engram (`engram.*`)
        if rest.startswith("engram."):
            if layer.engram is None:
                return set()
            sub = rest[len("engram.") :]
            return {f"{prefix}.engram.{k}" for k in layer.engram.load_weights([(sub, tensor)])}

        raise KeyError(f"Unexpected DeepSeek-V4.1 layer {layer_idx} parameter {rest!r}")

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load official HF DeepSeek-V4.1 checkpoint OR VeRL/VeOmni live BF16 refits."""
        loaded: set[str] = set()
        vision_weights: list[tuple[str, torch.Tensor]] = []
        aligner_weights: list[tuple[str, torch.Tensor]] = []
        touched_layers: set[int] = set()

        for raw_name, tensor in weights:
            name = raw_name
            # Drop MTP draft head weights & unused rotary buffers.
            if (
                name.startswith("mtp.")
                or ".mtp." in name
                or name.endswith(".rotary_emb.inv_freq")
            ):
                continue

            # Frozen Vision Tower (official `vision.*` or HF/VeOmni `model.vision.*`)
            if name.startswith("vision."):
                if self.vision is not None:
                    vision_weights.append((name[len("vision.") :], tensor))
                continue
            if name.startswith("model.vision."):
                if self.vision is not None:
                    vision_weights.append((name[len("model.vision.") :], tensor))
                continue

            # Trainable Aligner (official `aligner.*` or HF/VeOmni `model.aligner.*`)
            if name.startswith("aligner."):
                if self.aligner is not None:
                    aligner_weights.append((name[len("aligner.") :], tensor))
                continue
            if name.startswith("model.aligner."):
                if self.aligner is not None:
                    aligner_weights.append((name[len("model.aligner.") :], tensor))
                continue

            # Trainable multimodal delimiter vectors (with optional `model.` prefix)
            delim_name = name[len("model.") :] if name.startswith("model.") else name
            if delim_name in ("image_start", "image_newline", "image_end"):
                param = getattr(self, delim_name, None)
                if param is not None:
                    if not param.is_meta:
                        param.data.copy_(tensor.to(device=param.device, dtype=torch.bfloat16))
                    loaded.add(delim_name)
                continue

            # Top-level embedding, final norm, and LM head
            if name in (
                "embed.weight",
                "model.embed.weight",
                "model.embed_tokens.weight",
                "language_model.model.embed_tokens.weight",
            ):
                self.model.embed_tokens.load_weight_tensor(tensor)
                loaded.add("model.embed_tokens.weight")
                continue
            if name in (
                "norm.weight",
                "model.norm.weight",
                "language_model.model.norm.weight",
            ):
                if not self.model.norm_weight.is_meta:
                    self.model.norm_weight.data.copy_(
                        tensor.to(device=self.model.norm_weight.device, dtype=torch.bfloat16)
                    )
                loaded.add("model.norm_weight")
                continue
            if name in (
                "head.weight",
                "lm_head.weight",
                "language_model.lm_head.weight",
            ):
                self.lm_head.load_weight_tensor(tensor)
                loaded.add("lm_head.weight")
                continue

            # Per-layer parameters
            match = _LAYER_KEY_RE.match(name)
            if match is None:
                raise KeyError(f"Unexpected DeepSeek-V4.1 checkpoint parameter {name!r}")
            layer_idx = int(match.group(1))
            rest = match.group(2)
            if layer_idx >= self.num_hidden_layers:
                continue
            loaded |= self._load_layer_weight(layer_idx, rest, tensor)
            touched_layers.add(layer_idx)

        if self.vision is not None and vision_weights:
            for k in self.vision.load_weights(vision_weights):
                loaded.add(f"vision.{k}")
        if self.aligner is not None and aligner_weights:
            for k in self.aligner.load_weights(aligner_weights):
                loaded.add(f"aligner.{k}")

        for idx in touched_layers:
            layer = self.model.layers[idx]
            layer.attn.refresh_runtime_buffers()
            layer.ffn.refresh_runtime_buffers()
            if layer.engram is not None:
                layer.engram.refresh_runtime_buffers()

        return loaded

    @torch.no_grad()
    def update_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """RL weight-publication alias refreshing trainable weights in place at fixed addresses."""
        return self.load_weights(weights)

    @torch.no_grad()
    def process_weights_after_loading(self) -> None:
        if self.model.engram_hash is not None:
            self.model.engram_hash.refresh_hash_buffers(device=self.model.norm_weight.device)
        for layer in self.model.layers:
            layer.attn.refresh_rope_cache()
            layer.attn.refresh_runtime_buffers()
            layer.ffn.refresh_runtime_buffers()
            if layer.engram is not None:
                layer.engram.refresh_runtime_buffers()
                layer.engram.embed.snapshot_small_backup(force=False)
        if self.vision is not None:
            self.vision.snapshot_frozen_weights_to_cpu(force=False)


class DeepseekV41ForConditionalGeneration(DeepseekV41ForCausalLM):
    """Alias for multimodal DeepSeek-V4.1 checkpoints declared as ConditionalGeneration."""


__all__ = [
    "DeepseekV41ForCausalLM",
    "DeepseekV41ForConditionalGeneration",
    "DeepseekV41InvariantDecoderLayer",
    "DeepseekV41InvariantEmbedding",
    "DeepseekV41InvariantEngram",
    "DeepseekV41InvariantEngramEmbed",
    "DeepseekV41InvariantLMHead",
    "DeepseekV41InvariantModel",
    "DeepseekV41InvariantModelState",
    "DeepseekV41InvariantNgramHashState",
    "deepseek_v41_invariant_rms_norm",
]
