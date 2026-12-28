# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Bind Qwen3.8 PLE to shared grouped norms and a fixed gate reduction.

The process-wide invariant ``aten::mean.dim`` override changes upstream PLE
eager arithmetic, while an Inductor-only leaf uses a different feature
reduction tree from eager Transformers. PLE has exactly the same zero-centred
HC4 grouped-RMSNorm geometry as gated residual, so use the already-qualified
opaque provider shared with HF/FSDP. The gate uses the common fixed-row sum;
its BF16 product and subsequent pointwise casts remain native. Lookup/offload,
short-conv state, Parameters and module ownership stay upstream.
"""

from __future__ import annotations

import hashlib
import math
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.qwen38.spec import ALL_QWEN4_SPECS


# Pinned vLLM releases with verified native PLE layer sources.
_SUPPORTED_VLLM_VERSIONS = {"0.28.1rc1.dev132+ge126687a9", "0.29.0", "0.32.0", "0.35.0rc1", "0.35.0"}
_EXPECTED_PLE_SOURCE_SHA256 = (
    "30dfc38af374b5e922306f51c6c0c14002f0b1dbb90c027c34d7787d78066d74"
)
_V32_PLE_SOURCE_SHA256 = (
    "4e7c1ec9cefaf8188eff2348c82b61722be93f133df2b2e30a62b25129f04c46"
)
_V35_PLE_SOURCE_SHA256 = (
    "b344ea19def91955d54e43df517b605f39d5029ffb7332c43e8676699ee49bbd"
)
_V32_PLUS_PLE_SOURCE_SHA256S = frozenset(
    {
        _V32_PLE_SOURCE_SHA256,
        _V35_PLE_SOURCE_SHA256,
    }
)
_EXPECTED_PLE_SOURCE_SHA256S = frozenset(
    {
        _EXPECTED_PLE_SOURCE_SHA256,
        *_V32_PLUS_PLE_SOURCE_SHA256S,
    }
)
_PROVIDER = "vllm_e126687_grouped_gemma_rmsnorm_hc4"
_ALLOWED_HIDDEN_SIZES: frozenset[int] = frozenset(
    s.hidden_size for s in ALL_QWEN4_SPECS
)

_INSTALLED = False
_PLE_NORM_CLASS: type | None = None
_PLE_CLASS: type | None = None
_INSTALLED_PLE_FORWARD: Any | None = None
_ORIG_V32_START_PREFETCH: Any | None = None
_V32_PLE_OPS_REGISTERED = False


def _qwen38_ple_start_prefetch_op(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    prefetch_ids: torch.Tensor,
    layer_name: str,
) -> None:
    """Opaque splitting op for Qwen3.8 pinned-host PLE side-stream prefetch."""
    del prefetch_ids
    from vllm.forward_context import get_forward_context

    layer = get_forward_context().no_compile_layers[layer_name]
    if _ORIG_V32_START_PREFETCH is not None:
        _ORIG_V32_START_PREFETCH(layer, input_ids, query_start_loc, ngram_context)
    else:
        layer.ple_embedding.start_prefetch(input_ids, query_start_loc, ngram_context)


def _qwen38_ple_start_prefetch_fake(
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    prefetch_ids: torch.Tensor,
    layer_name: str,
) -> None:
    del input_ids, query_start_loc, ngram_context, prefetch_ids, layer_name
    return None


def _v32_start_prefetch(
    self: Any,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
) -> None:
    embedding = self.ple_embedding.ngram_embedding
    if not embedding.supports_prefetch:
        return
    if _V32_PLE_OPS_REGISTERED and getattr(self, "prefix", None) is not None:
        torch.ops.vllm.qwen38_ple_start_prefetch(
            input_ids,
            query_start_loc,
            ngram_context,
            self.ple_embedding._prefetch_ids,
            self.prefix,
        )
        return
    self.ple_embedding.start_prefetch(input_ids, query_start_loc, ngram_context)


def _qwen38_ple_embedding_op(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    """Opaque splitting op for Qwen3.8 PLE n-gram hashing + 20M-row embedding lookup."""
    from vllm.forward_context import get_forward_context

    layer = get_forward_context().no_compile_layers[layer_name]
    embeddings = layer.ple_embedding(
        hidden_states,
        input_ids,
        query_start_loc,
        ngram_context,
    )
    if embeddings.shape[0] != hidden_states.shape[0]:
        raise ValueError("PLE embeddings and hidden states must have equal token counts")
    embeddings = layer._dequantize_embeddings(embeddings, hidden_states.dtype)
    output.copy_(embeddings)


def _qwen38_ple_embedding_fake(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor,
    query_start_loc: torch.Tensor,
    ngram_context: torch.Tensor,
    output: torch.Tensor,
    layer_name: str,
) -> None:
    del hidden_states, input_ids, query_start_loc, ngram_context, output, layer_name
    return None


def _qwen38_ple_short_conv_op(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    outer_residual: torch.Tensor | None,
    layer_name: str,
) -> None:
    """Opaque splitting op for Qwen3.8 v0.32 PLE dilated short-conv + residual add."""
    from vllm.forward_context import get_forward_context

    layer = get_forward_context().no_compile_layers[layer_name]
    layer._short_conv(inputs, residual, outer_residual)


def _qwen38_ple_short_conv_fake(
    inputs: torch.Tensor,
    residual: torch.Tensor,
    outer_residual: torch.Tensor | None,
    layer_name: str,
) -> None:
    del inputs, residual, outer_residual, layer_name
    return None


def _ensure_v32_ple_custom_ops() -> bool:
    """Register Qwen3.8 v0.32 PLE splitting ops in the ``vllm`` namespace."""
    global _V32_PLE_OPS_REGISTERED
    if _V32_PLE_OPS_REGISTERED:
        return True
    try:
        from vllm.utils.torch_utils import direct_register_custom_op
    except (ImportError, ModuleNotFoundError):
        return False

    if not hasattr(torch.ops.vllm, "qwen38_ple_start_prefetch"):
        direct_register_custom_op(
            op_name="qwen38_ple_start_prefetch",
            op_func=_qwen38_ple_start_prefetch_op,
            mutates_args=["prefetch_ids"],
            fake_impl=_qwen38_ple_start_prefetch_fake,
        )
    if not hasattr(torch.ops.vllm, "qwen38_ple_embedding"):
        direct_register_custom_op(
            op_name="qwen38_ple_embedding",
            op_func=_qwen38_ple_embedding_op,
            mutates_args=["output"],
            fake_impl=_qwen38_ple_embedding_fake,
        )
    if not hasattr(torch.ops.vllm, "qwen38_ple_short_conv"):
        direct_register_custom_op(
            op_name="qwen38_ple_short_conv",
            op_func=_qwen38_ple_short_conv_op,
            mutates_args=["residual"],
            fake_impl=_qwen38_ple_short_conv_fake,
        )
    _V32_PLE_OPS_REGISTERED = True
    return True


def _ple_value_proj_vllm(value_proj: Any, embeddings: torch.Tensor) -> torch.Tensor:
    """Run PLE value_proj (H, H) via 0-ULP SM100 linear on B200, falling back off-SM100."""
    weight = getattr(value_proj, "weight", None)
    bias = getattr(value_proj, "bias", None)
    hidden_size = int(embeddings.shape[-1])
    if (
        embeddings.is_cuda
        and embeddings.dtype is torch.bfloat16
        and hidden_size in _ALLOWED_HIDDEN_SIZES
        and isinstance(weight, torch.Tensor)
        and weight.is_cuda
        and weight.dtype is torch.bfloat16
        and bias is None
        and tuple(weight.shape) == (hidden_size, hidden_size)
        and is_sm100(embeddings.device)
    ):
        from invariant_kernel.kernels.qwen38.linear_sm100 import (
            run_qwen38_ple_value_sm100_linear_into,
        )

        flat = embeddings.reshape(-1, hidden_size)
        x_c = flat if flat.is_contiguous() else flat.contiguous()
        w_c = weight if weight.is_contiguous() else weight.contiguous()
        out = torch.empty((x_c.shape[0], hidden_size), device=x_c.device, dtype=torch.bfloat16)
        run_qwen38_ple_value_sm100_linear_into(x_c, w_c, out)
        return out.view(*embeddings.shape[:-1], hidden_size)
    value, _ = value_proj(embeddings)
    return value


def _ple_forward(self, hidden_states, input_ids, query_start_loc, ngram_context):
    from invariant_kernel.kernels.common.reductions import sum_last_dim

    input_ids = input_ids.reshape(-1)
    if input_ids.shape[0] != hidden_states.shape[0]:
        raise ValueError("PLE input IDs and hidden states must have equal token counts")
    embeddings = self.ple_embedding(input_ids, query_start_loc, ngram_context)
    embeddings = self._dequantize_embeddings(embeddings, hidden_states.dtype)
    key, _ = self.key_proj(embeddings)
    value = _ple_value_proj_vllm(self.value_proj, embeddings)
    token_count = hidden_states.shape[0]
    key = key.reshape(token_count, self.hc_count, self.hidden_size)
    query = hidden_states.reshape(token_count, self.hc_count, self.hidden_size)
    key = self._apply_norm(self.norm_key, key)
    query = self._apply_norm(self.norm_query, query)
    gate = sum_last_dim(key * query) / math.sqrt(self.hidden_size)
    gate = torch.sigmoid(gate.sign() * gate.abs().clamp_min(1e-6).sqrt())
    gated_value = gate * value.unsqueeze(-2)
    normalized = self._apply_norm(self.norm_conv, gated_value).flatten(-2)
    conv_output = torch.zeros_like(normalized)
    torch.ops.vllm.qwen4_exp_ple_short_conv(normalized, conv_output, self.prefix)
    return gated_value.flatten(-2) + conv_output


def _ple_forward_v32(self, hidden_states, input_ids, query_start_loc, ngram_context):
    """vLLM 0.32 PLE forward: merged kv_proj, shared HC4 grouped norms, fused short-conv residual."""
    from invariant_kernel.kernels.common.reductions import sum_last_dim

    input_ids = input_ids.reshape(-1)
    if (
        not self.use_sequence_parallel
        and input_ids.shape[0] != hidden_states.shape[0]
    ):
        raise ValueError("PLE input IDs and hidden states must have equal token counts")
    use_opaque_ple_ops = (
        _V32_PLE_OPS_REGISTERED
        and getattr(self, "prefix", None) is not None
        and hasattr(self.ple_embedding, "embedding_dim")
    )
    if use_opaque_ple_ops:
        embeddings = hidden_states.new_empty(
            hidden_states.shape[0], self.ple_embedding.embedding_dim
        )
        torch.ops.vllm.qwen38_ple_embedding(
            hidden_states,
            input_ids,
            query_start_loc,
            ngram_context,
            embeddings,
            self.prefix,
        )
    else:
        embeddings = self.ple_embedding(
            hidden_states,
            input_ids,
            query_start_loc,
            ngram_context,
        )
        if embeddings.shape[0] != hidden_states.shape[0]:
            raise ValueError("PLE embeddings and hidden states must have equal token counts")
        embeddings = self._dequantize_embeddings(embeddings, hidden_states.dtype)
    kv, _ = self.kv_proj(embeddings)
    key, value = kv.split(self.kv_proj.output_sizes, dim=-1)
    token_count = hidden_states.shape[0]
    key = self.norm_key(key).reshape(token_count, self.hc_count, self.hidden_size)
    query = self.norm_query(hidden_states).reshape(
        token_count, self.hc_count, self.hidden_size
    )
    gate = sum_last_dim(key * query) / math.sqrt(self.hidden_size)
    gate = torch.sigmoid(gate.sign() * gate.abs().clamp_min(1e-6).sqrt())
    gated_value = gate * value.unsqueeze(-2)
    gated_output = gated_value.flatten(-2).contiguous()
    conv_input = self.norm_conv(gated_output)
    if self.use_sequence_parallel:
        from vllm.models.common.ops.sequence_parallel import sp_all_gather, sp_shard

        conv_input = sp_all_gather(conv_input)[: input_ids.shape[0]]
        conv_output = torch.zeros_like(conv_input)
        if use_opaque_ple_ops:
            torch.ops.vllm.qwen38_ple_short_conv(
                conv_input, conv_output, None, self.prefix
            )
        else:
            self._short_conv(conv_input, conv_output, outer_residual=None)
        gated_output.add_(sp_shard(conv_output))
        gated_output.add_(hidden_states)
    else:
        if use_opaque_ple_ops:
            torch.ops.vllm.qwen38_ple_short_conv(
                conv_input, gated_output, hidden_states, self.prefix
            )
        else:
            self._short_conv(conv_input, gated_output, hidden_states)
    return gated_output


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _forward(self: Any, hidden_states: torch.Tensor) -> torch.Tensor:
    group_size = int(getattr(self, "group_size", 0) or 0)
    expected_width = 4 * group_size
    if (
        hidden_states.dtype is not torch.bfloat16
        or not hidden_states.is_cuda
        or group_size not in _ALLOWED_HIDDEN_SIZES
        or hidden_states.shape[-1] != expected_width
        or tuple(self.weight.shape) != (expected_width,)
        or self.weight.dtype is not torch.bfloat16
    ):
        raise RuntimeError(
            "Qwen4 PLE grouped-norm instance changed: "
            f"input={tuple(hidden_states.shape)}/{hidden_states.dtype}/"
            f"{hidden_states.device}, weight={tuple(self.weight.shape)}/"
            f"{self.weight.dtype}, group_size={self.group_size!r}"
        )
    from invariant_kernel.kernels.qwen38.gr.gated_residual import (
        qwen38_gr_grouped_rms_norm_forward,
    )

    return qwen38_gr_grouped_rms_norm_forward(
        hidden_states.contiguous(),
        self.weight.contiguous(),
        float(self.eps),
    )


_forward._batch_invariant_qwen38_ple_norm_provider = _PROVIDER


def install_qwen38_ple_norm_vllm() -> bool:
    """Install the shared opaque PLE grouped-norm route."""

    global _INSTALLED, _PLE_NORM_CLASS, _PLE_CLASS, _INSTALLED_PLE_FORWARD
    global _ORIG_V32_START_PREFETCH
    from vllm.models.qwen4_exp.nvidia import ple_layer

    installed_version = version("vllm")
    if (
        installed_version not in _SUPPORTED_VLLM_VERSIONS
        and installed_version.partition("+")[0] not in _SUPPORTED_VLLM_VERSIONS
    ):
        raise RuntimeError(
            f"unsupported Qwen3.8 PLE vLLM version {installed_version!r}"
        )
    source = Path(ple_layer.__file__).resolve()
    actual = _sha256(source)
    if actual not in _EXPECTED_PLE_SOURCE_SHA256S:
        raise RuntimeError(
            f"unsupported Qwen3.8 PLE source {source}: {actual}, "
            f"expected one of {sorted(_EXPECTED_PLE_SOURCE_SHA256S)}"
        )

    is_v32_plus = actual in _V32_PLUS_PLE_SOURCE_SHA256S
    target_ple_forward = _ple_forward_v32 if is_v32_plus else _ple_forward
    if is_v32_plus:
        _ensure_v32_ple_custom_ops()
    cls = ple_layer.Qwen4ExpPLEGroupedNorm
    if _INSTALLED:
        if cls is not _PLE_NORM_CLASS or cls.forward is not _forward:
            raise RuntimeError("Qwen3.8 PLE norm binding changed after install")
        if (
            ple_layer.Qwen4ExpPLELayer is not _PLE_CLASS
            or _PLE_CLASS.forward is not _INSTALLED_PLE_FORWARD
        ):
            raise RuntimeError("Qwen3.8 PLE gate binding changed after install")
        return True
    if getattr(cls, "_batch_invariant_qwen38_ple_norm_provider", None) is not None:
        raise RuntimeError("Qwen3.8 PLE norm had an unexpected pre-existing patch")

    cls.forward = _forward
    cls._batch_invariant_qwen38_ple_norm_provider = _PROVIDER
    _PLE_NORM_CLASS = cls
    _PLE_CLASS = ple_layer.Qwen4ExpPLELayer
    _PLE_CLASS.forward = target_ple_forward
    if is_v32_plus and hasattr(_PLE_CLASS, "start_prefetch"):
        if _PLE_CLASS.start_prefetch is not _v32_start_prefetch:
            _ORIG_V32_START_PREFETCH = _PLE_CLASS.start_prefetch
            _PLE_CLASS.start_prefetch = _v32_start_prefetch
    _PLE_CLASS._batch_invariant_qwen38_ple_gate_provider = "fixed_row_sum_last_dim"
    _INSTALLED_PLE_FORWARD = target_ple_forward
    short_conv_backend = getattr(ple_layer, "PleShortConvAttentionBackend", None)
    if short_conv_backend is not None and hasattr(
        short_conv_backend, "supports_batch_invariance"
    ):
        short_conv_backend.supports_batch_invariance = classmethod(lambda cls: True)
    _INSTALLED = True
    return True


__all__ = ["install_qwen38_ple_norm_vllm"]
