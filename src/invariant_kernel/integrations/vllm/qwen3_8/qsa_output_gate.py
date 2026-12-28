# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Native QSA output-gate fusion with the rollout parent's BF16 cast edges.

Keep the pinned native attention forward and its packed projections/cache owner.
Only its sigmoid-plus-multiply leaf is compiled, matching the native fusion
boundary without changing the model-wide compiler policy or TP reduction.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any

import torch


_EXPECTED_NATIVE_OWNER_SHA256 = (
    "c501c2d2b647bdc93be3c0102f36a84446767b20cbff123314173e04757a026d"
)
_V32_NATIVE_OWNER_SHA256 = (
    "1eee006d61000de48aa783037dc2474202413310f9368fcd41c2713e1a41d95c"
)
_V35_NATIVE_OWNER_SHA256 = (
    "41c8d6688ca619283819605631f050bfb0b482e1d50c2fcf0fac04b07a996902"
)
_V32_PLUS_NATIVE_OWNER_SHA256S = frozenset(
    {
        _V32_NATIVE_OWNER_SHA256,
        _V35_NATIVE_OWNER_SHA256,
    }
)
_EXPECTED_NATIVE_OWNER_SHA256S = frozenset(
    {
        _EXPECTED_NATIVE_OWNER_SHA256,
        *_V32_PLUS_NATIVE_OWNER_SHA256S,
    }
)
_NATIVE: Any | None = None
_COMPILED_GATE: Any | None = None
_ORIGINAL_FORWARD: Any | None = None
_INSTALLED_V32 = False


def _output_gate(output: torch.Tensor, gate: torch.Tensor) -> torch.Tensor:
    return output * torch.sigmoid(gate)


def compiled_output_gate():
    """Construct one lazy Inductor leaf before model warmup/Graph capture."""
    global _COMPILED_GATE
    if _COMPILED_GATE is None:
        _COMPILED_GATE = torch.compile(
            _output_gate,
            backend="inductor",
            fullgraph=True,
            dynamic=True,
            options={
                "fallback_by_default": False,
                "emulate_precision_casts": True,
                "eager_numerics.division_rounding": True,
            },
        )
    return _COMPILED_GATE


def _forward(self, positions: torch.Tensor, hidden_states: torch.Tensor):
    # Mechanically retain e126's Qwen4ExpQSAAttention.forward; change only
    # the output-gate expression. Helpers remain owned by the native module.
    qkv, _ = self.qkv_proj(hidden_states)
    q, k, v, gate = self._project_qkv_gate(qkv, positions)
    num_tokens = hidden_states.shape[0]
    query = q.view(num_tokens, self.num_heads, self.head_dim)
    key = k.view(num_tokens, self.num_kv_heads, self.head_dim)
    value = v.view(num_tokens, self.num_kv_heads, self.head_dim)
    attn_output = torch.empty_like(query)
    encoded_layer_name = _NATIVE._encode_layer_name(self.layer_name)
    if _NATIVE.current_platform.opaque_attention_op():
        torch.ops.vllm.qwen4_exp_qsa_with_output(
            hidden_states, positions, query, key, value, attn_output,
            encoded_layer_name,
        )
    else:
        _NATIVE.qwen4_exp_qsa_with_output(
            hidden_states, positions, query, key, value, attn_output,
            encoded_layer_name,
        )
    flat_output = attn_output.view(num_tokens, -1)
    if gate is not None:
        flat_output = _COMPILED_GATE(flat_output, gate)
    output, _ = self.o_proj(flat_output)
    return output


_forward._batch_invariant_qwen38_qsa_output_gate = True


def install_qwen38_qsa_output_gate() -> None:
    global _NATIVE, _ORIGINAL_FORWARD, _INSTALLED_V32
    try:
        # Import model first to avoid vLLM 0.32's nvidia.qsa <-> nvidia.model circular import.
        import vllm.models.qwen4_exp.nvidia.model  # noqa: F401
    except ModuleNotFoundError:
        pass
    from vllm.models.qwen4_exp.nvidia import qsa as native

    path = Path(native.__file__).resolve()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    if digest not in _EXPECTED_NATIVE_OWNER_SHA256S:
        raise RuntimeError(f"unsupported native Qwen3.8 QSA owner: {path}")
    if digest in _V32_PLUS_NATIVE_OWNER_SHA256S:
        # vLLM 0.32+ passes output_gate directly into ops.qsa.qsa_sparse_paged_attention,
        # where our wrapper applies qwen38_qsa_apply_sigmoid_gate (0-ULP).
        if _INSTALLED_V32:
            if _NATIVE is not native:
                raise RuntimeError("Qwen3.8 QSA output-gate binding changed after install")
            return
        _NATIVE = native
        _INSTALLED_V32 = True
        return
    cls = native.Qwen4ExpQSAAttention
    if _ORIGINAL_FORWARD is not None:
        if _NATIVE is not native or cls.forward is not _forward:
            raise RuntimeError("Qwen3.8 QSA output-gate binding changed after install")
        return
    if cls.forward.__module__ != native.__name__:
        raise RuntimeError("unexpected pre-existing Qwen3.8 QSA forward patch")
    compiled_output_gate()
    _NATIVE = native
    _ORIGINAL_FORWARD = cls.forward
    cls.forward = _forward


__all__ = ["install_qwen38_qsa_output_gate"]
