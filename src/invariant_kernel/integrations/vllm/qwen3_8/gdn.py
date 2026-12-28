# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fail-closed Qwen3.8 binding for the qualified SM100 Causal-WY / CPR GDN parent.

The Qwen3.8 checkpoint keeps the Qwen3.5 split-Parameter GDN formula, but it
changes the instantiated value-head count, output gate, and rollout topology.
This module owns only that model-to-parent binding.  The Causal-WY / CPR
arithmetic remains in :mod:`invariant_kernel.kernels.gdn`; QSA,
hyper-connections, TP4 output reduction, cache/chunk lifecycle, and model
qualification stay outside this adapter.

Native prefix caching is connected through the Qwen3.8 V2 state adapter.
On SM100 Causal-WY (``C=64``), chunked prefill and 2-payload ``(conv, entry)``
Mamba state compaction are enabled by default; non-SM100 retains 3-payload CPR
with chunked prefill disabled. Speculative decoding remains disabled.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from functools import wraps
import os
from typing import Any

import torch

from invariant_kernel.kernels.qwen38.spec import (
    QWEN38_FLASH_NEXT_SPEC,
    QWEN4_35B_A3B_SPEC,
    QWEN4_FAMILY_TEXT_MODEL_TYPES,
    Qwen4ModelSpec,
    resolve_qwen4_spec,
)

from ..gdn_v2_common import (
    assert_v2_model_runner,
    gdn_mamba_state_dtypes,
    is_causal_wy_compact_mamba_state,
    lift_gdn_batch_invariance_veto,
    register_v2_gdn_wake_reset,
)


_VLLM_INVARIANT_ENV = "VLLM_BATCH_INVARIANT"
_INSTANCE_GUARD_INSTALLED = False
_MODEL_STATE_INSTALLED = False
_MODEL_STATE_CLS: type | None = None
_RMS_NORM_GATED_PATCHED = False


@torch.library.custom_op(
    "invariant_kernel::qwen38_gdn_rms_norm_gated", mutates_args=()
)
def qwen38_gdn_rms_norm_gated(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    z: torch.Tensor | None,
    eps: float,
    group_size: int | None,
    norm_before_gate: bool,
    activation: str,
) -> torch.Tensor:
    """Opaque boundary for GDN gated RMSNorm so Inductor preserves exact Triton arithmetic."""
    from vllm.third_party.flash_linear_attention.ops.layernorm_guard import (
        rmsnorm_fn,
    )

    return rmsnorm_fn(
        x,
        weight,
        bias,
        z=z,
        eps=eps,
        group_size=group_size,
        norm_before_gate=norm_before_gate,
        activation=activation,
    )


@qwen38_gdn_rms_norm_gated.register_fake
def _qwen38_gdn_rms_norm_gated_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    z: torch.Tensor | None,
    eps: float,
    group_size: int | None,
    norm_before_gate: bool,
    activation: str,
) -> torch.Tensor:
    del weight, bias, z, eps, group_size, norm_before_gate, activation
    return torch.empty_like(x)


def _install_rms_norm_gated_compile_boundary() -> None:
    """Route compiled ``RMSNormGated.forward_cuda`` through the opaque custom op."""
    global _RMS_NORM_GATED_PATCHED
    if _RMS_NORM_GATED_PATCHED:
        return
    try:
        import vllm.envs as envs
        from vllm.model_executor.layers.layernorm import RMSNormGated
    except (ImportError, ModuleNotFoundError):
        return

    orig_forward_cuda = RMSNormGated.forward_cuda
    if getattr(orig_forward_cuda, "_qwen38_opaque_norm_boundary", False):
        _RMS_NORM_GATED_PATCHED = True
        return

    @wraps(orig_forward_cuda)
    def _opaque_forward_cuda(
        self: Any, x: torch.Tensor, z: torch.Tensor | None = None
    ) -> torch.Tensor:
        if torch.compiler.is_compiling() and envs.VLLM_BATCH_INVARIANT and x.is_cuda:
            return qwen38_gdn_rms_norm_gated(
                x,
                self.weight,
                self.bias,
                z,
                float(self.eps),
                self.group_size,
                bool(self.norm_before_gate),
                str(self.activation),
            )
        return orig_forward_cuda(self, x, z)

    _opaque_forward_cuda._qwen38_opaque_norm_boundary = True
    RMSNormGated.forward_cuda = _opaque_forward_cuda
    _RMS_NORM_GATED_PATCHED = True


def gdn_checkpoint_suffix_shapes(spec: Qwen4ModelSpec) -> dict[str, tuple[int, ...]]:
    """Derive canonical GDN checkpoint parameter shapes dynamically from ``spec``.

    Computes ``conv_dim = 2 * key_heads * head_dim + value_heads * head_dim``
    (``10240`` for Qwen3.8 Flash-Next, ``8192`` for Qwen4-35B-A3B).
    """
    h = spec.hidden_size
    hk = spec.gdn_key_heads
    hv = spec.gdn_value_heads
    d = spec.gdn_head_dim
    conv_k = spec.gdn_conv_kernel_dim
    conv_dim = 2 * hk * d + hv * d
    v_dim = hv * d
    return {
        "A_log": (hv,),
        "conv1d.weight": (conv_dim, 1, conv_k),
        "dt_bias": (hv,),
        "in_proj_a.weight": (hv, h),
        "in_proj_b.weight": (hv, h),
        "in_proj_qkv.weight": (conv_dim, h),
        "in_proj_z.weight": (v_dim, h),
        "norm.weight": (d,),
        "out_proj.weight": (h, v_dim),
    }


QWEN38_GDN_CHECKPOINT_SUFFIX_SHAPES: dict[str, tuple[int, ...]] = (
    gdn_checkpoint_suffix_shapes(QWEN38_FLASH_NEXT_SPEC)
)

QWEN4_35B_GDN_CHECKPOINT_SUFFIX_SHAPES: dict[str, tuple[int, ...]] = (
    gdn_checkpoint_suffix_shapes(QWEN4_35B_A3B_SPEC)
)


@dataclass(frozen=True)
class Qwen38GDNContract:
    """Instantiated GDN geometry at the model and per-rank kernel boundaries."""

    hidden_size: int
    num_layers: int
    num_gdn_layers: int
    num_k_heads: int
    num_v_heads: int
    head_k_dim: int
    head_v_dim: int
    conv_kernel_size: int
    gqa_ratio: int
    output_gate: str
    recurrent_state_dtype: str
    rollout_tp: int
    rollout_num_k_heads: int
    rollout_num_v_heads: int


def _field(config: object, name: str) -> Any:
    if isinstance(config, Mapping):
        if name not in config:
            raise ValueError(f"Qwen3.8 GDN config is missing {name!r}")
        return config[name]
    if not hasattr(config, name):
        raise ValueError(f"Qwen3.8 GDN config is missing {name!r}")
    return getattr(config, name)


def _text_config(config: object) -> object:
    if isinstance(config, Mapping) and "text_config" in config:
        return config["text_config"]
    return getattr(config, "text_config", config)


def validate_qwen38_gdn_config(
    config: object,
    *,
    rollout_tp: int | None = None,
) -> Qwen38GDNContract:
    """Validate an admitted Qwen4-family (Qwen3.8 or Qwen4-35B-A3B) GDN instance.

    This is a construction gate, not kernel or model evidence.  It resolves the
    frozen ``Qwen4ModelSpec`` from ``config`` and rejects semantic/topology drift.
    """

    text = _text_config(config)
    spec = resolve_qwen4_spec(config)
    resolved_tp = spec.default_rollout_tp if rollout_tp is None else int(rollout_tp)

    mismatches = []
    model_type = _field(text, "model_type")
    if model_type not in QWEN4_FAMILY_TEXT_MODEL_TYPES:
        mismatches.append(
            f"model_type={model_type!r}, expected one of {sorted(QWEN4_FAMILY_TEXT_MODEL_TYPES)}"
        )

    num_hidden_layers = int(_field(text, "num_hidden_layers"))
    is_shallow_tiny = num_hidden_layers == 4
    expected = {
        "hidden_size": spec.hidden_size,
        "linear_num_key_heads": spec.gdn_key_heads,
        "linear_num_value_heads": spec.gdn_value_heads,
        "linear_key_head_dim": spec.gdn_head_dim,
        "linear_value_head_dim": spec.gdn_head_dim,
        "linear_conv_kernel_dim": spec.gdn_conv_kernel_dim,
        "hidden_act": "silu",
        "output_gate_type": "sigmoid",
        "mamba_ssm_dtype": "float32",
    }
    if not is_shallow_tiny and num_hidden_layers != spec.num_layers:
        mismatches.append(
            f"num_hidden_layers={num_hidden_layers!r}, expected {spec.num_layers!r}"
        )
    for name, wanted in expected.items():
        actual = _field(text, name)
        if actual != wanted:
            mismatches.append(f"{name}={actual!r}, expected {wanted!r}")

    raw_layer_types = tuple(_field(text, "layer_types"))
    # The immutable checkpoint JSON uses ``full_attention`` while pinned
    # Transformers config objects normalize the same QSA slots to
    # ``qwen_sparse_attention`` (pre-5.18) or ``indexed_attention`` (5.18+).
    # Canonicalize only these observed spellings; positions and every GDN slot
    # remain strict.
    layer_types = tuple(
        "full_attention"
        if kind in ("qwen_sparse_attention", "indexed_attention")
        else kind
        for kind in raw_layer_types
    )
    expected_layer_types = (
        ("linear_attention", "linear_attention", "linear_attention", "full_attention")
        if is_shallow_tiny
        else spec.expected_layer_types
    )
    if layer_types != expected_layer_types:
        blocks = len(expected_layer_types) // 4
        mismatches.append(
            f"layer_types must be exactly {blocks} repetitions of "
            "[linear_attention, linear_attention, linear_attention, full_attention]"
        )
    if resolved_tp not in (1, 2, 4, 8):
        mismatches.append(f"rollout_tp={resolved_tp}, expected one of (1, 2, 4, 8)")

    num_k_heads = int(_field(text, "linear_num_key_heads"))
    num_v_heads = int(_field(text, "linear_num_value_heads"))
    if num_k_heads <= 0 or num_v_heads % num_k_heads:
        mismatches.append(
            f"linear head mapping requires positive HV % HK == 0, got {num_v_heads}/{num_k_heads}"
        )
    if resolved_tp <= 0 or num_k_heads % resolved_tp or num_v_heads % resolved_tp:
        mismatches.append(
            f"TP{resolved_tp} must divide both HK={num_k_heads} and HV={num_v_heads}"
        )
    if mismatches:
        raise ValueError(
            f"unsupported {spec.display_name} GDN instance: " + "; ".join(mismatches)
        )

    return Qwen38GDNContract(
        hidden_size=spec.hidden_size,
        num_layers=num_hidden_layers,
        num_gdn_layers=layer_types.count("linear_attention"),
        num_k_heads=num_k_heads,
        num_v_heads=num_v_heads,
        head_k_dim=spec.gdn_head_dim,
        head_v_dim=spec.gdn_head_dim,
        conv_kernel_size=spec.gdn_conv_kernel_dim,
        gqa_ratio=num_v_heads // num_k_heads,
        output_gate="sigmoid",
        recurrent_state_dtype="float32",
        rollout_tp=resolved_tp,
        rollout_num_k_heads=num_k_heads // resolved_tp,
        rollout_num_v_heads=num_v_heads // resolved_tp,
    )


def assert_qwen38_gdn_instance(
    module: object,
    *,
    rollout_tp: int | None = None,
) -> Qwen38GDNContract:
    """Check a constructed vLLM GDN module before checkpoint execution."""

    config = getattr(module, "config", None)
    if config is None:
        config = getattr(getattr(module, "model_config", None), "hf_text_config", None)
    if config is None:
        raise RuntimeError("Qwen3.8 GDN module does not expose its HF text config")
    contract = validate_qwen38_gdn_config(config, rollout_tp=rollout_tp)
    actual = {
        "tp_size": getattr(module, "tp_size", None),
        "num_k_heads": getattr(module, "num_k_heads", None),
        "num_v_heads": getattr(module, "num_v_heads", None),
        "head_k_dim": getattr(module, "head_k_dim", None),
        "head_v_dim": getattr(module, "head_v_dim", None),
        "conv_kernel_size": getattr(module, "conv_kernel_size", None),
        "gqa_interleaved_layout": getattr(module, "gqa_interleaved_layout", None),
        "output_gate": getattr(getattr(module, "norm", None), "activation", None),
    }
    expected = {
        "tp_size": contract.rollout_tp,
        "num_k_heads": contract.num_k_heads,
        "num_v_heads": contract.num_v_heads,
        "head_k_dim": contract.head_k_dim,
        "head_v_dim": contract.head_v_dim,
        "conv_kernel_size": contract.conv_kernel_size,
        "gqa_interleaved_layout": False,
        "output_gate": contract.output_gate,
    }
    bad = [
        f"{name}={actual[name]!r}, expected {wanted!r}"
        for name, wanted in expected.items()
        if actual[name] != wanted
    ]
    if bad:
        raise RuntimeError("Qwen3.8 GDN module contract mismatch: " + "; ".join(bad))
    return contract


def _configure_parent_route() -> None:
    from invariant_kernel.kernels.gdn import ops as gdn_ops

    if not gdn_ops.gdn_native_prefix_cache_enabled():
        raise RuntimeError("Qwen3.8 GDN requires native Mamba-align prefix cache")


def _use_sm100_causal_wy() -> bool:
    return is_causal_wy_compact_mamba_state()


def _use_native_paged_gdn(vllm_config: object) -> bool:
    """Use vLLM's native Mamba KV pages (``NativePagedGDN``) unless non-chunked materialized prefill is requested.

    Reusing vLLM-owned ``(conv, [running,] entry)`` pages eliminates the duplicate private
    ``conv_state`` + ``entry_state`` pool (~30.76 GiB on Qwen4-35B TP=1 at ``max_num_seqs=512``)
    and allocates the remaining open-tail workspace during ``profile_run()`` before
    ``determine_available_memory()`` sizes the KV cache.
    """
    cache_cfg = getattr(vllm_config, "cache_config", None)
    scheduler_cfg = getattr(vllm_config, "scheduler_config", None)
    enable_pc = bool(getattr(cache_cfg, "enable_prefix_caching", False))
    enable_cp = bool(getattr(scheduler_cfg, "enable_chunked_prefill", True))
    cache_mode = getattr(
        cache_cfg,
        "mamba_cache_mode",
        "align" if enable_pc else "none",
    )
    materialized = bool(enable_pc and cache_mode == "align" and not enable_cp)
    return not materialized


def estimate_qwen38_gdn_private_workspace_bytes(
    config: object,
    *,
    rollout_tp: int | None = None,
    max_num_seqs: int = 512,
    causal_wy: bool = True,
    native_paged: bool = True,
) -> int:
    """Compute exact per-rank private GDN workspace bytes across all GDN layers.

    With ``native_paged=True`` (the production default via ``NativeGDNWorkspace``),
    ``conv_state`` and ``entry_state`` (and non-SM100 ``ssm_state``) live on vLLM's
    native Mamba KV pages and contribute 0 private bytes; only request-local open-chunk
    tails (``CausalWyDecodeState`` on SM100, or raw CPR tails off-SM100) are allocated
    before ``determine_available_memory()``.
    """
    import math

    from invariant_kernel.kernels.gdn.causal_wy_decode import CausalWyDecodeState
    from invariant_kernel.kernels.gdn.chunk_synced_state import cs_arena_specs
    from invariant_kernel.kernels.gdn.fla.utils import FLA_CHUNK_SIZE

    contract = validate_qwen38_gdn_config(config, rollout_tp=rollout_tp)
    rows = int(max_num_seqs) + 1
    hk = contract.rollout_num_k_heads
    hv = contract.rollout_num_v_heads
    kd = contract.head_k_dim
    vd = contract.head_v_dim
    conv_dim = 2 * hk * kd + hv * vd
    conv_shape = (rows, conv_dim, contract.conv_kernel_size - 1)

    if native_paged:
        if causal_wy:
            specs = [
                *CausalWyDecodeState.arena_specs(rows=rows, Hk=hk, Hv=hv),
                ("g_buf", (rows, FLA_CHUNK_SIZE, hv), torch.bfloat16),
                ("b_buf", (rows, FLA_CHUNK_SIZE, hv), torch.bfloat16),
                ("pos", (rows,), torch.int64),
            ]
        else:
            specs = [
                ("k_buf", (rows, FLA_CHUNK_SIZE, hk, kd), torch.bfloat16),
                ("v_buf", (rows, FLA_CHUNK_SIZE, hv, vd), torch.bfloat16),
                ("g_buf", (rows, FLA_CHUNK_SIZE, hv), torch.bfloat16),
                ("b_buf", (rows, FLA_CHUNK_SIZE, hv), torch.bfloat16),
                ("pos", (rows,), torch.int64),
            ]
    else:
        specs = [
            *cs_arena_specs(
                rows=rows,
                C=FLA_CHUNK_SIZE,
                HV=hv,
                K=kd,
                V=vd,
                Hk=hk,
                dt=torch.bfloat16,
                gdt=torch.bfloat16,
                conv_shape=conv_shape,
                include_causal_wy=causal_wy,
            ),
            ("pos", (rows,), torch.int64),
        ]

    per_layer = sum(
        math.prod(shape) * torch.empty(0, dtype=dtype).element_size()
        for _, shape, dtype in specs
    )
    return int(per_layer * contract.num_gdn_layers)


def _assert_vllm_feature_envelope(module: object, vllm_config: object) -> None:
    assert_v2_model_runner(vllm_config, owner="Qwen3.8 GDN")
    scheduler_config = getattr(vllm_config, "scheduler_config", None)
    sm100 = _use_sm100_causal_wy()
    unsupported = []
    if not sm100 and bool(getattr(scheduler_config, "enable_chunked_prefill", False)):
        unsupported.append("chunked prefill")
    if getattr(vllm_config, "speculative_config", None) is not None:
        unsupported.append("speculative decoding")
    if unsupported:
        raise RuntimeError(
            "Qwen3.8 GDN operator has no feature Gate for "
            + ", ".join(unsupported)
        )

    get_state_dtype = getattr(module, "get_state_dtype", None)
    if callable(get_state_dtype):
        actual_state_dtypes = tuple(get_state_dtype())
        expected_state_dtypes = gdn_mamba_state_dtypes(torch.bfloat16, compact=sm100)
        if actual_state_dtypes != expected_state_dtypes:
            raise RuntimeError(
                "Qwen3.8 GDN requires BF16 conv state and FP32 recurrent state; "
                f"expected {expected_state_dtypes!r}, got {actual_state_dtypes!r}"
            )


def _install_qwen38_model_state() -> bool:
    """Select the Q38-specific Model Runner V2 state owner."""

    global _MODEL_STATE_INSTALLED, _MODEL_STATE_CLS
    if _MODEL_STATE_INSTALLED:
        return True

    from vllm.models.qwen4_exp.nvidia.model import (
        Qwen4ExpForCausalLM,
        Qwen4ExpForConditionalGeneration,
    )

    from .model_state import build_qwen38_invariant_model_state_cls

    state_cls = build_qwen38_invariant_model_state_cls()

    def _get_model_state_cls() -> type:
        return state_cls

    _get_model_state_cls._batch_invariant_qwen38_gdn_model_state = True
    for model_cls in (Qwen4ExpForCausalLM, Qwen4ExpForConditionalGeneration):
        model_cls.get_model_state_cls = staticmethod(_get_model_state_cls)
    _MODEL_STATE_CLS = state_cls
    _MODEL_STATE_INSTALLED = True
    return True


def _install_qwen38_instance_guard() -> bool:
    global _INSTANCE_GUARD_INSTALLED
    if _INSTANCE_GUARD_INSTALLED:
        return True

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    original_init = QwenGatedDeltaNetAttention.__init__

    def _init(
        self,
        config,
        vllm_config,
        *args,
        **kwargs,
    ):
        # Preserve Qwen3.5's own _InvariantGDN subclass when both plugins load together.
        if getattr(self, "_qwen35_native_pages", False):
            return original_init(
                self,
                config,
                vllm_config,
                *args,
                **kwargs,
            )
        # vllm>=0.35 Qwen4ExpDecoderLayer passes overlap_ba_proj=True (aux CUDA stream),
        # which breaks Inductor artifact serialization under VLLM_COMPILE mode=3.
        if "overlap_ba_proj" in kwargs:
            kwargs["overlap_ba_proj"] = False
        if len(args) >= 4:
            args = (*args[:3], False, *args[4:])
        original_init(
            self,
            config,
            vllm_config,
            *args,
            **kwargs,
        )
        if getattr(self, "_ba_stream", None) is not None:
            self._ba_stream = None
        from .prefix_cache import bind_gdn_instance
        bind_gdn_instance(self)
        tp_size = getattr(self, "tp_size", None)
        if tp_size is None:
            tp_size = getattr(
                getattr(vllm_config, "parallel_config", None),
                "tensor_parallel_size",
                None,
            )
        assert_qwen38_gdn_instance(
            self, rollout_tp=None if tp_size is None else int(tp_size)
        )
        _assert_vllm_feature_envelope(self, vllm_config)
        if _use_native_paged_gdn(vllm_config):
            from ..qwen3_5.native_gdn import ensure_native_gdn_v2_hooks

            self._qwen38_native_pages = True
            # Invariant native-paged GDN writes scheduler-endpoint pages, never
            # internal prefill checkpoints (matches Qwen3.5 _InvariantGDN).
            self._checkpoint_alignment = None
            ensure_native_gdn_v2_hooks(owner="Qwen3.8 GDN")
        else:
            self._qwen38_native_pages = False

    QwenGatedDeltaNetAttention.__init__ = _init
    if hasattr(QwenGatedDeltaNetAttention, "get_cache_checkpoint_alignment"):
        orig_ckpt_align = QwenGatedDeltaNetAttention.get_cache_checkpoint_alignment

        def _get_cache_checkpoint_alignment(self):
            if getattr(self, "_qwen38_native_pages", False):
                return None
            return orig_ckpt_align(self)

        QwenGatedDeltaNetAttention.get_cache_checkpoint_alignment = (
            _get_cache_checkpoint_alignment
        )
    _INSTANCE_GUARD_INSTALLED = True
    return True


def _get_qwen38_layer_state(layer: Any):
    """Lazily build and bind Qwen3.8's ChunkSyncedGDN core (2-payload SM100 or 3-payload CPR)."""
    from invariant_kernel.kernels.gdn.chunk_synced_state import build_chunk_synced_gdn
    from invariant_kernel.kernels.gdn.fla.utils import FLA_CHUNK_SIZE
    from .prefix_cache import _bind_layer_kv_cache

    conv_weight = layer.conv1d.weight.view(layer.conv1d.weight.size(0), layer.conv1d.weight.size(2))
    conv_bias = getattr(layer.conv1d, "bias", None)
    cc = getattr(layer, "_isoexec_gdn", None)
    if cc is None:
        kv = getattr(layer, "kv_cache", None)
        slot_map_hint = int(kv[1].shape[0]) if kv is not None and len(kv) > 1 and kv[1].dim() > 0 else 0
        max_num_seqs = getattr(layer, "_isoexec_max_num_seqs", None) or slot_map_hint
        cc = build_chunk_synced_gdn(
            max_num_seqs=max_num_seqs,
            slot_map_hint=slot_map_hint,
            chunk_size=FLA_CHUNK_SIZE,
            conv_weight=conv_weight,
            conv_bias=conv_bias,
            A_log=layer.A_log,
            dt_bias=layer.dt_bias,
            num_k_heads=layer.num_k_heads // layer.tp_size,
            head_k_dim=layer.head_k_dim,
            num_v_heads=layer.num_v_heads // layer.tp_size,
            head_v_dim=layer.head_v_dim,
            activation=layer.activation,
            dtype=conv_weight.dtype,
            device=conv_weight.device,
        )
        cc.lazy_resync = True
        layer._isoexec_gdn = cc
    cache_cfg = getattr(layer, "cache_config", None)
    if getattr(cache_cfg, "enable_prefix_caching", True):
        _bind_layer_kv_cache(layer, cc)
    cc.conv_weight, cc.conv_bias = conv_weight, conv_bias
    cc.A_log, cc.dt_bias = layer.A_log, layer.dt_bias
    return cc


@torch.no_grad()
def _qwen38_forward_core(self: Any, mixed_qkv, b, a, core_attn_out):
    """Qwen3.8 GDN core entrypoint supporting native Mamba pages (default) and materialized fallback."""
    from types import SimpleNamespace
    from vllm.forward_context import get_forward_context
    from invariant_kernel.integrations.vllm.qwen3_5.gdn_runtime import (
        gdn_layer_core,
        gdn_metadata,
        materialized_prefix_page_plan,
    )
    from invariant_kernel.kernels.gdn.chunk_synced_state import ChunkSyncedGDN
    from .prefix_cache import chunked_prefix_page_plan, is_dummy_capture_step

    raw_md = get_forward_context().attn_metadata
    if raw_md is None or (isinstance(raw_md, dict) and self.prefix not in raw_md):
        if getattr(self, "_qwen38_native_pages", False):
            native_state = getattr(self, "_qwen35_native_state", None)
            native_group = getattr(native_state, "group", None)
            if bool(getattr(native_group, "in_real_step", False)):
                native_group.in_real_step = False
                raise RuntimeError(
                    f"Qwen3.8 NativePagedGDN layer {self.prefix!r} missing attention "
                    "metadata during a real step"
                )
            if isinstance(raw_md, dict) and raw_md:
                try:
                    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
                except Exception:
                    GDNAttentionMetadata = None  # type: ignore[assignment]
                if GDNAttentionMetadata is not None and any(
                    isinstance(val, GDNAttentionMetadata) for val in raw_md.values()
                ):
                    raise RuntimeError(
                        f"Qwen3.8 NativePagedGDN layer {self.prefix!r} missing from partial "
                        "GDN attention metadata"
                    )
        core_attn_out.zero_()
        return
    if getattr(self, "_qwen38_native_pages", False):
        if getattr(self, "_qwen35_native_state", None) is None:
            raise RuntimeError(
                "Qwen3.8 native-paged GDN executed before NativeGDNWorkspace.bind(); "
                "refusing fallback to duplicate private ChunkSyncedGDN pool"
            )
        from invariant_kernel.integrations.vllm.qwen3_5.native_gdn import (
            native_forward_core,
        )

        return native_forward_core(self, mixed_qkv, b, a, core_attn_out)
    md = gdn_metadata(self.prefix)
    if md is None:
        core_attn_out.zero_()
        return
    state = _get_qwen38_layer_state(self)
    if is_dummy_capture_step():
        mat_plan = None
        cache_md = (
            SimpleNamespace(prefill_state_indices=(None, (False,) * int(md.num_prefills)))
            if md.num_prefills and state._prefix_pages_bound()
            else None
        )
    else:
        mat_plan = materialized_prefix_page_plan(self.prefix)
        chunked_plan = chunked_prefix_page_plan(self.prefix) if mat_plan is None else None
        cache_md = (
            SimpleNamespace(prefill_state_indices=chunked_plan)
            if chunked_plan is not None
            else None
        )
    direct_output = (
        core_attn_out[: md.num_actual_tokens]
        if isinstance(state, ChunkSyncedGDN) and not md.num_prefills
        else None
    )
    out = gdn_layer_core(
        state,
        md,
        mixed_qkv,
        a,
        b,
        cache_md=cache_md,
        materialized_cache_state_indices=mat_plan,
        output=direct_output,
    )
    if out is not None and direct_output is None:
        core_attn_out[: out.shape[0]] = out


_qwen38_forward_core._qwen38_empty_md_guard = True


def _install_parent_runtime() -> bool:
    assert_v2_model_runner(owner="Qwen3.8 GDN")
    from .qwen4_moe_bridge import install_vllm_qwen4_moe_bridge

    try:
        install_vllm_qwen4_moe_bridge()
    except (ImportError, ModuleNotFoundError):
        pass
    from invariant_kernel.integrations.vllm.qwen3_5.gdn_runtime import (
        install_gdn_engine_patch,
    )

    if not install_gdn_engine_patch(force=True):
        return False
    register_v2_gdn_wake_reset()
    lift_gdn_batch_invariance_veto(allow_missing=True)
    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    if not getattr(QwenGatedDeltaNetAttention._forward_core, "_qwen38_empty_md_guard", False):
        QwenGatedDeltaNetAttention._forward_core = _qwen38_forward_core
    _install_rms_norm_gated_compile_boundary()
    return _install_qwen38_model_state() and _install_qwen38_instance_guard()


def register() -> None:
    """Install the Qwen3.8 GDN route from the vLLM general-plugin hook."""

    invariant = os.environ.get(_VLLM_INVARIANT_ENV, "0")
    if invariant not in {"0", "1"}:
        raise RuntimeError(f"{_VLLM_INVARIANT_ENV} must be exactly 0 or 1")
    if invariant == "0":
        return
    assert_v2_model_runner(owner="Qwen3.8 GDN")
    _configure_parent_route()
    from .prefix_cache import install_qwen38_prefix_cache
    install_qwen38_prefix_cache()
    if not _install_parent_runtime():
        raise RuntimeError("failed to install the Qwen3.8 GDN arithmetic parent")


def install_qwen38_gdn_parent(
    config: object,
    *,
    rollout_tp: int | None = None,
    enable_prefix_caching: bool = False,
    enable_chunked_prefill: bool | None = None,
    speculative: bool = False,
) -> Qwen38GDNContract:
    """Install the Causal-WY / CPR parent for a bounded Qwen3.8 route.

    The surrounding Qwen4Exp module retains its native split projections,
    width-4 SiLU convolution, sigmoid gated norm, and TP-aware output
    projection.  Only ``_forward_core`` and its deterministic state lifecycle
    are rebound by the existing parent.
    """

    contract = validate_qwen38_gdn_config(config, rollout_tp=rollout_tp)
    sm100 = _use_sm100_causal_wy()
    chunked = sm100 if enable_chunked_prefill is None else bool(enable_chunked_prefill)
    unsupported = []
    if chunked and not sm100:
        unsupported.append("chunked prefill")
    if speculative:
        unsupported.append("speculative decoding")
    if unsupported:
        raise ValueError(
            "Qwen3.8 GDN retarget has no feature Gate for "
            + ", ".join(unsupported)
            + "; keep non-SM100 routes unchunked and all routes non-speculative"
        )

    _configure_parent_route()
    from .prefix_cache import install_qwen38_prefix_cache
    install_qwen38_prefix_cache()
    if not _install_parent_runtime():
        raise RuntimeError("failed to install the Qwen3.5 GDN arithmetic parent")
    return contract


__all__ = [
    "QWEN38_GDN_CHECKPOINT_SUFFIX_SHAPES",
    "QWEN4_35B_GDN_CHECKPOINT_SUFFIX_SHAPES",
    "Qwen38GDNContract",
    "assert_qwen38_gdn_instance",
    "estimate_qwen38_gdn_private_workspace_bytes",
    "gdn_checkpoint_suffix_shapes",
    "install_qwen38_gdn_parent",
    "register",
    "validate_qwen38_gdn_config",
]
