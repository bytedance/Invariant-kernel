# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared vLLM Model Runner V2 GDN runtime dispatch helpers for Qwen3.5 and Qwen3.8.

Legacy Model Runner V1 lazy-driver hooks (``VLLM_USE_V2_MODEL_RUNNER=0``) are retired.
Qwen3.5 binds native Mamba pages through :mod:`native_gdn` and Qwen3.8 binds its
private Causal-WY / CPR pool through :mod:`invariant_kernel.integrations.vllm.qwen3_8`.
Both consumers share the V2 host-metadata handoff, canonical-group metadata lookup,
and batch-invariance veto lift maintained here.
"""

from __future__ import annotations

import logging
import os

import torch

from ..gdn_v2_common import (
    assert_v2_model_runner,
    clear_v2_gdn_host_step,
    get_v2_gdn_host_step,
    lift_gdn_batch_invariance_veto,
    lookup_gdn_group_plan,
    pin_gdn_v2_kernels,
    register_v2_gdn_wake_reset,
)

logger = logging.getLogger(__name__)

_patched = False

# Multi-group metadata canonicalization and raw group lookup shared by Qwen3.8 V2 prefix caching.
_GDN_CANON_PREFIX: list[str] = []
_GDN_GROUP_BY_PREFIX: dict[str, int] = {}
_DRIVER_MATERIALIZED_PAGES: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}


def gdn_alias_active() -> bool:
    """True iff GDN metadata fetches canonicalize to the first GDN layer's metadata object."""
    return True


def _materialized_prefix_page_plan(layer_prefix: str):
    """Return this layer's current prefill page plan, if materialized prefill is active."""
    return lookup_gdn_group_plan(
        _DRIVER_MATERIALIZED_PAGES,
        _GDN_GROUP_BY_PREFIX,
        layer_prefix,
        error_context="[qwen35-gdn] materialized prefix page plan",
    )


def materialized_prefix_page_plan(layer_prefix: str):
    """Public accessor for this layer's current prefill page plan."""
    return _materialized_prefix_page_plan(layer_prefix)


def _step_cpu(md, n_dec: int, n_pre: int) -> dict:
    """Return once-per-step host prefill metadata + cross-layer ``step_shared`` cache.

    In V2 Model Runner execution, ``Qwen38InvariantModelState.preprocess_state`` arms
    ``gdn_v2_common``'s host prefill step from CPU NumPy arrays (zero GPU syncs). Layer 0
    latches that step onto ``ForwardContext._isoexec_gdn_step_cpu`` and clears the global
    handoff slot immediately so all remaining layers reuse the exact host metadata and
    ``step_shared`` tensor cache for the duration of the forward context.
    """
    from vllm.forward_context import get_forward_context

    ctx = get_forward_context()
    key = (n_dec, n_pre, md.num_actual_tokens)
    step = getattr(ctx, "_isoexec_gdn_step_cpu", None)
    if step is not None and step.get("key") == key:
        if step.get("md") is not md:
            raise RuntimeError(
                "[qwen35-gdn] two GDN layers received DIFFERENT metadata objects in one forward: "
                "vLLM has split the mamba layers across multiple KV-cache groups (each with its "
                "own block table / state-slot ids) and no canonical-group metadata alias is "
                "active."
            )
        return step

    step = {"key": key, "md": md}
    fed = get_v2_gdn_host_step()
    use_fed = fed is not None and fed.get("key") == key
    if n_dec:
        step["dec_slots"] = (
            fed["dec_slots"]
            if use_fed
            else md.non_spec_state_indices_tensor[:n_dec].tolist()  # host-sync-ok: non-driver-fed step fallback reads metadata indices once per step
        )
    if n_pre:
        hi = md.prefill_has_initial_state
        step["pre_has_init"] = (
            fed["pre_has_init"]
            if use_fed
            else (
                None
                if hi is None
                else [bool(v) for v in hi.tolist()]  # host-sync-ok: non-driver-fed step fallback reads initial-state mask once per step
            )
        )
        if step["pre_has_init"] is not None and any(step["pre_has_init"]):
            from invariant_kernel.kernels.gdn.ops import (
                gdn_native_prefix_cache_enabled,
            )

            if not gdn_native_prefix_cache_enabled():
                raise RuntimeError(
                    "[qwen35-gdn] a prefill carries an initial state (prefix caching or chunked "
                    "prefill is on). ssm_state is a chunk-boundary state under this patch and cannot "
                    "be resumed."
                )
        pre_slots = (
            fed["pre_slots"]
            if use_fed
            else md.prefill_state_indices.tolist()  # host-sync-ok: non-driver-fed step fallback reads prefill slots once per step
        )
        if n_dec and set(pre_slots) & set(step["dec_slots"]):
            raise RuntimeError("[qwen35-gdn] a slot is being prefilled and decoded in one batch")
        step["pre_slots"] = pre_slots
        step["qsl"] = (
            fed["qsl"]
            if use_fed
            else md.prefill_query_start_loc.tolist()  # host-sync-ok: non-driver-fed step fallback reads prefill query start locs once per step
        )
        conv_md = fed.get("conv_metadata") if use_fed else None
        if conv_md is None:
            from invariant_kernel.kernels.gdn.packed_meta_cache import (
                causal_conv1d_metadata,
            )

            conv_md = causal_conv1d_metadata(
                md.prefill_query_start_loc,
                cu_host=step["qsl"] if use_fed else None,
                include_launch_args=False,
            )
        step["conv_metadata"] = conv_md
        step["step_shared"] = (
            fed["step_shared"]
            if (use_fed and isinstance(fed.get("step_shared"), dict))
            else {}
        )
    try:
        ctx._isoexec_gdn_step_cpu = step
    except Exception:
        pass  # uncacheable context: leave fed handoff intact until next step clears it
    else:
        if use_fed:
            clear_v2_gdn_host_step()
    return step


@torch.no_grad()
def recurrent_core(
    rg,
    md,
    mixed_qkv,
    a,
    b,
    cache_md=None,
    materialized_cache_state_indices=None,
    *,
    output=None,
    step_shared: dict | None = None,
):
    """Run one GDN layer's core for a vLLM V2 batch.

    Pure-decode steps touch no host data and capture into CUDA Graphs directly.
    Prefill and mixed steps consult ``_step_cpu`` once per step and share device
    index/chunk metadata across all GDN layers via ``step_shared``.
    """
    if md.spec_sequence_masks is not None:
        raise RuntimeError(
            "[qwen35-gdn] speculative decoding advances ssm_state several tokens at a time with the "
            "spec kernels. Disable spec decode for bitwise IsoExec."
        )

    n_dec, n_pre = md.num_decodes, md.num_prefills
    if n_dec == 0 and n_pre == 0:
        return None
    if md.num_decode_tokens != n_dec:
        raise RuntimeError(
            f"[qwen35-gdn] expected 1 token per decode, got {md.num_decode_tokens} for {n_dec}"
        )

    T = md.num_actual_tokens
    x, a, b = mixed_qkv[:T], a[:T], b[:T]

    if n_pre == 0:
        kwargs = {} if output is None else {"output": output}
        return rg.decode(md.non_spec_state_indices_tensor[:n_dec], x, a, b, **kwargs)

    if output is not None:
        raise ValueError("GDN caller output is supported only for pure decode")

    out = torch.empty(T, rg.num_v_heads, rg.head_v_dim, dtype=x.dtype, device=x.device)

    if n_dec:
        out[:n_dec] = rg.decode(
            md.non_spec_state_indices_tensor[:n_dec], x[:n_dec], a[:n_dec], b[:n_dec]
        )
    if n_pre:
        step = _step_cpu(md, n_dec, n_pre)
        prefill_kwargs = {}
        if materialized_cache_state_indices is not None:
            prefill_kwargs["materialized_cache_state_indices"] = (
                materialized_cache_state_indices
            )
        shared_dict = step_shared if step_shared is not None else step.get("step_shared")
        if shared_dict is not None:
            from invariant_kernel.kernels.gdn.chunk_synced_state import ChunkSyncedGDN

            if isinstance(rg, ChunkSyncedGDN):
                prefill_kwargs["step_shared"] = shared_dict
        out[n_dec:] = rg.prefill(
            md.prefill_state_indices,
            step["pre_slots"],
            x[n_dec:],
            a[n_dec:],
            b[n_dec:],
            step["qsl"],
            has_initial_state=step["pre_has_init"],
            conv_metadata=step.get("conv_metadata"),
            prefill_query_start_loc=md.prefill_query_start_loc,
            cache_state_indices=(
                None if cache_md is None else cache_md.prefill_state_indices
            ),
            **prefill_kwargs,
        )
    return out


def gdn_layer_core(
    state,
    md,
    mixed_qkv,
    a,
    b,
    cache_md=None,
    materialized_cache_state_indices=None,
    *,
    output=None,
    step_shared: dict | None = None,
):
    """Dispatch one GDN layer's core through ``recurrent_core`` (handling ``defer_ab``)."""
    from invariant_kernel.kernels.gdn.fused_split import defer_ab
    from invariant_kernel.kernels.gdn.recurrent_state import RecurrentGDN

    if output is not None:
        from invariant_kernel.kernels.gdn.chunk_synced_state import ChunkSyncedGDN

        if not isinstance(state, ChunkSyncedGDN) or md.num_prefills:
            raise ValueError("GDN caller output requires the chunk-synced pure-decode route")

    if not isinstance(state, RecurrentGDN):
        raise TypeError(
            f"[qwen35-gdn] gdn_layer_core requires a RecurrentGDN/ChunkSyncedGDN state, "
            f"got {type(state).__name__}"
        )

    if not defer_ab(state):
        a, b = a.contiguous(), b.contiguous()
    return recurrent_core(
        state,
        md,
        mixed_qkv,
        a,
        b,
        cache_md=cache_md,
        materialized_cache_state_indices=materialized_cache_state_indices,
        output=output,
        step_shared=step_shared,
    )


def gdn_metadata(prefix: str, *, canonical: bool = True):
    """Return this layer's ``GDNAttentionMetadata``, or ``None`` during profiling runs.

    Every GDN layer resolves to the first GDN layer's metadata object when canonical
    aliasing is active so the private Qwen3.8 stack shares one request-slot space across
    all layers, including CUDA Graph capture and replay.
    """
    from vllm.forward_context import get_forward_context
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

    if not _GDN_CANON_PREFIX:
        _GDN_CANON_PREFIX.append(prefix)
    md = get_forward_context().attn_metadata
    if md is None:
        return None
    assert isinstance(md, dict)
    md = (
        md[_GDN_CANON_PREFIX[0]]
        if canonical and gdn_alias_active()
        else md[prefix]
    )
    assert isinstance(md, GDNAttentionMetadata)
    return md


def install_gdn_engine_patch(*, force: bool = False) -> bool:
    """Install shared V2 GDN kernel pins, ``max_num_seqs`` capture, and veto lift. Idempotent."""
    global _patched

    assert_v2_model_runner(owner="Qwen3.5/Qwen3.8 GDN")
    if _patched:
        return True
    if not (force or os.environ.get("VLLM_BATCH_INVARIANT") == "1"):
        return False

    from vllm.model_executor.layers.mamba.gdn.qwen_gdn_linear_attn import (
        QwenGatedDeltaNetAttention,
    )

    pin_gdn_v2_kernels()
    register_v2_gdn_wake_reset()

    _orig_init = QwenGatedDeltaNetAttention.__init__

    def _init(
        self,
        config,
        vllm_config,
        *args,
        **kwargs,
    ):
        assert_v2_model_runner(vllm_config, owner="Qwen3.5/Qwen3.8 GDN")
        # vllm>=0.35 overlap_ba_proj=True spawns an aux CUDA stream ("for callers outside
        # torch.compile"), making Inductor artifacts unserializable under VLLM_COMPILE mode=3.
        if "overlap_ba_proj" in kwargs:
            kwargs["overlap_ba_proj"] = False
        if len(args) >= 4:
            args = (*args[:3], False, *args[4:])
        _orig_init(
            self,
            config,
            vllm_config,
            *args,
            **kwargs,
        )
        if getattr(self, "_ba_stream", None) is not None:
            self._ba_stream = None
        self._isoexec_max_num_seqs = vllm_config.scheduler_config.max_num_seqs

    QwenGatedDeltaNetAttention.__init__ = _init

    lift_gdn_batch_invariance_veto()
    if hasattr(QwenGatedDeltaNetAttention, "enable_packed_recurrent_decode"):
        QwenGatedDeltaNetAttention.enable_packed_recurrent_decode = False
    _patched = True
    logger.info(
        "[qwen35-gdn] V2 engine patch installed (Causal-WY / chunk-synced runtime, V1 retired)"
    )
    return True
