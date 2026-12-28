# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Restore shared Causal-WY / CPR prefix pages through Qwen3.8's native V2 owner."""
from __future__ import annotations

import types
import torch

from invariant_kernel.kernels.qwen38.spec import QWEN4_FAMILY_TEXT_MODEL_TYPES

from ..gdn_v2_common import (
    GDN_CHUNK_SIZE,
    align_mamba_block_size_up,
    bind_gdn_layer_kv_cache,
    clear_v2_gdn_host_step,
    gdn_mamba_block_col,
    gdn_mamba_state_dtypes,
    get_gdn_mamba_state_spec_pair,
    is_causal_wy_compact_mamba_state,
    lookup_gdn_group_plan,
    target_materialized_columns,
    v2_prefill_indices,
)

_INSTALLED = False
# Host metadata for the current non-chunked materialized prefill, indexed by native prefix.
_PLE_PLANS = {}
# Host/device prefill boundary publish plan for chunked-prefill align mode, indexed by group id.
_CHUNKED_PREFILL_PAGES: dict[int, object] = {}
# True only during dummy warmup / CUDA Graph capture passes (where preprocess_state does not run).
_DUMMY_CAPTURE_STEP = False


def set_dummy_capture_step(enabled: bool) -> None:
    global _DUMMY_CAPTURE_STEP
    _DUMMY_CAPTURE_STEP = bool(enabled)


def is_dummy_capture_step() -> bool:
    return _DUMMY_CAPTURE_STEP


def clear_step_plans() -> None:
    """Clear per-step prefix-cache publication plans (used before dummy capture/profile passes)."""
    _CHUNKED_PREFILL_PAGES.clear()
    _PLE_PLANS.clear()
    clear_v2_gdn_host_step()
    try:
        from ..qwen3_5 import gdn_runtime as shared
    except ImportError:
        return
    mat_pages = getattr(shared, "_DRIVER_MATERIALIZED_PAGES", None)
    if mat_pages:
        mat_pages.clear()


def chunked_prefix_page_plan(layer_prefix: str):
    """Return this layer's chunked-prefill boundary page plan, if active."""
    if not _CHUNKED_PREFILL_PAGES:
        return None
    from ..qwen3_5 import gdn_runtime as shared

    return lookup_gdn_group_plan(
        _CHUNKED_PREFILL_PAGES,
        shared._GDN_GROUP_BY_PREFIX,
        layer_prefix,
        error_context="Q38 chunked prefix page plan",
    )


def _bind_layer_kv_cache(module, state) -> None:
    """Bind 2-payload SM100 Causal-WY ``(conv, entry)`` or 3-payload CPR ``(conv, running, entry)``."""
    bind_gdn_layer_kv_cache(
        module,
        state,
        owner="Q38 native prefix cache",
        cache_attr="_q38_bound_kv_key",
    )


def install_qwen38_prefix_cache():
    global _INSTALLED
    if _INSTALLED:
        return
    from ..qwen3_5 import prefix_cache as shared
    original_predicate = shared._is_qwen35_candidate

    def _is_qwen35_or_qwen38_candidate(cfg):
        text = getattr(cfg.model_config, "hf_text_config", None)
        return (
            getattr(text, "model_type", None) in QWEN4_FAMILY_TEXT_MODEL_TYPES
            or original_predicate(cfg)
        )

    shared._is_qwen35_candidate = _is_qwen35_or_qwen38_candidate
    shared.install_qwen35_materialized_prefix_cache()

    # In spawned EngineCore / Worker subprocesses (vLLM 0.32 spawn default),
    # VllmConfig is unpickled without re-running MambaModelConfig.verify_and_update_config,
    # leaving shared._MATERIALIZED_PREFILL_ENABLED=False. Resolve from the
    # immutable vllm_config before hybrid block alignment and Mamba memory
    # accounting, and align Qwen3.8 attention blocks to a multiple of 64 so both
    # chunked-prefill align boundaries and non-chunked materialized boundaries
    # stay exact C=64 multiples.
    try:
        from vllm.platforms.interface import Platform
        from vllm.v1.kv_cache_interface import MambaSpec
    except ModuleNotFoundError:
        Platform = None
        MambaSpec = None
    if Platform is not None and hasattr(Platform, "_align_hybrid_block_size"):
        prev_align = Platform._align_hybrid_block_size.__func__

        def _qwen38_align_hybrid_block_size(cls, vllm_config, backend_cls) -> None:
            text = getattr(vllm_config.model_config, "hf_text_config", None)
            is_q38 = getattr(text, "model_type", None) in QWEN4_FAMILY_TEXT_MODEL_TYPES
            is_q38_mat = bool(
                is_q38 and shared._materialized_prefill_requested(vllm_config)
            )
            if is_q38_mat:
                shared.set_materialized_prefill(True)
            if is_q38 and vllm_config.cache_config.enable_prefix_caching:
                cache = vllm_config.cache_config
                cache.block_size = align_mamba_block_size_up(cache.block_size)
            prev_align(cls, vllm_config, backend_cls)
            cache_mode = getattr(
                vllm_config.cache_config,
                "mamba_cache_mode",
                "align" if getattr(vllm_config.cache_config, "enable_prefix_caching", False) else "none",
            )
            if is_q38 and cache_mode == "align":
                if is_q38_mat:
                    vllm_config.cache_config.mamba_block_size = GDN_CHUNK_SIZE
                else:
                    mbs = vllm_config.cache_config.mamba_block_size
                    if mbs is None or mbs % GDN_CHUNK_SIZE:
                        raise RuntimeError(
                            "Qwen3.8 chunked-prefill Mamba block size must be a multiple of 64; "
                            f"got {mbs!r}"
                        )

        Platform._align_hybrid_block_size = classmethod(_qwen38_align_hybrid_block_size)
    if MambaSpec is not None and hasattr(MambaSpec, "max_memory_usage_bytes"):
        prev_max_mem = MambaSpec.max_memory_usage_bytes

        def _qwen38_max_memory_usage_bytes(self, vllm_config) -> int:
            if shared._materialized_prefill_requested(vllm_config):
                shared.set_materialized_prefill(True)
            return prev_max_mem(self, vllm_config)

        MambaSpec.max_memory_usage_bytes = _qwen38_max_memory_usage_bytes
    from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpForCausalLM
    cls = Qwen4ExpForCausalLM
    for name in ('get_gdn_mamba_state_shape_from_config',
                 'get_gdn_mamba_state_dtype_from_config', 'get_mamba_state_copy_func'):
        original = getattr(cls, name).__func__
        def extended(owner, *args, _original=original, **kwargs):
            pair = _original(owner, *args, **kwargs)
            return get_gdn_mamba_state_spec_pair(pair[0], pair[1])
        setattr(cls, name, classmethod(extended))
    from vllm.models.qwen4_exp.nvidia.ple_layer import Qwen4ExpPLELayer
    from invariant_kernel.kernels.qwen38.ple_prefix import (
        ple_prefix_needs_previous,
        qwen38_ple_write_prefix_conv_state,
    )
    def _capture_ple_previous(plan, conv_state_len, conv_state, state_indices_p):
        if plan is None or not conv_state_len:
            return None
        _, starts, ends, _ = plan
        if ple_prefix_needs_previous(starts, ends, conv_state_len):
            return conv_state[state_indices_p.long()].clone()
        return None

    def _publish_ple_prefix_conv(plan, conv_state_len, x_p, conv_state, previous):
        if plan is not None and conv_state_len:
            pages, starts, ends, offsets = plan
            qwen38_ple_write_prefix_conv_state(
                x_p,
                conv_state,
                pages,
                starts,
                ends,
                offsets,
                conv_state_len,
                previous=previous,
            )

    if hasattr(Qwen4ExpPLELayer, "_short_conv_dilated_prefill_batched"):
        original_prefill = Qwen4ExpPLELayer._short_conv_dilated_prefill_batched

        def prefill(self, x_p, metadata, conv_state, conv_weights, state_indices_tensor_p,
                    num_prefills, num_decode_tokens, num_prefill_tokens):
            plan = _PLE_PLANS.get(self.prefix)
            previous = _capture_ple_previous(
                plan, self.conv_state_len, conv_state, state_indices_tensor_p[:num_prefills]
            )
            out = original_prefill(self, x_p, metadata, conv_state, conv_weights,
                                   state_indices_tensor_p, num_prefills,
                                   num_decode_tokens, num_prefill_tokens)
            _publish_ple_prefix_conv(plan, self.conv_state_len, x_p, conv_state, previous)
            return out

        Qwen4ExpPLELayer._short_conv_dilated_prefill_batched = prefill
    elif hasattr(Qwen4ExpPLELayer, "_short_conv_dilated_dispatch"):
        original_dispatch = Qwen4ExpPLELayer._short_conv_dilated_dispatch

        def dispatch(
            self,
            inputs,
            residual,
            outer_residual,
            metadata,
            conv_state,
            conv_weights,
        ):
            plan = _PLE_PLANS.get(self.prefix)
            num_prefills = int(metadata.num_prefills)
            previous = None
            if plan is not None and self.conv_state_len and num_prefills > 0:
                if metadata.spec_sequence_masks is not None:
                    raise RuntimeError(
                        "Qwen3.8 PLE prefix cache requires non-speculative dispatch"
                    )
                num_decodes = int(metadata.num_decodes)
                state_indices = metadata.state_indices_tensor
                if state_indices is None:
                    raise RuntimeError(
                        "Qwen3.8 PLE prefix cache requires state_indices_tensor"
                    )
                state_indices_p = state_indices[num_decodes : num_decodes + num_prefills]
                previous = _capture_ple_previous(
                    plan, self.conv_state_len, conv_state, state_indices_p
                )
            out = original_dispatch(
                self,
                inputs,
                residual,
                outer_residual,
                metadata,
                conv_state,
                conv_weights,
            )
            if plan is not None and self.conv_state_len and num_prefills > 0:
                num_decode_tokens = int(metadata.num_decode_tokens)
                num_prefill_tokens = int(metadata.num_prefill_tokens)
                x_p = inputs[num_decode_tokens : num_decode_tokens + num_prefill_tokens]
                _publish_ple_prefix_conv(plan, self.conv_state_len, x_p, conv_state, previous)
            return out

        Qwen4ExpPLELayer._short_conv_dilated_dispatch = dispatch
    else:
        raise RuntimeError(
            "Qwen3.8 prefix cache requires Qwen4ExpPLELayer._short_conv_dilated_prefill_batched "
            "or _short_conv_dilated_dispatch"
        )
    _INSTALLED = True


def bind_gdn_instance(module):
    """Configure Qwen3.8 GDN state payloads: 2-payload on SM100 Causal-WY, 3-payload on non-SM100 CPR."""
    # The native metadata-free warmup autotunes chunk_gated_delta_rule, which
    # our invariant core never executes. Causal-WY / CPR kernels warm up via
    # the actual candidate prefill/graph route.
    module._prefill_kernels_warmed_up = True
    # Invariant Causal-WY / CPR GDN writes scheduler-endpoint pages, not vLLM>=0.35
    # internal prefill checkpoints; returning None keeps MambaManager on endpoint caching.
    module._checkpoint_alignment = None
    module.get_cache_checkpoint_alignment = types.MethodType(lambda self: None, module)
    if is_causal_wy_compact_mamba_state():
        return
    shape, dtype = module.get_state_shape, module.get_state_dtype
    module.get_state_shape = types.MethodType(
        lambda self: get_gdn_mamba_state_spec_pair(*shape(), compact=False), module
    )
    module.get_state_dtype = types.MethodType(
        lambda self: gdn_mamba_state_dtypes(dtype()[0], compact=False), module
    )


def _cached_mamba_groups(owner, config, states, is_materialized: bool):
    """Cache immutable Mamba KV-cache group metadata + per-group GDN layer pairs."""
    cache_key = (id(config), len(states), is_materialized)
    cached = getattr(owner, "_qwen38_mamba_group_cache", None)
    if cached is not None and cached[0] == cache_key:
        return cached[1]
    import vllm.v1.kv_cache_interface as _kvi
    from vllm.v1.kv_cache_interface import MambaSpec

    uniform_cls = getattr(_kvi, "UniformTypeKVCacheSpecs", None)
    gdn_prefixes = set(owner._qwen38_gdn_prefixes)
    mod_state_pairs = list(zip(owner._qwen38_gdn_modules, states, strict=True)) if states else []
    groups_info = []
    for gi, group in enumerate(config.kv_cache_groups):
        spec = getattr(group, "kv_cache_spec", None)
        if spec is None:
            specs = getattr(group, "kv_cache_specs", None)
            spec = next(iter(specs.values()), None) if specs else None
        if uniform_cls is not None and isinstance(spec, uniform_cls):
            spec = spec.first_spec
        if not isinstance(spec, MambaSpec):
            continue
        bs = int(spec.block_size)
        if bs % GDN_CHUNK_SIZE:
            raise RuntimeError("Q38 cache boundaries must preserve C64 entries")
        hash_bs = int(getattr(owner.cache_config, "prefix_match_unit", None) or bs)
        if hash_bs % GDN_CHUNK_SIZE:
            raise RuntimeError("Q38 prefix hash unit must preserve C64 entries")
        publish_stride = GDN_CHUNK_SIZE if is_materialized else hash_bs
        layer_set = set(group.layer_names)
        gdn_names = [p for p in group.layer_names if p in gdn_prefixes]
        ple_names = [p for p in group.layer_names if p not in gdn_prefixes]
        group_pairs = [(m, s) for m, s in mod_state_pairs if m.prefix in layer_set]
        groups_info.append((gi, bs, hash_bs, publish_stride, gdn_names, ple_names, group_pairs))
    owner._qwen38_mamba_group_cache = (cache_key, groups_info)
    return groups_info


def prepare_prefix_pages(
    owner,
    batch,
    tables,
    config,
    states,
    *,
    publish=False,
    _slots: list[int] | None = None,
    _positions: list[int] | None = None,
) -> bool:
    """Prepare V2 prefix adoption, prefill publish targets, and decode boundary publication.

    Returns ``True`` iff any prefix-cache hit rows were adopted on this call.
    """
    if not owner.cache_config.enable_prefix_caching:
        return False
    if publish and not states:
        return False
    from ..qwen3_5 import gdn_runtime as shared
    from ..qwen3_5 import prefix_cache as shared_pc

    n = batch.num_reqs
    slots = _slots if _slots is not None else [int(i) + 1 for i in batch.idx_mapping_np[:n]]
    positions = _positions if _positions is not None else [int(i) for i in batch.num_computed_tokens_np[:n]]
    is_materialized = bool(shared_pc.materialized_prefill_enabled())
    groups_info = _cached_mamba_groups(owner, config, states, is_materialized)
    if not groups_info:
        return False

    if publish:
        # On 831/832 steady-state decode steps no request sits on a Mamba block boundary.
        min_stride = min(g[3] for g in groups_info)
        if not any(p > 0 and (p % min_stride == 0) for p in positions):
            return False
        prefills: list[int] = []
    else:
        scheduled = batch.num_scheduled_tokens
        # Match GDNAttentionMetadataBuilder's contiguous-suffix decode/prefill split.
        prefills = v2_prefill_indices(scheduled, positions, n)
        if shared._DRIVER_MATERIALIZED_PAGES:
            shared._DRIVER_MATERIALIZED_PAGES.clear()
        if _CHUNKED_PREFILL_PAGES:
            _CHUNKED_PREFILL_PAGES.clear()
        if _PLE_PLANS:
            _PLE_PLANS.clear()
        # Steady-state pure decode fast path: zero prefills and all resumed slots already mapped.
        if not prefills and states:
            l0_map = states[0]._slot2row
            if not any(positions[i] > 0 and slots[i] not in l0_map for i in range(n)):
                return False

    publications = []
    adopted_any = False
    for gi, bs, hash_bs, publish_stride, gdn_names, ple_names, group_pairs in groups_info:
        if prefills and not publish:
            ends = [positions[i] + int(scheduled[i]) for i in prefills]
            if is_materialized:
                col_pairs = [target_materialized_columns(end, bs) for end in ends]
                cache_cols = [pair[0] for pair in col_pairs]
                current_cols = [pair[1] for pair in col_pairs]
                rows = torch.tensor(prefills, device=owner.device)
                current = tables[gi][rows, torch.tensor(current_cols, device=owner.device)].int()
                cache = tables[gi][
                    rows, torch.tensor([max(c, 0) for c in cache_cols], device=owner.device)
                ].int()
                cache = torch.where(torch.tensor(cache_cols, device=owner.device) >= 0, cache, -1)
                for prefix in gdn_names:
                    shared._GDN_GROUP_BY_PREFIX[prefix] = gi
                    shared._DRIVER_MATERIALIZED_PAGES[gi] = (cache, current)
                if ple_names:
                    offsets = [
                        int(batch.query_start_loc_np[i] - batch.query_start_loc_np[prefills[0]])
                        for i in prefills
                    ]
                    starts = [positions[i] for i in prefills]
                    for prefix in ple_names:
                        _PLE_PLANS[prefix] = (cache, starts, ends, offsets)
            else:
                if gdn_names:
                    for prefix in gdn_names:
                        shared._GDN_GROUP_BY_PREFIX[prefix] = gi
                    boundary_flags = tuple(
                        end > positions[i] and end % hash_bs == 0
                        for i, end in zip(prefills, ends, strict=True)
                    )
                    if any(boundary_flags):
                        cols = [gdn_mamba_block_col(end, bs) for end in ends]
                        rows = torch.tensor(prefills, device=owner.device)
                        target_pages = tables[gi][rows, torch.tensor(cols, device=owner.device)].int()
                        if not all(boundary_flags):
                            mask = torch.tensor(boundary_flags, device=owner.device, dtype=torch.bool)
                            target_pages = torch.where(mask, target_pages, -1)
                        _CHUNKED_PREFILL_PAGES[gi] = (target_pages, boundary_flags)
                    else:
                        _CHUNKED_PREFILL_PAGES[gi] = (None, boundary_flags)
        # Page ownership is shared by the layers in this group. Read each
        # selected page vector once per step, without retaining stale tables
        # across allocation, COW, or a later batch.
        page_vectors = {}
        for module, state in group_pairs:
            if publish:
                published_pos = getattr(state, "_published_pos", {})
                selected = [
                    i
                    for i in range(n)
                    if positions[i] > 0
                    and positions[i] % publish_stride == 0
                    and (row := state._slot2row.get(slots[i])) is not None
                    and published_pos.get(row, 0) < positions[i]
                ]
            else:
                # A cache hit leaving one prompt token is classified as decode
                # by V2. Ownership is new-slot + cached position, not the
                # attention builder's prefill/decode execution classification.
                selected = [i for i in range(n) if positions[i] > 0 and slots[i] not in state._slot2row]
            if not selected and (publish or not prefills):
                continue
            _bind_layer_kv_cache(module, state)
            if not selected:
                continue
            key = tuple(selected)
            if key not in page_vectors:
                columns = [gdn_mamba_block_col(positions[i], bs) for i in selected]
                page_vectors[key] = tables[gi][
                    torch.tensor(selected, device=owner.device),
                    torch.tensor(columns, device=owner.device),
                ].cpu().tolist()
            page_ids = page_vectors[key]
            selected_slots = [slots[i] for i in selected]
            selected_positions = [positions[i] for i in selected]
            if publish:
                publications.append((state, selected_slots, page_ids, selected_positions))
            else:
                state.adopt_native_prefix_cache(selected_slots, page_ids, selected_positions)
                adopted_any = True
    if publications:
        _publish_pages_batched(owner, publications)
    return adopted_any


def _publish_pages_batched(owner, publications):
    """Preserve native-page predicates while publishing 2-payload Causal-WY or 3-payload CPR pages."""
    from invariant_kernel.kernels.gdn.chunk_synced_state import (
        NATIVE_PREFIX_CACHE_STATS,
        _dev_idx,
    )
    from invariant_kernel.kernels.gdn.prefix_copy import PrivatePrefixCopies

    states, source_rows, target_pages, row_pos_marks = [], [], [], []
    published = 0
    has_running_payload = all(state._prefix_cache_running is not None for state, *_ in publications)
    for state, slots, pages, positions in publications:
        if not state._native_prefix_cache or not state._prefix_pages_bound():
            raise RuntimeError("Q38 native prefix pages are not bound")
        destinations = {}
        for slot, page, pos in zip(slots, pages, positions, strict=True):
            row = state._slot2row.get(int(slot))
            if row is None:
                raise RuntimeError(f"Q38 cannot publish unmapped slot {slot}")
            if pos <= 0 or pos % state.chunk_size or state._entry_pos.get(row) != int(pos):
                raise RuntimeError(f"Q38 row {row} is not resynced at boundary {pos}")
            if not 0 <= page < state._prefix_cache_entry.shape[0]:
                raise RuntimeError("Q38 prefix target page is out of range")
            if page in destinations and destinations[page][1] != pos:
                raise RuntimeError("Q38 shared prefix page has conflicting positions")
            # Native shared-prefix pages identify identical histories. Write
            # once per page, avoiding concurrent identical stores by replicas.
            destinations[page] = (row, pos)
        states.append(state)
        target_pages.append(list(destinations))
        source_rows.append([row for row, _pos in destinations.values()])
        row_pos_marks.append(list(destinations.values()))
        published += len(slots)

    if has_running_payload:
        plan = getattr(owner, "_qwen38_prefix_copy_plan", None)
        if plan is None or not plan.matches(states):
            plan = owner._qwen38_prefix_copy_plan = PrivatePrefixCopies(states)
        count = max(map(len, source_rows))
        rows = torch.tensor(
            [r + [-1] * (count - len(r)) for r in source_rows],
            device=plan.device,
            dtype=torch.int64,
        )
        pages = torch.tensor(
            [r + [-1] * (count - len(r)) for r in target_pages],
            device=plan.device,
            dtype=torch.int64,
        )
        plan.publish(rows, pages)
    else:
        for state, s_rows, t_pages in zip(states, source_rows, target_pages, strict=True):
            if not s_rows:
                continue
            dev = state.entry_state.device
            rows_t = _dev_idx(s_rows, torch.long, dev)
            pages_t = _dev_idx(t_pages, torch.long, dev)
            state._prefix_cache_entry[pages_t] = state.entry_state[rows_t]
            state._prefix_cache_conv[pages_t] = state.conv_state[rows_t].to(
                state._prefix_cache_conv.dtype
            )
    for state, marks in zip(states, row_pos_marks, strict=True):
        published_pos = state.__dict__.setdefault("_published_pos", {})
        for row, pos in marks:
            published_pos[row] = max(published_pos.get(row, 0), int(pos))
    NATIVE_PREFIX_CACHE_STATS["decode_boundary_published_rows"] += published
