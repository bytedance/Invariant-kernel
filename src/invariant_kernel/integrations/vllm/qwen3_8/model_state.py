# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 Model Runner V2 ownership for invariant GDN state.

Qwen4Exp has two independent Mamba state families: the native PLE short
convolution and the 36 GDN layers.  The upstream model state correctly owns
the PLE inputs and native cache pages.  The invariant chunk-synced GDN parent,
however, owns a private recurrent/open-tail pool and must not use physical
Mamba page ids as request identity.

This adapter gives only GDN metadata a stable, request-state index
(``req_index + 1``).  PLE metadata and cache state stay entirely upstream.
The stable index is bounded by ``max_num_seqs``, remains unchanged across
batch reorder and CUDA Graph replay, and is explicitly released when Model
Runner V2 releases the request state.

Prefix caching and SM100 Causal-WY chunked prefill are supported through
:mod:`prefix_cache`; speculative decoding remains rejected by :mod:`gdn`.
"""

from __future__ import annotations

from typing import Any

import torch

from invariant_kernel.kernels.qwen38.spec import resolve_qwen4_spec

from ..gdn_v2_common import (
    build_v2_gdn_prefill_host_step,
    clear_v2_gdn_host_step,
    gdn_mamba_block_col,
    runtime_sleep_pool_context,
    set_v2_gdn_host_step,
)

_NULL_STATE_INDEX = -1
_EXPECTED_GDN_LAYERS = 36


def _resolve_expected_gdn_layers(model: Any, vllm_cfg: Any = None) -> int:
    """Resolve the expected GDN layer count for Qwen4-family checkpoints (36, 30, or 3 tiny)."""
    cfg = getattr(model, "config", None)
    if cfg is None and vllm_cfg is not None:
        cfg = getattr(getattr(vllm_cfg, "model_config", None), "hf_config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is not None:
        gdn_count = sum(1 for kind in layer_types if kind == "linear_attention")
        if gdn_count > 0:
            return gdn_count
    if cfg is not None:
        try:
            return resolve_qwen4_spec(cfg).num_gdn_layers
        except ValueError:
            pass
    return _EXPECTED_GDN_LAYERS


def _validate_one_gdn_metadata(
    metadata: Any,
    num_real: int,
    *,
    allow_decode_padding: bool = False,
) -> tuple[torch.Tensor | None, int, int, int]:
    """Validate one raw GDN metadata buffer without mutating it."""

    if metadata.spec_sequence_masks is not None:
        raise RuntimeError("Qwen3.8 invariant GDN model state is non-speculative")
    if metadata.spec_state_indices_tensor is not None:
        raise RuntimeError("Qwen3.8 invariant GDN received speculative state indices")

    num_decodes = int(metadata.num_decodes)
    num_prefills = int(metadata.num_prefills)
    num_live = num_decodes + num_prefills
    if num_real > num_live:
        raise RuntimeError(
            "Qwen3.8 GDN request batch has more rows than its metadata: "
            f"{num_real} > {num_live}"
        )
    graph_padded_decode = bool(
        allow_decode_padding and num_prefills == 0 and num_decodes >= num_real
    )
    if num_live > num_real and not graph_padded_decode:
        raise RuntimeError(
            "Qwen3.8 GDN metadata has more live rows than the request batch: "
            f"{num_live} > {num_real}"
        )

    state_indices = metadata.non_spec_state_indices_tensor
    if state_indices is None:
        if num_live:
            raise RuntimeError("Qwen3.8 GDN metadata omitted non-spec state indices")
        return None, num_decodes, num_prefills, num_live
    if state_indices.numel() < num_live:
        raise RuntimeError(
            "Qwen3.8 GDN state-index buffer is smaller than its live rows: "
            f"{state_indices.numel()} < {num_live}"
        )

    if num_prefills:
        prefill_indices = metadata.prefill_state_indices
        if prefill_indices is None or prefill_indices.numel() != num_prefills:
            size = None if prefill_indices is None else prefill_indices.numel()
            raise RuntimeError(
                "Qwen3.8 GDN prefill state-index shape changed: "
                f"{size} != {num_prefills}"
            )
    return state_indices, num_decodes, num_prefills, num_live


def _rewrite_one_gdn_metadata(
    metadata: Any,
    stable_slots: torch.Tensor,
    *,
    allow_decode_padding: bool = False,
) -> None:
    """Replace physical GDN page ids with stable request-owned indices.

    ``stable_slots`` is in the same decode-first real-request order used to
    build ``GDNAttentionMetadata``.  A FULL CUDA Graph decode may report its
    padded capture size in ``num_decodes`` while ``stable_slots`` contains only
    the real requests; the remaining state-index lanes stay on the null row.
    Mutation is in place so capture and replay keep the builder-owned tensor
    addresses.  The function is kept independent of vLLM imports for focused
    CPU contract tests.
    """

    num_real = int(stable_slots.numel())
    state_indices, num_decodes, num_prefills, num_live = (
        _validate_one_gdn_metadata(
            metadata,
            num_real,
            allow_decode_padding=allow_decode_padding,
        )
    )
    if state_indices is None:
        return

    # Preserve the captured buffer address.  Padding lanes map to the private
    # pool's null row and never acquire request state.
    state_indices.fill_(_NULL_STATE_INDEX)
    if num_real:
        state_indices[:num_real].copy_(
            stable_slots.to(dtype=state_indices.dtype),
            non_blocking=True,
        )

    if num_prefills:
        prefill_indices = metadata.prefill_state_indices
        assert prefill_indices is not None
        prefill_indices.copy_(
            stable_slots[num_decodes:num_live].to(dtype=prefill_indices.dtype),
            non_blocking=True,
        )


def build_qwen38_invariant_model_state_cls() -> type:
    """Build the Qwen4Exp Model Runner V2 state subclass lazily."""

    import sys
    from vllm.models.qwen4_exp.nvidia.model_state import Qwen4ExpModelState
    from vllm.config.compilation import CUDAGraphMode
    from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata
    _gdn_rt = sys.modules.get("invariant_kernel.integrations.vllm.qwen3_5.gdn_runtime")
    if _gdn_rt is None:
        from invariant_kernel.integrations.vllm.qwen3_5 import gdn_runtime as _gdn_rt
    from invariant_kernel.kernels.gdn.chunk_synced_state import layer_batched_resync
    from invariant_kernel.kernels.gdn.recurrent_state import flush_slot_maps
    from . import prefix_cache as _q38_pc

    class Qwen38InvariantModelState(Qwen4ExpModelState):
        """Keep PLE native while owning invariant GDN request state."""

        _batch_invariant_qwen38_gdn_model_state = True

        def __init__(self, *args: Any, **kwargs: Any) -> None:
            vllm_cfg = kwargs.get("vllm_config", args[0] if args else None)
            with runtime_sleep_pool_context(vllm_cfg):
                super().__init__(*args, **kwargs)
            self._qwen38_expected_gdn_layers = _resolve_expected_gdn_layers(
                self.model, vllm_cfg
            )
            self._qwen38_gdn_modules = tuple(
                module
                for module in self.model.modules()
                if type(module).__name__ == "QwenGatedDeltaNetAttention"
            )
            if len(self._qwen38_gdn_modules) != self._qwen38_expected_gdn_layers:
                raise RuntimeError(
                    "Qwen4 ModelState expected exactly "
                    f"{self._qwen38_expected_gdn_layers} GDN layers, found "
                    f"{len(self._qwen38_gdn_modules)}"
                )
            self._qwen38_gdn_prefixes = tuple(
                str(module.prefix) for module in self._qwen38_gdn_modules
            )
            if len(set(self._qwen38_gdn_prefixes)) != self._qwen38_expected_gdn_layers:
                raise RuntimeError("Qwen4 GDN layer prefixes are not unique")
            self._qwen38_gdn_states_cache: list[Any] | None = None
            self._qwen35_workspace: Any = None
            self._qwen35_runner: Any = None
            self._qwen38_batch_resync_copy = True
            self._qwen38_resync_copy_plan = None
            self._qwen38_slots_by_request: dict[str, int] = {}
            self._qwen38_request_by_slot: dict[int, str] = {}
            self._qwen38_metadata_rewrites = 0
            self._qwen38_preprocess_calls = 0
            self._qwen38_release_calls = 0
            self._qwen38_in_real_step = False
            self._qwen38_slots_dirty = True
            self._qwen38_driver_latched = False
            self._publish_route_state()

        def _publish_route_state(self) -> None:
            # ``LLM.apply_model`` receives the model, not its ModelState.  Keep
            # only scalar diagnostics on the model so the real worker can prove
            # this owner was selected and executed without retaining a cycle.
            # Write directly to ``__dict__`` to bypass slow ``nn.Module.__setattr__``.
            md = self.model.__dict__
            md["_batch_invariant_qwen38_gdn_model_state"] = True
            md["_batch_invariant_qwen38_gdn_native_pages"] = (
                self._qwen35_workspace is not None
            )
            md["_batch_invariant_qwen38_gdn_batch_resync_copy"] = self._qwen38_batch_resync_copy
            md["_batch_invariant_qwen38_gdn_metadata_rewrites"] = self._qwen38_metadata_rewrites
            md["_batch_invariant_qwen38_gdn_preprocess_calls"] = self._qwen38_preprocess_calls
            md["_batch_invariant_qwen38_gdn_release_calls"] = self._qwen38_release_calls

        def _gdn_states(self) -> list[Any]:
            if self._qwen38_gdn_states_cache is not None:
                return self._qwen38_gdn_states_cache
            states = [
                state
                for module in self._qwen38_gdn_modules
                if (state := getattr(module, "_isoexec_gdn", None)) is not None
            ]
            expected = self._qwen38_expected_gdn_layers
            if states and len(states) != expected:
                raise RuntimeError(
                    "Qwen4 GDN state initialization is partial: "
                    f"{len(states)} != {expected}"
                )
            if len(states) == expected:
                if len({id(state) for state in states}) != expected:
                    raise RuntimeError("Qwen4 GDN layers do not own distinct states")
                self._qwen38_gdn_states_cache = states
                self._qwen38_slots_dirty = True
                self._qwen38_driver_latched = False
            return states

        def add_request(self, req_index: int, new_req_data: Any) -> None:
            super().add_request(req_index, new_req_data)
            if self._qwen35_workspace is not None:
                # NativePagedGDN owns request tails in NativeGDNWorkspace.owner
                # while vLLM's MambaHybridModelState owns physical Mamba pages.
                return
            if getattr(self, "_align_mode", False):
                # Native V2 seeds this column using the attention block size.
                # QSA pages and C64 recurrent snapshots have different token
                # intervals; the subsequent native pre-copy uses MambaSpec.
                block_size = self.cache_config.mamba_block_size
                if block_size is None or block_size <= 0:
                    raise RuntimeError("Qwen3.8 prefix cache lacks its Mamba block size")
                self._mamba_state_idx_gpu[req_index].fill_(
                    gdn_mamba_block_col(new_req_data.num_computed_tokens, block_size)
                )
            request_id = str(new_req_data.req_id)
            slot = int(req_index) + 1
            if not 1 <= slot <= self.max_num_reqs:
                raise RuntimeError(
                    f"Qwen3.8 GDN request slot {slot} exceeds max_num_seqs "
                    f"{self.max_num_reqs}"
                )
            previous_request = self._qwen38_request_by_slot.get(slot)
            if previous_request is not None and previous_request != request_id:
                raise RuntimeError(
                    "Qwen3.8 GDN request-state slot was reused before release: "
                    f"slot {slot}, old={previous_request!r}, new={request_id!r}"
                )
            previous_slot = self._qwen38_slots_by_request.get(request_id)
            if previous_slot is not None and previous_slot != slot:
                raise RuntimeError(
                    "Qwen3.8 GDN request moved between state indices without release: "
                    f"{request_id!r}: {previous_slot} -> {slot}"
                )
            self._qwen38_slots_by_request[request_id] = slot
            self._qwen38_request_by_slot[slot] = request_id
            self._qwen38_slots_dirty = True
            # Release any leftover slot populated by dummy warmup/capture passes.
            for state in self._gdn_states():
                slot_map = getattr(state, "_slot2row", None)
                if slot_map is not None and slot in slot_map:
                    state.release_slot(slot)

        def remove_request(self, req_id: str) -> None:
            super().remove_request(req_id)
            if self._qwen35_workspace is not None:
                self._qwen35_workspace.release(str(req_id))
                self._qwen38_release_calls += 1
                self._publish_route_state()
                return
            request_id = str(req_id)
            slot = self._qwen38_slots_by_request.pop(request_id, None)
            if slot is None:
                return
            self._qwen38_request_by_slot.pop(slot, None)
            self._qwen38_slots_dirty = True
            states = self._gdn_states()
            for state in states:
                state.release_slot(slot)
            self._qwen38_release_calls += 1
            self._publish_route_state()

        @torch.inference_mode()
        def reset_gdn_state_on_wake(self) -> None:
            """Reset Qwen3.8 GDN request slots, layer states, and dirty flags on ``wake_up``."""
            self._qwen38_slots_by_request.clear()
            self._qwen38_request_by_slot.clear()
            self._qwen38_in_real_step = False
            self._qwen38_slots_dirty = True
            self._qwen38_driver_latched = False
            self._qwen38_resync_copy_plan = None
            _q38_pc.clear_step_plans()
            clear_v2_gdn_host_step()

            states = self._gdn_states()
            if states:
                from invariant_kernel.kernels.gdn import cs_sleep as _cs_sleep

                arena_asleep = bool(getattr(_cs_sleep, "_asleep", False))
                for state in states:
                    flat_arena = getattr(state, "_flat_arena", None)
                    if flat_arena is not None:
                        if not arena_asleep:
                            flat_arena.zero_()
                    else:
                        for attr in ("conv_state", "entry_state"):
                            t = getattr(state, attr, None)
                            if torch.is_tensor(t):
                                t.zero_()
                        ssm_t = getattr(state, "ssm_state", None)
                        entry_t = getattr(state, "entry_state", None)
                        if torch.is_tensor(ssm_t) and ssm_t is not entry_t:
                            ssm_t.zero_()
                        cwy_st = getattr(state, "_cwy_state", None)
                        if cwy_st is not None and torch.is_tensor(getattr(cwy_st, "H_pool", None)):
                            cwy_st.H_pool.zero_()
                    for attr in ("pos", "slot2row", "last_used", "_clock"):
                        t = getattr(state, attr, None)
                        if torch.is_tensor(t):
                            t.zero_()
                    for attr in (
                        "_slot2row",
                        "_row2slot",
                        "_slot_pending",
                        "_entry_pos",
                        "_row_pos",
                        "_published_pos",
                    ):
                        mapping = getattr(state, attr, None)
                        if hasattr(mapping, "clear"):
                            mapping.clear()
                    pos_t = getattr(state, "pos", None)
                    if torch.is_tensor(pos_t):
                        rows = int(pos_t.numel())
                        if hasattr(state, "_free"):
                            state._free = list(range(1, rows))
                        if hasattr(state, "_free_set"):
                            state._free_set = set(range(1, rows))
                        if hasattr(state, "_last_used_host"):
                            state._last_used_host[:] = [0] * rows
                            state._clock_host = 0
                            state._host_lru_valid = True
                    if hasattr(state, "_driver_managed"):
                        state._driver_managed = False
                    if hasattr(state, "_q38_bound_kv_key"):
                        state._q38_bound_kv_key = None
            self._publish_route_state()

        def preprocess_state(
            self,
            input_batch: Any,
            block_tables: tuple[torch.Tensor, ...],
            kv_cache_config: Any,
            num_computed_tokens: torch.Tensor,
        ) -> None:
            workspace = self._qwen35_workspace
            runner = self._qwen35_runner
            if workspace is not None and runner is not None:
                # Native V2 align pre-copy migrates (conv, [running,] entry) across
                # block boundaries for both GDN and PLE groups first; NativeGDNWorkspace
                # then updates per-group page_to_row/row_to_page mappings, zeroes cold
                # rows, and syncs H_pool on prefix-cache hits.
                try:
                    super().preprocess_state(
                        input_batch, block_tables, kv_cache_config, num_computed_tokens
                    )
                    workspace.prepare_v2(runner, input_batch)
                except BaseException:
                    self._qwen38_in_real_step = False
                    raise
                self._qwen38_in_real_step = True
                self._qwen38_preprocess_calls += 1
                self._publish_route_state()
                return
            num_reqs = int(input_batch.num_reqs)
            idx_slice = input_batch.idx_mapping_np[:num_reqs]
            idx_list = idx_slice.tolist() if hasattr(idx_slice, "tolist") else [int(v) for v in idx_slice]  # host-sync-ok: idx_mapping_np is a CPU NumPy array (zero GPU sync)
            pos_slice = input_batch.num_computed_tokens_np[:num_reqs]
            positions = pos_slice.tolist() if hasattr(pos_slice, "tolist") else [int(v) for v in pos_slice]  # host-sync-ok: num_computed_tokens_np is a CPU NumPy array (zero GPU sync)
            sched_slice = input_batch.num_scheduled_tokens[:num_reqs]
            scheduled_np = sched_slice.tolist() if hasattr(sched_slice, "tolist") else [int(v) for v in sched_slice]  # host-sync-ok: num_scheduled_tokens is a CPU NumPy array (zero GPU sync)
            slots_by_req = self._qwen38_slots_by_request
            slots: list[int] = [0] * num_reqs
            for index, request_id_raw in enumerate(input_batch.req_ids[:num_reqs]):
                expected_slot = idx_list[index] + 1
                slot = slots_by_req.get(request_id_raw)
                if slot is None:
                    slot = slots_by_req.get(str(request_id_raw))
                if slot != expected_slot:
                    raise RuntimeError(
                        "Qwen3.8 GDN ModelState/request mapping changed: "
                        f"{str(request_id_raw)!r} has {slot}, batch requires {expected_slot}"
                    )
                slots[index] = slot

            prefill_idx = _q38_pc.v2_prefill_indices(scheduled_np, positions, num_reqs)
            try:
                if prefill_idx:
                    set_v2_gdn_host_step(
                        build_v2_gdn_prefill_host_step(
                            slots=slots,
                            positions=positions,
                            scheduled=scheduled_np,
                            prefill_indices=prefill_idx,
                            device=getattr(self, "device", None),
                        )
                    )
                else:
                    clear_v2_gdn_host_step()

                states = self._gdn_states()
                _q38_pc.set_dummy_capture_step(False)

                if states:
                    # Advance boundary bookkeeping / resync existing rows and publish
                    # decode-closed prefix pages BEFORE adopting hits for newly arriving
                    # requests in the same step.
                    l0 = states[0]
                    c_size = l0.chunk_size
                    if any(p > 0 and (p % c_size == 0) for p in positions):
                        pairs = list(zip(slots, positions, strict=True))
                        if getattr(l0, "_causal_wy_mode", False):
                            layer_batched_resync(states, pairs)
                        elif self._qwen38_batch_resync_copy:
                            if self._qwen38_resync_copy_plan is None:
                                from invariant_kernel.kernels.gdn.resync_copy import PrivateResyncCopies
                                self._qwen38_resync_copy_plan = PrivateResyncCopies(states)
                            layer_batched_resync(states, pairs, copy_plan=self._qwen38_resync_copy_plan)
                        else:
                            layer_batched_resync(states, pairs)
                    _q38_pc.prepare_prefix_pages(
                        self, input_batch, block_tables, kv_cache_config, states, publish=True,
                        _slots=slots, _positions=positions,
                    )

                adopted = _q38_pc.prepare_prefix_pages(
                    self, input_batch, block_tables, kv_cache_config, states,
                    _slots=slots, _positions=positions,
                )
                if states:
                    prefill_positions = [(slots[i], positions[i]) for i in prefill_idx]
                    if adopted or prefill_positions:
                        self._qwen38_slots_dirty = True
                    if self._qwen38_slots_dirty or not self._qwen38_driver_latched:
                        active_resumed = [slots[i] for i in range(num_reqs) if positions[i] > 0]
                        for state in states:
                            state.lazy_resync = True
                            state.note_slot_positions(prefill_positions)
                            for slot in active_resumed:
                                state.require_row(slot)
                        flush_slot_maps(states)
                        self._qwen38_driver_latched = True
                        # Prefill assigns new slots during forward; keep dirty until next step verifies them.
                        self._qwen38_slots_dirty = bool(prefill_positions)
                    else:
                        # Pure steady-state decode: all 36 layers stay lockstepped with zero
                        # slot-map mutations; verify layer 0 still maps every live resumed slot.
                        l0 = states[0]
                        for i in range(num_reqs):
                            if positions[i] > 0:
                                l0.require_row(slots[i])

                super().preprocess_state(input_batch, block_tables, kv_cache_config, num_computed_tokens)
            except BaseException:
                self._qwen38_in_real_step = False
                _q38_pc.clear_step_plans()
                clear_v2_gdn_host_step()
                raise

            self._qwen38_in_real_step = True
            self._qwen38_preprocess_calls += 1
            self._publish_route_state()

        def prepare_attn(self, *args: Any, **kwargs: Any) -> dict[str, Any]:
            if self._qwen35_workspace is not None:
                # NativePagedGDN consumes each GDN KV group's real physical Mamba
                # page IDs directly (no canonical-group rewrite to idx_mapping + 1).
                is_real_step = self._qwen38_in_real_step
                self._qwen38_in_real_step = False
                try:
                    attn_metadata = super().prepare_attn(*args, **kwargs)
                    gdn_entries = []
                    for prefix in self._qwen38_gdn_prefixes:
                        metadata = attn_metadata.get(prefix)
                        if metadata is None:
                            continue
                        if not isinstance(metadata, GDNAttentionMetadata):
                            raise RuntimeError(
                                f"Qwen3.8 GDN metadata type changed for {prefix!r}"
                            )
                        gdn_entries.append((prefix, metadata))
                    if gdn_entries and len(gdn_entries) != self._qwen38_expected_gdn_layers:
                        raise RuntimeError(
                            "Qwen3.8 NativePagedGDN attention metadata contains only "
                            f"{len(gdn_entries)}/{self._qwen38_expected_gdn_layers} GDN layers"
                        )
                    if not gdn_entries:
                        if any(
                            isinstance(metadata, GDNAttentionMetadata)
                            for metadata in attn_metadata.values()
                        ):
                            raise RuntimeError("Qwen3.8 GDN metadata prefixes changed")
                        if is_real_step:
                            raise RuntimeError(
                                "Qwen3.8 NativePagedGDN received zero GDN metadata entries on a "
                                f"real step (expected {self._qwen38_expected_gdn_layers})"
                            )
                        self._publish_route_state()
                        return attn_metadata
                    seen_metadata: set[int] = set()
                    for _, metadata in gdn_entries:
                        metadata_id = id(metadata)
                        if metadata_id in seen_metadata:
                            continue
                        seen_metadata.add(metadata_id)
                        if metadata.spec_sequence_masks is not None:
                            raise RuntimeError(
                                "Qwen3.8 invariant GDN model state is non-speculative"
                            )
                        if metadata.spec_state_indices_tensor is not None:
                            raise RuntimeError(
                                "Qwen3.8 invariant GDN received speculative state indices"
                            )
                except BaseException:
                    ws_step = getattr(self._qwen35_workspace, "step", None)
                    if isinstance(ws_step, dict):
                        ws_step.clear()
                    ws_groups = getattr(self._qwen35_workspace, "groups", None)
                    if isinstance(ws_groups, dict):
                        for mapping in ws_groups.values():
                            if hasattr(mapping, "in_real_step"):
                                mapping.in_real_step = False
                    raise
                self._qwen38_metadata_rewrites += 1
                self._publish_route_state()
                return attn_metadata
            input_batch = args[0] if args else kwargs["input_batch"]
            cudagraph_mode = args[1] if len(args) > 1 else kwargs["cudagraph_mode"]

            is_real_step = self._qwen38_in_real_step
            self._qwen38_in_real_step = False
            try:
                if not is_real_step:
                    _q38_pc.clear_step_plans()
                    clear_v2_gdn_host_step()
                _q38_pc.set_dummy_capture_step(not is_real_step)
                attn_metadata = super().prepare_attn(*args, **kwargs)
                gdn_entries = []
                for prefix in self._qwen38_gdn_prefixes:
                    metadata = attn_metadata.get(prefix)
                    if metadata is None:
                        continue
                    if not isinstance(metadata, GDNAttentionMetadata):
                        raise RuntimeError(
                            f"Qwen3.8 GDN metadata type changed for {prefix!r}"
                        )
                    gdn_entries.append((prefix, metadata))
                if gdn_entries and len(gdn_entries) != self._qwen38_expected_gdn_layers:
                    raise RuntimeError(
                        "Qwen4 attention metadata contains only "
                        f"{len(gdn_entries)}/{self._qwen38_expected_gdn_layers} GDN layers"
                    )
                if not gdn_entries:
                    clear_v2_gdn_host_step()
                    if any(
                        isinstance(metadata, GDNAttentionMetadata)
                        for metadata in attn_metadata.values()
                    ):
                        raise RuntimeError("Qwen3.8 GDN metadata prefixes changed")
                    self._publish_route_state()
                    return attn_metadata

                if not _gdn_rt.gdn_alias_active():
                    raise RuntimeError(
                        "Qwen3.8 ModelState requires canonical GDN metadata aliasing"
                    )
                stable_slots = input_batch.idx_mapping[: input_batch.num_reqs].to(
                    dtype=torch.int32
                ) + 1
                allow_decode_padding = cudagraph_mode == CUDAGraphMode.FULL
                seen_metadata: set[int] = set()
                for _, metadata in gdn_entries:
                    metadata_id = id(metadata)
                    if metadata_id in seen_metadata:
                        continue
                    seen_metadata.add(metadata_id)
                    _validate_one_gdn_metadata(
                        metadata,
                        int(stable_slots.numel()),
                        allow_decode_padding=allow_decode_padding,
                    )

                canonical_metadata = gdn_entries[0][1]
                if int(canonical_metadata.num_prefills) == 0:
                    clear_v2_gdn_host_step()
                _rewrite_one_gdn_metadata(
                    canonical_metadata,
                    stable_slots,
                    allow_decode_padding=allow_decode_padding,
                )
            except BaseException:
                _q38_pc.clear_step_plans()
                clear_v2_gdn_host_step()
                raise
            # Memory profiling deliberately removes Mamba attention groups,
            # so zero rewrites is valid there.  Worker route inventory requires
            # a positive count after graph capture or the first real step.
            self._qwen38_metadata_rewrites += 1
            self._publish_route_state()
            return attn_metadata

    Qwen38InvariantModelState.__name__ = "Qwen38InvariantModelState"
    Qwen38InvariantModelState.__qualname__ = "Qwen38InvariantModelState"
    return Qwen38InvariantModelState


__all__ = [
    "_rewrite_one_gdn_metadata",
    "build_qwen38_invariant_model_state_cls",
    "runtime_sleep_pool_context",
]
