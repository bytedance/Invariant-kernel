# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.5 GDN state on native Mamba pages, with runner-owned open tails.

The engine owns page allocation, hashing, COW and eviction: 2-payload
``(conv, entry)`` pages on SM100 Causal-WY (Decision 0016) and 3-payload
``(conv, running, entry)`` pages on non-SM100 CPR fallback. Only the unfinished
C64 inputs are request-local. No prefix snapshot store, canonical-group alias,
private recurrent pool or custom cache manager is used.
"""

from __future__ import annotations

from contextlib import nullcontext

import torch

from invariant_kernel.integrations.vllm.gdn_v2_common import (
    GDN_CHUNK_SIZE,
    assert_v2_model_runner,
    gdn_mamba_block_col,
    lift_gdn_batch_invariance_veto,
    pin_gdn_v2_kernels,
    register_v2_gdn_wake_reset,
    runtime_sleep_pool_context,
    unpack_gdn_kv_cache,
    v2_decode_count,
)
from invariant_kernel.kernels.gdn.chunk_synced_state import (
    ChunkSyncedGDN,
    _dev_idx,
    layer_batched_resync,
)
from invariant_kernel.kernels.gdn.recurrent_state import RecurrentGDN


CHUNK = GDN_CHUNK_SIZE
_installed = False
_sampler_enabled = True


class RequestTails:
    """Runner-owned rows for live requests; pages are never allocated here."""

    def __init__(self, capacity: int):
        self.capacity = capacity
        self.rows: dict[str, int] = {}
        self.positions: dict[str, int] = {}
        self.free = list(range(capacity, 0, -1))

    def release(self, request_id: str) -> None:
        row = self.rows.pop(request_id, None)
        self.positions.pop(request_id, None)
        if row is not None:
            self.free.append(row)

    def reset(self) -> None:
        self.rows.clear()
        self.positions.clear()
        self.free[:] = range(self.capacity, 0, -1)

    def acquire(self, request_id: str, position: int) -> tuple[int, bool]:
        if request_id in self.rows:
            if self.positions[request_id] != position:
                raise RuntimeError(
                    f"GDN tail position for {request_id!r}: "
                    f"{self.positions[request_id]} != scheduler {position}; "
                    "resume/recompute must release the old tail first"
                )
            return self.rows[request_id], False
        if position < 0 or position % CHUNK:
            raise RuntimeError(
                f"GDN new/resumed request {request_id!r} starts at {position}; "
                "a native cache hit must end at a CPR boundary"
            )
        if not self.free:
            raise RuntimeError("GDN active-request tail capacity exhausted")
        row = self.free.pop()
        self.rows[request_id] = row
        self.positions[request_id] = position
        return row, True


class GroupRows:
    """Address translation for one real KV group, shared by its GDN layers."""

    def __init__(self, capacity: int, num_pages: int, device):
        self.num_pages = num_pages
        # The shared fused resolver clamps high sentinels to its final cell.
        # Keep that cell distinct from the last valid physical page.
        self.page_to_row = torch.zeros(num_pages + 1, dtype=torch.long, device=device)
        self.row_to_page = torch.zeros(capacity + 1, dtype=torch.long, device=device)
        self.pages: dict[int, int] = {}
        self.host_page_to_row: dict[int, int] = {}
        # This step's prefill (state pages, query starts, continuation mask) as vLLM's GDN
        # metadata will carry them, built on the host by NativeGDNWorkspace.prepare_v2.
        self.prefill_host = None
        self.step_shared = None
        self.in_real_step = False
        self._host_checks = 0

    def host_prefill(self, md):
        """The prepared host copy of ``md``'s prefill fields, or ``None`` to read them back.

        Reading ``prefill_state_indices``/``prefill_query_start_loc``/``prefill_has_initial_state``
        with ``.tolist()`` synchronizes the stream once per field, group and step. The mirror is
        derived from the same scheduler arrays vLLM builds them from; it is checked against the
        device values on the first 4 prefill steps and every 512th after, and fails closed.
        """
        host = self.prefill_host
        if host is None or not host_prefill_meta_enabled() or len(host[0]) != md.num_prefills:
            return None
        self._host_checks += 1
        if self._host_checks <= 4 or self._host_checks % 512 == 0:  # host-sync-ok: periodic fail-closed host-vs-device prefill metadata check
            device = (md.prefill_state_indices.tolist(), md.prefill_query_start_loc.tolist(),
                      md.prefill_has_initial_state.tolist())
            if tuple(device) != tuple(host):
                raise RuntimeError(
                    f"GDN host prefill metadata mirror differs from vLLM metadata: {host} != {device}"
                )
        return host

    def decode_indices(self, slots, metadata, owner):
        """Share translation within one native metadata object and KV group.

        The first consuming layer refreshes on every invocation, including
        capture warmups with reused metadata. During full Graph replay its
        captured translation updates the storage consumed by later layers.
        Distinct metadata, groups, and slot views never share an entry.
        """
        cache = getattr(metadata, "_qwen35_decode_indices", None)
        if cache is None:
            cache = metadata._qwen35_decode_indices = {}
        key = (self, slots.data_ptr(), tuple(slots.shape), tuple(slots.stride()), slots.dtype)
        entry = cache.get(key)
        if entry is None or entry[0] == owner:
            from invariant_kernel.kernels.gdn.cs_rows import cs_resolve_rows

            pages = torch.where((slots > 0) & (slots < self.num_pages), slots, 0).to(torch.int32)
            pair = cs_resolve_rows(slots, self.page_to_row) if slots.is_cuda else None
            if pair is None:
                rows = self.page_to_row[pages.long()]
                pair = rows, rows.to(torch.int32)
            entry = owner, (*pair, pages)
            cache[key] = entry
        return entry[1]

    def update(self, pages: dict[int, int]) -> None:
        if pages == self.pages:
            return
        if any(row <= 0 or row >= self.row_to_page.numel() for row in pages):
            raise RuntimeError("GDN tail row outside runner capacity")
        if any(page <= 0 or page >= self.num_pages for page in pages.values()):
            raise RuntimeError("GDN live request has a null/out-of-range native page")
        if len(set(pages.values())) != len(pages):
            raise RuntimeError("GDN requests share a writable native state page")
        dev = self.page_to_row.device
        old_pages = list(self.pages.values())
        if old_pages:
            # index_fill_, not ``[idx] = 0``: a Python-scalar index_put copies the value with a
            # blocking H2D copy, i.e. a full stream sync on every step whose pages change.
            self.page_to_row.index_fill_(0, _dev_idx(old_pages, torch.long, dev), 0)
        self.row_to_page.zero_()
        if pages:
            rows = _dev_idx(list(pages), torch.long, dev)
            ids = _dev_idx(list(pages.values()), torch.long, dev)
            self.page_to_row[ids] = rows
            self.row_to_page[rows] = ids
        self.pages = dict(pages)
        self.host_page_to_row = {page: row for row, page in pages.items()}


_PREFILL_PLAN_ENABLED: bool = True
_HOST_PREFILL_META_ENABLED: bool = True
_PREFILL_GLUE_ENABLED: bool = True
# 0 means unbounded at the workspace driver boundary; fused SM100 resync uses 1D grid.x
# (no 65535 grid-y cap) and derives HBM-bounded waves dynamically, while non-SM100/legacy
# paths still enforce CUDA grid-y limits in finish().
_DEFAULT_NATIVE_RESYNC_ROWS: int = 0


def prefill_plan_enabled() -> bool:
    """Return whether one shared host prefill plan is built per step and group (default on)."""
    return bool(_PREFILL_PLAN_ENABLED)


def _matched_prep_forced(k_raw, a, b, A_log, dt_bias):
    """``native_matched_prep`` with the exact three-launch l2 on every architecture.

    The l2 keeps the pinned ``torch.sum`` association of ``maybe_matched_prep_fused_l2`` but takes
    the length at run time (that kernel's compile-time length recompiles per prefill length).
    In this host-bound per-layer path, four fewer launches than the eager chain matter.
    """
    from invariant_kernel.kernels.gdn.chunk_synced import native_matched_prep
    from invariant_kernel.kernels.gdn.matched_prep_gate import maybe_matched_prep_fused_gate
    from invariant_kernel.kernels.gdn.native_prefill_glue import l2_normalize

    if k_raw.dtype != torch.bfloat16 or not k_raw.is_contiguous() or not k_raw.is_cuda or k_raw.numel() == 0:
        return native_matched_prep(k_raw, a, b, A_log, dt_bias)
    kn = l2_normalize(k_raw)
    fused = maybe_matched_prep_fused_gate(a, b, A_log, dt_bias) if a.dtype == k_raw.dtype else None
    if fused is None:
        x = a.float() + dt_bias.float()
        softplus = torch.where(x <= 20.0, torch.log(1.0 + torch.exp(x)), x)
        g = -torch.exp(A_log.float()) * softplus
        beta = torch.sigmoid(b.float()).to(k_raw.dtype)
    else:
        g, beta = fused
        beta = beta.to(k_raw.dtype)
    return kn, g, beta


def host_prefill_meta_enabled() -> bool:
    """Use the prepared host copy of prefill metadata instead of D2H read-backs."""
    return bool(_HOST_PREFILL_META_ENABLED)


def prefill_glue_enabled() -> bool:
    """Return whether fused prefill data movement is enabled (default on)."""
    return bool(_PREFILL_GLUE_ENABLED)


class NativePrefillPlan:
    """Host-derived prefill bookkeeping shared by every GDN layer of one KV group in one step.

    Everything here depends only on the scheduler's rows, query starts, continuation mask and
    positions, which ``NativeGDNWorkspace.prepare_v2`` makes identical for all layers of a group.
    Each layer re-checks its own host position mirror against the plan before using it.
    """

    __slots__ = (
        "N", "rows", "lens", "pos0", "cont_rows", "cont_pos0", "fresh_rows", "seq_r", "seq_m",
        "pass_seqs", "pass_spans", "pass_lens", "Tp", "n_snap", "boundary", "new_row_pos",
        "new_entry_pos", "cu", "has", "rows_t", "state_rows", "rows32", "fresh_rows_t",
        "fresh_state", "_pass_rows_t", "pass_state", "cup", "idx", "cu_seg", "seg_last", "bpos",
        "bsel", "tr", "tc", "ts", "pos_new", "conv_metadata", "pack_src", "pack_slice",
        "tail_dst", "pass_of", "bnd", "pass_chunk_indices", "pass_chunk_offsets",
        "qsl", "is_cont",
    )

    @classmethod
    def build(cls, state, slots_cpu, qsl, has_initial_state, cu, dev):
        import numpy as np

        if has_initial_state is None:
            raise RuntimeError("Native GDN prefill requires the engine initial-state mask")
        C = CHUNK
        N = len(slots_cpu)
        rows = state._assign_many(slots_cpu)
        is_cont = [bool(value) for value in has_initial_state]
        mirror = state._row_pos
        pos0 = []
        for r, c in zip(rows, is_cont):
            if not c:
                pos0.append(0)
            elif r in mirror:
                pos0.append(mirror[r])
            else:
                return None  # exact device-read fallback stays on the reference path
        step_shared = getattr(state.group, "step_shared", None)
        geom_key = None
        if step_shared is not None:
            geom_key = (tuple(rows), tuple(qsl), tuple(is_cont), tuple(pos0), dev)
            base = step_shared.get(geom_key)
            if base is not None:
                return base.for_group(state, cu)

        self = cls()
        self.N = N
        self.rows = rows
        self.qsl = [int(v) for v in qsl]
        self.is_cont = is_cont
        self.fresh_rows = [r for r, c in zip(rows, is_cont) if not c]
        self.pos0 = pos0
        self.cont_rows = [r for r, c in zip(rows, is_cont) if c]
        self.cont_pos0 = [p for p, c in zip(pos0, is_cont) if c]
        lens = self.lens = [qsl[i + 1] - qsl[i] for i in range(N)]
        seq_r = self.seq_r = [p % C for p in pos0]
        seq_m = self.seq_m = [(seq_r[i] + lens[i]) // C for i in range(N)]
        pass_seqs = self.pass_seqs = [i for i in range(N) if seq_m[i] > 0]
        # Packed boundary-pass input, in the reference concatenation order.
        spans = []
        cu_l = [0]
        for i in pass_seqs:
            s, r = qsl[i], seq_r[i]
            spans.append((rows[i], r, s, s + seq_m[i] * C - r))
            cu_l.append(cu_l[-1] + seq_m[i] * C)
        self.pass_spans = spans
        self.pass_lens = [cu_l[j + 1] - cu_l[j] for j in range(len(cu_l) - 1)]
        self.Tp = cu_l[-1]
        P = len(pass_seqs)
        # Identity-span detection: when every pass span starts at chunk offset 0 and forms
        # a contiguous slice [s0, e0) of the incoming prefill tokens, skip pack_pass_inputs.
        pack_slice = None
        if spans and all(r == 0 for _, r, _, _ in spans):
            s0 = cur = spans[0][2]
            ok = True
            for _, _, s, e in spans:
                if s != cur:
                    ok = False
                    break
                cur = e
            if ok:
                pack_slice = (s0, cur)
        self.pack_slice = pack_slice
        self.n_snap = n_snap = int(sum(seq_m[i] for i in pass_seqs))
        # Segment grid and pool rows: identical construction to the reference.
        snap_base = 1 + N
        final_base = snap_base + n_snap
        snap_off, final_row_of = {}, {}
        off = 0
        for j, i in enumerate(pass_seqs):
            snap_off[i] = snap_base + off
            off += seq_m[i]
            final_row_of[i] = final_base + j
        seg_cu = [0]
        seg_rows = []
        seg_last = []
        for i in range(N):
            s, e = qsl[i], qsl[i + 1]
            r = seq_r[i]
            t = s
            first = True
            while t < e:
                seg = min(C - (r if first else 0), e - t) if first else min(C, e - t)
                if first:
                    seg_rows.append(1 + i)
                else:
                    c_rel = (r + (t - s)) // C
                    seg_rows.append(final_row_of[i] if c_rel == seq_m[i] else snap_off[i] + c_rel)
                seg_cu.append(seg_cu[-1] + seg)
                t += seg
                first = False
            seg_last.append(seg_rows[-1])
        M = len(seg_rows)
        seg_lens = np.diff(np.asarray(seg_cu, dtype=np.int64))
        Tmax = int(seg_lens.max())
        pad = max(64, 1 << (Tmax - 1).bit_length())
        idx_np = np.zeros((M, pad), dtype=np.int32)
        rows_np = np.asarray(seg_rows, dtype=np.int32)
        idx_np[:, 0] = rows_np
        idx_np[np.arange(M), seg_lens - 1] = rows_np
        r2 = [(seq_r[i] + lens[i]) % C for i in range(N)]
        boundary = self.boundary = [i for i in pass_seqs if lens[i] > 0 and r2[i] == 0]
        tr, tc, ts = [], [], []
        for i in range(N):
            if r2[i]:
                new_tail = min(r2[i], lens[i])
                base = r2[i] - new_tail
                e = qsl[i + 1]
                tr.extend([rows[i]] * new_tail)
                tc.extend(range(base, r2[i]))
                ts.extend(range(e - new_tail, e))
        new_pos = [pos0[i] + lens[i] for i in range(N)]
        self.new_row_pos = new_pos
        self.new_entry_pos = [p // C * C for p in new_pos]
        # One int64 and one int32 upload carry every index of the step.
        pass_rows = [rows[i] for i in pass_seqs]
        bsel = [pass_seqs.index(i) for i in boundary]
        # Fused-glue indices: packed pass source (tail rows encoded as -(flat+1)), flat tail
        # destinations, per-sequence pass index (-1 none) and boundary flag.
        pack_src = []
        if pack_slice is None:
            for row, r, s, e in spans:
                pack_src.extend(-(row * C + col) - 1 for col in range(r))
                pack_src.extend(range(s, e))
        tail_dst = [row * C + col for row, col in zip(tr, tc)]
        pass_of = [-1] * N
        for j, i in enumerate(pass_seqs):
            pass_of[i] = j
        bnd = [0] * N
        for i in boundary:
            bnd[i] = 1
        parts64 = [rows, self.fresh_rows, pass_rows, new_pos, seg_last, boundary, bsel, tr, tc, ts,
                   pack_src, tail_dst, pass_of, bnd]
        offs = np.cumsum([0] + [len(p) for p in parts64])
        flat64 = np.concatenate([np.asarray(p, dtype=np.int64) for p in parts64])
        d64 = torch.from_numpy(flat64).to(dev, non_blocking=True)
        v64 = [d64[offs[j]:offs[j + 1]] for j in range(len(parts64))]
        (self.rows_t, self.fresh_rows_t, pass_rows_t, self.pos_new, self.seg_last, self.bpos,
         self.bsel, self.tr, self.tc, self.ts, self.pack_src, self.tail_dst, self.pass_of, self.bnd) = v64
        self._pass_rows_t = pass_rows_t
        # Kernels assume 16-byte aligned index pointers: start every part on a 4-element boundary.
        parts32 = [idx_np.reshape(-1), np.asarray(seg_cu, dtype=np.int32), np.asarray(cu_l, dtype=np.int32)]
        offs32 = [0]
        for part in parts32:
            offs32.append(offs32[-1] + (part.size + 3) // 4 * 4)
        flat32 = np.zeros(offs32[-1], dtype=np.int32)
        for part, o32 in zip(parts32, offs32):
            flat32[o32:o32 + part.size] = part
        d32 = torch.from_numpy(flat32).to(dev, non_blocking=True)
        self.idx = d32[: M * pad].view(M, pad)[:, :Tmax]
        self.cu_seg = d32[offs32[1]: offs32[1] + len(seg_cu)]
        self.cup = d32[offs32[2]: offs32[2] + len(cu_l)]
        self.has = torch.from_numpy(np.asarray(is_cont, dtype=np.bool_)).to(dev, non_blocking=True)
        self.cu = cu if cu is not None else torch.from_numpy(np.asarray(qsl, dtype=np.int32)).to(dev, non_blocking=True)
        self.state_rows = state.state_rows(self.rows_t)
        self.rows32 = self.state_rows.to(torch.int32)
        self.fresh_state = state.state_rows(self.fresh_rows_t) if self.fresh_rows else None
        self.pass_state = state.state_rows(pass_rows_t) if P else None
        if P:
            from invariant_kernel.kernels.gdn.batch_invariant import pin_fla_autotune_configs
            from invariant_kernel.kernels.gdn.chunk_synced import host_chunk_meta, host_meta_enabled

            pin_fla_autotune_configs()
            if host_meta_enabled():
                self.pass_chunk_indices, self.pass_chunk_offsets = host_chunk_meta(
                    self.pass_lens, C, dev, torch.int32
                )
            else:
                self.pass_chunk_indices = self.pass_chunk_offsets = None
        else:
            self.pass_chunk_indices = self.pass_chunk_offsets = None
        from ..gdn_v2_common import build_causal_conv1d_metadata_from_qsl

        self.conv_metadata = build_causal_conv1d_metadata_from_qsl(qsl, dev)
        if step_shared is not None and geom_key is not None:
            step_shared[geom_key] = self
        return self

    def for_group(self, state, cu):
        """Share step-level host/device geometry across GDN KV groups without aliasing page tables."""
        derived = type(self)()
        for slot in self.__slots__:
            setattr(derived, slot, getattr(self, slot))
        if cu is not None:
            derived.cu = cu
        derived.state_rows = state.state_rows(self.rows_t)
        derived.rows32 = derived.state_rows.to(torch.int32)
        derived.fresh_state = state.state_rows(self.fresh_rows_t) if self.fresh_rows else None
        derived.pass_state = state.state_rows(self._pass_rows_t) if self.pass_seqs else None
        return derived

    def matches(self, state) -> bool:
        mirror = state._row_pos
        return all(mirror.get(r) == p for r, p in zip(self.cont_rows, self.cont_pos0))


class NativePagedGDN(ChunkSyncedGDN):
    """Native-paged GDN state supporting SM100 2-payload Causal-WY and 3-payload CPR."""

    def __init__(
        self,
        *,
        conv_state,
        ssm_state=None,
        entry_state,
        group,
        tails,
        cwy_tails=None,
        **kwargs,
    ):
        # Bypass ChunkSyncedGDN's private-pool constructor. Native RecurrentGDN
        # binds the supplied tensors without allocating any conv/SSM state.
        # In SM100 compact 2-payload mode (ssm_state is None), pass entry_state
        # solely for RecurrentGDN's FP32/conv validation and clear self.ssm_state
        # once Causal-WY eligibility is verified.
        if entry_state.dtype != torch.float32:
            raise ValueError("GDN entry page must have FP32 dtype")
        if ssm_state is not None and entry_state.shape != ssm_state.shape:
            raise ValueError("GDN entry page must have the running page's shape and FP32 dtype")
        RecurrentGDN.__init__(
            self,
            conv_state=conv_state,
            ssm_state=entry_state if ssm_state is None else ssm_state,
            **kwargs,
        )
        expected_state_tail = (self.num_v_heads, self.head_v_dim, self.head_k_dim)
        if entry_state.ndim != 4 or tuple(entry_state.shape[1:]) != expected_state_tail:
            raise ValueError(
                f"GDN entry page must have shape [pages, {expected_state_tail}], "
                f"got {tuple(entry_state.shape)}"
            )
        self.entry_state = entry_state
        self.group = group
        self.chunk_size = CHUNK
        self.k_buf, self.v_buf, self.g_buf, self.b_buf, self.pos = tails
        from invariant_kernel.kernels.gdn.causal_wy_prefill import causal_wy_prefill_eligible

        self._causal_wy_mode = (
            cwy_tails is not None
            and causal_wy_prefill_eligible(
                device=entry_state.device,
                dtype=conv_state.dtype,
                Hk=self.num_k_heads,
                Hv=self.num_v_heads,
                K=self.head_k_dim,
                V=self.head_v_dim,
                chunk_size=self.chunk_size,
            )
        )
        if ssm_state is None:
            if not self._causal_wy_mode:
                raise ValueError(
                    "Compact 2-payload GDN state (conv, entry) requires SM100 Causal-WY"
                )
            self.ssm_state = None
        if self._causal_wy_mode:
            from invariant_kernel.kernels.gdn.causal_wy_decode import CausalWyDecodeState

            for attr_name, tensor in cwy_tails.items():
                setattr(self, attr_name, tensor)
            self._cwy_state = CausalWyDecodeState.from_owner(
                self, e_pool=self.entry_state, pos=self.pos
            )
        else:
            self._cwy_state = None
        self._native_core = self._native_conv = True
        self._fused_scatter = True
        # The shared helper uses request-tail rows; conv/recurrent keep their
        # independent native page indices in ChunkSyncedGDN.decode.
        self._fused_split_append = True
        self.lazy_resync = self._driver_managed = True
        self._native_prefix_cache = False
        self._row_pos = {}
        self._entry_pos = {}
        # layer_batched_resync accepts logical slot identifiers. Here those
        # identifiers ARE shared request-tail rows, independent of KV groups.
        self._slot2row = {row: row for row in range(1, self.capacity + 1)}

    def state_rows(self, rows):
        return self.group.row_to_page[rows]

    def refresh_weight_refs(self, layer):
        """Bind current weights at load/wake, outside the decode hot path.

        These are aliases, not derived weight images. Native publication and
        level-1 wake preserve captured storage; replacing that storage still
        requires the engine's normal graph recapture, as for other weights.
        """
        self._resync_copy_generation = getattr(self, "_resync_copy_generation", 0) + 1
        self.A_log, self.dt_bias = layer.A_log, layer.dt_bias
        self.conv_weight = layer.conv1d.weight.view(layer.conv1d.weight.size(0), -1)
        self.conv_bias = getattr(layer.conv1d, "bias", None)

    def decode_state_rows(self, slots, rows32):
        if getattr(self, "_shared_decode_indices", None) is not None:
            return self._shared_decode_indices[2]
        # Model metadata belongs to this layer's actual group. Never alias it
        # to another group's block table. Padded lanes use the native null page.
        return torch.where(
            (slots > 0) & (slots < self.entry_state.shape[0]), slots, 0
        ).to(torch.int32)

    def _rows_pair(self, slots):
        if getattr(self, "_shared_decode_indices", None) is not None:
            return self._shared_decode_indices[:2]
        from invariant_kernel.kernels.gdn.cs_rows import cs_resolve_rows

        if slots.is_cuda:
            pair = cs_resolve_rows(slots, self.group.page_to_row)
            if pair is not None:
                return pair
        pages = self.decode_state_rows(slots, None).long()
        rows = self.group.page_to_row[pages]
        return rows, rows.to(torch.int32)

    def decode(self, slots, x, a, b, *, indices=None, output=None):
        if self.ssm_state is None and not (
            getattr(self, "_causal_wy_mode", False) and self._cwy_state is not None
        ):
            raise RuntimeError(
                "Compact 2-payload GDN state (conv, entry) requires SM100 Causal-WY decode"
            )
        self._shared_decode_indices = indices
        try:
            return super().decode(slots, x, a, b, output=output)
        finally:
            self._shared_decode_indices = None

    def _assign_many(self, slots):
        return [self.group.host_page_to_row[int(page)] for page in slots]

    def _continuation_mask(self, slots, has_initial_state):
        if has_initial_state is None:
            raise RuntimeError("Native GDN prefill requires the engine initial-state mask")
        return [bool(value) for value in has_initial_state]

    def _glue_ok(self) -> bool:
        ok = getattr(self, "_glue_supported", None)
        if ok is None:
            from invariant_kernel.kernels.gdn.native_prefill_glue import glue_supported

            ok = self._glue_supported = glue_supported(self)
        return ok

    @torch.no_grad()
    def _prefill_planned(self, p: NativePrefillPlan, x, a, b, *, output=None):
        """``ChunkSyncedGDN._prefill_native`` for this native-page layer, driven by a step plan.

        Same device operations on the same values and in the same order as the reference; only
        the host bookkeeping and index construction come precomputed from ``p``. The native
        layer never publishes prefix boundaries or runs APC, so those branches do not exist.
        """
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

        from invariant_kernel.kernels.common.arch import is_sm100
        from invariant_kernel.kernels.gdn.chunk_synced import (
            _chunk_boundary_states_from_cumsum,
            chunk_boundary_states,
            native_matched_prep,
        )
        from invariant_kernel.kernels.gdn.ops import gdn_native_core_kernel

        C = CHUNK
        dev = x.device
        y = causal_conv1d_fn(
            x.transpose(0, 1),
            self.conv_weight,
            self.conv_bias,
            activation=self.activation,
            conv_states=self.conv_state,
            has_initial_state=p.has,
            cache_indices=p.rows32,
            query_start_loc=p.cu,
            metadata=p.conv_metadata,
        ).transpose(0, 1)
        if getattr(self, "_causal_wy_mode", False) and self._cwy_state is not None:
            o_cwy, _ = self._prefill_causal_wy_post_conv(
                y,
                a,
                b,
                rows=p.rows,
                rows_t=p.rows_t,
                state_rows_t=p.state_rows,
                qsl=p.qsl,
                pos0=p.pos0,
                lens=p.lens,
                is_cont=p.is_cont,
                fresh_rows=p.fresh_rows,
                fresh_rows_t=p.fresh_rows_t if p.fresh_rows else None,
                fresh_state=p.fresh_state,
                cu=p.cu,
                output=output,
                step_shared=getattr(self.group, "step_shared", None),
            )
            return o_cwy
        if self.ssm_state is None:
            raise RuntimeError(
                "Compact 2-payload GDN state (conv, entry) requires SM100 Causal-WY prefill"
            )
        q, k, v, a, b = self._split_qkv_raw(y, a, b)
        glue = prefill_glue_enabled() and self._glue_ok()
        if p.fresh_rows:
            # _reset_rows: zero running + entry pages and device position, then the host mirror.
            if glue:
                from invariant_kernel.kernels.gdn.native_prefill_glue import zero_rows

                # The device pos of these rows is rewritten by handoff below and read by nothing
                # in between, so only the final value is stored.
                zero_rows(self, p.fresh_state)
            else:
                self.ssm_state.index_fill_(0, p.fresh_state, 0.0)
                self.entry_state.index_fill_(0, p.fresh_state, 0.0)
                self.pos.index_fill_(0, p.fresh_rows_t, 0)
            for r in p.fresh_rows:
                self._row_pos[r] = 0
        P = len(p.pass_seqs)
        h = final = None
        if P:
            if (
                p.pack_slice is not None
                and k.is_contiguous()
                and v.is_contiguous()
                and a.is_contiguous()
                and b.is_contiguous()
            ):
                s0, e0 = p.pack_slice
                kp = k[s0:e0].unsqueeze(0)
                vp = v[s0:e0].unsqueeze(0)
                ap = a[s0:e0]
                bp = b[s0:e0]
            elif glue:
                from invariant_kernel.kernels.gdn.native_prefill_glue import pack_pass_inputs

                kp, vp, ap, bp = pack_pass_inputs(p.pack_src, k, v, a, b, self)
            else:
                ks, vs, as_, bs_ = [], [], [], []
                for row, r, s, e in p.pass_spans:
                    if r:
                        ks.append(self.k_buf[row, :r])
                        vs.append(self.v_buf[row, :r])
                        as_.append(self.g_buf[row, :r])
                        bs_.append(self.b_buf[row, :r])
                    ks.append(k[s:e])
                    vs.append(v[s:e])
                    as_.append(a[s:e])
                    bs_.append(b[s:e])
                kp = torch.cat(ks, dim=0).unsqueeze(0)
                vp = torch.cat(vs, dim=0).unsqueeze(0)
                ap = torch.cat(as_, dim=0)
                bp = torch.cat(bs_, dim=0)
            Tp = p.Tp
            init = self.entry_state[p.pass_state]
            fused_gcs_beta = None
            if (
                glue
                and p.pass_chunk_indices is not None
                and kp.dtype == torch.bfloat16
                and kp.is_contiguous()
                and kp.is_cuda
                and kp.numel() > 0
                and ap.dtype == kp.dtype
            ):
                from invariant_kernel.kernels.gdn.matched_prep_gate import (
                    maybe_matched_prep_fused_gate_cumsum,
                )

                fused_gcs_beta = maybe_matched_prep_fused_gate_cumsum(
                    ap,
                    bp,
                    self.A_log,
                    self.dt_bias,
                    cu_seqlens=p.cup,
                    chunk_indices=p.pass_chunk_indices,
                    chunk_size=C,
                    beta_dtype=kp.dtype,
                )
            if fused_gcs_beta is not None:
                from invariant_kernel.kernels.gdn.native_prefill_glue import l2_normalize

                kn = l2_normalize(kp)
                g_cs, beta_ = fused_gcs_beta
                single_seq_len = p.pass_lens[0] if len(p.pass_lens) == 1 else None
                seg_tokens = (
                    4096
                    if (
                        single_seq_len is not None
                        and is_sm100(kn)
                        and C == 64
                        and single_seq_len >= 65536
                    )
                    else None
                )
                h, final, _ci = _chunk_boundary_states_from_cumsum(
                    kn,
                    vp,
                    g_cs,
                    beta_,
                    p.cup,
                    p.pass_chunk_indices,
                    p.pass_chunk_offsets,
                    C,
                    initial_state=init,
                    output_final_state=True,
                    single_seq_len=single_seq_len,
                    seg_tokens=seg_tokens,
                )
            else:
                if glue:
                    kn, g_, beta_ = _matched_prep_forced(kp, ap, bp, self.A_log, self.dt_bias)
                else:
                    kn, g_, beta_ = native_matched_prep(kp, ap, bp, self.A_log, self.dt_bias)
                h, final, _ci = chunk_boundary_states(
                    None, kn, vp, g_.reshape(1, Tp, -1), beta_.reshape(1, Tp, -1), p.cup, C,
                    initial_state=init, output_final_state=True, lens=p.pass_lens,
                    cu_fla=p.cup if glue else None,
                )
            if h.shape[1] != p.n_snap:
                raise RuntimeError("GDN boundary pass chunk count differs from the plan")
            final = final.to(torch.float32)
        S = self.ssm_state[0].numel()
        pos_written = False
        if glue and (h is None or (h.is_contiguous() and h.dtype == torch.bfloat16 and h[0, 0].numel() == S
                                   and final.is_contiguous())):
            from invariant_kernel.kernels.gdn.native_prefill_glue import (
                build_pool,
                cute_prefill_direct,
                handoff,
            )

            pool = build_pool(self, p.state_rows, h, final, p.N, p.n_snap if P else 0, P)
            q4, k4, v4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            out4 = output.unsqueeze(0) if output is not None else None
            o = cute_prefill_direct(
                q4, k4, v4, a, b, self.A_log, self.dt_bias, pool, p.idx, p.cu_seg, output=out4
            )
            if o is None:
                o = gdn_native_core_kernel(
                    q4, k4, v4, a, b, self.A_log, self.dt_bias,
                    ssm_state=pool, state_indices=p.idx, cu_seqlens=p.cu_seg,
                )
            handoff(self, pool, final, p.state_rows, p.seg_last, p.pass_of, p.bnd, p.N,
                    pos=self.pos, rows=p.rows_t, pos_new=p.pos_new)
            pos_written = True
        else:
            if glue and p.fresh_rows:
                self.pos.index_fill_(0, p.fresh_rows_t, 0)
            pool_parts = [
                torch.zeros(1, *self.ssm_state.shape[1:], dtype=torch.float32, device=dev),
                self.ssm_state[p.state_rows],
            ]
            if P:
                # The reference concatenates per-sequence views h[0, off:off+m] in pass order,
                # which is exactly h[0] (the pass covers whole chunks only).
                pool_parts.append(h[0].to(torch.float32))
                pool_parts.append(final.to(torch.bfloat16).to(torch.float32))
            pool = torch.cat(pool_parts, dim=0)
            o = gdn_native_core_kernel(
                q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), a, b, self.A_log, self.dt_bias,
                ssm_state=pool, state_indices=p.idx, cu_seqlens=p.cu_seg,
            )
            exits = pool[p.seg_last]
            if P:
                self.entry_state[p.pass_state] = final
                if p.boundary:
                    snap_final = final.to(torch.bfloat16).to(torch.float32)
                    exits = exits.clone()
                    exits[p.bpos] = snap_final[p.bsel]
            self.ssm_state[p.state_rows] = exits
        if p.tr.numel():
            if glue:
                from invariant_kernel.kernels.gdn.native_prefill_glue import scatter_tails

                scatter_tails(p.tail_dst, p.ts, k, v, a, b, self)
            else:
                self.k_buf[p.tr, p.tc] = k[p.ts]
                self.v_buf[p.tr, p.tc] = v[p.ts]
                self.g_buf[p.tr, p.tc] = a[p.ts].to(self.g_buf.dtype)
                self.b_buf[p.tr, p.tc] = b[p.ts].to(self.b_buf.dtype)
        if not pos_written:
            self.pos[p.rows_t] = p.pos_new
        for r, np_, ne in zip(p.rows, p.new_row_pos, p.new_entry_pos):
            self._row_pos[r] = np_
            self._entry_pos[r] = ne
        return o[0]

    def _publish_native_prefill_boundaries(self, *args, **kwargs):
        # Native align hashes scheduler endpoints, including the fine-grained
        # prompt-tail stop. _prefill_native wrote the actual exit (all three
        # states) there. Native producer COW protects it before continuation;
        # the operator must not publish another copy or invent a checkpoint.
        return None


def _is_native_gdn_page_layer(layer: object) -> bool:
    """Return True iff ``layer`` participates in native Mamba-paged GDN state ownership."""
    return bool(
        getattr(layer, "_qwen35_native_pages", False)
        or getattr(layer, "_qwen38_native_pages", False)
    )


def _mamba_group_spec_and_mode(group, mamba_spec_cls=None):
    spec = getattr(group, "kv_cache_spec", None)
    if spec is None:
        specs = getattr(group, "kv_cache_specs", None)
        spec = next(iter(specs.values()), None) if specs else None
    if spec is not None and hasattr(spec, "first_spec"):
        spec = spec.first_spec
    if spec is None or (mamba_spec_cls is not None and not isinstance(spec, mamba_spec_cls)):
        return None, None, None
    manager_params = getattr(getattr(group, "manager_config", None), "params", None)
    if hasattr(spec, "mamba_cache_mode"):
        cache_mode = spec.mamba_cache_mode
    elif manager_params is not None and hasattr(manager_params, "enable_prefix_caching"):
        cache_mode = "align" if manager_params.enable_prefix_caching else "none"
    else:
        cache_mode = "align"
    return spec, cache_mode, manager_params


class NativeGDNWorkspace:
    """One workspace per GPUModelRunner; allocations precede Graph capture."""

    def __init__(self, runner, *, resync_rows: int | None = None):
        # A synchronized long decode can close every request's C64 chunk at
        # once. Bound transient stacked state-pass tensors independently of
        # scheduler concurrency and the engine-owned KV cache budget.
        raw_limit = _DEFAULT_NATIVE_RESYNC_ROWS if resync_rows is None else resync_rows
        if isinstance(raw_limit, bool) or not isinstance(raw_limit, int) or raw_limit < 0:
            raise ValueError("native resync row limit must be nonnegative integer (0 means unbounded)")
        self._resync_rows = raw_limit
        self._resync_copy_plan = None
        self._tail_allocator_pool = None
        self.owner = RequestTails(runner.scheduler_config.max_num_seqs)
        self.modules = {
            name: layer
            for name, layer in runner.compilation_config.static_forward_context.items()
            if _is_native_gdn_page_layer(layer)
        }
        self.tails = {}
        self.cwy_tails = {}
        self.groups = {}
        self.states = {}
        self.step = {}
        self._mamba_host_tables = {}
        rows = self.owner.capacity + 1
        from invariant_kernel.kernels.gdn.causal_wy_decode import CausalWyDecodeState
        from invariant_kernel.kernels.gdn.causal_wy_prefill import causal_wy_prefill_eligible

        for name, layer in self.modules.items():
            dev = layer.A_log.device
            hk, hv = layer.num_k_heads // layer.tp_size, layer.num_v_heads // layer.tp_size
            k, v = layer.head_k_dim, layer.head_v_dim
            if causal_wy_prefill_eligible(
                device=dev,
                dtype=layer.conv1d.weight.dtype,
                Hk=hk,
                Hv=hv,
                K=k,
                V=v,
                chunk_size=CHUNK,
            ):
                cwy = {
                    attr: torch.zeros(shape, device=dev, dtype=adt)
                    for attr, shape, adt in CausalWyDecodeState.arena_specs(
                        rows=rows, Hk=hk, Hv=hv
                    )
                }
                self.cwy_tails[name] = cwy
                # Share k_buf / v_buf storage with Causal-WY open tails to avoid duplicate HBM.
                self.tails[name] = (
                    cwy["cwy_k_buf"].transpose(1, 2),
                    cwy["cwy_vb_buf"].transpose(1, 2),
                    torch.zeros(rows, CHUNK, hv, device=dev, dtype=torch.bfloat16),
                    torch.zeros(rows, CHUNK, hv, device=dev, dtype=torch.bfloat16),
                    torch.zeros(rows, device=dev, dtype=torch.long),
                )
            else:
                self.tails[name] = (
                    torch.zeros(rows, CHUNK, hk, k, device=dev, dtype=torch.bfloat16),
                    torch.zeros(rows, CHUNK, hv, v, device=dev, dtype=torch.bfloat16),
                    torch.zeros(rows, CHUNK, hv, device=dev, dtype=torch.bfloat16),
                    torch.zeros(rows, CHUNK, hv, device=dev, dtype=torch.bfloat16),
                    torch.zeros(rows, device=dev, dtype=torch.long),
                )

    def _bind_v2_block_tables(self, runner) -> None:
        block_tables = getattr(runner, "block_tables", None)
        if block_tables is None or not hasattr(block_tables, "append_block_ids"):
            return
        import numpy as np

        host_tables = {}
        for gid in self.groups:
            bt_shape = block_tables.block_tables[gid].gpu.shape
            max_num_reqs = max(int(bt_shape[0]), self.owner.capacity)
            max_num_blocks = int(bt_shape[1])
            host_tables[gid] = np.zeros(
                (max_num_reqs, max_num_blocks), dtype=np.int32
            )
        self._mamba_host_tables = host_tables
        block_tables._qwen35_mamba_host_tables = host_tables

        if getattr(block_tables, "_qwen35_host_mirror_installed", False):
            return
        original_append = block_tables.append_block_ids

        def mirrored_append(req_index, new_block_ids, overwrite):
            tables = getattr(block_tables, "_qwen35_mamba_host_tables", None)
            if tables:
                redirect = getattr(block_tables, "redirect_writes_to_null_block", False)
                writes = []
                for gid, table_np in tables.items():
                    start = 0 if overwrite else int(block_tables.num_blocks.np[gid, req_index])
                    block_ids = new_block_ids[gid]
                    if block_ids:
                        end = start + len(block_ids)
                        if req_index < 0 or req_index >= table_np.shape[0]:
                            raise IndexError(
                                f"GDN V2 host block-table req_index {req_index} out of bounds "
                                f"for row count {table_np.shape[0]}"
                            )
                        if end > table_np.shape[1]:
                            raise RuntimeError(
                                f"GDN V2 host block-table write for request {req_index}, "
                                f"group {gid} exceeds row capacity ({end} > {table_np.shape[1]})"
                            )
                        writes.append((table_np, start, end, block_ids))
                for table_np, start, end, block_ids in writes:
                    if redirect:
                        table_np[req_index, start:end] = 0
                    else:
                        table_np[req_index, start:end] = block_ids
            return original_append(req_index, new_block_ids, overwrite)

        block_tables.append_block_ids = mirrored_append
        block_tables._qwen35_host_mirror_installed = True

    def bind(self, runner):
        from vllm.v1.kv_cache_interface import MambaSpec

        self.unbind()
        for gid, group in enumerate(runner.kv_cache_config.kv_cache_groups):
            spec, cache_mode, manager_params = _mamba_group_spec_and_mode(group, MambaSpec)
            if spec is None:
                continue
            # Hybrid models such as Qwen4Exp carry non-GDN Mamba groups (e.g. PLE
            # SHORT_CONV) alongside GDN groups. Skip groups with no GDN layers and
            # fail closed if a group mixes GDN with non-GDN layers.
            if not any(name in self.modules for name in group.layer_names):
                continue
            missing = [name for name in group.layer_names if name not in self.modules]
            if missing:
                raise ValueError(
                    f"Native GDN Mamba group mixes GDN and non-GDN layers: {missing!r}"
                )
            num_spec_blocks = getattr(
                spec,
                "num_speculative_blocks",
                getattr(manager_params, "num_speculative_blocks", 0),
            )
            num_ckpt_blocks = getattr(
                spec,
                "num_prefill_checkpoint_blocks",
                getattr(manager_params, "num_prefill_checkpoint_blocks", 0),
            )
            if cache_mode not in ("none", "align") or num_spec_blocks:
                raise ValueError("Native CPR GDN supports non-speculative Mamba none/align")
            if num_ckpt_blocks:
                raise ValueError("Native CPR GDN writes scheduler endpoints, not internal prefill checkpoints")
            if cache_mode == "align" and spec.block_size % CHUNK:
                raise ValueError("Mamba cache block must be a multiple of CPR C64")
            for name in group.layer_names:
                layer = self.modules[name]
                conv, running, entry = unpack_gdn_kv_cache(
                    layer.kv_cache, owner="Native GDN", error_cls=ValueError
                )
                if gid not in self.groups:
                    self.groups[gid] = GroupRows(self.owner.capacity, entry.shape[0], entry.device)
                state = NativePagedGDN(
                    capacity=self.owner.capacity,
                    conv_state=conv,
                    ssm_state=running, entry_state=entry,
                    group=self.groups[gid], tails=self.tails[name],
                    conv_weight=layer.conv1d.weight.view(layer.conv1d.weight.size(0), -1),
                    conv_bias=getattr(layer.conv1d, "bias", None), A_log=layer.A_log, dt_bias=layer.dt_bias,
                    num_k_heads=layer.num_k_heads // layer.tp_size,
                    num_v_heads=layer.num_v_heads // layer.tp_size,
                    head_k_dim=layer.head_k_dim, head_v_dim=layer.head_v_dim,
                    activation=layer.activation, dtype=conv.dtype, device=conv.device,
                    cwy_tails=self.cwy_tails.get(name),
                )
                self.states[name] = state
                layer._qwen35_native_state = state
        unbound = [name for name in self.modules if name not in self.states]
        if unbound:
            raise RuntimeError(
                f"Native GDN workspace failed to bind {len(unbound)} GDN layers: {unbound[:4]!r}"
            )
        self._bind_v2_block_tables(runner)
        self.reset()

    def unbind(self):
        # Profiling creates then destroys a minimal KV cache before allocating
        # the real one. Do not keep those pages alive through a layer adapter.
        for layer in self.modules.values():
            if hasattr(layer, "_qwen35_native_state"):
                del layer._qwen35_native_state
        for group in self.groups.values():
            group.in_real_step = False
        self._resync_copy_plan = None
        self.states.clear()
        self.groups.clear()
        host_tables = getattr(self, "_mamba_host_tables", None)
        if host_tables is not None:
            host_tables.clear()
        self.owner.reset()
        self.step.clear()

    @torch.inference_mode()
    def reset(self):
        # Profiling allocates inference tensors, while real-cache initialization
        # and wake are outside execute_model's inference context. Mutate the
        # existing storage here; cloning would break captured workspace aliases.
        self.owner.reset()
        self.step.clear()
        for group in self.groups.values():
            # These allocations may have been discarded by sleep. Even an
            # already-empty host mapping must initialize their restored bytes.
            group.page_to_row.zero_()
            group.row_to_page.zero_()
            group.pages.clear()
            group.host_page_to_row.clear()
            group.prefill_host = None
            group.step_shared = None
            group.in_real_step = False
        for table_np in getattr(self, "_mamba_host_tables", {}).values():
            table_np.fill(0)
        for name, state in self.states.items():
            state.refresh_weight_refs(self.modules[name])
            state.pos.zero_()
            if getattr(state, "_cwy_state", None) is not None:
                state._cwy_state.H_pool.zero_()
            state._row_pos.clear()
            state._entry_pos.clear()
        self._resync_copy_plan = None
        if self.states and not all(getattr(s, "_causal_wy_mode", False) for s in self.states.values()):
            is_qwen38 = any(
                getattr(layer, "_qwen38_native_pages", False)
                for layer in self.modules.values()
            )
            if not is_qwen38 and any(layer.tp_size != 1 for layer in self.modules.values()):
                raise ValueError("Batched native resync copy candidate requires Qwen3.5 TP1")
            if all(layer.tp_size == 1 for layer in self.modules.values()):
                from invariant_kernel.kernels.gdn.resync_copy import NativeResyncCopies

                self._resync_copy_plan = NativeResyncCopies(list(self.states.values()))

    def abort_step(self):
        self.step.clear()
        for mapping in self.groups.values():
            mapping.prefill_host = None
            mapping.step_shared = None
            mapping.in_real_step = False

    def release(self, request_id):
        row = self.owner.rows.get(request_id)
        self.owner.release(request_id)
        if row is not None:
            for state in self.states.values():
                state._on_row_released(row)

    @torch.no_grad()
    def prepare_v2(self, runner, input_batch):
        """Prepare CPR tail/page mappings for a real vLLM V2 Model Runner step.

        Runs inside ``Qwen35InvariantModelState.preprocess_state`` right after
        vLLM's fused GPU align pre-copy, using only host mirrors (zero D2H syncs
        and zero device ops on steady-state decode).
        """
        num_reqs = int(input_batch.num_reqs)
        req_ids = input_batch.req_ids[:num_reqs]
        idx_mapping_np = input_batch.idx_mapping_np[:num_reqs]
        num_computed_np = input_batch.num_computed_tokens_np[:num_reqs]
        num_scheduled_np = input_batch.num_scheduled_tokens[:num_reqs]
        is_prefilling_np = input_batch.is_prefilling_np[:num_reqs]

        # Match GDNAttentionMetadataBuilder.build() (split_decodes_and_prefills
        # with decode_threshold=1 and treat_short_extends_as_decodes=False).
        num_decodes = v2_decode_count(
            num_scheduled_np,
            num_computed_np,
            num_reqs,
            is_prefilling=is_prefilling_np,
        )

        self.step = {}
        positions = {}
        fresh_positions = {}
        for i, rid in enumerate(req_ids):
            position = int(num_computed_np[i])
            count = int(num_scheduled_np[i])
            row, fresh = self.owner.acquire(rid, position)
            self.step[rid] = (row, position, count)
            if i >= num_decodes:
                positions[row] = position
            if fresh:
                fresh_positions[row] = position

        fresh_by_device = {}
        for state in self.states.values() if positions or fresh_positions else ():
            if positions:
                state._row_pos.update(positions)
            if fresh_positions:
                key = (state.pos.device, state.pos.dtype)
                tensors = fresh_by_device.get(key)
                if tensors is None:
                    tensors = (
                        _dev_idx(list(fresh_positions), torch.long, state.pos.device),
                        _dev_idx(list(fresh_positions.values()), state.pos.dtype, state.pos.device),
                    )
                    fresh_by_device[key] = tensors
                state._entry_pos.update(fresh_positions)
                state.pos.index_copy_(0, tensors[0], tensors[1])

        live_rows = set(self.owner.rows.values())
        prefill_rows = []
        qsl = [0]
        has = []
        for i in range(num_decodes, num_reqs):
            rid = req_ids[i]
            row, position, count = self.step[rid]
            prefill_rows.append(row)
            qsl.append(qsl[-1] + count)
            has.append(position > 0)

        step_shared = {}
        for gid, mapping in self.groups.items():
            group = runner.kv_cache_config.kv_cache_groups[gid]
            spec, cache_mode, _ = _mamba_group_spec_and_mode(group)
            pages = {row: page for row, page in mapping.pages.items() if row in live_rows}
            table = self._mamba_host_tables[gid]
            for i, rid in enumerate(req_ids):
                row, position, count = self.step[rid]
                req_idx = int(idx_mapping_np[i])
                col = gdn_mamba_block_col(position + count, spec.block_size) if cache_mode == "align" else 0
                pages[row] = int(table[req_idx, col])
            mapping.update(pages)
            mapping.prefill_host = ([pages[row] for row in prefill_rows], qsl, has)
            mapping.step_shared = step_shared
            mapping.in_real_step = True

        cold_rows = [row for row, position, _ in self.step.values() if position == 0]
        if cold_rows:
            cold_by_device = {}
            for state in self.states.values():
                rows = cold_by_device.get(state.pos.device)
                if rows is None:
                    rows = _dev_idx(cold_rows, torch.long, state.pos.device)
                    cold_by_device[state.pos.device] = rows
                pages = state.state_rows(rows)
                state.conv_state.index_fill_(0, pages, 0)
                if state.ssm_state is not None:
                    state.ssm_state.index_fill_(0, pages, 0)
                state.entry_state.index_fill_(0, pages, 0)
                if getattr(state, "_cwy_state", None) is not None:
                    state._cwy_state.zero_rows(rows)
        resumed_fresh = [row for row, position in fresh_positions.items() if position > 0]
        if resumed_fresh:
            resumed_by_device = {}
            for state in self.states.values():
                if getattr(state, "_cwy_state", None) is None:
                    continue
                rows = resumed_by_device.get(state.pos.device)
                if rows is None:
                    rows = _dev_idx(resumed_fresh, torch.long, state.pos.device)
                    resumed_by_device[state.pos.device] = rows
                state._cwy_state.sync_h_from_e(rows, state.entry_state, state.state_rows(rows))

    @torch.no_grad()
    def finish(self):
        # Run after the complete model call (including Graph replay), before
        # returning to the scheduler. A copied/hashed page therefore already
        # contains the C64 entry and canonical running snapshot.
        layers = list(self.states.values())
        first = layers[0] if layers else None
        pairs = [(row, position + count) for row, position, count in self.step.values()
                 if first is not None and position + count > 0
                 and (position + count) % CHUNK == 0
                 and first._entry_pos.get(row, 0) < position + count]
        plan = getattr(self, "_resync_copy_plan", None)
        if pairs:
            if getattr(first, "_causal_wy_mode", False):
                # Causal-WY Decode v3.5s commits j==63 inline inside the CUDA Graph;
                # update host _entry_pos mirrors with zero outside-graph GPU launches.
                updates = dict(pairs)
                for ly in layers:
                    ly._entry_pos.update(updates)
            else:
                if hasattr(plan, "ensure_fresh"):
                    plan.ensure_fresh()
                raw_limit = getattr(self, "_resync_rows", _DEFAULT_NATIVE_RESYNC_ROWS)
                if getattr(plan, "supports_large_grid", False):
                    limit = raw_limit or len(pairs)
                else:
                    # The unchanged FLA state pass launches one grid-y lane per
                    # (layer, request, value head). CUDA grid-y is limited to 65535.
                    grid_limit = 65535 // (len(layers) * first.num_v_heads)
                    if grid_limit < 1:
                        raise RuntimeError("native GDN state-pass geometry exceeds CUDA grid-y")
                    limit = min(raw_limit or len(pairs), grid_limit)
                for offset in range(0, len(pairs), limit):
                    layer_batched_resync(layers, pairs[offset:offset + limit], copy_plan=plan)
        for rid, (_, position, count) in self.step.items():
            self.owner.positions[rid] = position + count
        self.step.clear()
        for mapping in self.groups.values():
            mapping.prefill_host = None
            mapping.step_shared = None
            mapping.in_real_step = False


@torch.no_grad()
def native_forward_core(layer, mixed_qkv, b, a, core_attn_out):
    from vllm.forward_context import get_forward_context

    metadata = get_forward_context().attn_metadata
    if metadata is None:
        return  # memory profiling: no real KV cache or request
    md = metadata.get(layer.prefix)
    if md is None:
        return  # V2 profile dummy run omits Mamba groups
    state = layer._qwen35_native_state
    if md.spec_sequence_masks is not None or md.num_decode_tokens != md.num_decodes:
        raise RuntimeError("Native CPR GDN requires non-speculative, one-token decode")
    nd, np = md.num_decodes, md.num_prefills
    total = md.num_actual_tokens
    if not np:
        if nd:
            indices = state.group.decode_indices(
                md.non_spec_state_indices_tensor[:nd], md, layer.prefix
            )
            state.decode(
                md.non_spec_state_indices_tensor[:nd], mixed_qkv[:total], a[:total], b[:total],
                indices=indices, output=core_attn_out[:total],
            )
        return
    if not getattr(state.group, "in_real_step", True):
        # V2 PIECEWISE CUDA Graph capture runs splitting ops eagerly on zeroed
        # dummy block tables with no live request rows bound.
        return
    if nd:
        out_decode = core_attn_out[:nd]
        indices = state.group.decode_indices(
            md.non_spec_state_indices_tensor[:nd], md, layer.prefix
        )
        dec_res = state.decode(
            md.non_spec_state_indices_tensor[:nd], mixed_qkv[:nd], a[:nd], b[:nd],
            indices=indices, output=out_decode,
        )
        if dec_res is not None and dec_res.data_ptr() != out_decode.data_ptr():
            out_decode.copy_(dec_res)
    # Prefill is uncaptured. Host data is shared per metadata object/group,
    # never canonicalized across distinct group block tables.
    step = getattr(md, "_qwen35_native_host", None)
    if step is None:
        step = state.group.host_prefill(md)
        if step is None:  # host-sync-ok: prefill-only fallback when host_prefill_meta unavailable
            step = (
                md.prefill_state_indices.tolist(),
                md.prefill_query_start_loc.tolist(),
                md.prefill_has_initial_state.tolist(),
            )
        md._qwen35_native_host = step
    slots, qsl, has = step
    out_prefill = core_attn_out[nd:total]
    res = native_prefill(
        state, md, md.prefill_state_indices, slots, mixed_qkv[nd:total], a[nd:total], b[nd:total],
        qsl, has, md.prefill_query_start_loc, output=out_prefill,
    )
    if res.data_ptr() != out_prefill.data_ptr():
        out_prefill.copy_(res)


def native_prefill(state, holder, slots, slots_cpu, x, a, b, qsl, has, cu, *, output=None):
    """One layer's prefill. ``holder`` (the step's metadata object) carries the group plans."""
    if prefill_plan_enabled():
        plans = getattr(holder, "_qwen35_native_plans", None)
        if plans is None:
            plans = holder._qwen35_native_plans = {}
        plan = plans.get(state.group, False)
        if plan is False:
            plan = plans[state.group] = NativePrefillPlan.build(state, slots_cpu, qsl, has, cu, x.device)
        if plan is not None and plan.matches(state):
            return state._prefill_planned(plan, x, a, b, output=output)
    return state._prefill_native(
        slots, slots_cpu, x, a, b, qsl, has_initial_state=has,
        conv_metadata=_host_conv_metadata(holder, qsl, cu), prefill_query_start_loc=cu,
        step_shared=getattr(state.group, "step_shared", None),
    )


def _host_conv_metadata(holder, qsl, cu):
    """vLLM's causal-conv launch grid for this step's prefill slice, built from the host offsets.

    The planned path gets the same thing from ``NativePrefillPlan.build``. On this fallback vLLM
    would otherwise derive it inside every GDN layer via ``cu.diff().to("cpu")``, draining the
    compute stream once per layer -- and the fallback is the path taken when the plan knob is off,
    which is exactly when a per-layer cost would distort a comparison against the planned path.

    Native metadata describes all non-speculative rows, including decode; this frontend calls
    convolution on the prefill slice only, so the builder gets that slice's exact offsets and no
    device length read-back. Cached on the metadata object rather than on the state: ``qsl`` comes
    from that same object and one metadata object serves every layer of one KV group, so host data
    is never canonicalized across distinct group block tables. ``None`` (the cache turned off)
    restores vLLM's per-call construction exactly, which is also ``_prefill_native``'s default.
    """
    cached = getattr(holder, "_qwen35_native_conv", False)
    if cached is not False:
        return cached
    from invariant_kernel.kernels.gdn.packed_meta_cache import causal_conv1d_metadata

    holder._qwen35_native_conv = causal_conv1d_metadata(
        cu, cu_host=qsl, include_launch_args=False,
    )
    return holder._qwen35_native_conv


_MODEL_STATE_CLS: type | None = None


def build_qwen35_invariant_model_state_cls() -> type:
    """Build the Qwen3.5 Model Runner V2 state subclass lazily."""
    global _MODEL_STATE_CLS
    if _MODEL_STATE_CLS is not None:
        return _MODEL_STATE_CLS

    from vllm.v1.worker.gpu.model_states.mamba_hybrid import MambaHybridModelState

    class Qwen35InvariantModelState(MambaHybridModelState):
        """Own Qwen3.5 CPR tail/page preparation and V2 0-ULP sampler selection."""

        _batch_invariant_qwen35_model_state = True

        def __init__(self, vllm_config, model, encoder_cache, device) -> None:
            with runtime_sleep_pool_context(vllm_config):
                super().__init__(vllm_config, model, encoder_cache, device)
            self._qwen35_workspace: NativeGDNWorkspace | None = None
            self._qwen35_runner = None

        def custom_sampler(self, sampler):
            if not _sampler_enabled:
                return None
            from invariant_kernel.integrations.vllm.qwen3_5.sampling import (
                wrap_v2_sampler,
            )

            return wrap_v2_sampler(sampler), None

        def remove_request(self, req_id: str) -> None:
            super().remove_request(req_id)
            workspace = self._qwen35_workspace
            if workspace is not None:
                workspace.release(req_id)

        def preprocess_state(
            self,
            input_batch,
            block_tables,
            kv_cache_config,
            num_computed_tokens,
        ) -> None:
            # Native V2 align pre-copy migrates (conv, entry) on SM100 or
            # (conv, running, entry) on non-SM100 across block boundaries first;
            # host bookkeeping then maps the active destination pages and zeroes
            # only fresh cold rows (position == 0).
            super().preprocess_state(
                input_batch, block_tables, kv_cache_config, num_computed_tokens
            )
            workspace = self._qwen35_workspace
            runner = self._qwen35_runner
            if workspace is not None and runner is not None:
                workspace.prepare_v2(runner, input_batch)

    Qwen35InvariantModelState.__name__ = "Qwen35InvariantModelState"
    Qwen35InvariantModelState.__qualname__ = "Qwen35InvariantModelState"
    _MODEL_STATE_CLS = Qwen35InvariantModelState
    return Qwen35InvariantModelState


def _ensure_native_gdn_workspace(runner):
    if not any(
        _is_native_gdn_page_layer(layer)
        for layer in runner.compilation_config.static_forward_context.values()
    ):
        return None
    workspace = getattr(runner, "_qwen35_gdn_workspace", None)
    if workspace is None:
        context = nullcontext()
        allocator = None
        if runner.model_config.enable_cumem_allocator:
            from vllm.device_allocator import get_mem_allocator_instance

            allocator = get_mem_allocator_instance()
            if allocator.current_tag != "kv_cache":
                context = allocator.use_memory_pool(tag="kv_cache")
        with context:
            workspace = NativeGDNWorkspace(runner)
            if allocator is not None:
                # CuMem retains only the latest pool for each tag. Tails
                # allocated during profiling precede the runner's real KV
                # pool; retain their allocator/pool tuple until the tails
                # die, including across replacement of that dictionary
                # entry. The native kv_cache sleep/wake tag stays intact.
                workspace._tail_allocator_pool = allocator.allocator_and_pools["kv_cache"]
        runner._qwen35_gdn_workspace = workspace
    return workspace


def _install_v2_runner_hooks(runner_cls) -> None:
    """Install Qwen3.5 Causal-WY/CPR workspace and V2 sampler/prompt-logprob hooks on GPUModelRunner."""
    if getattr(runner_cls, "_qwen35_native_v2_hooked", False):
        return

    original_load_model = getattr(runner_cls, "load_model", None)
    if original_load_model is not None:

        def load_model_v2(self, *args, **kwargs):
            result = original_load_model(self, *args, **kwargs)
            if _sampler_enabled:
                from invariant_kernel.integrations.vllm.qwen3_5.sampling import (
                    Qwen35V2Sampler,
                    wrap_v2_sampler,
                )
                from invariant_kernel.integrations.vllm.sampling_v2 import (
                    QWEN35_V2_SAMPLER_CONFIG,
                    wrap_v2_prompt_logprobs_worker,
                )

                model_state = getattr(self, "model_state", None)
                sampler = getattr(self, "sampler", None)
                if getattr(
                    model_state, "_batch_invariant_qwen35_model_state", False
                ) or isinstance(sampler, Qwen35V2Sampler):
                    if sampler is not None:
                        sampler = wrap_v2_sampler(sampler)
                        self.sampler = sampler
                    prompt_worker = getattr(self, "prompt_logprobs_worker", None)
                    if prompt_worker is not None:
                        self.prompt_logprobs_worker = wrap_v2_prompt_logprobs_worker(
                            prompt_worker,
                            config=QWEN35_V2_SAMPLER_CONFIG,
                            sampler=sampler,
                        )
            return result

        runner_cls.load_model = load_model_v2

    original_profile = runner_cls.profile_run

    def profile_v2(self, *args, **kwargs):
        assert_v2_model_runner(getattr(self, "vllm_config", None), owner="Qwen3.5 native GDN")
        _ensure_native_gdn_workspace(self)
        return original_profile(self, *args, **kwargs)

    runner_cls.profile_run = profile_v2

    original_profile_cg = runner_cls.profile_cudagraph_memory

    def profile_cg_v2(self, *args, **kwargs):
        try:
            return original_profile_cg(self, *args, **kwargs)
        finally:
            workspace = getattr(self, "_qwen35_gdn_workspace", None)
            if workspace is not None:
                workspace.unbind()

    runner_cls.profile_cudagraph_memory = profile_cg_v2

    original_init = runner_cls.initialize_kv_cache

    def initialize_v2(self, *args, **kwargs):
        assert_v2_model_runner(getattr(self, "vllm_config", None), owner="Qwen3.5 native GDN")
        result = original_init(self, *args, **kwargs)
        workspace = _ensure_native_gdn_workspace(self)
        if workspace is not None:
            workspace.bind(self)
            model_state = getattr(self, "model_state", None)
            if model_state is not None:
                model_state._qwen35_workspace = workspace
                model_state._qwen35_runner = self
        return result

    runner_cls.initialize_kv_cache = initialize_v2

    original_execute = runner_cls.execute_model

    def execute_v2(self, scheduler_output, *args, **kwargs):
        workspace = getattr(self, "_qwen35_gdn_workspace", None)
        if workspace is not None and not kwargs.get("dummy_run", False):
            cached = getattr(scheduler_output, "scheduled_cached_reqs", None)
            resumed = getattr(cached, "resumed_req_ids", None) if cached is not None else None
            if resumed:
                for rid in resumed:
                    workspace.release(rid)
        try:
            result = original_execute(self, scheduler_output, *args, **kwargs)
        except BaseException:
            if workspace is not None:
                workspace.abort_step()
            raise
        if workspace is not None and workspace.step:
            workspace.finish()
        return result

    runner_cls.execute_model = execute_v2

    original_shutdown = runner_cls.shutdown

    def shutdown_v2(self, *args, **kwargs):
        sampler = getattr(self, "sampler", None)
        if sampler is not None and hasattr(sampler, "clear"):
            sampler.clear()
        prompt_worker = getattr(self, "prompt_logprobs_worker", None)
        if prompt_worker is not None and hasattr(prompt_worker, "clear"):
            prompt_worker.clear()
        try:
            return original_shutdown(self, *args, **kwargs)
        finally:
            workspace = getattr(self, "_qwen35_gdn_workspace", None)
            if workspace is not None:
                workspace.unbind()
                workspace.tails.clear()
                cwy_tails = getattr(workspace, "cwy_tails", None)
                if cwy_tails is not None:
                    cwy_tails.clear()
                workspace.modules.clear()
                del self._qwen35_gdn_workspace

    runner_cls.shutdown = shutdown_v2
    runner_cls._qwen35_native_v2_hooked = True


def ensure_native_gdn_v2_hooks(*, owner: str = "Native GDN") -> None:
    """Install V2 Model Runner native-paged GDN hooks idempotently without locking sampler policy.

    Shared by Qwen3.8 / Qwen4-35B so native-paged GDN coexists cleanly with Qwen3.5's
    ``install_native_gdn_runtime(install_sampler=...)`` policy freeze in multi-plugin processes.
    """
    assert_v2_model_runner(owner=owner)
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2
    except ImportError as exc:
        raise RuntimeError(
            f"{owner} requires vLLM Model Runner V2 "
            "(vllm.v1.worker.gpu.model_runner.GPUModelRunner is unavailable); "
            "legacy Model Runner V1 is retired."
        ) from exc

    pin_gdn_v2_kernels()
    lift_gdn_batch_invariance_veto()
    _install_v2_runner_hooks(GPUModelRunnerV2)
    register_v2_gdn_wake_reset()


def install_native_gdn_runtime(*, install_sampler: bool = True):
    """Install V2 Model Runner page-state hooks, optionally retaining the engine's sampler.

    Legacy Model Runner V1 (``VLLM_USE_V2_MODEL_RUNNER=0``) fails closed. The standard
    Qwen3.5 plugin retains its V2 0-ULP sampler selection via ``Qwen35InvariantModelState``.
    A caller reusing only the Causal-WY/CPR state frontend can explicitly keep its model's
    native output policy; the choice is frozen for this process once installed.
    """
    global _installed, _sampler_enabled
    if type(install_sampler) is not bool:
        raise TypeError("install_sampler must be a bool")
    assert_v2_model_runner(owner="Qwen3.5 native GDN")
    if _installed:
        if install_sampler != _sampler_enabled:
            raise RuntimeError("native GDN sampler selection changed after installation")
        return
    try:
        from vllm.v1.worker.gpu.model_runner import GPUModelRunner as GPUModelRunnerV2
    except ImportError as exc:
        raise RuntimeError(
            "Qwen3.5 native GDN requires vLLM Model Runner V2 "
            "(vllm.v1.worker.gpu.model_runner.GPUModelRunner is unavailable); "
            "legacy Model Runner V1 is retired."
        ) from exc

    pin_gdn_v2_kernels()
    lift_gdn_batch_invariance_veto()

    _install_v2_runner_hooks(GPUModelRunnerV2)
    register_v2_gdn_wake_reset()
    _sampler_enabled = install_sampler
    _installed = True
