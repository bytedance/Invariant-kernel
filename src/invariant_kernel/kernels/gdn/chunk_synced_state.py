# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Engine state for the canonical chunk-synced GDN function.

Decode advances the fused recurrent core one token at a time and records the prepared inputs in an
open-chunk buffer. At each chunk boundary the FLA state pass recomputes the boundary from the fp32
entry state: the running recurrent state receives the bf16 snapshot upcast to fp32, while the next
entry retains the fp32 final state. That rounding order is shared with the trainer forward, and prefill
and chunked-prefill continuation preserve the same running state, boundary entry and open tail.
"""

from __future__ import annotations

import numpy as np
import torch

from .chunk_synced import chunk_boundary_states
from .recurrent_state import _HOST_BOOKKEEPING_STATS, RecurrentGDN


def _dev_idx(vals, dtype, dev) -> torch.Tensor:
    """Python sequence -> device index tensor, without ``torch.tensor(list, device=cuda)``.

    ``torch.tensor(<python list>, device=cuda)`` walks the list element by element through the Python
    C-API to build a CPU tensor before copying; going through numpy skips that walk. These are integer
    index tensors, so there is no arithmetic here that could round differently.
    """
    npdt = {torch.long: np.int64, torch.int64: np.int64, torch.int32: np.int32, torch.bool: np.bool_}[dtype]
    return torch.from_numpy(np.asarray(vals, dtype=npdt)).to(dev, non_blocking=True)


def entry_read(layer: "ChunkSyncedGDN", rows) -> torch.Tensor:
    """Rows of ``layer``'s fp32 entry state as a device ``[M, HV, V, K]`` tensor."""
    return layer.entry_state[layer.state_rows(_dev_idx(rows, torch.long, layer.ssm_state.device))]


def entry_write(layer: "ChunkSyncedGDN", rows, vals: torch.Tensor) -> None:
    """Write ``vals`` ``[M, HV, V, K]`` fp32 into ``layer``'s entry state at ``rows``."""
    layer.entry_state[layer.state_rows(_dev_idx(rows, torch.long, layer.ssm_state.device))] = vals


def entry_zero(layer: "ChunkSyncedGDN", rows) -> None:
    """Zero ``rows`` -- a fresh prompt's entry state, which must be the trainer's zero h[0]."""
    layer.entry_state[layer.state_rows(_dev_idx(rows, torch.long, layer.ssm_state.device))] = 0.0


def entry_read_stacked(layers: list["ChunkSyncedGDN"], rows, rows_t: torch.Tensor) -> torch.Tensor:
    """``cat([ly.entry_state[rows] for ly in layers])`` -- layer-major ``[L*M, HV, V, K]`` fp32."""
    return torch.cat([ly.entry_state[ly.state_rows(rows_t)] for ly in layers], dim=0)


def entry_write_stacked(layers: list["ChunkSyncedGDN"], rows, rows_t: torch.Tensor, final: torch.Tensor) -> None:
    """Write a layer-major ``[L*M, HV, V, K]`` fp32 result back to every layer's entry state."""
    M = len(rows)
    for j, ly in enumerate(layers):
        ly.entry_state[ly.state_rows(rows_t)] = final[j * M : (j + 1) * M]


# Every live ChunkSyncedGDN in this process, in construction (layer) order. The lazy-resync driver
# iterates this once per decode step, on the host and before the forward, which is what lets decode()
# itself capture into a CUDA graph.
CHUNK_SYNCED_LAYERS: list["ChunkSyncedGDN"] = []

NATIVE_PREFIX_CACHE_STATS = {
    "adopted_rows": 0,
    "prefill_published_rows": 0,
    "decode_boundary_published_rows": 0,
}


def _alloc_state(shape, dtype, device):
    """Allocate ordinary zeroed state in the caller's current CUDA memory-pool context."""
    return torch.zeros(shape, dtype=dtype, device=device)


def layer_batched_resync(layers: list["ChunkSyncedGDN"], slot_pos: list[tuple[int, int]], *, copy_plan=None) -> int:
    """Fire pending boundary resyncs for ALL layers in ONE stacked state-pass call.

    All layers march in lockstep, so their independent closed chunks are stacked as one packed
    state-pass call. Sequence-local kernels preserve each lane's arithmetic and the FP32 finals are
    split back by layer.

    Dedup: (row, pos) via layer 0's ``_entry_pos`` -- the mirrors are lockstepped, and every
    layer's mirror is updated. Returns the number of (layer-shared) rows resynced.
    """
    if not layers:
        return 0
    l0 = layers[0]
    C = l0.chunk_size
    rows_b: list[int] = []
    poss: list[int] = []
    for slot, pos in slot_pos:
        if pos <= 0 or pos % C:
            continue
        row = l0._slot2row.get(int(slot))
        if row is None or l0._entry_pos.get(row, 0) >= pos:
            continue
        rows_b.append(row)
        poss.append(pos)
    if not rows_b:
        return 0
    if getattr(l0, "_causal_wy_mode", False):
        # Causal-WY Decode v3.5s commits j==63 inline inside the CUDA-Graph-captured
        # decode kernel (updating entry_state and H_pool in place); only the host
        # _entry_pos mirror needs advancement here.
        row_pos_updates = dict(zip(rows_b, poss))
        for ly in layers:
            ly._entry_pos.update(row_pos_updates)
        return len(rows_b)
    dev = l0.ssm_state.device
    rows_t = _dev_idx(rows_b, torch.long, dev)
    M = len(rows_b)
    L = len(layers)
    HV, Kd, Vd = l0.num_v_heads, l0.head_k_dim, l0.head_v_dim

    if copy_plan is not None:
        if len(copy_plan.layers) != L or any(a is not b for a, b in zip(copy_plan.layers, layers)):
            raise ValueError("Native resync copy descriptor belongs to different state layers")
        if hasattr(copy_plan, "ensure_fresh"):
            copy_plan.ensure_fresh()
        if getattr(copy_plan, "supports_fused_resync", False):
            copy_plan.fused_resync(rows_t)
            row_pos_updates = dict(zip(rows_b, poss))
            for ly in layers:
                ly._entry_pos.update(row_pos_updates)
            return M

    from .chunk_synced import native_matched_prep

    Hk = l0.num_k_heads
    if copy_plan is None:
        k_raw = torch.cat([ly.k_buf[rows_t] for ly in layers], dim=0).reshape(1, L * M * C, Hk, Kd)
        v = torch.cat([ly.v_buf[rows_t] for ly in layers], dim=0).reshape(1, L * M * C, HV, Vd)
        a_raw = torch.cat([ly.g_buf[rows_t] for ly in layers], dim=0).reshape(L * M * C, HV)
        b_raw = torch.cat([ly.b_buf[rows_t] for ly in layers], dim=0).reshape(L * M * C, HV)
        # A_log/dt_bias differ per layer: expand each layer's params across its M*C rows so the single
        # eager prep computes every layer with its own parameters.
        A_log = torch.cat([ly.A_log.expand(M * C, HV).reshape(M * C, HV) for ly in layers], dim=0)
        dt_bias = torch.cat([ly.dt_bias.expand(M * C, HV).reshape(M * C, HV) for ly in layers], dim=0)
        init = entry_read_stacked(layers, rows_b, rows_t)
    else:
        k_raw, v, a_raw, b_raw, init, A_log, dt_bias = copy_plan.pack(rows_t)
    k, g, beta = native_matched_prep(k_raw, a_raw, b_raw, A_log, dt_bias)
    g = g.reshape(1, L * M * C, HV)
    beta = beta.reshape(1, L * M * C, HV)
    cu = torch.arange(0, (L * M + 1) * C, C, dtype=torch.int32, device=dev)
    # Uniform grid (L*M sequences of exactly C): hand the lengths in so the chunk metadata is built on
    # the host instead of through the vendored device read-back, which also keeps a `.tolist()` sync out
    # of a driver designed to have none.
    _h, final, _ci = chunk_boundary_states(
        None, k, v, g, beta, cu, C, initial_state=init, output_final_state=True, lens=[C] * (L * M)
    )
    final = final.to(torch.float32)  # [L*M, HV, V, K]
    snap = final.to(torch.bfloat16).to(torch.float32)
    row_pos_updates = dict(zip(rows_b, poss))
    if copy_plan is None:
        entry_write_stacked(layers, rows_b, rows_t, final)
        for j, ly in enumerate(layers):
            ly.ssm_state[ly.state_rows(rows_t)] = snap[j * M : (j + 1) * M]
            ly._entry_pos.update(row_pos_updates)
    else:
        copy_plan.write(rows_t, final, snap)
        for ly in layers:
            ly._entry_pos.update(row_pos_updates)
    return M


def cs_arena_specs(*, rows, C, HV, K, V, Hk, dt, gdt, conv_shape, include_causal_wy: bool = False) -> list:
    """``[(attr, shape, dtype), ...]`` for the chunk-synced DEVICE arena, in allocation order.

    Extracted from ``ChunkSyncedGDN.__init__`` so allocation order remains explicit.
    When ``include_causal_wy`` is True (SM100 Causal-WY C=64), legacy CPR ``ssm_state``
    and raw open-chunk buffers (``k_buf``/``v_buf``/``g_buf``/``b_buf``) are omitted
    from the arena and aliased to ``entry_state`` / ``CausalWyDecodeState`` storage.
    """
    if include_causal_wy:
        from .causal_wy_decode import CausalWyDecodeState

        return [
            ("conv_state", tuple(conv_shape), dt),
            ("entry_state", (rows, HV, V, K), torch.float32),
            *CausalWyDecodeState.arena_specs(rows=rows, Hk=Hk, Hv=HV),
        ]
    return [
        ("ssm_state", (rows, HV, V, K), torch.float32),
        ("conv_state", tuple(conv_shape), dt),
        ("entry_state", (rows, HV, V, K), torch.float32),
        ("k_buf", (rows, C, Hk, K), dt),
        ("v_buf", (rows, C, HV, V), dt),
        ("g_buf", (rows, C, HV), gdt),
        ("b_buf", (rows, C, HV), dt),
    ]


def build_chunk_synced_gdn(*, max_num_seqs: int, chunk_size: int, **kw) -> "ChunkSyncedGDN":
    """Build a :class:`ChunkSyncedGDN` sized by the scheduler's concurrency cap."""
    return ChunkSyncedGDN(capacity=max_num_seqs, chunk_size=chunk_size, **kw)


class ChunkSyncedGDN(RecurrentGDN):
    """RecurrentGDN + per-slot open-chunk buffers, fp32 entry states, and the boundary resync."""

    _entry_state_dev = None

    def state_rows(self, rows: torch.Tensor) -> torch.Tensor:
        """Map active-workspace rows to state storage; private callers use identity.

        The native vLLM frontend overrides only this addressing operation. Its
        conv/running/entry tensors are engine pages, while open tails are sized
        by active-request capacity. The CPR arithmetic is shared unchanged.
        """
        return rows

    def decode_state_rows(self, slots, rows32):
        return rows32

    @property
    def entry_state(self) -> torch.Tensor:
        """The fp32 boundary chain, ``[rows, HV, V, K]``.

        A view into the chunk-synced device arena.
        """
        return self._entry_state_dev

    @entry_state.setter
    def entry_state(self, t: torch.Tensor) -> None:
        self._entry_state_dev = t

    def __init__(self, *, capacity: int, chunk_size: int, ssm_state=None, conv_state=None, **kw):
        if ssm_state is not None or conv_state is not None:
            raise ValueError(
                "[qwen35-gdn] chunk_synced mode owns its state pool (entry states + open-chunk "
                "buffers live beside it); direct recurrent native state is not supported."
            )
        super().__init__(capacity=capacity, **kw)
        rows = capacity + 1  # row 0 = null, as in the parent pool
        C = int(chunk_size)
        HV, K, V = self.num_v_heads, self.head_k_dim, self.head_v_dim
        dev = self.ssm_state.device
        dt = self.conv_state.dtype  # bf16: the kernels' input dtype
        self.chunk_size = C
        # The fused-sigmoid core evaluates within-chunk scans and the native conv pair handles
        # convolution. Boundary prep is recomputed from buffered raw compressed k and raw a/b.
        # Chunk-synced state remains in the private pool.
        self._native_core = True
        # Open-chunk buffers store raw values (compressed-head k, raw a in the g slot, raw b) and
        # native_matched_prep recomputes the boundary prep from them at resync, as the trainer does.
        # The fp32 entry state is the chunk-pass accumulator at the slot's last crossed boundary; it is
        # what makes the bf16 snapshots exact and must never round through bf16.
        _Hk = self.num_k_heads
        _gdt = dt
        from .causal_wy_prefill import causal_wy_prefill_eligible

        self._causal_wy_mode = causal_wy_prefill_eligible(
            device=dev, dtype=dt, Hk=_Hk, Hv=HV, K=K, V=V, chunk_size=C
        )
        _specs = cs_arena_specs(
            rows=rows,
            C=C,
            HV=HV,
            K=K,
            V=V,
            Hk=_Hk,
            dt=dt,
            gdt=_gdt,
            conv_shape=self.conv_state.shape,
            include_causal_wy=self._causal_wy_mode,
        )
        from .cs_sleep import alloc_cs_arena, register_layer

        _arena = alloc_cs_arena(_specs, dev)
        if _arena is None:
            if self._causal_wy_mode:
                from .causal_wy_decode import CausalWyDecodeState

                self.conv_state = _alloc_state(tuple(self.conv_state.shape), dt, dev)
                self.entry_state = _alloc_state((rows, HV, V, K), torch.float32, dev)
                for _attr, _shape, _dtype in CausalWyDecodeState.arena_specs(
                    rows=rows, Hk=_Hk, Hv=HV
                ):
                    setattr(self, _attr, _alloc_state(_shape, _dtype, dev))
            else:
                self.ssm_state = _alloc_state((rows, HV, V, K), torch.float32, dev)
                self.conv_state = _alloc_state(tuple(self.conv_state.shape), dt, dev)
                self.entry_state = _alloc_state((rows, HV, V, K), torch.float32, dev)
                self.k_buf = _alloc_state((rows, C, _Hk, K), dt, dev)
                self.v_buf = _alloc_state((rows, C, HV, V), dt, dev)
                self.g_buf = _alloc_state((rows, C, HV), _gdt, dev)
                self.b_buf = _alloc_state((rows, C, HV), dt, dev)
            self._flat_arena = None
        else:
            self._flat_arena = _arena.pop("_flat")
            for _name, _t in _arena.items():
                setattr(self, _name, _t)
        if self._causal_wy_mode:
            # Causal-WY never reads or writes legacy CPR running/open-chunk buffers;
            # alias them onto entry_state and CausalWyDecodeState storage so callers
            # inspecting tensor metadata/aliasing incur zero duplicate HBM.
            self.ssm_state = self.entry_state
            self.k_buf = self.cwy_k_buf.view(rows, C, _Hk, K)
            self.v_buf = self.cwy_vb_buf.view(rows, C, HV, V)
            self.g_buf = self.cwy_g_buf.view(dt).reshape(-1)[: rows * C * HV].view(rows, C, HV)
            self.b_buf = self.cwy_b_buf.view(dt).reshape(-1)[: rows * C * HV].view(rows, C, HV)
        # Absolute position (tokens consumed) per row; pos % C is how much of the open chunk is full.
        # Kept out of the sleep arena: it is small, and the wake-time reset rewrites it in lockstep with
        # the host mirrors, so its bytes are restored by sleep rather than dropped.
        self.pos = torch.zeros(rows, dtype=torch.int64, device=dev)
        if self._causal_wy_mode:
            from .causal_wy_decode import CausalWyDecodeState

            self._cwy_state = CausalWyDecodeState.from_owner(
                self, e_pool=self.entry_state, pos=self.pos
            )
        else:
            self._cwy_state = None
        if self._flat_arena is not None:
            register_layer(self, self._flat_arena, capacity)

        # Lazy-resync mode (the CUDA-graph path). Off: decode() detects boundary crossings itself (one
        # host sync per step) and resyncs, self-contained but uncapturable. On: decode() is pure device
        # work, and a host driver that knows every lane's position from the scheduler's metadata calls
        # host_resync() before the step's forward, between graph replays. Bits are identical either way:
        # the resync for the chunk closed at step t may run any time before the lane's next token, and
        # the buffer column it would overwrite at t+1 is written after the pre-forward driver runs.
        self.lazy_resync = False
        # Host mirror: row -> absolute position of its fp32 entry state (the last boundary at which
        # entry_state[row] was set). The driver uses it to fire each boundary exactly once, since
        # prefill may already have resynced a prompt that ended on a boundary.
        self._entry_pos: dict[int, int] = {}
        # Host mirror: row -> highest boundary position already published to vLLM prefix pages.
        self._published_pos: dict[int, int] = {}
        # Host mirror of `pos`, fed from the scheduler-owned arrays by the lazy driver and maintained
        # by prefill/APC/reset; it removes `self.pos[rows].tolist()` from every engine prefill layer.
        # Missing rows fall back to the device read, so callers that bypass the driver still work.
        self._row_pos: dict[int, int] = {}
        # True only after the vLLM lazy driver has supplied scheduler-owned positions. Setting
        # `lazy_resync=True` in an offline harness is not enough: such a caller has no host oracle for
        # non-boundary decode rows and must keep the device-read fallback.
        self._driver_managed = False
        self._native_conv = True
        self._fused_scatter = True
        # Unconditionally enabled; SM100 fused decode + CPR append and Triton split_append guard layout at call time.
        self._fused_split_append = True
        from .ops import gdn_native_prefix_cache_enabled

        self._native_prefix_cache = gdn_native_prefix_cache_enabled()
        self._prefix_cache_conv: torch.Tensor | None = None
        self._prefix_cache_running: torch.Tensor | None = None
        self._prefix_cache_entry: torch.Tensor | None = None
        self._vllm_layer_prefix: str | None = None
        CHUNK_SYNCED_LAYERS.append(self)

    # -- internals ------------------------------------------------------------------------
    def _reset_rows(self, rows) -> None:
        """Zero the chunk-synced side state for rows starting a FRESH prompt.

        ``rows`` is a host list of row indices, not a device tensor: prefill decides freshness on the
        host and every caller already has the list.
        """
        entry_zero(self, rows)
        rows_t = _dev_idx(rows, torch.long, self.pos.device)
        self.pos[rows_t] = 0
        if getattr(self, "_cwy_state", None) is not None:
            self._cwy_state.zero_rows(rows_t)
        published_pos = getattr(self, "_published_pos", None)
        for r in rows:
            self._row_pos[int(r)] = 0
            if published_pos is not None:
                published_pos.pop(int(r), None)

    def _on_row_released(self, row: int) -> None:
        """A released row keeps no chunk-synced side state."""
        self._entry_pos.pop(int(row), None)
        self._row_pos.pop(int(row), None)
        published_pos = getattr(self, "_published_pos", None)
        if published_pos is not None:
            published_pos.pop(int(row), None)

    def note_slot_positions(self, slot_pos) -> None:
        """Mirror scheduler positions for this step's PREFILL rows, host-only.

        ``_row_pos`` is consumed only by ``_prefill_pos0``. Decode advances the device ``pos`` but
        never consumes this mirror, so the engine deliberately omits decode rows from ``slot_pos``.
        ``None`` means the driver could not positively validate the decode/prefill split: clear the
        mirror so a possible continuation takes the exact device-read fallback instead of trusting
        a position that decode may have advanced.

        Calling this method also latches scheduler lifecycle ownership. Once latched, a full pool
        must be relieved by finished/preempted release; ``_assign_many`` may not LRU-evict a mapped
        row because it can belong to a temporarily unscheduled live request.
        """

        self._driver_managed = True
        if slot_pos is None:
            self._row_pos.clear()
            return
        for slot, pos in slot_pos:
            row = self._slot2row.get(int(slot))
            if row is not None:
                self._row_pos[row] = int(pos)

    def _prefill_pos0(self, rows, rows_t=None) -> list[int]:
        """Starting positions from the host mirror, with the old D2H path as exact fallback."""

        if all(int(r) in self._row_pos for r in rows):
            _HOST_BOOKKEEPING_STATS["pos_mirror"] += 1
            return [self._row_pos[int(r)] for r in rows]
        if rows_t is None:
            rows_t = _dev_idx(rows, torch.long, self.pos.device)
        pos0 = [int(v) for v in self.pos[rows_t].tolist()]  # host-sync-ok: exact D2H fallback when host _row_pos mirror misses
        for r, p in zip(rows, pos0):
            self._row_pos[int(r)] = p
        _HOST_BOOKKEEPING_STATS["pos_device_fallback"] += 1
        return pos0

    # -- native vLLM Mamba-align prefix-cache pages ---------------------------------------
    def _prefix_pages_bound(self) -> bool:
        """True iff the required vLLM prefix-cache page views are bound."""
        if self._prefix_cache_conv is None or self._prefix_cache_entry is None:
            return False
        if not getattr(self, "_causal_wy_mode", False) and self._prefix_cache_running is None:
            return False
        return True

    def bind_native_prefix_cache(
        self,
        conv_state: torch.Tensor,
        running_state: torch.Tensor | None,
        entry_state: torch.Tensor,
        *,
        layer_prefix: str,
    ) -> None:
        """Bind this layer's native cacheable ``(conv, [running,] entry)`` page views.

        The views are owned and relocated by vLLM.  SM100 Causal-WY binds the
        compact 2-payload ``(conv, entry)`` pair (``running_state=None``); legacy
        non-SM100 CPR retains 3-payload ``(conv, running, entry)``.
        """

        if not self._native_prefix_cache:
            return
        expected_entry = tuple(self.entry_state.shape[1:])
        expected_conv = tuple(self.conv_state.shape[1:])
        if running_state is None:
            if not getattr(self, "_causal_wy_mode", False):
                raise RuntimeError(
                    "[qwen35-gdn] prefix running page is required outside SM100 Causal-WY mode"
                )
        elif running_state.dtype is not torch.float32 or tuple(running_state.shape[1:]) != expected_entry:
            raise RuntimeError(
                "[qwen35-gdn] prefix running page must be FP32 with shape "
                f"[blocks,{expected_entry}], found {tuple(running_state.shape)} {running_state.dtype}"
            )
        if entry_state.dtype is not torch.float32 or tuple(entry_state.shape[1:]) != expected_entry:
            raise RuntimeError(
                "[qwen35-gdn] prefix entry page must be FP32 with shape "
                f"[blocks,{expected_entry}], found {tuple(entry_state.shape)} {entry_state.dtype}"
            )
        if tuple(conv_state.shape[1:]) != expected_conv:
            raise RuntimeError(
                "[qwen35-gdn] prefix conv page shape mismatch: expected "
                f"[blocks,{expected_conv}], found {tuple(conv_state.shape)}"
            )
        self._prefix_cache_conv = conv_state
        self._prefix_cache_running = running_state
        self._prefix_cache_entry = entry_state
        self._vllm_layer_prefix = str(layer_prefix)

    def adopt_native_prefix_cache(
        self,
        slots_cpu: list[int],
        cache_slots_cpu: list[int],
        positions: list[int],
    ) -> list[int]:
        """Restore cache-hit boundary pages into private mutable rows."""

        if not slots_cpu:
            return []
        if not self._native_prefix_cache or not self._prefix_pages_bound():
            raise RuntimeError("[qwen35-gdn] native prefix-cache pages are not bound")
        if not (len(slots_cpu) == len(cache_slots_cpu) == len(positions)):
            raise RuntimeError("[qwen35-gdn] prefix-cache adoption arrays disagree")
        if any(p <= 0 or p % self.chunk_size for p in positions):
            raise RuntimeError(
                f"[qwen35-gdn] cache hit is not on a canonical C={self.chunk_size} boundary: {positions}"
            )
        rows = self._assign_many(slots_cpu)
        dev = self.entry_state.device
        rows_t = _dev_idx(rows, torch.long, dev)
        cache_t = _dev_idx(cache_slots_cpu, torch.long, dev)
        entry = self._prefix_cache_entry[cache_t]
        entry_write(self, rows, entry)
        if getattr(self, "_cwy_state", None) is not None:
            self._cwy_state.H_pool[rows_t] = entry.to(torch.bfloat16)
        if not getattr(self, "_causal_wy_mode", False):
            self.ssm_state[rows_t] = self._prefix_cache_running[cache_t]
        self.conv_state[rows_t] = self._prefix_cache_conv[cache_t].to(self.conv_state.dtype)
        self.pos[rows_t] = _dev_idx(positions, torch.long, dev)
        published_pos = self.__dict__.setdefault("_published_pos", {})
        for row, pos in zip(rows, positions, strict=True):
            self._row_pos[row] = int(pos)
            self._entry_pos[row] = int(pos)
            published_pos[row] = int(pos)
        NATIVE_PREFIX_CACHE_STATS["adopted_rows"] += len(rows)
        return rows

    def publish_native_boundary_pages(
        self,
        slots_cpu: list[int],
        cache_slots_cpu: list[int],
        positions: list[int],
    ) -> int:
        """Publish already-resynced private rows to vLLM-owned cache pages."""

        if not slots_cpu:
            return 0
        if not self._native_prefix_cache or not self._prefix_pages_bound():
            raise RuntimeError("[qwen35-gdn] native prefix-cache pages are not bound")
        rows: list[int] = []
        for slot, pos in zip(slots_cpu, positions, strict=True):
            row = self._slot2row.get(int(slot))
            if row is None:
                raise RuntimeError(f"[qwen35-gdn] cannot publish unmapped slot {slot}")
            if pos <= 0 or pos % self.chunk_size or self._entry_pos.get(row) != int(pos):
                raise RuntimeError(
                    f"[qwen35-gdn] row {row} is not resynced at boundary {pos}; "
                    f"entry position is {self._entry_pos.get(row)}"
                )
            rows.append(row)
        dev = self.entry_state.device
        rows_t = _dev_idx(rows, torch.long, dev)
        cache_t = _dev_idx(cache_slots_cpu, torch.long, dev)
        self._prefix_cache_entry[cache_t] = self.entry_state[rows_t]
        if self._prefix_cache_running is not None:
            if getattr(self, "_causal_wy_mode", False):
                self._prefix_cache_running[cache_t] = (
                    self.entry_state[rows_t].to(torch.bfloat16).to(torch.float32)
                )
            else:
                self._prefix_cache_running[cache_t] = self.ssm_state[rows_t]
        self._prefix_cache_conv[cache_t] = self.conv_state[rows_t].to(
            self._prefix_cache_conv.dtype
        )
        published_pos = self.__dict__.setdefault("_published_pos", {})
        for row, pos in zip(rows, positions, strict=True):
            published_pos[row] = int(pos)
        NATIVE_PREFIX_CACHE_STATS["decode_boundary_published_rows"] += len(rows)
        return len(rows)

    def _publish_native_prefill_boundaries(
        self,
        cache_state_indices: torch.Tensor | tuple[torch.Tensor | None, tuple[bool, ...]] | None,
        materialized_cache_state_indices,
        x: torch.Tensor,
        conv_before: torch.Tensor | None,
        rows: list[int],
        qsl: list[int],
        pos0: list[int],
        lens: list[int],
        pass_seqs: list[int],
        finals: dict[int, torch.Tensor],
        prev_finals: dict[int, torch.Tensor] | None = None,
    ) -> None:
        """Write canonical prefill boundaries into vLLM-owned pages.

        The ordinary align path ends every relevant scheduler chunk on the
        boundary and therefore supplies ``cache_state_indices`` (either a page
        tensor or a ``(pages_or_none, host_publish_flags)`` pair). Materialized
        non-chunked prefill instead supplies ``(last-reusable, current-running)``
        pages. When the prompt ends exactly on a boundary both are useful: the
        current page receives the final state and the reusable page receives the
        preceding FP32 chain state (vLLM must recompute the prompt's final token).
        """

        if not self._native_prefix_cache:
            return
        pages_bound = self._prefix_pages_bound()
        indices_supplied = (
            cache_state_indices is not None
            or materialized_cache_state_indices is not None
        )
        if (
            materialized_cache_state_indices is None
            and isinstance(cache_state_indices, tuple)
            and cache_state_indices[0] is None
            and not any(cache_state_indices[1])
        ):
            return
        if not pages_bound and not indices_supplied:
            return
        if not pages_bound:
            raise RuntimeError("[qwen35-gdn] native prefix-cache pages are not bound")
        if not indices_supplied or conv_before is None:
            raise RuntimeError("[qwen35-gdn] prefix-cache prefill lacks page indices or initial conv state")
        Wm1 = self.conv_state.shape[-1]
        selected_pages: list[torch.Tensor] = []
        convs: list[torch.Tensor] = []
        entries: list[torch.Tensor] = []
        published_marks: list[tuple[int, int]] = []
        pass_j = {i: j for j, i in enumerate(pass_seqs)}
        prev_finals = prev_finals or {}

        def _conv_at(i: int, boundary: int) -> torch.Tensor:
            rel = boundary - pos0[i]
            if rel == 0:
                return conv_before[i].contiguous()
            s = qsl[i]
            if rel >= Wm1:
                conv = x[s + rel - Wm1 : s + rel].transpose(0, 1).contiguous()
            else:
                conv = torch.cat(
                    (conv_before[i, :, rel:], x[s : s + rel].transpose(0, 1)),
                    dim=-1,
                ).contiguous()
            if conv.shape != self.conv_state.shape[1:]:
                raise RuntimeError(
                    f"[qwen35-gdn] boundary conv shape {tuple(conv.shape)} does not match "
                    f"{tuple(self.conv_state.shape[1:])}"
                )
            return conv

        if materialized_cache_state_indices is None:
            if isinstance(cache_state_indices, tuple):
                cache_pages_t, publish_flags = cache_state_indices
            else:
                cache_pages_t, publish_flags = cache_state_indices, None
            if cache_pages_t is None or len(cache_pages_t) != len(rows):
                raise RuntimeError(
                    "[qwen35-gdn] chunked prefill page plan does not match the prefill batch"
                )
            if publish_flags is not None and len(publish_flags) != len(rows):
                raise RuntimeError(
                    "[qwen35-gdn] chunked prefill publish flags do not match the prefill batch"
                )
            for i in pass_seqs:
                if publish_flags is not None and not publish_flags[i]:
                    continue
                end = pos0[i] + lens[i]
                boundary = end // self.chunk_size * self.chunk_size
                rel = boundary - pos0[i]
                if boundary <= pos0[i] or rel <= 0 or rel > lens[i]:
                    continue
                if publish_flags is not None and end != boundary:
                    raise RuntimeError(
                        f"[qwen35-gdn] chunked prefill boundary {end} is not aligned to C={self.chunk_size}"
                    )
                selected_pages.append(cache_pages_t[i])
                convs.append(_conv_at(i, boundary))
                entries.append(finals[i])
                published_marks.append((rows[i], boundary))
        else:
            cache_pages, current_pages = materialized_cache_state_indices
            if len(cache_pages) != len(rows) or len(current_pages) != len(rows):
                raise RuntimeError(
                    "[qwen35-gdn] materialized prefill page plan does not match "
                    f"the prefill batch: {len(cache_pages)}/{len(current_pages)} vs {len(rows)}"
                )
            C = self.chunk_size
            for i in pass_seqs:
                end = pos0[i] + lens[i]
                latest = end // C * C
                if latest <= pos0[i]:
                    continue
                latest_page = current_pages[i] if end % C == 0 else cache_pages[i]
                selected_pages.append(latest_page)
                convs.append(_conv_at(i, latest))
                entries.append(finals[i])
                published_marks.append((rows[i], latest))

                reusable = (end - 1) // C * C
                if reusable <= pos0[i] or reusable == latest:
                    continue
                j = pass_j[i]
                previous = prev_finals.get(j)
                if previous is None:
                    raise RuntimeError(
                        "[qwen35-gdn] an exact-boundary prefill lacks the FP32 "
                        f"preceding state at {reusable}"
                    )
                page = cache_pages[i]
                selected_pages.append(page)
                convs.append(_conv_at(i, reusable))
                entries.append(previous)

        if not selected_pages:
            return
        cache_t = torch.stack(selected_pages).to(torch.long)
        entries_t = torch.stack(entries, dim=0)
        self._prefix_cache_entry[cache_t] = entries_t
        if self._prefix_cache_running is not None:
            self._prefix_cache_running[cache_t] = entries_t.to(torch.bfloat16).to(torch.float32)
        self._prefix_cache_conv[cache_t] = torch.stack(convs, dim=0).to(
            self._prefix_cache_conv.dtype
        )
        published_pos = self.__dict__.setdefault("_published_pos", {})
        for row, bpos in published_marks:
            published_pos[row] = max(published_pos.get(row, 0), int(bpos))
        NATIVE_PREFIX_CACHE_STATS["prefill_published_rows"] += len(selected_pages)

    # -- boundary checkpoints (host-visible, prefill-only) --------------------------------
    def _apc_prev_finals(self, k, v, g, beta, cu_l, ms, init):
        """fp32 entry states at the boundary one before each pass sequence's last one.

        ``chunk_boundary_states`` exposes intermediate boundaries only as the bf16 snapshots ``h``, and
        resuming a request from a bf16-rounded entry would not reproduce a cold prefill, so the fp32
        value must come from a pass that ends at the boundary being checkpointed. Re-running the same
        pass truncated by one chunk is the cheapest way to get it and leaves the production pass
        untouched. It is exact because the state pass is a chunk-sequential fp32 scan: its final over
        the first m-1 chunks equals its own internal entry to chunk m-1.
        """
        C = self.chunk_size
        sel = [j for j, m in enumerate(ms) if m >= 2]
        if not sel:
            return {}
        dev = k.device
        idx: list[int] = []
        cu2 = [0]
        for j in sel:
            s, e = cu_l[j], cu_l[j + 1] - C
            idx.extend(range(s, e))
            cu2.append(cu2[-1] + (e - s))
        ti = _dev_idx(idx, torch.long, dev)
        sel_t = _dev_idx(sel, torch.long, dev)
        cu2_t = _dev_idx(cu2, torch.int32, dev)
        _h, final, _ci = chunk_boundary_states(
            None,
            k[:, ti],
            v[:, ti],
            g[:, ti],
            beta[:, ti],
            cu2_t,
            C,
            initial_state=init[sel_t],
            output_final_state=True,
            lens=[cu2[a + 1] - cu2[a] for a in range(len(sel))],
        )
        return {j: final[a].to(torch.float32) for a, j in enumerate(sel)}

    # -- lazy-resync driver API (host, pre-forward, outside any CUDA graph) ----------------
    def host_resync(self, slot_pos: list[tuple[int, int]]) -> int:
        """Resync every (engine slot, absolute position) pair that sits on an unserviced boundary.

        Called by the metadata-builder wrap once per decode step, before the forward. ``pos`` is the
        lane's tokens-consumed count, which the scheduler knows on the host, so there is no device
        readback. ``_entry_pos`` dedups against prefill's own boundary handoff and against repeated
        driver calls, so the state pass fires exactly once per boundary per row. Returns rows resynced.
        """
        if getattr(self, "_causal_wy_mode", False):
            # SM100 Causal-WY commits entry_state/H_pool inline inside the decode kernel at j==63;
            # only advance host _entry_pos bookkeeping and never run legacy CPR _resync().
            for slot, pos in slot_pos:
                if pos <= 0 or pos % self.chunk_size:
                    continue
                row = self._slot2row.get(int(slot))
                if row is not None and self._entry_pos.get(row, 0) < pos:
                    self._entry_pos[row] = pos
            return 0
        rows_b = []
        for slot, pos in slot_pos:
            if pos <= 0 or pos % self.chunk_size:
                continue
            row = self._slot2row.get(int(slot))
            if row is None:
                continue
            if self._entry_pos.get(row, 0) >= pos:
                continue  # this boundary was already serviced (by prefill or an earlier call)
            rows_b.append(row)
            self._entry_pos[row] = pos
        if rows_b:
            self._resync(rows_b)
        return len(rows_b)

    def _resync(self, rows) -> None:
        """Boundary resync for rows whose position just reached a multiple of C.

        Re-runs the chunk state pass over each row's full buffer (exactly C tokens) from its fp32 entry
        state, then applies the handoff: running state <- bf16(final) upcast to fp32 (the snapshot the
        trainer's next scan segment loads), entry <- final (the fp32 chain).

        ``rows`` is a host list; the device index tensor the buffer gathers need is built here, once.
        """
        if getattr(self, "_causal_wy_mode", False):
            return
        M = len(rows)
        if M == 0:
            return
        C = self.chunk_size
        dev = self.ssm_state.device
        rows_b = _dev_idx(rows, torch.long, dev)
        v = self.v_buf[rows_b].reshape(1, M * C, self.num_v_heads, self.head_v_dim)
        # Buffers hold raw compressed-head k and raw a/b: recompute the boundary prep eagerly with
        # the same shared function the trainer forward uses.
        from .chunk_synced import native_matched_prep

        k_raw = self.k_buf[rows_b].reshape(1, M * C, self.num_k_heads, self.head_k_dim)
        a_raw = self.g_buf[rows_b].reshape(M * C, self.num_v_heads)
        b_raw = self.b_buf[rows_b].reshape(M * C, self.num_v_heads)
        k, g, beta = native_matched_prep(k_raw, a_raw, b_raw, self.A_log, self.dt_bias)
        g = g.reshape(1, M * C, self.num_v_heads)
        beta = beta.reshape(1, M * C, self.num_v_heads)
        cu = torch.arange(0, (M + 1) * C, C, dtype=torch.int32, device=dev)
        _h, final, _ci = chunk_boundary_states(
            None,
            k,
            v,
            g,
            beta,
            cu,
            C,
            initial_state=entry_read(self, rows),
            output_final_state=True,
            lens=[C] * M,  # uniform grid: host-built chunk metadata (see host_chunk_meta)
        )
        final = final.to(torch.float32)
        self.ssm_state[self.state_rows(rows_b)] = final.to(torch.bfloat16).to(torch.float32)
        entry_write(self, rows, final)

    # -- public API -----------------------------------------------------------------------
    @torch.no_grad()
    def _prefill_causal_wy_post_conv(
        self,
        y: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        *,
        rows: list[int],
        rows_t: torch.Tensor,
        state_rows_t: torch.Tensor,
        qsl: list[int],
        pos0: list[int],
        lens: list[int],
        is_cont: list[bool],
        fresh_rows: list[int],
        fresh_rows_t: torch.Tensor | None = None,
        fresh_state: torch.Tensor | None = None,
        cu: torch.Tensor | None = None,
        output: torch.Tensor | None = None,
        need_prev_finals: bool = False,
        pass_seqs: list[int] | None = None,
        step_shared: dict | None = None,
    ) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        """Execute Causal-WY (C=64) post-conv prefill with direct compact open-tail writeback."""
        from .causal_wy_decode import causal_wy_decode_step
        from .causal_wy_prefill import (
            _DEFAULT_SLAB_L,
            build_varlen_chunk_meta_from_lens,
            causal_wy_prefill_varlen,
        )

        C = self.chunk_size
        dev = y.device
        N = len(rows)
        T = int(y.shape[0])

        if fresh_rows:
            if fresh_rows_t is not None:
                fr_t = fresh_rows_t
            elif step_shared is not None:
                fr_key = ("_cwy_fresh_rows_t", tuple(fresh_rows), dev)
                fr_t = step_shared.get(fr_key)
                if fr_t is None:
                    fr_t = _dev_idx(fresh_rows, torch.long, dev)
                    step_shared[fr_key] = fr_t
            else:
                fr_t = _dev_idx(fresh_rows, torch.long, dev)
            fs_t = fresh_state if fresh_state is not None else self.state_rows(fr_t)
            self.entry_state.index_fill_(0, fs_t, 0.0)
            self._cwy_state.zero_rows(fr_t)
            self.pos.index_fill_(0, fr_t, 0)
            published_pos = getattr(self, "_published_pos", None)
            for r in fresh_rows:
                self._row_pos[int(r)] = 0
                self._entry_pos[int(r)] = 0
                if published_pos is not None:
                    published_pos.pop(int(r), None)

        new_pos = [pos0[i] + lens[i] for i in range(N)]
        all_aligned = all((p % C) == 0 for p in pos0)

        if all_aligned and not need_prev_finals:
            has_init_list = [1 if (c and p > 0) else 0 for c, p in zip(is_cont, pos0)]
            any_init = any(has_init_list)
            # Only pass precomputed chunk_indices/chunk_offsets when T <= _DEFAULT_SLAB_L;
            # above _DEFAULT_SLAB_L leave them None so memory-bounded slab streaming stays active.
            use_precomputed = T <= _DEFAULT_SLAB_L
            cache_key = (
                "_cwy_aligned_meta",
                tuple(lens),
                tuple(has_init_list) if any_init else (),
                tuple(new_pos),
                use_precomputed,
                dev,
            )
            cached = step_shared.get(cache_key) if step_shared is not None else None
            if cached is None:
                if use_precomputed:
                    cu_i32, chunk_indices, chunk_offsets, _ = build_varlen_chunk_meta_from_lens(
                        lens, dev
                    )
                else:
                    cu_i32 = (
                        cu.to(device=dev, dtype=torch.int32).contiguous()
                        if cu is not None
                        else _dev_idx(qsl, torch.int32, dev)
                    )
                    chunk_indices = None
                    chunk_offsets = None
                has_init_t = _dev_idx(has_init_list, torch.int32, dev) if any_init else None
                new_pos_t = _dev_idx(new_pos, torch.long, dev)
                cached = (cu_i32, chunk_indices, chunk_offsets, has_init_t, new_pos_t)
                if step_shared is not None:
                    step_shared[cache_key] = cached
            cu_i32, chunk_indices, chunk_offsets, has_init_t, new_pos_t = cached
            o, _ = causal_wy_prefill_varlen(
                a=a,
                b=b,
                A_log=self.A_log,
                dt_bias=self.dt_bias,
                cu_seqlens=cu_i32,
                Hk=self.num_k_heads,
                Hv=self.num_v_heads,
                y=y,
                lens_host=lens,
                chunk_indices=chunk_indices,
                chunk_offsets=chunk_offsets,
                initial_E=self.entry_state if any_init else None,
                out_E=self.entry_state,
                state_rows=state_rows_t,
                has_initial_state=has_init_t,
                tail_rows=rows_t,
                tail_state=self._cwy_state,
                out=output,
            )
            self.pos[rows_t] = new_pos_t
            for r, np_ in zip(rows, new_pos):
                self._row_pos[r] = np_
                self._entry_pos[r] = np_ // C * C
            return o, {}

        out = (
            output
            if output is not None
            else torch.empty((T, self.num_v_heads, self.head_v_dim), dtype=torch.bfloat16, device=dev)
        )
        dec_steps = [
            min(C - (pos0[i] % C), lens[i]) if (pos0[i] % C) != 0 else 0
            for i in range(N)
        ]
        max_steps = max(dec_steps, default=0)
        for step in range(max_steps):
            active = [i for i in range(N) if step < dec_steps[i]]
            dec_key = (
                "_cwy_dec_step_idx",
                step,
                tuple(qsl[i] + step for i in active),
                tuple(rows[i] for i in active),
                tuple(active),
                dev,
            )
            cached_dec = step_shared.get(dec_key) if step_shared is not None else None
            if cached_dec is None:
                tok_idx = _dev_idx([qsl[i] + step for i in active], torch.long, dev)
                tr_step = _dev_idx([rows[i] for i in active], torch.long, dev)
                act_idx = _dev_idx(active, torch.long, dev)
                cached_dec = (tok_idx, tr_step, act_idx)
                if step_shared is not None:
                    step_shared[dec_key] = cached_dec
            tok_idx, tr_step, act_idx = cached_dec
            sr_step = tr_step.to(torch.int32) if state_rows_t is rows_t else state_rows_t[act_idx].to(torch.int32)
            out_step = causal_wy_decode_step(
                y[tok_idx],
                a[tok_idx],
                b[tok_idx],
                self.A_log,
                self.dt_bias,
                state=self._cwy_state,
                e_pool=self.entry_state,
                tail_rows=tr_step,
                state_rows=sr_step,
                pos_table=self.pos,
                advance_pos=True,
            )
            out[tok_idx] = out_step

        rem_starts = [qsl[i] + dec_steps[i] for i in range(N)]
        rem_seqs = [i for i in range(N) if rem_starts[i] < qsl[i + 1]]
        prev_finals: dict[int, torch.Tensor] = {}

        if rem_seqs:
            if not need_prev_finals:
                rem_lens = [qsl[i + 1] - rem_starts[i] for i in rem_seqs]
                rem_hinit = [1 if (pos0[i] + dec_steps[i]) > 0 else 0 for i in rem_seqs]
                any_rem_init = any(rem_hinit)
                is_contiguous_span = (
                    rem_starts[rem_seqs[0]] == 0
                    and qsl[rem_seqs[-1] + 1] == T
                    and all(
                        rem_starts[rem_seqs[k]] == qsl[rem_seqs[k - 1] + 1]
                        for k in range(1, len(rem_seqs))
                    )
                )
                rem_total = T if is_contiguous_span else sum(rem_lens)
                use_precomputed = rem_total <= _DEFAULT_SLAB_L
                rem_key = (
                    "_cwy_rem_meta",
                    is_contiguous_span,
                    tuple(rem_lens),
                    tuple(rem_hinit) if any_rem_init else (),
                    tuple(rem_seqs),
                    tuple(rows[i] for i in rem_seqs),
                    use_precomputed,
                    dev,
                )
                cached_rem = step_shared.get(rem_key) if step_shared is not None else None
                if cached_rem is None:
                    if use_precomputed:
                        rem_cu_t, rem_cidx, rem_co, _ = build_varlen_chunk_meta_from_lens(
                            rem_lens, dev
                        )
                    else:
                        rem_cu = [0]
                        for rl in rem_lens:
                            rem_cu.append(rem_cu[-1] + rl)
                        rem_cu_t = _dev_idx(rem_cu, torch.int32, dev)
                        rem_cidx = None
                        rem_co = None
                    rem_rows_t = _dev_idx([rows[i] for i in rem_seqs], torch.long, dev)
                    rem_idx_t = _dev_idx(rem_seqs, torch.long, dev)
                    rem_hinit_t = _dev_idx(rem_hinit, torch.int32, dev) if any_rem_init else None
                    cached_rem = (rem_cu_t, rem_cidx, rem_co, rem_rows_t, rem_idx_t, rem_hinit_t)
                    if step_shared is not None:
                        step_shared[rem_key] = cached_rem
                rem_cu_t, rem_cidx, rem_co, rem_rows_t, rem_idx_t, rem_hinit_t = cached_rem
                rem_srows_t = rem_rows_t if state_rows_t is rows_t else state_rows_t[rem_idx_t]
                if is_contiguous_span:
                    causal_wy_prefill_varlen(
                        a=a,
                        b=b,
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        cu_seqlens=rem_cu_t,
                        Hk=self.num_k_heads,
                        Hv=self.num_v_heads,
                        y=y,
                        lens_host=rem_lens,
                        chunk_indices=rem_cidx,
                        chunk_offsets=rem_co,
                        initial_E=self.entry_state if any_rem_init else None,
                        out_E=self.entry_state,
                        state_rows=rem_srows_t,
                        has_initial_state=rem_hinit_t,
                        tail_rows=rem_rows_t,
                        tail_state=self._cwy_state,
                        out=out,
                    )
                else:
                    y_pack = torch.cat([y[rem_starts[i] : qsl[i + 1]] for i in rem_seqs], dim=0)
                    a_pack = torch.cat([a[rem_starts[i] : qsl[i + 1]] for i in rem_seqs], dim=0)
                    b_pack = torch.cat([b[rem_starts[i] : qsl[i + 1]] for i in rem_seqs], dim=0)
                    o_pack, _ = causal_wy_prefill_varlen(
                        a=a_pack,
                        b=b_pack,
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        cu_seqlens=rem_cu_t,
                        Hk=self.num_k_heads,
                        Hv=self.num_v_heads,
                        y=y_pack,
                        lens_host=rem_lens,
                        chunk_indices=rem_cidx,
                        chunk_offsets=rem_co,
                        initial_E=self.entry_state if any_rem_init else None,
                        out_E=self.entry_state,
                        state_rows=rem_srows_t,
                        has_initial_state=rem_hinit_t,
                        tail_rows=rem_rows_t,
                        tail_state=self._cwy_state,
                    )
                    off = 0
                    for i, rl in zip(rem_seqs, rem_lens):
                        out[rem_starts[i] : qsl[i + 1]].copy_(o_pack[off : off + rl])
                        off += rl
            else:
                # Batched path for need_prev_finals=True (prefix-caching prefill):
                # Partition rem_seqs into split_seqs (end_i % C == 0, seq_m_i >= 2, sl_i >= C)
                # and whole_seqs, executing at most 2 batched causal_wy_prefill_varlen calls
                # instead of O(N) per-request Python launches (0-ULP identical per sequence).
                pass_index = {i: j for j, i in enumerate(pass_seqs or [])}
                split_seqs: list[int] = []
                batch1_seqs: list[tuple[int, int, int]] = []  # (i, start, end)
                for i in rem_seqs:
                    s_i, e_i = rem_starts[i], qsl[i + 1]
                    sl_i = e_i - s_i
                    end_i = pos0[i] + lens[i]
                    seq_m_i = ((pos0[i] % C) + lens[i]) // C
                    if end_i % C == 0 and seq_m_i >= 2 and sl_i >= C:
                        split_seqs.append(i)
                        if sl_i > C:
                            batch1_seqs.append((i, s_i, e_i - C))
                    else:
                        batch1_seqs.append((i, s_i, e_i))

                if batch1_seqs:
                    b1_lens = [e_i - s_i for _, s_i, e_i in batch1_seqs]
                    b1_rows_t = _dev_idx([rows[i] for i, _, _ in batch1_seqs], torch.long, dev)
                    b1_srows_t = state_rows_t[_dev_idx([i for i, _, _ in batch1_seqs], torch.long, dev)]
                    b1_hinit = [1 if (pos0[i] + dec_steps[i]) > 0 else 0 for i, _, _ in batch1_seqs]
                    any_b1_init = any(b1_hinit)
                    b1_cu = [0]
                    for bl in b1_lens:
                        b1_cu.append(b1_cu[-1] + bl)
                    b1_cu_t = _dev_idx(b1_cu, torch.int32, dev)
                    import numpy as np

                    b1_idx = torch.from_numpy(
                        np.concatenate([np.arange(s_i, e_i, dtype=np.int64) for _, s_i, e_i in batch1_seqs])
                    ).to(device=dev, non_blocking=True)
                    o_b1, _ = causal_wy_prefill_varlen(
                        a=a.index_select(0, b1_idx),
                        b=b.index_select(0, b1_idx),
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        cu_seqlens=b1_cu_t,
                        Hk=self.num_k_heads,
                        Hv=self.num_v_heads,
                        y=y.index_select(0, b1_idx),
                        lens_host=b1_lens,
                        initial_E=self.entry_state if any_b1_init else None,
                        out_E=self.entry_state,
                        state_rows=b1_srows_t,
                        has_initial_state=_dev_idx(b1_hinit, torch.int32, dev) if any_b1_init else None,
                        tail_rows=b1_rows_t,
                        tail_state=self._cwy_state,
                    )
                    out.index_copy_(0, b1_idx, o_b1)

                if split_seqs:
                    pass_split = [i for i in split_seqs if i in pass_index]
                    if pass_split:
                        ps_sr_t = state_rows_t[_dev_idx(pass_split, torch.long, dev)]
                        snap = self.entry_state[ps_sr_t].clone()
                        for k_idx, i in enumerate(pass_split):
                            prev_finals[pass_index[i]] = snap[k_idx]

                    n_sp = len(split_seqs)
                    b2_lens = [C] * n_sp
                    b2_rows_t = _dev_idx([rows[i] for i in split_seqs], torch.long, dev)
                    b2_srows_t = state_rows_t[_dev_idx(split_seqs, torch.long, dev)]
                    b2_cu_t = _dev_idx(list(range(0, (n_sp + 1) * C, C)), torch.int32, dev)
                    b2_hinit_t = _dev_idx([1] * n_sp, torch.int32, dev)
                    b2_starts_t = _dev_idx([qsl[i + 1] - C for i in split_seqs], torch.long, dev)
                    b2_idx = (b2_starts_t[:, None] + torch.arange(C, dtype=torch.long, device=dev)[None, :]).reshape(-1)
                    o_b2, _ = causal_wy_prefill_varlen(
                        a=a.index_select(0, b2_idx),
                        b=b.index_select(0, b2_idx),
                        A_log=self.A_log,
                        dt_bias=self.dt_bias,
                        cu_seqlens=b2_cu_t,
                        Hk=self.num_k_heads,
                        Hv=self.num_v_heads,
                        y=y.index_select(0, b2_idx),
                        lens_host=b2_lens,
                        initial_E=self.entry_state,
                        out_E=self.entry_state,
                        state_rows=b2_srows_t,
                        has_initial_state=b2_hinit_t,
                        tail_rows=b2_rows_t,
                        tail_state=self._cwy_state,
                    )
                    out.index_copy_(0, b2_idx, o_b2)

        if step_shared is not None:
            pos_key = ("_cwy_new_pos_t", tuple(new_pos), dev)
            new_pos_t = step_shared.get(pos_key)
            if new_pos_t is None:
                new_pos_t = _dev_idx(new_pos, torch.long, dev)
                step_shared[pos_key] = new_pos_t
        else:
            new_pos_t = _dev_idx(new_pos, torch.long, dev)
        self.pos[rows_t] = new_pos_t
        for r, np_ in zip(rows, new_pos):
            self._row_pos[r] = np_
            self._entry_pos[r] = np_ // C * C
        return out, prev_finals

    @torch.no_grad()
    def _prefill_native(
        self,
        slots,
        slots_cpu,
        x,
        a,
        b,
        qsl,
        has_initial_state=None,
        conv_metadata=None,
        prefill_query_start_loc=None,
        cache_state_indices=None,
        materialized_cache_state_indices=None,
        step_shared: dict | None = None,
    ):
        """v2 prefill: native conv fn + matched-prep boundary pass + segmented fused-core scan.

        Same slot bookkeeping, segment grid and bf16-snapshot/fp32-chain handoff as the v1 ``prefill``
        below; only the composition differs -- raw q/k/a/b drive the fused core, and the boundary pass
        consumes ``native_matched_prep`` of the raw buffered values.
        """
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import causal_conv1d_fn

        from .chunk_synced import native_matched_prep
        from .ops import gdn_native_core_kernel

        N = len(slots_cpu)
        dev = x.device
        C = self.chunk_size
        is_cont = self._continuation_mask(slots_cpu, has_initial_state)
        # One batched claim for all N prompts: one slot-map flush, one LRU host read, one clock
        # scatter. Nothing between here and the end of this forward reads the device slot map
        # (``_continuation_mask`` reads the host mirror and runs first; ``_rows`` is decode-only and
        # decode precedes prefill in a mixed batch), so this is inside the flush's ordering contract.
        rows = self._assign_many(slots_cpu)
        rows_key = tuple(rows)
        if step_shared is not None:
            rt_key = ("_cwy_rows_t", rows_key, dev)
            rows_t = step_shared.get(rt_key)
            if rows_t is None:
                rows_t = _dev_idx(rows, torch.long, dev)
                step_shared[rt_key] = rows_t
        else:
            rows_t = _dev_idx(rows, torch.long, dev)

        state_rows = self.state_rows(rows_t)

        skip_prefix_publish = (
            materialized_cache_state_indices is None
            and isinstance(cache_state_indices, tuple)
            and cache_state_indices[0] is None
            and not any(cache_state_indices[1])
        )
        conv_before = None
        if (
            self._native_prefix_cache
            and self._prefix_cache_conv is not None
            and not skip_prefix_publish
        ):
            conv_before = self.conv_state[state_rows].clone()
            fresh = [i for i, c in enumerate(is_cont) if not c]
            if fresh:
                if step_shared is not None:
                    fi_key = ("_cwy_fresh_idx", tuple(fresh), dev)
                    fresh_t = step_shared.get(fi_key)
                    if fresh_t is None:
                        fresh_t = _dev_idx(fresh, torch.long, dev)
                        step_shared[fi_key] = fresh_t
                else:
                    fresh_t = _dev_idx(fresh, torch.long, dev)
                conv_before.index_fill_(0, fresh_t, 0)

        if state_rows is rows_t and step_shared is not None:
            r32_key = ("_cwy_rows32", rows_key, dev)
            rows32 = step_shared.get(r32_key)
            if rows32 is None:
                rows32 = state_rows.to(torch.int32)
                step_shared[r32_key] = rows32
        else:
            rows32 = state_rows.to(torch.int32)
        cu = prefill_query_start_loc
        if cu is None:
            if step_shared is not None:
                cu_key = ("_cwy_cu_i32", tuple(qsl), dev)
                cu = step_shared.get(cu_key)
                if cu is None:
                    cu = _dev_idx(qsl, torch.int32, dev)
                    step_shared[cu_key] = cu
            else:
                cu = _dev_idx(qsl, torch.int32, dev)
        if step_shared is not None:
            has_key = ("_cwy_has_bool", tuple(is_cont), dev)
            has = step_shared.get(has_key)
            if has is None:
                has = _dev_idx(is_cont, torch.bool, dev)
                step_shared[has_key] = has
        else:
            has = _dev_idx(is_cont, torch.bool, dev)
        y = causal_conv1d_fn(
            x.transpose(0, 1),
            self.conv_weight,
            self.conv_bias,
            activation=self.activation,
            conv_states=self.conv_state,
            has_initial_state=has,
            cache_indices=rows32,
            query_start_loc=cu,
            metadata=conv_metadata,
        ).transpose(0, 1)

        if getattr(self, "_causal_wy_mode", False) and self._cwy_state is not None:
            fresh_rows = [r for r, c in zip(rows, is_cont) if not c]
            lens = [qsl[i + 1] - qsl[i] for i in range(N)]
            cont_indices = [i for i, c in enumerate(is_cont) if c]
            pos0 = [0] * N
            if cont_indices:
                cont_rows = [rows[i] for i in cont_indices]
                cont_pos0 = self._prefill_pos0(cont_rows)
                for i, p in zip(cont_indices, cont_pos0, strict=True):
                    pos0[i] = p
            seq_r = [p % C for p in pos0]
            seq_m = [(seq_r[i] + lens[i]) // C for i in range(N)]
            pass_seqs = [i for i in range(N) if seq_m[i] > 0]
            need_materialized_prev = (
                materialized_cache_state_indices is not None
                and any((pos0[i] + lens[i]) % C == 0 and seq_m[i] >= 2 for i in pass_seqs)
            )
            o_cwy, prev_cwy = self._prefill_causal_wy_post_conv(
                y,
                a,
                b,
                rows=rows,
                rows_t=rows_t,
                state_rows_t=state_rows,
                qsl=qsl,
                pos0=pos0,
                lens=lens,
                is_cont=is_cont,
                fresh_rows=fresh_rows,
                cu=cu,
                need_prev_finals=need_materialized_prev,
                pass_seqs=pass_seqs,
                step_shared=step_shared,
            )
            finals_cwy: dict[int, torch.Tensor] = {}
            if (
                pass_seqs
                and not skip_prefix_publish
                and (cache_state_indices is not None or materialized_cache_state_indices is not None)
            ):
                for i in pass_seqs:
                    finals_cwy[i] = self.entry_state[rows[i]]
            self._publish_native_prefill_boundaries(
                cache_state_indices,
                materialized_cache_state_indices,
                x,
                conv_before,
                rows,
                qsl,
                pos0,
                lens,
                pass_seqs,
                finals_cwy,
                prev_cwy,
            )
            return o_cwy

        # One launch for the three column slices and the alpha/beta compaction ``gdn_layer_core``
        # deferred here; ``a``/``b`` are not read before this point, so the deferral is a pure move.
        q, k, v, a, b = self._split_qkv_raw(y, a, b)

        fresh_rows = [r for r, c in zip(rows, is_cont) if not c]
        if fresh_rows:
            fr = _dev_idx(fresh_rows, torch.long, dev)
            self.ssm_state[self.state_rows(fr)] = 0.0
            self._reset_rows(fresh_rows)

        lens = [qsl[i + 1] - qsl[i] for i in range(N)]
        pos0 = self._prefill_pos0(rows, rows_t)
        for i, (p, c) in enumerate(zip(pos0, is_cont)):
            if not c and p != 0:
                raise RuntimeError(f"[qwen35-gdn] fresh row {rows[i]} has pos {p}")

        seq_r = [p % C for p in pos0]
        seq_m = [(seq_r[i] + lens[i]) // C for i in range(N)]
        pass_seqs = [i for i in range(N) if seq_m[i] > 0]
        snaps: dict[int, torch.Tensor] = {}
        finals: dict[int, torch.Tensor] = {}
        prev: dict[int, torch.Tensor] = {}
        if pass_seqs:
            ks, vs, as_, bs_ = [], [], [], []
            cu_l = [0]
            for i in pass_seqs:
                s = qsl[i]
                r = seq_r[i]
                span = seq_m[i] * C - r
                if r:
                    row = rows[i]
                    ks.append(self.k_buf[row, :r])
                    vs.append(self.v_buf[row, :r])
                    as_.append(self.g_buf[row, :r])
                    bs_.append(self.b_buf[row, :r])
                ks.append(k[s : s + span])
                vs.append(v[s : s + span])
                as_.append(a[s : s + span])
                bs_.append(b[s : s + span])
                cu_l.append(cu_l[-1] + seq_m[i] * C)
            kp = torch.cat(ks, dim=0).unsqueeze(0)
            vp = torch.cat(vs, dim=0).unsqueeze(0)
            ap = torch.cat(as_, dim=0)
            bp = torch.cat(bs_, dim=0)
            kn, g_, beta_ = native_matched_prep(kp, ap, bp, self.A_log, self.dt_bias)
            Tp = kp.shape[1]
            cup = _dev_idx(cu_l, torch.int32, dev)
            init = entry_read(self, [rows[i] for i in pass_seqs])
            h, final, _ci = chunk_boundary_states(
                None,
                kn,
                vp,
                g_.reshape(1, Tp, -1),
                beta_.reshape(1, Tp, -1),
                cup,
                C,
                initial_state=init,
                output_final_state=True,
                lens=[cu_l[j + 1] - cu_l[j] for j in range(len(cu_l) - 1)],
            )
            off = 0
            for j, i in enumerate(pass_seqs):
                snaps[i] = h[0, off : off + seq_m[i]]
                finals[i] = final[j].to(torch.float32)
                off += seq_m[i]
            need_materialized_prev = (
                materialized_cache_state_indices is not None
                and any(
                    (pos0[i] + lens[i]) % C == 0 and seq_m[i] >= 2
                    for i in pass_seqs
                )
            )
            if need_materialized_prev:
                ms = [seq_m[i] for i in pass_seqs]
                prev = self._apc_prev_finals(kn, vp, g_.reshape(1, Tp, -1), beta_.reshape(1, Tp, -1), cu_l, ms, init)

        # (2) Segment grid and state pool. All index construction is host python/numpy; the device
        # sees a handful of batched ops. Pool row order is free, since the kernel reads explicit
        # state_indices:
        #   row 0          null | rows 1..N   first-segment inits (running fp32 states, one gather)
        #   next n_snap    the boundary pass's bf16 snapshots (h) upcast, one cat
        #   next P         bf16(final).fp32 per pass sequence (the new open chunk's entry)
        P = len(pass_seqs)
        finals_t = torch.stack([finals[i] for i in pass_seqs], dim=0) if P else None  # [P,...] fp32
        snap_base = 1 + N
        n_snap = int(sum(seq_m[i] for i in pass_seqs))
        final_base = snap_base + n_snap
        pool_parts = [
            torch.zeros(1, *self.ssm_state.shape[1:], dtype=torch.float32, device=dev),
            self.ssm_state[state_rows],
        ]
        snap_off: dict[int, int] = {}
        final_row_of: dict[int, int] = {}
        if P:
            off = 0
            for j, i in enumerate(pass_seqs):
                snap_off[i] = snap_base + off
                off += seq_m[i]
                final_row_of[i] = final_base + j
            pool_parts.append(torch.cat([snaps[i] for i in pass_seqs], dim=0).to(torch.float32))
            pool_parts.append(finals_t.to(torch.bfloat16).to(torch.float32))
        pool = torch.cat(pool_parts, dim=0)

        seg_cu = [0]
        seg_rows: list[int] = []
        seg_last_of_seq: list[int] = []  # POOL row holding each sequence's LAST segment exit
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
            seg_last_of_seq.append(seg_rows[-1])
        M = len(seg_rows)
        cu_seg = _dev_idx(seg_cu, torch.int32, dev)
        seg_lens = np.diff(np.asarray(seg_cu, dtype=np.int64))
        Tmax = int(seg_lens.max())
        pad = max(64, 1 << (Tmax - 1).bit_length())
        idx_np = np.zeros((M, pad), dtype=np.int32)
        rows_np = np.asarray(seg_rows, dtype=np.int32)
        idx_np[:, 0] = rows_np
        idx_np[np.arange(M), seg_lens - 1] = rows_np
        idx = torch.from_numpy(idx_np).to(dev, non_blocking=True)[:, :Tmax]
        o = gdn_native_core_kernel(
            q.unsqueeze(0),
            k.unsqueeze(0),
            v.unsqueeze(0),
            a,
            b,
            self.A_log,
            self.dt_bias,
            ssm_state=pool,
            state_indices=idx,
            cu_seqlens=cu_seg,
        )

        # (3) Handoff. Each segment stored its exit at its own pool row, so a sequence's running state
        # is pool[its last segment row]. Sequences ending exactly on a boundary must instead take
        # bf16(final), and seg_last_of_seq does not already point there (their last segment row is a
        # snapshot row whose exit the kernel's store overwrote), so they are selected explicitly.
        r2_np = (np.asarray(seq_r, dtype=np.int64) + np.asarray(lens, dtype=np.int64)) % C
        exits = pool[_dev_idx(seg_last_of_seq, torch.long, dev)]
        if P:
            entry_write(self, [rows[i] for i in pass_seqs], finals_t)
            snap_final = finals_t.to(torch.bfloat16).to(torch.float32)
            boundary = [i for i in pass_seqs if lens[i] > 0 and r2_np[i] == 0]
            if boundary:
                bsel = _dev_idx([pass_seqs.index(i) for i in boundary], torch.long, dev)
                bpos = _dev_idx(boundary, torch.long, dev)
                exits = exits.clone()
                exits[bpos] = snap_final[bsel]
        self.ssm_state[state_rows] = exits
        # Open-chunk buffer tails: flattened (row, col, src) triples, one batched index_put each.
        tail_rows: list[int] = []
        tail_cols: list[int] = []
        tail_src: list[int] = []
        for i in range(N):
            r2 = int(r2_np[i])
            if r2:
                new_tail = min(r2, lens[i])
                base = r2 - new_tail
                e = qsl[i + 1]
                tail_rows.extend([rows[i]] * new_tail)
                tail_cols.extend(range(base, r2))
                tail_src.extend(range(e - new_tail, e))
        if tail_rows:
            tr = _dev_idx(tail_rows, torch.long, dev)
            tc = _dev_idx(tail_cols, torch.long, dev)
            ts = _dev_idx(tail_src, torch.long, dev)
            self.k_buf[tr, tc] = k[ts]
            self.v_buf[tr, tc] = v[ts]
            self.g_buf[tr, tc] = a[ts].to(self.g_buf.dtype)
            self.b_buf[tr, tc] = b[ts].to(self.b_buf.dtype)
        # self.pos is int64 (see __init__); index_put casts to the destination dtype either way.
        self.pos[rows_t] = _dev_idx([pos0[i] + lens[i] for i in range(N)], torch.long, dev)
        for i in range(N):
            self._row_pos[rows[i]] = pos0[i] + lens[i]
            self._entry_pos[rows[i]] = (pos0[i] + lens[i]) // C * C
        self._publish_native_prefill_boundaries(
            cache_state_indices,
            materialized_cache_state_indices,
            x,
            conv_before,
            rows,
            qsl,
            pos0,
            lens,
            pass_seqs,
            finals,
            prev,
        )
        return o[0]

    @torch.no_grad()
    def prefill(
        self,
        slots,
        slots_cpu,
        x,
        a,
        b,
        qsl,
        has_initial_state=None,
        conv_metadata=None,
        prefill_query_start_loc=None,
        cache_state_indices=None,
        materialized_cache_state_indices=None,
        step_shared: dict | None = None,
    ):
        """Prefill via the canonical chunk-synced forward; leaves decode-compatible slot state.

        Handles fresh prompts and chunked-prefill continuations (a slot already in the map resumes
        from its running state, entry state, and open-chunk buffer -- a mid-chunk prefill stop and a
        decode mid-chunk are the same state by construction).
        """
        return self._prefill_native(
            slots,
            slots_cpu,
            x,
            a,
            b,
            qsl,
            has_initial_state,
            conv_metadata,
            prefill_query_start_loc,
            cache_state_indices,
            materialized_cache_state_indices,
            step_shared=step_shared,
        )

    @torch.no_grad()
    def decode(self, slots, x, a, b, *, output=None):
        """One decode step for N requests, plus buffer append and boundary resync where crossed.

        The eager form reads the crossing mask back to the host, so it does not capture into a CUDA
        graph. With ``lazy_resync`` on that branch is skipped entirely -- decode becomes pure device
        work and captures -- and the pre-forward host driver services boundaries between replays.
        """
        N = x.shape[0]
        if output is not None:
            from .output import validate_decode_output

            validate_decode_output(
                output, (N, self.num_v_heads, self.head_v_dim), x, a, b, slots,
                self.conv_state, self.ssm_state, self.entry_state,
                self.k_buf, self.v_buf, self.g_buf, self.b_buf, self.pos,
                self.conv_weight, self.conv_bias, self.A_log, self.dt_bias,
            )
        # One launch for the slot->row chain and both widths; the ATen form is five single-block
        # kernels per layer inside the captured graph.
        rows, rows32 = self._rows_pair(slots)
        C = self.chunk_size

        # Native pages and request-local open tails have different indices.
        # Keep the engine's physical state index on all conv/recurrent loads.
        state_rows32 = self.decode_state_rows(slots, rows32)
        history_appended = False

        # Native conv update plus the fused_sigmoid core against our own pool, with the raw k/a/b
        # buffered for the matched-prep boundary pass. Note causal_conv1d_update writes its output
        # into ``x`` in place, so callers must not reuse ``x`` after this call.
        from vllm.model_executor.layers.mamba.ops.causal_conv1d import (
            causal_conv1d_update,
        )

        from .ops import gdn_native_core_kernel

        y = causal_conv1d_update(
            x,
            self.conv_state,
            self.conv_weight,
            self.conv_bias,
            self.activation,
            conv_state_indices=state_rows32,
        )
        if getattr(self, "_causal_wy_mode", False) and self._cwy_state is not None:
            from .causal_wy_decode import causal_wy_decode_eligible, causal_wy_decode_step

            if causal_wy_decode_eligible(
                y,
                a,
                b,
                self.A_log,
                self.dt_bias,
                e_pool=self.entry_state,
                Hk=self.num_k_heads,
                Hv=self.num_v_heads,
            ):
                if not self._native:
                    self._clock += 1
                o = causal_wy_decode_step(
                    y,
                    a,
                    b,
                    self.A_log,
                    self.dt_bias,
                    state=self._cwy_state,
                    e_pool=self.entry_state,
                    tail_rows=rows,
                    state_rows=state_rows32,
                    pos_table=self.pos,
                    last_used=self.last_used if not self._native else None,
                    clock=self._clock if not self._native else None,
                    output=output,
                    advance_pos=True,
                )
                if not self.lazy_resync:  # host-sync-ok: uncapturable non-lazy fallback; inline j==63 already committed E/H
                    crossed = (rows > 0) & (self.pos[rows] % C == 0)
                    if bool(crossed.any().item()):
                        rows_b = rows[crossed]
                        for r, p_val in zip(rows_b.tolist(), self.pos[rows_b].tolist()):
                            self._entry_pos[r] = p_val
                if not self.lazy_resync or not self._driver_managed:
                    self._row_pos.clear()
                return output if output is not None else o
            raise RuntimeError(
                "[qwen35-gdn] Causal-WY decode layer received ineligible decode inputs; "
                "refusing fallback to legacy CPR over aliased Causal-WY buffers"
            )
        fused_decode_out = None
        if (getattr(self, "_fused_split_append", False)
                and y.dtype == a.dtype == b.dtype == self.k_buf.dtype
                == self.v_buf.dtype == self.g_buf.dtype == self.b_buf.dtype == torch.bfloat16
                and y.stride(-1) == a.stride(-1) == b.stride(-1) == 1):
            if not self._native:
                self._clock += 1
            if y.is_cuda:
                from .cute_decode_fused import maybe_cute_decode_fused

                fused_decode_out = maybe_cute_decode_fused(
                    y, a, b, self.A_log, self.dt_bias,
                    ssm_state=self.ssm_state,
                    state_indices=state_rows32,
                    rows=rows,
                    pos=self.pos,
                    k_buf=self.k_buf,
                    v_buf=self.v_buf,
                    g_buf=self.g_buf,
                    b_buf=self.b_buf,
                    last_used=self.last_used if not self._native else None,
                    clock=self._clock if not self._native else None,
                    output=output,
                )
            if fused_decode_out is not None:
                o = fused_decode_out
                history_appended = True
                buf_k = buf_g = buf_b = None
            else:
                from .fused_split_append import split_append

                q, k, v, a, b = split_append(
                    y, a, b, rows, self.pos, self.k_buf, self.v_buf, self.g_buf, self.b_buf,
                    last_used=self.last_used if not self._native else None,
                    clock=self._clock if not self._native else None,
                )
                history_appended = True
        else:
            q, k, v, a, b = self._split_qkv_raw(y, a, b)
        if fused_decode_out is None:
            o = gdn_native_core_kernel(
                q.unsqueeze(1),
                k.unsqueeze(1),
                v.unsqueeze(1),
                a,
                b,
                self.A_log,
                self.dt_bias,
                ssm_state=self.ssm_state,
                state_indices=state_rows32,
                cu_seqlens=None,
                output=None if output is None else output.unsqueeze(1),
            )
            o = o[:, 0]
            buf_k, buf_g, buf_b = k, a, b  # raw values; the resync recomputes the prep

        # Append this token to the open-chunk buffer, with the same values the boundary pass consumes.
        # Row 0 absorbs padded/null lanes' writes; its buffer is garbage no live request reads.
        if not history_appended:
            stamp_in_scatter = not self._native
            if stamp_in_scatter:
                # Hoisted above the scatter so the fused kernel can carry the last_used stamp with it;
                # nothing between here and the bottom of this method reads `_clock` or `last_used`.
                self._clock += 1
            # One launch for all four buffer writes, the pos advance and the LRU stamp. Pure data
            # movement and capture-safe.
            from .cs_scatter import cs_buffer_scatter

            cs_buffer_scatter(
                buf_k.to(self.k_buf.dtype),
                v.to(self.v_buf.dtype),
                buf_g.to(self.g_buf.dtype),
                buf_b.to(self.b_buf.dtype),
                rows,
                self.pos,
                self.k_buf,
                self.v_buf,
                self.g_buf,
                self.b_buf,
                C,
                last_used=self.last_used if stamp_in_scatter else None,
                clock=self._clock if stamp_in_scatter else None,
            )

        if not self.lazy_resync:  # host-sync-ok: uncapturable non-lazy fallback; production uses lazy_resync=True
            # Self-contained boundary resync; host-syncs the crossing mask and is therefore
            # uncapturable. The lazy path skips it: the pre-forward host driver already serviced any
            # boundary before this step's forward and will service the one this token closes before the
            # next. This branch syncs anyway, so recomputing the liveness mask here is free.
            crossed = (rows > 0) & (self.pos[rows] % C == 0)
            if bool(crossed.any().item()):
                rows_b = rows[crossed]
                # This branch already host-syncs, so reading the crossing rows to the host costs
                # nothing new, and the entry state is addressed by host row list either way.
                rows_l = rows_b.tolist()
                # A row can appear at most once per step (one token per request per decode step).
                self._resync(rows_l)
                # Keep the host mirror true so a later switch to the lazy driver cannot double-fire.
                for r, p in zip(rows_l, self.pos[rows_b].tolist()):
                    self._entry_pos[r] = p

        # An offline harness may set `lazy_resync=True` and call `host_resync` only at boundaries;
        # without the installed driver it has no scheduler-authoritative prefill position mirror.
        if not self.lazy_resync or not self._driver_managed:
            self._row_pos.clear()
        if output is not None:
            return output
        return o
