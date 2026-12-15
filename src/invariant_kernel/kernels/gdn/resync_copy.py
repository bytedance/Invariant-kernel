# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Batch native-page CPR resync movement; no state-pass arithmetic.

The owner must rebuild this descriptor after binding/replacing allocations or
refreshing weight references. Page-map *contents* remain dynamic device inputs.
History and state values from different layers are never combined numerically.
"""
from __future__ import annotations

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100


@triton.jit
def _read_tail(D, Rows, Out, layer, off, M, COL: tl.constexpr,
               SIZE: tl.constexpr, BLOCK: tl.constexpr):
    ptr = tl.load(D + layer * 11 + COL).to(tl.pointer_type(tl.uint16))
    row = tl.load(Rows + off // SIZE, off < M * SIZE, 0)
    value = tl.load(ptr + row * SIZE + off % SIZE, off < M * SIZE, 0)
    tl.store(Out.to(tl.pointer_type(tl.uint16)) + layer * M * SIZE + off,
             value, off < M * SIZE)


@triton.jit(do_not_specialize=["M"])
def _gather_resync(D, Rows, K, V, A, B, Entry, ALog, Bias, M,
                   KS: tl.constexpr, VS: tl.constexpr, GS: tl.constexpr,
                   SS: tl.constexpr, HV: tl.constexpr,
                   A32: tl.constexpr, D32: tl.constexpr, BLOCK: tl.constexpr):
    tile = tl.program_id(0).to(tl.int64)
    # Widen before multiplying: stacked FP32 states can exceed 2**31 elements
    # even when each individual layer and request allocation is smaller.
    layer = tl.program_id(1).to(tl.int64)
    nk = tl.cdiv(M * KS, BLOCK)
    nv = tl.cdiv(M * VS, BLOCK)
    ng = tl.cdiv(M * GS, BLOCK)
    ns = tl.cdiv(M * SS, BLOCK)
    x = tl.arange(0, BLOCK).to(tl.int64)
    if tile < nk:
        _read_tail(D, Rows, K, layer, tile * BLOCK + x, M, 0, KS, BLOCK)
    elif tile < nk + nv:
        _read_tail(D, Rows, V, layer, (tile - nk) * BLOCK + x, M, 1, VS, BLOCK)
    elif tile < nk + nv + ng:
        _read_tail(D, Rows, A, layer, (tile - nk - nv) * BLOCK + x, M, 2, GS, BLOCK)
    elif tile < nk + nv + 2 * ng:
        _read_tail(D, Rows, B, layer, (tile - nk - nv - ng) * BLOCK + x, M, 3, GS, BLOCK)
    elif tile < nk + nv + 2 * ng + ns:
        off = (tile - nk - nv - 2 * ng) * BLOCK + x
        row = tl.load(Rows + off // SS, off < M * SS, 0)
        mapping = tl.load(D + layer * 11 + 6).to(tl.pointer_type(tl.int64))
        page = tl.load(mapping + row, off < M * SS, 0)
        entry_ptr = tl.load(D + layer * 11 + 4).to(tl.pointer_type(tl.uint32))
        stride = tl.load(D + layer * 11 + 9)
        entry_value = tl.load(entry_ptr + page * stride + off % SS, off < M * SS, 0)
        tl.store(Entry.to(tl.pointer_type(tl.uint32)) + layer * M * SS + off,
                 entry_value, off < M * SS)
    elif tile < nk + nv + 3 * ng + ns:
        off = (tile - nk - nv - 2 * ng - ns) * BLOCK + x
        alog_ptr = tl.load(D + layer * 11 + 7)
        if A32:
            alog_value = tl.load(alog_ptr.to(tl.pointer_type(tl.uint32)) + off % HV,
                            off < M * GS, 0)
            tl.store(ALog.to(tl.pointer_type(tl.uint32)) + layer * M * GS + off,
                     alog_value, off < M * GS)
        else:
            alog_value = tl.load(alog_ptr.to(tl.pointer_type(tl.uint16)) + off % HV,
                            off < M * GS, 0)
            tl.store(ALog.to(tl.pointer_type(tl.uint16)) + layer * M * GS + off,
                     alog_value, off < M * GS)
    else:
        off = (tile - nk - nv - 3 * ng - ns) * BLOCK + x
        bias_ptr = tl.load(D + layer * 11 + 8)
        if D32:
            bias_value = tl.load(bias_ptr.to(tl.pointer_type(tl.uint32)) + off % HV,
                            off < M * GS, 0)
            tl.store(Bias.to(tl.pointer_type(tl.uint32)) + layer * M * GS + off,
                     bias_value, off < M * GS)
        else:
            bias_value = tl.load(bias_ptr.to(tl.pointer_type(tl.uint16)) + off % HV,
                            off < M * GS, 0)
            tl.store(Bias.to(tl.pointer_type(tl.uint16)) + layer * M * GS + off,
                     bias_value, off < M * GS)


@triton.jit(do_not_specialize=["M"])
def _scatter_resync(D, Rows, Final, Snapshot, M, SS: tl.constexpr, BLOCK: tl.constexpr):
    layer = tl.program_id(1).to(tl.int64)
    off = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    row = tl.load(Rows + off // SS, off < M * SS, 0)
    mapping = tl.load(D + layer * 11 + 6).to(tl.pointer_type(tl.int64))
    page = tl.load(mapping + row, off < M * SS, 0)
    ep = tl.load(D + layer * 11 + 4).to(tl.pointer_type(tl.uint32))
    rp = tl.load(D + layer * 11 + 5).to(tl.pointer_type(tl.uint32))
    es = tl.load(D + layer * 11 + 9)
    rs = tl.load(D + layer * 11 + 10)
    f = tl.load(Final.to(tl.pointer_type(tl.uint32)) + layer * M * SS + off,
                off < M * SS, 0)
    snap = tl.load(Snapshot.to(tl.pointer_type(tl.uint32)) + layer * M * SS + off,
                   off < M * SS, 0)
    tl.store(ep + page * es + off % SS, f, off < M * SS)
    tl.store(rp + page * rs + off % SS, snap, off < M * SS)


class NativeResyncCopies:
    """Lifetime-bound pointer table for independent native GDN layers.

    ``rows`` are unique live request-tail rows, supplied by the existing host
    driver. Each layer's native group maps those rows to unique writable pages.
    Null/inactive pages are not addressed. The owner retains all allocations.
    """

    def __init__(self, layers, *, block=1024):
        self.layers = tuple(layers)
        if not layers or block not in (512, 1024, 2048):
            raise ValueError("Native resync requires layers and a supported copy tile")
        self.block = block
        first = layers[0]
        self.device = first.ssm_state.device
        self.c, self.hk, self.hv, self.k, self.v = (
            first.chunk_size, first.num_k_heads, first.num_v_heads,
            first.head_k_dim, first.head_v_dim,
        )
        self.a_dtype, self.d_dtype = first.A_log.dtype, first.dt_bias.dtype
        if self.device.type != "cuda" or self.c != 64:
            raise ValueError("Native resync copy candidate requires CUDA and C64")
        records = []
        self._references = []
        self._generations = tuple(getattr(s, "_resync_copy_generation", 0) for s in self.layers)
        for state in self.layers:
            shape = (state.chunk_size, state.num_k_heads, state.num_v_heads,
                     state.head_k_dim, state.head_v_dim)
            if shape != (self.c, self.hk, self.hv, self.k, self.v) or not state._native_core:
                raise ValueError("Native resync layers must have one native geometry")
            tails = (state.k_buf, state.v_buf, state.g_buf, state.b_buf)
            expected = ((self.c, self.hk, self.k), (self.c, self.hv, self.v),
                        (self.c, self.hv), (self.c, self.hv))
            for tensor, suffix in zip(tails, expected, strict=True):
                if (tensor.device != self.device or tensor.dtype != torch.bfloat16
                        or tuple(tensor.shape[1:]) != suffix or not tensor.is_contiguous()):
                    raise ValueError("Native resync histories must be contiguous BF16 tails")
            for tensor in (state.entry_state, state.ssm_state):
                if (tensor.device != self.device or tensor.dtype != torch.float32
                        or tuple(tensor.shape[1:]) != (self.hv, self.v, self.k)
                        or tensor.stride()[1:] != (self.v * self.k, self.k, 1)
                        or tensor.stride(0) < self.hv * self.v * self.k):
                    raise ValueError("Native resync requires nonoverlapping compact page payloads")
            mapping = self._state_mapping(state)
            if mapping.device != self.device or mapping.dtype != torch.int64 or not mapping.is_contiguous():
                raise ValueError("Native resync requires a contiguous int64 group page map")
            for tensor, dtype in ((state.A_log, self.a_dtype), (state.dt_bias, self.d_dtype)):
                if (tensor.device != self.device or tensor.dtype != dtype
                        or dtype not in (torch.float32, torch.bfloat16)
                        or tensor.numel() != self.hv or not tensor.is_contiguous()):
                    raise ValueError("Native resync requires homogeneous BF16/FP32 gate parameters")
            refs = (*tails, state.entry_state, state.ssm_state, mapping, state.A_log, state.dt_bias)
            self._references.extend(refs)
            records.append([t.data_ptr() for t in refs] +
                           [state.entry_state.stride(0), state.ssm_state.stride(0)])
        self.descriptor = torch.tensor(records, device=self.device, dtype=torch.int64)
        first_map = self._state_mapping(first)
        self._offset_bases = (
            first.k_buf,
            first.v_buf,
            first.g_buf,
            first.b_buf,
            first.entry_state,
            first.ssm_state,
            first_map,
            first.A_log,
            first.dt_bias,
        )
        base_ptrs = tuple(t.data_ptr() for t in self._offset_bases)
        elem_sizes = tuple(t.element_size() for t in self._offset_bases)
        aligned16 = (
            base_ptrs[0] % 16 == 0
            and base_ptrs[1] % 16 == 0
            and base_ptrs[4] % 16 == 0
            and base_ptrs[5] % 16 == 0
        )
        offset_records = []
        for rec in records:
            diffs = [rec[i] - base_ptrs[i] for i in range(9)]
            if any(d % es != 0 for d, es in zip(diffs, elem_sizes, strict=True)):
                aligned16 = False
                break
            if (
                diffs[0] % 16 != 0
                or diffs[1] % 16 != 0
                or diffs[4] % 16 != 0
                or diffs[5] % 16 != 0
                or rec[9] % 4 != 0
                or rec[10] % 4 != 0
            ):
                aligned16 = False
            offset_records.append(
                [d // es for d, es in zip(diffs, elem_sizes, strict=True)] + [rec[9], rec[10]]
            )
        self._aligned16 = aligned16
        self._offset_table = (
            torch.tensor(offset_records, device=self.device, dtype=torch.int64)
            if aligned16 and offset_records
            else None
        )
        self.supports_fused_resync = bool(
            self._aligned16
            and self._offset_table is not None
            and is_sm100(self.device)
            and self.c == 64
            and self.k == 128
            and self.v == 128
            and self.hk > 0
            and self.hv > 0
            and self.hv % self.hk == 0
        )
        # Fused SM100 resync uses 1D grid.x (limit 2^31 - 1) and internal HBM-bounded
        # waves, removing the legacy FLA 65535 grid-y limit.
        self.supports_large_grid = self.supports_fused_resync

    def _state_mapping(self, state):
        return state.group.row_to_page

    def ensure_fresh(self):
        generations = tuple(getattr(s, "_resync_copy_generation", 0) for s in self.layers)
        if generations != self._generations:
            # Refit can replace aliases. Rebuild outside model Graph replay.
            self.__init__(self.layers, block=self.block)

    def fused_resync(self, rows):
        """Execute exact 0-ULP fused SM100 boundary resync directly on layer states."""
        self.ensure_fresh()
        if not self.supports_fused_resync:
            raise RuntimeError("Fused SM100 GDN resync is not supported for this descriptor")
        if rows.ndim != 1 or rows.device != self.device or rows.dtype != torch.int64 or not rows.is_contiguous():
            raise ValueError("Native resync rows must be a contiguous CUDA int64 vector")
        from .resync_fused import fused_resync_sm100

        fused_resync_sm100(
            self._offset_table,
            self._offset_bases,
            rows,
            num_layers=len(self.layers),
            hk=self.hk,
            hv=self.hv,
            c=self.c,
            k_dim=self.k,
            v_dim=self.v,
        )

    def allocate(self, count):
        if not 0 < count <= self.layers[0].capacity:
            raise ValueError("Native resync active-row count exceeds its owner capacity")
        lmc = len(self.layers) * count * self.c
        def empty(shape, dtype):
            return torch.empty(shape, device=self.device, dtype=dtype)
        return (
            empty((1, lmc, self.hk, self.k), torch.bfloat16),
            empty((1, lmc, self.hv, self.v), torch.bfloat16),
            empty((lmc, self.hv), torch.bfloat16),
            empty((lmc, self.hv), torch.bfloat16),
            empty((len(self.layers) * count, self.hv, self.v, self.k), torch.float32),
            empty((lmc, self.hv), self.a_dtype),
            empty((lmc, self.hv), self.d_dtype),
        )

    def pack(self, rows, out=None):
        self.ensure_fresh()
        count = rows.numel()
        if rows.ndim != 1 or rows.device != self.device or rows.dtype != torch.int64 or not rows.is_contiguous():
            raise ValueError("Native resync rows must be a contiguous CUDA int64 vector")
        out = self.allocate(count) if out is None else out
        sizes = (self.c * self.hk * self.k, self.c * self.hv * self.v,
                 self.c * self.hv, self.c * self.hv, self.hv * self.v * self.k,
                 self.c * self.hv, self.c * self.hv)
        grid = (sum(triton.cdiv(count * n, self.block) for n in sizes), len(self.layers))
        _gather_resync[grid](self.descriptor, rows, *out, count,
                             sizes[0], sizes[1], sizes[2], sizes[4], self.hv,
                             self.a_dtype == torch.float32, self.d_dtype == torch.float32,
                             self.block, num_warps=4)
        return out

    def write(self, rows, final, snapshot):
        expected = (len(self.layers) * rows.numel(), self.hv, self.v, self.k)
        for tensor in (final, snapshot):
            if (tuple(tensor.shape) != expected or tensor.dtype != torch.float32
                    or tensor.device != self.device or not tensor.is_contiguous()):
                raise ValueError("Native resync write requires compact FP32 final and snapshot")
        size = self.hv * self.v * self.k
        _scatter_resync[(triton.cdiv(rows.numel() * size, self.block), len(self.layers))](
            self.descriptor, rows, final, snapshot, rows.numel(), size, self.block,
            num_warps=4,
        )


class PrivateResyncCopies(NativeResyncCopies):
    """Same byte-copy kernels for Q38's private, identity-addressed state pool.

    The map is immutable and owned here. Request slot-to-row assignment remains
    owned by ModelState/the existing CPR pool; the driver supplies resolved rows.
    Validate allocation addresses at nonempty boundaries so replaced storage or
    gate-parameter aliases cannot leave stale pointers in the descriptor.
    """

    def __init__(self, layers, *, block=1024):
        from .chunk_synced_state import ChunkSyncedGDN

        if not layers or any(type(s).state_rows is not ChunkSyncedGDN.state_rows for s in layers):
            raise ValueError("Private resync requires identity-addressed CPR states")
        if any(s.capacity != layers[0].capacity for s in layers):
            raise ValueError("Private resync layers must share row capacity")
        self._identity = torch.arange(layers[0].capacity + 1,
                                      device=layers[0].ssm_state.device, dtype=torch.int64)
        super().__init__(layers, block=block)
        self._addresses = self._current_addresses()

    def _state_mapping(self, state):
        return self._identity

    def _current_addresses(self):
        return tuple(t.data_ptr() for s in self.layers for t in (
            s.k_buf, s.v_buf, s.g_buf, s.b_buf, s.entry_state, s.ssm_state,
            s.A_log, s.dt_bias,
        ))

    def ensure_fresh(self):
        if self._current_addresses() != self._addresses:
            self.__init__(self.layers, block=self.block)

    def pack(self, rows, out=None):
        self.ensure_fresh()
        return super().pack(rows, out)
