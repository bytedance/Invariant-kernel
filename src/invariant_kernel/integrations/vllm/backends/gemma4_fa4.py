# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma FA4 paged forward with metadata owned by the vLLM builder."""
from typing import Any

import torch

from ....kernels.gemma4.attention_config import GEMMA4_FULL_ATTENTION_REGION_SIZE
from ....kernels.gemma4.attention.fa4.runtime import (
    Attention,
    Config,
    _signature,
    run_varlen_paged_virtual,
)


class Gemma4FA4PagedAttention:
    """Paged causal Gemma global attention; the workspace serves split decode only.

    Multi-request prefill batches execute in a single ragged varlen+paged
    virtual-split launch per PV256 slice (with single-row prefill using the
    single-launch dual-V persistent virtual kernel). Single-token decode rows
    in pure-decode or mixed batches execute in a single batched decode launch.
    Only fixed CUDA Graph decode buckets retain a single rebindable plan
    object; dynamic execution is stateless with zero shape-keyed plan caches
    and synchronous non-pinned small integer metadata copies.
    """

    def __init__(self, device, workspace, *, graph_capacity=None):
        self.device = device
        self.workspace = workspace
        self.graph_capacity = graph_capacity
        self.config = Config(region_size=GEMMA4_FULL_ATTENTION_REGION_SIZE)
        # Fixed single-bucket plan for CUDA Graph capture/replay only (never a shape LRU).
        self._graph_plan = None
        self._graph_signature = None
        self.metadata = None
        # Dynamic grow-only device buffers (unused for CUDA Graph fixed buffers).
        self._table_buf = None
        self._usedq_buf = None
        self._usedk_buf = None
        self._prefill_cu_q_buf = None
        # Per-step mixed/prefill execution slices prepared by plan().
        self._prefill_rows: list[int] = []
        self._prefill_contig: tuple[int, int] | None = None
        self._prefill_cu_q: torch.Tensor | None = None
        self._prefill_table: torch.Tensor | None = None
        self._prefill_usedk: torch.Tensor | None = None
        self._prefill_token_idx: torch.Tensor | None = None
        self._decode_contig: tuple[int, int] | None = None
        self._decode_token_idx: torch.Tensor | None = None
        self._decode_table: torch.Tensor | None = None
        self._decode_usedk: torch.Tensor | None = None
        self._decode_capacity: int = 0
        self.planned = False

    @staticmethod
    def _copy_i32_sync(dst: torch.Tensor, values: Any) -> None:
        """Copy small int32 metadata without pinned-host async overwrite races.

        Using a non-pinned CPU source with ``non_blocking=False`` guarantees the
        host staging read finishes before ``plan()`` returns while keeping the
        device write stream-ordered behind any in-flight GPU work from step t.
        """
        if isinstance(values, torch.Tensor):
            if values.device == dst.device:
                dst.copy_(values, non_blocking=False)
                return
            host = values.to(device="cpu", dtype=torch.int32).contiguous()
            if host.is_pinned():
                host = host.clone()
        else:
            host = torch.tensor(values, dtype=torch.int32)
        dst.copy_(host, non_blocking=False)

    def plan(
        self,
        starts,
        lengths,
        block_table,
        page_size,
        *,
        lengths_device=None,
        query_starts_device=None,
    ):
        if (
            torch.device(self.device).type == "cuda"
            and torch.cuda.is_current_stream_capturing()
        ):
            raise RuntimeError('FA4 scheduler plan must precede Graph capture')
        starts, lengths = tuple(map(int, starts)), tuple(map(int, lengths))
        batch = len(lengths)
        if batch == 0 or len(starts) != batch + 1 or starts[0] != 0:
            raise ValueError('Invalid Gemma FA4 query boundaries')
        qlens = tuple(b - a for a, b in zip(starts, starts[1:]))
        if any(q < 0 or k < q for q, k in zip(qlens, lengths)):
            raise ValueError('Gemma FA4 requires ordered queries within KV lengths')
        if page_size not in (32, 64, 128):
            raise ValueError('Gemma FA4 requires page32/64/128')
        if block_table.dtype != torch.int32 or block_table.device != self.workspace.device:
            raise ValueError('Gemma FA4 requires device int32 block table')
        cap = self.graph_capacity or max(1, max(lengths))
        pages = (cap + page_size - 1) // page_size
        if max(lengths) > pages * page_size or block_table.shape[0] != batch or block_table.shape[1] < pages:
            raise ValueError('Gemma FA4 page capacity exceeded')
        if self.graph_capacity and any(q not in (0, 1) for q in qlens):
            raise ValueError('Gemma FA4 Graph supports single-token decode only')
        shape = (batch, pages)
        if self.graph_capacity:
            if self.metadata is None:
                self.metadata = (
                    torch.empty(shape, device=self.device, dtype=torch.int32),
                    torch.empty(batch, device=self.device, dtype=torch.int32),
                    torch.empty(batch, device=self.device, dtype=torch.int32),
                )
            elif self.metadata[0].shape != shape:
                raise ValueError('Cannot resize captured FA4 metadata')
            self.table, self.usedq, self.usedk = self.metadata
        else:
            elems = batch * pages
            if self._table_buf is None or self._table_buf.numel() < elems:
                self._table_buf = torch.empty(
                    (max(elems, 4096),), device=self.device, dtype=torch.int32
                )
            if self._usedq_buf is None or self._usedq_buf.numel() < batch:
                self._usedq_buf = torch.empty(
                    (max(batch, 256),), device=self.device, dtype=torch.int32
                )
            if self._usedk_buf is None or self._usedk_buf.numel() < batch:
                self._usedk_buf = torch.empty(
                    (max(batch, 256),), device=self.device, dtype=torch.int32
                )
            self.table = self._table_buf[:elems].view(batch, pages)
            self.usedq = self._usedq_buf[:batch]
            self.usedk = self._usedk_buf[:batch]
        self.table.copy_(block_table[:, :pages], non_blocking=False)
        if query_starts_device is None:
            self._copy_i32_sync(self.usedq, qlens)
        else:
            if (query_starts_device.shape != (batch + 1,)
                    or query_starts_device.dtype != torch.int32
                    or query_starts_device.device != self.usedq.device):
                raise ValueError('Invalid FA4 device query boundaries')
            # Consume vLLM's already-uploaded authoritative integer metadata.
            torch.sub(query_starts_device[1:], query_starts_device[:-1], out=self.usedq)
        if lengths_device is None:
            self._copy_i32_sync(self.usedk, lengths)
        else:
            if (lengths_device.shape != (batch,)
                    or lengths_device.dtype != torch.int32
                    or lengths_device.device != self.usedk.device):
                raise ValueError('Invalid FA4 device KV lengths')
            self.usedk.copy_(lengths_device, non_blocking=False)
        self.starts, self.lengths, self.qlens = starts, lengths, qlens
        self.capacity, self.page_size, self.planned = pages * page_size, page_size, True
        self._prefill_rows = []
        self._prefill_contig = None
        self._prefill_cu_q = None
        self._prefill_table = None
        self._prefill_usedk = None
        self._prefill_token_idx = None
        self._decode_contig = None
        self._decode_token_idx = None
        self._decode_table = None
        self._decode_usedk = None
        self._decode_capacity = 0

        if self.graph_capacity or all(q == 1 for q in qlens):
            return

        prefill_rows = [row for row, q in enumerate(qlens) if q > 1]
        self._prefill_rows = prefill_rows
        if len(prefill_rows) > 1:
            p = len(prefill_rows)
            prefill_pages = max((lengths[row] + page_size - 1) // page_size for row in prefill_rows)
            if prefill_rows[-1] - prefill_rows[0] + 1 == p:
                r0 = prefill_rows[0]
                t0 = starts[r0]
                t1 = starts[r0 + p]
                self._prefill_contig = (t0, t1)
                if query_starts_device is not None and r0 == 0:
                    self._prefill_cu_q = query_starts_device[: p + 1]
                else:
                    if self._prefill_cu_q_buf is None or self._prefill_cu_q_buf.numel() < p + 1:
                        self._prefill_cu_q_buf = torch.empty(
                            (max(p + 1, 256),), device=self.device, dtype=torch.int32
                        )
                    self._prefill_cu_q = self._prefill_cu_q_buf[: p + 1]
                    if query_starts_device is not None:
                        torch.sub(
                            query_starts_device[r0 : r0 + p + 1],
                            t0,
                            out=self._prefill_cu_q,
                        )
                    else:
                        self._copy_i32_sync(
                            self._prefill_cu_q, [starts[r] - t0 for r in range(r0, r0 + p + 1)]
                        )
                self._prefill_usedk = self.usedk[r0 : r0 + p]
                if prefill_pages == pages:
                    self._prefill_table = self.table[r0 : r0 + p]
                else:
                    self._prefill_table = self.table[r0 : r0 + p, :prefill_pages].contiguous()
            else:
                cu_list = [0]
                tok_idx: list[int] = []
                for row in prefill_rows:
                    s0, s1 = starts[row], starts[row + 1]
                    tok_idx.extend(range(s0, s1))
                    cu_list.append(cu_list[-1] + (s1 - s0))
                if self._prefill_cu_q_buf is None or self._prefill_cu_q_buf.numel() < p + 1:
                    self._prefill_cu_q_buf = torch.empty(
                        (max(p + 1, 256),), device=self.device, dtype=torch.int32
                    )
                self._prefill_cu_q = self._prefill_cu_q_buf[: p + 1]
                self._copy_i32_sync(self._prefill_cu_q, cu_list)
                row_idx = torch.tensor(prefill_rows, dtype=torch.int64, device=self.device)
                self._prefill_token_idx = torch.tensor(tok_idx, dtype=torch.int64, device=self.device)
                self._prefill_table = (
                    self.table.index_select(0, row_idx)[:, :prefill_pages].contiguous()
                )
                self._prefill_usedk = self.usedk.index_select(0, row_idx)

        decode_rows = [row for row, q in enumerate(qlens) if q == 1]
        if decode_rows:
            d = len(decode_rows)
            decode_pages = max((lengths[row] + page_size - 1) // page_size for row in decode_rows)
            self._decode_capacity = decode_pages * page_size
            if decode_rows[-1] - decode_rows[0] + 1 == d:
                r0 = decode_rows[0]
                t0 = starts[r0]
                self._decode_contig = (t0, t0 + d)
                self._decode_usedk = self.usedk[r0:r0 + d]
                if decode_pages == pages:
                    self._decode_table = self.table[r0:r0 + d]
                else:
                    self._decode_table = self.table[r0:r0 + d, :decode_pages].contiguous()
            else:
                row_idx = torch.tensor(decode_rows, dtype=torch.int64, device=self.device)
                self._decode_token_idx = torch.tensor(
                    [starts[row] for row in decode_rows], dtype=torch.int64, device=self.device
                )
                self._decode_table = (
                    self.table.index_select(0, row_idx)[:, :decode_pages].contiguous()
                )
                self._decode_usedk = self.usedk.index_select(0, row_idx)

    def _run_varlen(self, q, k, v, cu_q, uk, table, out, lse):
        return run_varlen_paged_virtual(
            q, k, v, cu_q, uk, table, output=out, lse=lse, config=self.config
        )

    def _run(self, q, k, v, out, table, uq, uk, capacity):
        tensors = (q, k, v, out, table, uq, uk)
        if self.graph_capacity is not None:
            signature = (tuple(_signature(t) for t in tensors), capacity)
            plan = self._graph_plan
            if plan is None or self._graph_signature != signature:
                plan = Attention(
                    q, k, v, output=out, config=self.config, page_table=table,
                    seqused_q=uq, seqused_k=uk, kv_capacity=capacity,
                    workspace=self.workspace, workspace_limit_bytes=self.workspace.numel(),
                    validate_metadata=False,
                )
                self._graph_plan = plan
                self._graph_signature = signature
            else:
                plan.bind(*tensors)
            return plan.run()
        plan = Attention(
            q, k, v, output=out, config=self.config, page_table=table,
            seqused_q=uq, seqused_k=uk, kv_capacity=capacity,
            workspace=self.workspace, workspace_limit_bytes=self.workspace.numel(),
            validate_metadata=False,
        )
        return plan.run()

    def run(self, query, k, v, *, output, lse=None):
        if not self.planned or query.shape[1:] != (16, 512) or k.shape[1:] != (self.page_size, 2, 512):
            raise ValueError('Gemma FA4 requires matching planned Q/cache')
        expected = len(self.qlens) if self.graph_capacity else self.starts[-1]
        if query.shape[0] != expected or output.shape != query.shape:
            raise ValueError('Gemma FA4 query capacity differs from scheduler plan')
        if self.graph_capacity or all(q == 1 for q in self.qlens):
            batch = len(self.qlens)
            _, state = self._run(
                query.view(batch, 1, 16, 512), k, v, output.view(batch, 1, 16, 512),
                self.table, self.usedq, self.usedk, self.capacity,
            )
            state = state[:, :, 0]
            if lse is not None:
                lse.copy_(state)
                state = lse
            return output, state
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Ragged FA4 prefill uses vLLM piecewise execution')
        lse_out = (
            lse
            if lse is not None
            else torch.empty((self.starts[-1], 16), device=query.device, dtype=torch.float32)
        )
        if len(self._prefill_rows) == 1:
            row = self._prefill_rows[0]
            start, end = self.starts[row], self.starts[row + 1]
            n = self.lengths[row]
            cap = (n + self.page_size - 1) // self.page_size * self.page_size
            table = self.table[row:row + 1, :cap // self.page_size].contiguous()
            _, state = self._run(
                query[start:end].unsqueeze(0), k, v, output[start:end].unsqueeze(0),
                table, None, self.usedk[row:row + 1], cap,
            )
            lse_out[start:end].copy_(state[0].T)
        elif self._prefill_contig is not None:
            t0, t1 = self._prefill_contig
            self._run_varlen(
                query[t0:t1],
                k,
                v,
                self._prefill_cu_q,
                self._prefill_usedk,
                self._prefill_table,
                output[t0:t1],
                lse_out[t0:t1],
            )
        elif self._prefill_token_idx is not None:
            idx = self._prefill_token_idx
            q_pre = query.index_select(0, idx)
            o_pre = torch.empty_like(q_pre)
            lse_pre = torch.empty((idx.numel(), 16), device=query.device, dtype=torch.float32)
            self._run_varlen(
                q_pre,
                k,
                v,
                self._prefill_cu_q,
                self._prefill_usedk,
                self._prefill_table,
                o_pre,
                lse_pre,
            )
            output.index_copy_(0, idx, o_pre)
            lse_out.index_copy_(0, idx, lse_pre)
        if self._decode_contig is not None:
            t0, t1 = self._decode_contig
            d = t1 - t0
            _, state = self._run(
                query[t0:t1].view(d, 1, 16, 512), k, v, output[t0:t1].view(d, 1, 16, 512),
                self._decode_table, None, self._decode_usedk, self._decode_capacity,
            )
            lse_out[t0:t1].copy_(state[:, :, 0])
        elif self._decode_token_idx is not None:
            idx = self._decode_token_idx
            d = idx.numel()
            q_dec = query.index_select(0, idx)
            o_dec = torch.empty((d, 16, 512), dtype=output.dtype, device=output.device)
            _, state = self._run(
                q_dec.view(d, 1, 16, 512), k, v, o_dec.view(d, 1, 16, 512),
                self._decode_table, None, self._decode_usedk, self._decode_capacity,
            )
            output.index_copy_(0, idx, o_dec)
            lse_out.index_copy_(0, idx, state[:, :, 0])
        return output, lse_out
