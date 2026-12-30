# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""FA4 adapter for vLLM's native Qwen3.5 block-table metadata lifecycle."""

import torch

from ....kernels.qwen35.attention import _paged_attention_inputs, qwen35_attention_workspace_bytes
from ....kernels.qwen35.attention_config import QWEN35_ATTENTION_REGION
from ....kernels.qwen35.fa4.decode_sm100 import Sm100Decode, run_sm100_decode
from ....kernels.qwen35.fa4.runtime import Config, run_varlen_paged_virtual


class Qwen35FA4PagedAttention:
    """Native ragged varlen+paged prefill and SM100 tcgen05 paged decode frontend.

    Cache updates remain in vLLM and finish before this operator, including all
    current-chunk K/V. Thus chunk attention reads a complete paged prefix.
    Multi-token requests execute in a single native ragged varlen+paged SM100
    virtual-split launch (zero per-request Python loop, zero per-shape `_plans`
    cache), while single-token decode rows execute in one batched SM100 decode
    launch (preserving the fixed-address CUDA Graph fast path).
    """

    def __init__(
        self,
        device,
        page_size,
        *,
        workspace=None,
        workspace_bytes=None,
        use_cuda_graph=False,
        max_num_tokens=0,
        kv_capacity=None,
    ):
        if page_size != 64:
            raise ValueError("Qwen3.5 vLLM FA4 requires 64-token pages")
        self.device, self.page_size = device, page_size
        self.config = Config(region_size=QWEN35_ATTENTION_REGION)
        self.use_cuda_graph = use_cuda_graph
        self.graph_batch = max_num_tokens if use_cuda_graph else None
        if use_cuda_graph and (not max_num_tokens or not kv_capacity or kv_capacity % 64):
            raise ValueError("FA4 Graph requires a fixed batch and page-aligned capacity")
        self.graph_pages = kv_capacity // 64 if use_cuda_graph else None
        if workspace is not None:
            self.workspace = workspace
        else:
            resolved_ws_bytes = workspace_bytes
            if resolved_ws_bytes is None:
                if max_num_tokens and kv_capacity:
                    resolved_ws_bytes = qwen35_attention_workspace_bytes(
                        batch=int(max_num_tokens),
                        kv_capacity=int(kv_capacity),
                        region_size=self.config.region_size,
                        device=device,
                    )
                else:
                    resolved_ws_bytes = qwen35_attention_workspace_bytes(device=device)
            self.workspace = torch.empty(
                resolved_ws_bytes,
                dtype=torch.uint8,
                device=device,
            )
        self._planned = False
        self._metadata = None
        # Dynamic grow-only backing storage (unused for CUDA Graph fixed buffers).
        self._table_buf = None
        self._used_k_buf = None
        self._lse_buf = None
        self._cu_q_dev = None
        self._seqused_q_dev = None
        # Fixed single-plan runner for CUDA Graph pure-decode capture/replay.
        self._graph_decode: Sm100Decode | None = None
        self._graph_lse: torch.Tensor | None = None
        self._graph_p0: torch.Tensor | None = None
        self._graph_l0: torch.Tensor | None = None
        # Per-step execution plan populated by plan() once across all layers.
        self._mode = "decode"
        self._decode_contig = None
        self._decode_token_idx = None
        self._decode_table = None
        self._decode_used_k = None
        self._decode_capacity = 0
        self._prefill_token_range = None
        self._prefill_cu_q = None
        self._prefill_seqused_q = None
        self._prefill_table = None
        self._prefill_used_k = None

    def _ensure_graph_decode(self) -> None:
        if self._graph_decode is not None:
            return
        b = self.graph_batch
        cap = self.graph_pages * 64
        dec = Sm100Decode(
            b,
            cap,
            self.config.region_size,
            self.page_size,
            True,
            False,
            True,
            self.device,
            query_heads=16,
            kv_heads=2,
        )
        if dec.needs_workspace:
            rows = b * 16
            p_bytes = rows * dec.splits * 256 * 4
            l_bytes = rows * dec.splits * 4
            needed = p_bytes + l_bytes
            if self.workspace.numel() < needed:
                raise ValueError(
                    f"Planned workspace {needed} exceeds limit {self.workspace.numel()}"
                )
            self._graph_p0 = self.workspace[:p_bytes].view(torch.float32).view(rows, dec.splits, 256)
            self._graph_l0 = self.workspace[p_bytes:needed].view(torch.float32).view(rows, dec.splits)
        else:
            self._graph_p0 = None
            self._graph_l0 = None
        self._graph_lse = torch.empty((b, 1, 16), dtype=torch.float32, device=self.device)
        self._graph_decode = dec

    def _upload_i32(self, values, slot: str) -> torch.Tensor:
        # Use a non-pinned CPU source + synchronous host-side copy (`non_blocking=False`)
        # into stream-ordered device storage so vLLM V2 async scheduling on step t+1 can
        # never overwrite step t's in-flight H2D DMA source.
        if isinstance(values, torch.Tensor):
            src = values.to(device="cpu", dtype=torch.int32).contiguous()
            if src.is_pinned():
                src = src.clone()
        else:
            src = torch.tensor(values, dtype=torch.int32)
        n = src.numel()
        dev_attr = f"_{slot}_dev"
        dev = getattr(self, dev_attr)
        if dev is None or dev.numel() < n:
            cap = max(n, 256)
            dev = torch.empty((cap,), dtype=torch.int32, device=self.device)
            setattr(self, dev_attr, dev)
        d_view = dev[:n]
        d_view.copy_(src, non_blocking=False)
        return d_view

    def _get_lse_scratch(self, num_tokens: int) -> torch.Tensor:
        buf = self._lse_buf
        if buf is None or buf.shape[0] < num_tokens:
            cap = max(num_tokens, 256)
            buf = torch.empty((cap, 16), dtype=torch.float32, device=self.device)
            self._lse_buf = buf
        return buf[:num_tokens]

    def plan(self, qo_indptr, block_table, *, seq_lens_cpu, seq_lens, qo_indptr_dev=None):
        if self.device.type == "cuda" and torch.cuda.is_current_stream_capturing():
            raise RuntimeError("FA4 scheduler metadata must be prepared outside capture")
        for tensor in (qo_indptr, seq_lens_cpu):
            if tensor.device.type != "cpu" or tensor.dtype != torch.int32:
                raise ValueError("FA4 plan consumes scheduler CPU int32 mirrors")
        starts, lengths = qo_indptr.tolist(), seq_lens_cpu.tolist()
        batch = len(lengths)
        if batch == 0 or len(starts) != batch + 1 or starts[0] != 0:
            raise ValueError("Invalid FA4 query boundaries")
        if (
            block_table.ndim != 2
            or block_table.shape[0] != batch
            or block_table.dtype != torch.int32
            or block_table.device != self.workspace.device
            or seq_lens.shape != (batch,)
            or seq_lens.dtype != torch.int32
            or seq_lens.device != self.workspace.device
        ):
            raise ValueError("FA4 requires native device int32 table and sequence lengths")
        if qo_indptr_dev is not None and (
            qo_indptr_dev.ndim != 1
            or qo_indptr_dev.shape != (batch + 1,)
            or qo_indptr_dev.dtype != torch.int32
            or qo_indptr_dev.device != self.workspace.device
            or not qo_indptr_dev.is_contiguous()
        ):
            raise ValueError("FA4 requires contiguous device int32 query_start_loc [batch+1]")
        qlens = [b - a for a, b in zip(starts, starts[1:])]
        # The runner repeats the last query offset and supplies zero KV length
        # for trailing CUDA Graph padding slots. Their physical query/output
        # slots still exist in the captured fixed-size tensor.
        live = next(
            (i for i, (q, k) in enumerate(zip(qlens, lengths)) if q == 0 and k == 0),
            batch,
        )
        padded = self.use_cuda_graph and live < batch
        if padded and any(q != 0 or k != 0 for q, k in zip(qlens[live:], lengths[live:])):
            raise ValueError("FA4 graph padding must be trailing empty scheduler rows")
        checked = zip(qlens[:live], lengths[:live]) if padded else zip(qlens, lengths)
        if any(q < 0 or k < q or k <= 0 for q, k in checked):
            raise ValueError("FA4 requires 0 <= query length <= positive KV length")
        counts = [(k + 63) // 64 for k in lengths]
        if self.use_cuda_graph and (batch != self.graph_batch or any(q != 1 for q in qlens[:live])):
            raise ValueError("FA4 graph frontend requires its fixed single-query batch")
        pages = self.graph_pages if self.use_cuda_graph else max(counts)
        if max(counts) > pages or block_table.shape[1] < pages:
            raise ValueError("FA4 KV lengths exceed graph capacity")
        shape = (batch, pages)
        if self.use_cuda_graph:
            if self._metadata is None:
                self._metadata = (
                    torch.empty(shape, dtype=torch.int32, device=self.device),
                    torch.empty(batch, dtype=torch.int32, device=self.device),
                )
            elif self._metadata[0].shape != shape:
                raise RuntimeError("Cannot resize FA4 graph metadata")
            self.table, self.used_k = self._metadata
            self._ensure_graph_decode()
        else:
            elems = batch * pages
            if self._table_buf is None or self._table_buf.numel() < elems:
                self._table_buf = torch.empty(
                    (max(elems, 4096),), dtype=torch.int32, device=self.device
                )
            if self._used_k_buf is None or self._used_k_buf.numel() < batch:
                self._used_k_buf = torch.empty(
                    (max(batch, 256),), dtype=torch.int32, device=self.device
                )
            self.table = self._table_buf[:elems].view(batch, pages)
            self.used_k = self._used_k_buf[:batch]
        # Reuse the scheduler's uploaded integer metadata. Stable destinations
        # are owned per capture bucket and shared by all full-attention layers.
        self.table.copy_(block_table[:, :pages])
        self.used_k.copy_(seq_lens)
        self.starts, self.lengths, self.qlens = starts, lengths, qlens
        self.capacity, self._planned = pages * 64, True
        self._decode_contig = None
        self._decode_token_idx = None
        self._decode_table = None
        self._decode_used_k = None
        self._decode_capacity = 0
        self._prefill_token_range = None
        self._prefill_cu_q = None
        self._prefill_seqused_q = None
        self._prefill_table = None
        self._prefill_used_k = None

        if self.use_cuda_graph:
            self._mode = "graph_decode"
            return
        if all(q == 1 for q in qlens):
            self._mode = "decode"
            return

        decode_rows = [row for row, q in enumerate(qlens) if q == 1]
        prefill_rows = [row for row, q in enumerate(qlens) if q > 1]
        if not decode_rows:
            self._mode = "prefill"
            if len(prefill_rows) == batch:
                self._prefill_token_range = (0, starts[-1])
                self._prefill_cu_q = (
                    qo_indptr_dev if qo_indptr_dev is not None else self._upload_i32(qo_indptr, "cu_q")
                )
                self._prefill_seqused_q = None
                self._prefill_table = self.table
                self._prefill_used_k = self.used_k
            elif prefill_rows:
                # Some q == 0 rows present; let VarlenDecoder skip them via seqused_q.
                self._prefill_token_range = None
                self._prefill_cu_q = (
                    qo_indptr_dev if qo_indptr_dev is not None else self._upload_i32(qo_indptr, "cu_q")
                )
                self._prefill_seqused_q = self._upload_i32(
                    [q if q > 1 else 0 for q in qlens], "seqused_q"
                )
                self._prefill_table = self.table
                self._prefill_used_k = self.used_k
            return

        self._mode = "mixed"
        d = len(decode_rows)
        decode_pages = max((lengths[row] + 63) // 64 for row in decode_rows)
        self._decode_capacity = decode_pages * 64
        if decode_rows[-1] - decode_rows[0] + 1 == d:
            r0 = decode_rows[0]
            t0 = starts[r0]
            self._decode_contig = (t0, t0 + d)
            self._decode_used_k = self.used_k[r0 : r0 + d]
            if decode_pages == pages:
                self._decode_table = self.table[r0 : r0 + d]
            else:
                self._decode_table = self.table[r0 : r0 + d, :decode_pages].contiguous()
        else:
            row_idx = torch.tensor(decode_rows, dtype=torch.int64, device=self.device)
            self._decode_token_idx = torch.tensor(
                [starts[row] for row in decode_rows], dtype=torch.int64, device=self.device
            )
            self._decode_table = (
                self.table.index_select(0, row_idx)[:, :decode_pages].contiguous()
            )
            self._decode_used_k = self.used_k.index_select(0, row_idx)

        if prefill_rows:
            p = len(prefill_rows)
            if prefill_rows[-1] - prefill_rows[0] + 1 == p:
                pr0 = prefill_rows[0]
                pr1 = pr0 + p
                pt0 = starts[pr0]
                pt1 = starts[pr1]
                self._prefill_token_range = (pt0, pt1)
                if pt0 == 0 and qo_indptr_dev is not None:
                    self._prefill_cu_q = qo_indptr_dev[pr0 : pr1 + 1]
                else:
                    self._prefill_cu_q = self._upload_i32(
                        [starts[r] - pt0 for r in range(pr0, pr1 + 1)], "cu_q"
                    )
                self._prefill_seqused_q = None
                prefill_pages = max((lengths[row] + 63) // 64 for row in prefill_rows)
                if prefill_pages == pages:
                    self._prefill_table = self.table[pr0:pr1]
                else:
                    self._prefill_table = self.table[pr0:pr1, :prefill_pages].contiguous()
                self._prefill_used_k = self.used_k[pr0:pr1]
            else:
                # Scattered prefill rows: keep original row indices with seqused_q=0 on decode rows.
                self._prefill_token_range = None
                self._prefill_cu_q = (
                    qo_indptr_dev if qo_indptr_dev is not None else self._upload_i32(qo_indptr, "cu_q")
                )
                self._prefill_seqused_q = self._upload_i32(
                    [q if q > 1 else 0 for q in qlens], "seqused_q"
                )
                self._prefill_table = self.table
                self._prefill_used_k = self.used_k

    def run(self, query, key_cache, value_cache, gate, *, output, lse=None, return_lse=True):
        _paged_attention_inputs(query, key_cache, value_cache, gate, self.page_size)
        if not self._planned or query.shape[0] != (
            self.graph_batch if self.use_cuda_graph else self.starts[-1]
        ):
            raise RuntimeError("FA4 requires matching preplanned scheduler metadata")
        if not query.is_contiguous() or not gate.is_contiguous() or not output.is_contiguous():
            raise ValueError("FA4 Q/gate/output must be contiguous at the opaque attention boundary")

        if self._mode == "graph_decode":
            b = self.graph_batch
            self._graph_decode.bind(
                query.view(b, 1, 16, 256),
                key_cache,
                value_cache,
                gate.view(b, 1, 16, 256),
                output.view(b, 1, 16, 256),
                self._graph_lse,
                self.table,
                None,
                self.used_k,
                p0=self._graph_p0,
                l0=self._graph_l0,
            )
            self._graph_decode.run()
            state = self._graph_lse[:, 0, :]
            if lse is not None:
                lse.copy_(state)
                state = lse
            return output, state

        total_q = self.starts[-1]
        if self._mode == "decode":
            if lse is not None:
                lse_buf = lse
            elif return_lse:
                lse_buf = torch.empty((total_q, 16), dtype=torch.float32, device=query.device)
            else:
                lse_buf = self._get_lse_scratch(total_q)
            run_sm100_decode(
                query,
                key_cache,
                value_cache,
                gate,
                output,
                lse_buf,
                self.table,
                self.used_k,
                capacity=self.capacity,
                region=self.config.region_size,
                workspace=self.workspace,
            )
            return output, (lse_buf if (lse is not None or return_lse) else None)

        lse_out = lse
        if lse_out is None and return_lse:
            lse_out = torch.empty((total_q, 16), dtype=torch.float32, device=query.device)
        lse_work = lse_out if lse_out is not None else self._get_lse_scratch(total_q)

        # Run native single-launch ragged varlen+paged virtual split for all prefill rows first
        # (so scattered prefill gating never clobbers decode outputs written right after).
        if self._prefill_cu_q is not None:
            if self._prefill_token_range is not None:
                pt0, pt1 = self._prefill_token_range
                run_varlen_paged_virtual(
                    query[pt0:pt1],
                    key_cache,
                    value_cache,
                    self._prefill_cu_q,
                    self._prefill_used_k,
                    self._prefill_table,
                    output=output[pt0:pt1],
                    lse=lse_work[pt0:pt1],
                    gate=gate[pt0:pt1],
                    config=self.config,
                )
            else:
                run_varlen_paged_virtual(
                    query,
                    key_cache,
                    value_cache,
                    self._prefill_cu_q,
                    self._prefill_used_k,
                    self._prefill_table,
                    output=output,
                    lse=lse_work,
                    gate=gate,
                    seqused_q=self._prefill_seqused_q,
                    config=self.config,
                )

        if self._decode_contig is not None:
            t0, t1 = self._decode_contig
            run_sm100_decode(
                query[t0:t1],
                key_cache,
                value_cache,
                gate[t0:t1],
                output[t0:t1],
                lse_work[t0:t1],
                self._decode_table,
                self._decode_used_k,
                capacity=self._decode_capacity,
                region=self.config.region_size,
                workspace=self.workspace,
            )
        elif self._decode_token_idx is not None:
            idx = self._decode_token_idx
            d = idx.numel()
            q_dec = query.index_select(0, idx)
            g_dec = gate.index_select(0, idx)
            o_dec = torch.empty((d, 16, 256), dtype=output.dtype, device=output.device)
            l_dec = torch.empty((d, 16), dtype=torch.float32, device=query.device)
            run_sm100_decode(
                q_dec,
                key_cache,
                value_cache,
                g_dec,
                o_dec,
                l_dec,
                self._decode_table,
                self._decode_used_k,
                capacity=self._decode_capacity,
                region=self.config.region_size,
                workspace=self.workspace,
            )
            output.index_copy_(0, idx, o_dec)
            if lse_out is not None:
                lse_out.index_copy_(0, idx, l_dec)

        return output, lse_out
