# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-26.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/qwen35/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Q35 FA4 phase plans: virtual-split prefill/F and split warp decode."""

from dataclasses import dataclass
from collections import OrderedDict
from pathlib import Path

import torch
import cutlass.cute as cute
from flash_attn.cute.cute_dsl_utils import to_cute_tensor
from flash_attn.cute.utils import AuxData

from ...common.arch import is_sm100, sm_count as _sm_count
from ...common.cute_aot_cache import load_or_compile_cute_aot
from ...common.fa4 import block_info as _block_info_mod
from ...common.fa4 import merge as _merge_mod
from ...common.fa4 import producer as _common_producer_mod
from ...common.fa4 import role_barrier as _role_barrier_mod
from ...common.fa4 import schedulers as _schedulers_mod
from ...common.fa4.phase_host import (
    allocate_sm100_decode_workspace as _allocate_sm100_decode_workspace,
    cached_compile as _shared_cached_compile,
    compile_signature as _compile_signature,
    get_or_compile_varlen_producer as _get_or_compile_varlen_producer,
    tensor_signature as _signature,
    validate_varlen_paged_virtual_inputs as _validate_varlen_paged_virtual_inputs,
    virtual_cute_arg as _virtual_cute,
)
from ...common.fa4.source_contract import verify_fa4_source
from ..attention_config import qwen35_attention_tensor_heads
from . import gate as _gate_mod
from . import producer as _producer_mod
from .producer import FixedRegionForwardSm100
from ...common.fa4.merge import ordered_merge, ordered_merge_warp, ordered_merge_prefetch
from .gate import output_gate
from .padded_pack import PACKED_QHEADS_PER_KVHEAD, prefers_padded_pack, run_padded_pack


_COMPILED = OrderedDict()
_VARLEN_PRODUCER_CACHE: dict[tuple, object] = {}
_GATE_FAST_CACHE: dict[tuple[int, torch.dtype], object] = {}
# `output_gate` passes flattened 1-D views to CuTe (`i32` dynamic shape), which
# overflows signed int32 at 2**31 elements: 524,288 tokens of 16 query heads, or
# 349,526 of 24. Chunking above 1 << 30 elements keeps every launch
# 16-byte/vector-aligned and < 2**31 while preserving bitwise-identical elementwise
# BF16 output and CUDA Graph replay.
_OUTPUT_GATE_MAX_CHUNK_ELEMS = 1 << 30
_AUX_EMPTY = AuxData()


def _output_gate_chunks(target: torch.Tensor, gate: torch.Tensor, output: torch.Tensor):
    t1d, g1d, o1d = target.view(-1), gate.view(-1), output.view(-1)
    n = t1d.numel()
    if n <= _OUTPUT_GATE_MAX_CHUNK_ELEMS:
        return ((t1d, g1d, o1d),)
    return tuple(
        (t1d[s : s + _OUTPUT_GATE_MAX_CHUNK_ELEMS],
         g1d[s : s + _OUTPUT_GATE_MAX_CHUNK_ELEMS],
         o1d[s : s + _OUTPUT_GATE_MAX_CHUNK_ELEMS])
        for s in range(0, n, _OUTPUT_GATE_MAX_CHUNK_ELEMS)
    )
_AOT_SOURCES = (
    Path(__file__),
    Path(_producer_mod.__file__),
    Path(_common_producer_mod.__file__),
    Path(_block_info_mod.__file__),
    Path(_role_barrier_mod.__file__),
    Path(_gate_mod.__file__),
    Path(_merge_mod.__file__),
    Path(_schedulers_mod.__file__),
    Path(_schedulers_mod.__file__).with_name("fa4-helper-sha256.json"),
)


def _cached_compile(key, build):
    return _shared_cached_compile(
        _COMPILED,
        cache_tag="qwen35_fa4_phase_runtime",
        key=key,
        source_files=_AOT_SOURCES,
        build=build,
        maxsize=32,
    )


@dataclass(frozen=True)
class Config:
    region_size: int = 512
    tile_m: int = 128
    tile_n: int = 64
    pack_gqa: bool = False
    clip_causal: bool = True
    warp_merge: bool | None = None
    prefetch_merge: bool = True
    stream_store: bool = True

    def __post_init__(self):
        if self.tile_m != 128 or self.tile_n not in (64, 128):
            raise ValueError("Unsupported experimental SM100 tile")
        if type(self.region_size) is not int or self.region_size < self.tile_n or self.region_size % self.tile_n:
            raise ValueError("Region must be a positive multiple of KV tile")
        for name in ('pack_gqa', 'clip_causal', 'prefetch_merge', 'stream_store'):
            if type(getattr(self, name)) is not bool:
                raise ValueError(f'{name} must be boolean')
        if self.warp_merge is not None and type(self.warp_merge) is not bool:
            raise ValueError('warp_merge must be boolean or None')


def _producer_pack_gqa(config: "Config", use_2cta: bool, qhead_per_kvhead: int) -> bool:
    """PackGQA needs a query tile holding whole KV-head groups; other ratios stay unpacked.

    Packed and unpacked layouts feed the same per-head rows to the same fold, so the choice
    is a physical schedule and never changes an output bit.
    """
    pack_gqa = True if use_2cta else config.pack_gqa
    return pack_gqa and config.tile_m % qhead_per_kvhead == 0


def _varlen_uses_2cta(config: "Config", page_size: int) -> bool:
    return (
        page_size % config.tile_n == 0
        and config.tile_n == 64
        and config.region_size >= 128
        and config.region_size % 128 == 0
    )


def run_varlen_paged_virtual(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    seqused_k: torch.Tensor,
    page_table: torch.Tensor,
    *,
    output: torch.Tensor,
    lse: torch.Tensor,
    gate: torch.Tensor | None = None,
    ungated: torch.Tensor | None = None,
    seqused_q: torch.Tensor | None = None,
    config: Config = Config(),
) -> tuple[torch.Tensor, torch.Tensor]:
    """Ragged varlen (cu_seqlens_q) + paged KV virtual-split forward.

    Zero per-shape plan cache, zero per-request host loop, zero DtoH sync.
    Preserves the exact fixed-region virtual-split arithmetic (0-ULP bitwise
    equal to per-request paged virtual split, split decode, and training varlen).
    One launch, except short queries of an unpackable head pair (see ``padded_pack``).
    """
    query_heads, kv_heads, qhead_per_kvhead = qwen35_attention_tensor_heads(q, k)
    batch = _validate_varlen_paged_virtual_inputs(
        q, k, v, cu_seqlens_q, seqused_k, page_table, output=output, lse=lse,
        head_dim=256, allowed_page_sizes=(64, 128), family_name="Qwen35 FA4 varlen paged",
        seqused_q=seqused_q, gate=gate, ungated=ungated,
        query_heads=query_heads, kv_heads=kv_heads,
    )

    torch.cuda.set_device(q.device)
    use_2cta = _varlen_uses_2cta(config, k.shape[1])
    use_padded_pack = (
        not _producer_pack_gqa(config, use_2cta, qhead_per_kvhead)
        and _producer_pack_gqa(config, use_2cta, PACKED_QHEADS_PER_KVHEAD)
        and prefers_padded_pack(
            batch=batch, total_q=q.shape[0], kv_capacity=k.shape[1] * page_table.shape[1],
            query_heads=query_heads, kv_heads=kv_heads, sm_count=_sm_count(q.device),
        )
    )
    operands = (q, k, v, cu_seqlens_q, seqused_k, page_table)
    # The gate is elementwise, so it runs once on the restored rows whichever route ran.
    target = output if ungated is None else ungated
    options = dict(output=target, lse=lse, seqused_q=seqused_q, config=config)
    if use_padded_pack:
        run_padded_pack(_launch_varlen_paged_virtual, *operands, **options)
    else:
        _launch_varlen_paged_virtual(*operands, **options)
    if gate is not None:
        _apply_output_gate(target, gate, output)
    return output, lse


def _launch_varlen_paged_virtual(
    q, k, v, cu_seqlens_q, seqused_k, page_table, *, output, lse, seqused_q, config,
) -> None:
    """One ungated producer launch on operands ``run_varlen_paged_virtual`` validated."""
    query_heads, kv_heads, qhead_per_kvhead = qwen35_attention_tensor_heads(q, k)
    producer_args = (
        q, k, v, output, None, 1 / 16,
        cu_seqlens_q, None, seqused_q, seqused_k, page_table,
        None, None, None, None, None, _AUX_EMPTY,
        output.view(-1, 256), lse.view(-1),
        None, None, None,
    )
    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    has_broadcast = any(
        t is not None and 0 in t.stride()
        for t in (q, k, v, output, lse, cu_seqlens_q, seqused_q, seqused_k, page_table)
    )
    paged_kv_non_tma = k.shape[1] % config.tile_n != 0
    static_page_tiles = 0 if paged_kv_non_tma else (k.shape[1] // config.tile_n)
    use_2cta = _varlen_uses_2cta(config, k.shape[1])
    qk_n_factor = 2 if use_2cta else 1
    paged_k_single_tile = bool(use_2cta and k.shape[1] == config.tile_n)
    pack_gqa = _producer_pack_gqa(config, use_2cta, qhead_per_kvhead)

    def _build_producer():
        if use_2cta:
            return FixedRegionForwardSm100(
                256, 256, qhead_per_kvhead=qhead_per_kvhead, is_causal=True, is_split_kv=True,
                pack_gqa=pack_gqa, m_block_size=config.tile_m,
                n_block_size=config.tile_n, q_stage=1, is_persistent=False,
                paged_kv_non_tma=False,
                is_varlen_q=True, use_2cta_instrs=True,
                region_size=config.region_size, clip_causal=config.clip_causal,
                stream_store=config.stream_store, s_double_buffer=True,
                qk_n_factor=qk_n_factor, separate_kv_smem=True,
                paged_k_single_tile=paged_k_single_tile,
                virtual_g_tmem_cols=0, virtual_g_smem_cols=0,
                virtual_softmax_regs=120, virtual_correction_regs=184,
                virtual_other_regs=24,
                dual_correction=True, sm_stats_ping_pong=True, split_p_arrive=0,
                static_page_tiles=static_page_tiles,
            )
        return FixedRegionForwardSm100(
            256, 256, qhead_per_kvhead=qhead_per_kvhead, is_causal=True, is_split_kv=True,
            pack_gqa=pack_gqa, m_block_size=config.tile_m,
            n_block_size=config.tile_n, q_stage=1, is_persistent=False,
            paged_kv_non_tma=paged_kv_non_tma,
            is_varlen_q=True, use_2cta_instrs=False,
            region_size=config.region_size, clip_causal=config.clip_causal,
            stream_store=config.stream_store, s_double_buffer=not paged_kv_non_tma,
            static_page_tiles=static_page_tiles,
        )

    producer_fn = _get_or_compile_varlen_producer(
        _VARLEN_PRODUCER_CACHE,
        fast_key=None if has_broadcast else (
            config, query_heads, kv_heads, k.shape[1], seqused_q is not None, dev_idx,
        ),
        slice_args=producer_args,
        compile_key_prefix=(
            "virtual_varlen",
            query_heads,
            kv_heads,
            config,
            paged_kv_non_tma,
            static_page_tiles,
            use_2cta,
            qk_n_factor,
            paged_k_single_tile,
            pack_gqa,
        ),
        cached_compile_fn=_cached_compile,
        build_producer=_build_producer,
        align_out_arg3=False,
    )
    producer_fn(*producer_args)


def _apply_output_gate(target: torch.Tensor, gate: torch.Tensor, output: torch.Tensor) -> None:
    """Write ``target * sigmoid(gate)`` to ``output``, which may be ``target`` itself."""
    dev_idx = output.device.index if output.device.index is not None else torch.cuda.current_device()
    gate_chunks = _output_gate_chunks(target, gate, output)
    gate_args = gate_chunks[0]
    gate_has_broadcast = any(
        0 in t.stride() for t in (target, gate, output, *gate_args)
    )
    gate_fast_key = None if gate_has_broadcast else (dev_idx, output.dtype)
    gate_fn = _GATE_FAST_CACHE.get(gate_fast_key) if gate_fast_key is not None else None
    if gate_fn is None:
        gate_key = ("output_gate", tuple(_compile_signature(t) for t in gate_args))
        gate_fn = _cached_compile(
            gate_key,
            lambda: cute.compile(
                output_gate,
                *(to_cute_tensor(t) for t in gate_args),
                cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True),
                options="--enable-tvm-ffi",
            ),
        )
        if gate_fast_key is not None:
            _GATE_FAST_CACHE[gate_fast_key] = gate_fn
    for chunk_args in gate_chunks:
        gate_fn(*chunk_args)


def workspace_size_bytes(batch, queries, kv_capacity, region_size, debug=False, query_heads=16):
    """Planned scratch only; final outputs and caller inputs are excluded."""
    if any(type(x) is not int or x <= 0 for x in (batch, queries, kv_capacity, region_size)):
        raise ValueError('Workspace dimensions and region size must be positive integers')
    regions = (kv_capacity + region_size - 1) // region_size
    return regions * batch * queries * query_heads * (257 + (258 if debug else 0)) * 4


class Attention:
    """A fixed shape/capacity plan with changing device sequence lengths.

    Q[B,Q,Hq,256], contiguous K/V[B,K,Hkv,256] or paged K/V[P,page,Hkv,256], with
    (Hq, Hkv) one of ``QWEN35_ATTENTION_HEAD_GEOMETRIES``. The warp-MMA reference
    decode and the debug intermediates exist for 16Q/2KV only.
    Position is causal bottom-right (used_K - used_Q + query_index).
    Returned LSE[B,Hq,Q] and FP32 partials are ungated. Invalid padded rows
    are outside the kernel comparison surface until their lengths are valid.
    """

    def __init__(self, q, k, v, *, config=Config(), gate=None, page_table=None,
                 seqused_q=None, seqused_k=None, kv_capacity=None, debug=False,
                 workspace_limit_bytes=8 << 30, workspace=None, output=None, route=None,
                 ungated=None, lse_rows=None):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('FA4 plans must be warmed before CUDA Graph capture')
        if not q.is_cuda or not is_sm100(q.device):
            raise ValueError("Qwen35 FA4 research requires SM100")
        query_heads, kv_heads, qhead_per_kvhead = qwen35_attention_tensor_heads(q, k)
        if q.ndim != 4:
            raise ValueError("Expected Q[B,Q,Hq,256]")
        if any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v)):
            raise ValueError("Q/K/V must be BF16 on one device")
        if k.shape != v.shape:
            raise ValueError("Expected matching K/V[..., Hkv, 256]")
        self.query_heads, self.kv_heads, self.qhead_per_kvhead = query_heads, kv_heads, qhead_per_kvhead
        if gate is not None and (gate.shape != q.shape or gate.dtype != q.dtype or not gate.is_contiguous()):
            raise ValueError("Gate must be contiguous BF16 with Q shape")
        if not q.is_contiguous() or q.data_ptr() % 16:
            raise ValueError('Q must be contiguous and 16-byte aligned')
        # vLLM NHD pages are views of [blocks, heads, page, K+V]. TMA
        # consumes their actual strides without copying the complete cache.
        for tensor in (k, v):
            if (tensor.data_ptr() % 16 or tensor.stride(-1) != 1
                    or any(s <= 0 or s % 8 for s in tensor.stride()[:-1])):
                raise ValueError('K/V require aligned positive outer strides and unit D stride')
        if k.ndim != 4 or min(q.shape[:2]) < 1 or min(k.shape[:2]) < 1:
            raise ValueError('Positive dense query and KV capacities are required')
        if gate is not None and (gate.device != q.device or gate.data_ptr() % 16):
            raise ValueError('Gate must be aligned on the Q device')
        batch, queries = q.shape[:2]
        if page_table is None:
            if k.shape[0] != batch:
                raise ValueError('Contiguous Q and K/V batch dimensions must match')
            physical_capacity = k.shape[1]
        else:
            if (page_table.device != q.device or page_table.dtype != torch.int32
                    or page_table.ndim != 2 or page_table.shape[0] != batch
                    or page_table.shape[1] < 1 or not page_table.is_contiguous()
                    or k.shape[1] not in (64, 128)):
                raise ValueError('Expected contiguous int32 page table [B, pages] with page64/128')
            physical_capacity = k.shape[1] * page_table.shape[1]
            ids = page_table.detach().cpu()
            if bool((ids < 0).any()) or bool((ids >= k.shape[0]).any()):
                raise ValueError('Every page-table slot must name an allocated physical page')
        capacity = physical_capacity if kv_capacity is None else kv_capacity
        if type(capacity) is not int or not 0 < capacity <= physical_capacity:
            raise ValueError('KV capacity must be positive and fit physical storage')
        if capacity != physical_capacity and seqused_k is None:
            raise ValueError('A smaller KV capacity requires explicit used-K lengths')
        for name, lengths, bound in [('Q', seqused_q, queries), ('K', seqused_k, capacity)]:
            if lengths is not None:
                if (lengths.device != q.device or lengths.dtype != torch.int32
                        or lengths.shape != (batch,) or not lengths.is_contiguous()):
                    raise ValueError(f'Used-{name} lengths must be contiguous device int32 [B]')
                values = lengths.detach().cpu()
                if bool((values < 0).any()) or bool((values > bound).any()):
                    raise ValueError(f'Used-{name} length exceeds declared capacity')
        if type(workspace_limit_bytes) is not int or workspace_limit_bytes <= 0:
            raise ValueError('Workspace limit must be a positive byte count')
        # Multi-token queries use the virtual split; the split decode is also
        # its exactness oracle (route="decode" accepts any query capacity).
        route = route or ("decode" if queries == 1 else "virtual")
        if route not in ("decode", "virtual"):
            raise ValueError("Unknown Qwen3.5 FA4 route")
        if route == "virtual":
            torch.cuda.set_device(q.device)
            self._plan_virtual(q, k, v, gate, page_table, seqused_q, seqused_k,
                               capacity, config, debug, output, ungated, lse_rows)
            return
        torch.cuda.set_device(q.device)
        if ungated is not None:
            raise ValueError('A separate ungated output is a virtual-route output')
        if lse_rows is not None:
            raise ValueError('External lse_rows is a virtual-route output')
        needed = workspace_size_bytes(batch, queries, capacity, config.region_size, debug, query_heads)
        if needed > workspace_limit_bytes:
            raise ValueError(f'Planned workspace {needed} exceeds limit {workspace_limit_bytes}')
        verify_fa4_source()
        self.config = config
        self.inputs = (q, k, v)
        self.gate = gate
        self.page_table = page_table
        self.seqused_q = seqused_q
        self.seqused_k = seqused_k
        self.kv_capacity = capacity
        batch, queries = q.shape[:2]
        splits = (self.kv_capacity + config.region_size - 1) // config.region_size
        if output is not None and (output.shape != q.shape or output.dtype != q.dtype
                or output.device != q.device or not output.is_contiguous() or output.data_ptr() % 16):
            raise ValueError('Output must be aligned contiguous BF16 with Q shape/device')
        if workspace is not None and (debug or workspace.dtype != torch.uint8 or workspace.device != q.device
                or not workspace.is_contiguous() or workspace.data_ptr() % 16
                or workspace.numel() < needed):
            raise ValueError('External workspace must be aligned device uint8 with sufficient capacity; debug unsupported')
        self.output = torch.empty_like(q) if output is None else output
        self._binding_signature = tuple(_signature(t) for t in (q, k, v, gate, self.output))
        self.lse_rows = torch.empty((batch, queries, query_heads), dtype=torch.float32, device=q.device)
        self.route = "decode"
        if config.tile_n != 64:
            raise ValueError("Warp decode requires KV64")
        from .decode_sm100 import Sm100Decode, is_sm100_decode_eligible
        if is_sm100_decode_eligible(
            q, k, v, gate, self.output, page_table,
            config.region_size, config.tile_n, debug, config.warp_merge,
        ):
            self._sm100_decode = True
            self.prefixes = None
            self.decode = Sm100Decode(
                batch, capacity, config.region_size, k.shape[1],
                seqused_k is not None, seqused_q is not None, gate is not None, q.device,
                query_heads=query_heads, kv_heads=kv_heads,
            )
            rows = batch * queries * query_heads
            if self.decode.needs_workspace:
                self.partial, self.partial_lse = _allocate_sm100_decode_workspace(
                    workspace, rows=rows, splits=splits, head_dim=256, device=q.device,
                )
            else:
                self.partial = None
                self.partial_lse = None
            # Keep producer_args layout so the vLLM adapter can rebind slots 9 and 10.
            self.producer_args = (q, k, v, self.partial, self.partial_lse, 1 / 16,
                                  None, None, seqused_q, seqused_k, page_table)
            self.producer = self.decode
            self.merge_args = None
            self.reducer = None
            self.decode.bind(
                q, k, v, gate, self.output, self.lse_rows, page_table, seqused_q, seqused_k,
                p0=self.partial, l0=self.partial_lse,
            )
            return

        if (query_heads, kv_heads) != (16, 2):
            raise ValueError(
                f"The warp-MMA reference decode supports 16Q/2KV only, got {query_heads}Q/{kv_heads}KV; "
                "Sm100Decode needs a page table, one query token, KV64 tiles and debug=False"
            )
        self._sm100_decode = False
        self.decode = None
        if workspace is not None:
            elements = splits * batch * queries * 16
            self.partial = workspace[:elements * 256 * 4].view(torch.float32).view(splits, batch, queries, 16, 256)
            self.partial_lse = workspace[elements * 256 * 4:needed].view(torch.float32).view(splits, batch, 16, queries)
        else:
            self.partial = torch.empty((splits, batch, queries, 16, 256), dtype=torch.float32, device=q.device)
            self.partial_lse = torch.empty((splits, batch, 16, queries), dtype=torch.float32, device=q.device)
        self.prefixes = torch.empty((splits, batch * queries * 16, 258), dtype=torch.float32, device=q.device) if debug else None
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        # WarpDecode argument order; the vLLM adapter rebinds 9 and 10.
        self.producer_args = (q, k, v, self.partial, self.partial_lse, 1 / 16,
                              None, None, seqused_q, seqused_k, page_table)
        from .decode import WarpDecode
        self.producer = WarpDecode(batch, queries, capacity, config.region_size)
        self.merge_args = (self.partial.view(splits, -1, 256), self.partial_lse,
                           gate.view(-1, 256) if gate is not None else None,
                           self.output.view(-1, 256), self.lse_rows.view(-1), self.prefixes)
        use_warp_merge = config.warp_merge if config.warp_merge is not None else batch * queries * 16 >= 2048
        merge_fn = ordered_merge_warp if use_warp_merge else ordered_merge_prefetch if config.prefetch_merge else ordered_merge
        merge_key = ("merge", merge_fn.__name__, tuple(_compile_signature(t) for t in self.merge_args))
        self.reducer = _cached_compile(merge_key, lambda: cute.compile(merge_fn, *(to_cute_tensor(t) if t is not None else None for t in self.merge_args),
                                    stream, options="--enable-tvm-ffi"))

    def _plan_virtual(self, q, k, v, gate, page_table, seqused_q, seqused_k,
                      capacity, config, debug, output, ungated, lse_rows=None):
        """One producer launch; each CTA folds its tile's regions in order.

        No partial workspace, fills or merge launch. The producer writes the
        ungated output (to `ungated` when given, else in place in `output`);
        a gate is applied by the elementwise output_gate epilogue. With
        debug, the producer also writes every visited region's partial,
        partial LSE and merge prefix in the explicit route's layouts.
        """
        verify_fa4_source()
        batch, queries = q.shape[:2]
        heads = self.query_heads
        if debug and (self.query_heads, self.kv_heads) != (16, 2):
            raise ValueError("Debug intermediates mirror the 16Q/2KV split decode layouts only")
        splits = (capacity + config.region_size - 1) // config.region_size
        for name, tensor in (('Output', output), ('Ungated output', ungated)):
            if tensor is not None and (tensor.shape != q.shape or tensor.dtype != q.dtype
                    or tensor.device != q.device or not tensor.is_contiguous()
                    or tensor.data_ptr() % 16):
                raise ValueError(f'{name} must be aligned contiguous BF16 with Q shape/device')
        if lse_rows is not None and (
            lse_rows.shape != (batch, queries, heads)
            or lse_rows.dtype != torch.float32
            or lse_rows.device != q.device
            or not lse_rows.is_contiguous()
            or lse_rows.data_ptr() % 4
        ):
            raise ValueError('lse_rows must be aligned contiguous FP32 [B,Q,Hq] on Q device')
        self.config = config
        self.route = "virtual"
        self._sm100_decode = False
        self.decode = None
        self.inputs = (q, k, v)
        self.gate = gate
        self.page_table = page_table
        self.seqused_q = seqused_q
        self.seqused_k = seqused_k
        self.kv_capacity = capacity
        self.output = torch.empty_like(q) if output is None else output
        self.ungated = ungated
        self._owns_lse = lse_rows is None
        self.lse_rows = (
            torch.empty((batch, queries, heads), dtype=torch.float32, device=q.device)
            if lse_rows is None
            else lse_rows
        )
        self._binding_signature = tuple(
            _signature(t)
            for t in (q, k, v, gate, self.output, ungated, None if self._owns_lse else self.lse_rows)
        )
        if debug:
            # The explicit route's fills: unvisited slots stay +0 / -inf.
            self.partial = torch.zeros((splits, batch, queries, 16, 256), dtype=torch.float32, device=q.device)
            self.partial_lse = torch.full((splits, batch, 16, queries), -float('inf'), dtype=torch.float32, device=q.device)
            self.prefixes = torch.full((splits, batch * queries * 16, 258), float('nan'), dtype=torch.float32, device=q.device)
        else:
            self.partial = self.partial_lse = self.prefixes = None
        paged_kv_non_tma = page_table is not None and k.shape[1] % config.tile_n != 0
        static_page_tiles = (
            (k.shape[1] // config.tile_n)
            if (page_table is not None and not paged_kv_non_tma)
            else 0
        )
        use_2cta = (
            not paged_kv_non_tma
            and seqused_q is None
            and config.tile_n == 64
            and config.region_size >= 128
            and config.region_size % 128 == 0
        )
        qk_n_factor = 2 if use_2cta else 1
        paged_k_single_tile = bool(use_2cta and page_table is not None and k.shape[1] == config.tile_n)
        pack_gqa = _producer_pack_gqa(config, use_2cta, self.qhead_per_kvhead)
        if use_2cta:
            producer = FixedRegionForwardSm100(
                256, 256, qhead_per_kvhead=self.qhead_per_kvhead, is_causal=True, is_split_kv=True,
                pack_gqa=pack_gqa, m_block_size=config.tile_m,
                n_block_size=config.tile_n, q_stage=1, is_persistent=False,
                paged_kv_non_tma=False,
                is_varlen_q=False, use_2cta_instrs=True,
                region_size=config.region_size, clip_causal=config.clip_causal,
                stream_store=config.stream_store, s_double_buffer=True,
                qk_n_factor=qk_n_factor, separate_kv_smem=True,
                paged_k_single_tile=paged_k_single_tile,
                virtual_g_tmem_cols=0, virtual_g_smem_cols=0,
                virtual_softmax_regs=120, virtual_correction_regs=184,
                virtual_other_regs=24,
                dual_correction=True, sm_stats_ping_pong=True, split_p_arrive=0,
                static_page_tiles=static_page_tiles,
            )
        else:
            producer = FixedRegionForwardSm100(
                256, 256, qhead_per_kvhead=self.qhead_per_kvhead, is_causal=True, is_split_kv=True,
                pack_gqa=pack_gqa, m_block_size=config.tile_m,
                n_block_size=config.tile_n, q_stage=1, is_persistent=False,
                paged_kv_non_tma=paged_kv_non_tma,
                is_varlen_q=seqused_q is not None, use_2cta_instrs=False,
                region_size=config.region_size, clip_causal=config.clip_causal,
                stream_store=config.stream_store, s_double_buffer=not paged_kv_non_tma,
                static_page_tiles=static_page_tiles,
            )
        self.producer_object = producer
        self.producer_args = self._virtual_args()
        stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        compile_args = tuple(_virtual_cute(t, i) for i, t in enumerate(self.producer_args))
        key = ("virtual", self.query_heads, self.kv_heads, config, paged_kv_non_tma, static_page_tiles, debug, use_2cta, qk_n_factor,
               paged_k_single_tile, pack_gqa,
               tuple(_compile_signature(t) for t in self.producer_args))
        self.producer = _cached_compile(key, lambda: cute.compile(
            producer, *compile_args, stream, options="--enable-tvm-ffi"))
        self.merge_args = None
        self.reducer = None
        if gate is not None:
            gate_args = self._gate_chunks()[0]
            gate_key = ("output_gate", tuple(_compile_signature(t) for t in gate_args))
            self.gate_fn = _cached_compile(gate_key, lambda: cute.compile(
                output_gate, *(to_cute_tensor(t) for t in gate_args), stream, options="--enable-tvm-ffi"))
        else:
            self.gate_fn = None

    def _virtual_args(self):
        q, k, v = self.inputs
        target = self.output if self.ungated is None else self.ungated
        return (q, k, v, self.output, None, 1 / 16, None, None,
                self.seqused_q, self.seqused_k, self.page_table,
                None, None, None, None, None, AuxData(),
                None if target is None else target.view(-1, 256), self.lse_rows.view(-1),
                None if self.partial is None else self.partial.view(self.partial.shape[0], -1, 256),
                self.partial_lse, self.prefixes)

    def _gate_chunks(self):
        target = self.output if self.ungated is None else self.ungated
        return _output_gate_chunks(target, self.gate, self.output)

    @property
    def workspace_bytes(self):
        if self.route == "virtual":
            return 0
        if self._sm100_decode:
            if self.partial is None:
                return 0
            return self.partial.numel() * 4 + self.partial_lse.numel() * 4
        return self.partial.numel() * 4 + self.partial_lse.numel() * 4 + (self.prefixes.numel() * 4 if self.prefixes is not None else 0)

    def run(self):
        torch.cuda.set_device(self.output.device)
        if self.route == "virtual":
            if self.partial is not None:
                # Debug slots a run does not visit must not keep an earlier
                # run's values: reset to the split route's +0 / -inf (prefix NaN).
                self.partial.zero_()
                self.partial_lse.fill_(-float('inf'))
                self.prefixes.fill_(float('nan'))
            self.producer(*self.producer_args)
            if self.gate_fn is not None:
                for chunk_args in self._gate_chunks():
                    self.gate_fn(*chunk_args)
            return self.output, self.lse_rows.permute(0, 2, 1)
        if self._sm100_decode:
            self.decode.run()
            return self.output, self.lse_rows.permute(0, 2, 1)
        # Decode writes every partial slot, including empty regions and padded rows.
        self.producer(*self.producer_args)
        self.reducer(*self.merge_args)
        return self.output, self.lse_rows.permute(0, 2, 1)

    def bind(self, q, k, v, gate, output, ungated=None, *,
             page_table=None, seqused_q=None, seqused_k=None, lse_rows=None):
        """Rebind same-layout storage between layers; metadata/scratch stay owned.

        No allocation, device readback or compilation occurs here. Captured
        callers retain the bound tensor addresses for that graph's lifetime.
        """
        if self.route == "virtual":
            bound_lse = None if self._owns_lse else lse_rows
            if self._owns_lse and lse_rows is not None:
                raise ValueError('Cannot bind external lse_rows onto an internal-LSE plan')
            if self._binding_signature != tuple(_signature(t) for t in (q, k, v, gate, output, ungated, bound_lse)):
                raise ValueError('Rebinding a FA4 plan requires identical tensor layouts')
            self.inputs, self.gate, self.output, self.ungated = (q, k, v), gate, output, ungated
            if not self._owns_lse:
                self.lse_rows = lse_rows
            self.producer_args = self._virtual_args()
            return
        if ungated is not None or lse_rows is not None:
            raise ValueError('A separate ungated/lse_rows output is a virtual-route output')
        if self._binding_signature != tuple(_signature(t) for t in (q, k, v, gate, output)):
            raise ValueError('Rebinding a FA4 plan requires identical tensor layouts')
        if self._sm100_decode:
            pt = page_table if page_table is not None else self.producer_args[10]
            uk = seqused_k if seqused_k is not None else self.producer_args[9]
            uq = seqused_q if seqused_q is not None else self.producer_args[8]
            if (uk is not None) != self.decode._has_uk or (uq is not None) != self.decode._has_uq:
                raise ValueError('Rebinding cannot add or remove seqused metadata')
            if (pt is None or pt.shape != self.page_table.shape or pt.dtype != self.page_table.dtype
                    or pt.device != self.page_table.device or not pt.is_contiguous()):
                raise ValueError('Rebinding requires matching contiguous int32 page_table layout')
            self.page_table, self.seqused_q, self.seqused_k = pt, uq, uk
            self.inputs, self.gate, self.output = (q, k, v), gate, output
            self.producer_args = (q, k, v, self.partial, self.partial_lse, 1 / 16,
                                  None, None, uq, uk, pt)
            self.decode.bind(
                q, k, v, gate, output, self.lse_rows, pt, uq, uk,
                p0=self.partial, l0=self.partial_lse,
            )
            return
        self.inputs, self.gate, self.output = (q, k, v), gate, output
        self.producer_args = (q, k, v, *self.producer_args[3:])
        self.merge_args = (self.merge_args[0], self.partial_lse,
                           None if gate is None else gate.view(-1, 256),
                           output.view(-1, 256), self.lse_rows.view(-1), self.prefixes)

    def release_bindings(self):
        """Drop caller activations after HF forward; keep compiled plan/scratch.

        HF autograd owns its saved tensors. A cached plan must not retain a
        previous layer's activation graph or an FSDP materialized Parameter.
        Rebind before the next run. Captured rollout plans retain their inputs.
        """
        if self.route == "virtual":
            self.inputs, self.gate, self.output, self.ungated = (None, None, None), None, None, None
            lse_slot = self.producer_args[18] if self._owns_lse else None
            if not self._owns_lse:
                self.lse_rows = None
            self.producer_args = (None, None, None, None, *self.producer_args[4:17],
                                  None, lse_slot, *self.producer_args[19:])
            assert len(self.producer_args) == 22
            return
        if self._sm100_decode:
            self.inputs, self.gate, self.output = (None, None, None), None, None
            self.producer_args = (None, None, None, *self.producer_args[3:])
            self.decode.release_bindings()
            return
        self.inputs, self.gate, self.output = (None, None, None), None, None
        self.producer_args = (None, None, None, *self.producer_args[3:])
        self.merge_args = (self.merge_args[0], self.partial_lse, None, None,
                           self.lse_rows.view(-1), self.prefixes)
