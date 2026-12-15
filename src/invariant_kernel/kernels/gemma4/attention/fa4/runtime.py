# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/gemma4/attention/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Fixed-region Gemma global attention, separate QK512/PV256 slices.

Multi-token queries use the virtual split (one producer launch per PV256 slice,
regions folded in the CTA, no partial workspace). Q capacity 1 uses the split
warp decode + ordered merge, which is also the virtual split's exactness oracle
(route="decode" accepts any query capacity).
"""
from ....common.arch import is_sm100, sm_count as _arch_sm_count
from dataclasses import dataclass
from collections import OrderedDict
from pathlib import Path
import torch
import cutlass
import cutlass.cute as cute
from flash_attn.cute.cute_dsl_utils import to_cute_tensor
from flash_attn.cute.utils import AuxData
from ....common.cute_aot_cache import load_or_compile_cute_aot
from ....common.fa4 import block_info as _block_info_mod
from ....common.fa4 import merge as _merge_mod
from ....common.fa4 import producer as _common_producer_mod
from ....common.fa4 import role_barrier as _role_barrier_mod
from ....common.fa4 import schedulers as _schedulers_mod
from ....common.fa4.phase_host import (
    allocate_sm100_decode_workspace as _allocate_sm100_decode_workspace,
    cached_compile as _shared_cached_compile,
    compile_signature as _compile_signature,
    get_or_compile_varlen_producer as _get_or_compile_varlen_producer,
    tensor_signature as _signature,
    validate_varlen_paged_virtual_inputs as _validate_varlen_paged_virtual_inputs,
    virtual_cute_arg as _shared_virtual_cute_arg,
)
from . import producer as _producer_mod
from ....common.fa4.source_contract import verify_fa4_source
from .producer import FixedRegionForwardSm100
from ....common.fa4.merge import ordered_merge, ordered_merge_warp


_AOT_SOURCES = (
    Path(__file__),
    Path(_producer_mod.__file__),
    Path(_common_producer_mod.__file__),
    Path(_block_info_mod.__file__),
    Path(_role_barrier_mod.__file__),
    Path(_merge_mod.__file__),
    Path(_schedulers_mod.__file__),
    Path(_schedulers_mod.__file__).with_name("fa4-helper-sha256.json"),
)
_AUX_STREAMS = {}
_AUX_EVENTS = {}
_AUX_EMPTY = AuxData()
_VARLEN_PRODUCER_CACHE: dict[tuple, object] = {}
_VARLEN_CONTIG_PRODUCER_CACHE: dict[tuple, object] = {}


def _compiled_cache() -> OrderedDict:
    cache = getattr(_compiled_cache, "_store", None)
    if cache is None:
        cache = OrderedDict()
        _compiled_cache._store = cache
    return cache


def _get_aux_stream(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    stream = _AUX_STREAMS.get(idx)
    if stream is None:
        stream = torch.cuda.Stream(device=device)
        _AUX_STREAMS[idx] = stream
    return stream


def _get_aux_events(device):
    idx = device.index if device.index is not None else torch.cuda.current_device()
    events = _AUX_EVENTS.get(idx)
    if events is None:
        events = (torch.cuda.Event(), torch.cuda.Event())
        _AUX_EVENTS[idx] = events
    return events


def _cached_compile(key, build):
    return _shared_cached_compile(
        _compiled_cache(),
        cache_tag="gemma4_fa4_phase_runtime",
        key=key,
        source_files=_AOT_SOURCES,
        build=build,
        maxsize=64,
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
    seqused_q: torch.Tensor | None = None,
    config: "Config | None" = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch ragged varlen (cu_seqlens_q) + paged KV virtual-split forward.

    Runs the two PV256 slices of Gemma 4's QK512/PV256 fixed-region virtual split
    directly over all prefill requests in one batched varlen launch per slice,
    eliminating per-request Python loops while preserving exact 0-ULP parity
    with per-request virtual split, split decode, and training contiguous FA4.
    """
    if config is None:
        config = Config()
    if config.tile_n != 32:
        raise ValueError("Phase family supports KV32 only")
    batch = _validate_varlen_paged_virtual_inputs(
        q, k, v, cu_seqlens_q, seqused_k, page_table, output=output, lse=lse,
        head_dim=512, allowed_page_sizes=(32, 64, 128), family_name="Experimental Gemma FA4",
        seqused_q=seqused_q,
    )

    torch.cuda.set_device(q.device)
    out_2d = output.view(-1, 512)
    lse_1d = lse.view(-1)
    args0 = (
        q, k, v[..., :256], output[..., :256], None, 1.0,
        cu_seqlens_q, None, seqused_q, seqused_k, page_table,
        None, None, None, None, None, _AUX_EMPTY,
        out_2d[:, :256], lse_1d,
        None, None, None,
    )
    args1 = (
        q, k, v[..., 256:], output[..., 256:], None, 1.0,
        cu_seqlens_q, None, seqused_q, seqused_k, page_table,
        None, None, None, None, None, _AUX_EMPTY,
        out_2d[:, 256:], None,
        None, None, None,
    )
    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    has_broadcast = any(
        t is not None and 0 in t.stride()
        for t in (q, k, v, output, lse, cu_seqlens_q, seqused_q, seqused_k, page_table)
    )

    def _get_slice_fn(slice_args, write_lse: bool):
        paged_kv_non_tma = k.shape[1] % config.tile_n != 0
        use_2cta = True
        qk_n_factor = 2 if (use_2cta and not paged_kv_non_tma and config.tile_n == 32 and k.shape[1] == config.tile_n) else 1
        use_dual_corr = use_2cta and not paged_kv_non_tma
        g_tmem_cols = 0 if use_dual_corr else (128 if qk_n_factor == 2 else 192)
        sm_regs, cr_regs, ot_regs = (120, 184, 24) if use_dual_corr else (None, 208, None)
        return _get_or_compile_varlen_producer(
            _VARLEN_PRODUCER_CACHE,
            fast_key=None if has_broadcast else (config, k.shape[1], seqused_q is not None, write_lse, dev_idx),
            slice_args=slice_args,
            compile_key_prefix=(
                "virtual_varlen",
                config,
                paged_kv_non_tma,
                use_2cta,
                qk_n_factor,
                use_dual_corr,
                write_lse,
            ),
            cached_compile_fn=_cached_compile,
            build_producer=lambda: FixedRegionForwardSm100(
                512, 256, qhead_per_kvhead=8,
                is_causal=True, is_split_kv=True, pack_gqa=config.pack_gqa,
                m_block_size=128, n_block_size=config.tile_n, q_stage=1,
                is_persistent=False,
                mask_mod=None, has_aux_tensors=False,
                paged_kv_non_tma=paged_kv_non_tma,
                is_varlen_q=True, use_2cta_instrs=use_2cta,
                region_size=config.region_size, clip_causal=True, stream_store=True,
                s_double_buffer=not paged_kv_non_tma,
                virtual_g_tmem_cols=g_tmem_cols,
                virtual_g_smem_cols=0,
                virtual_correction_regs=cr_regs,
                virtual_softmax_regs=sm_regs,
                virtual_other_regs=ot_regs,
                qk_n_factor=qk_n_factor,
                dual_v_chunk=False,
                dual_correction=use_dual_corr,
                sm_stats_ping_pong=use_dual_corr,
            ),
            align_out_arg3=True,
        )

    fn0 = _get_slice_fn(args0, True)
    fn1 = _get_slice_fn(args1, False)
    sm_count = _arch_sm_count(q.device)
    est_ctas_per_slice = (((q.shape[0] + 15) // 16) + batch) * (2 if config.pack_gqa else 16)
    _launch_varlen_virtual_slices(
        q.device,
        fn0,
        args0,
        fn1,
        args1,
        parallel=est_ctas_per_slice <= sm_count,
    )
    return output, lse


def _launch_varlen_virtual_slices(
    device: torch.device,
    fn0,
    args0: tuple,
    fn1,
    args1: tuple,
    *,
    parallel: bool,
) -> None:
    if parallel and not torch.cuda.is_current_stream_capturing():
        cur_stream = torch.cuda.current_stream(device)
        aux_stream = _get_aux_stream(device)
        fork_ev, join_ev = _get_aux_events(device)
        fork_ev.record(cur_stream)
        aux_stream.wait_event(fork_ev)
        for t in args1:
            if isinstance(t, torch.Tensor):
                t.record_stream(aux_stream)
        try:
            fn0(*args0)
            with torch.cuda.stream(aux_stream):
                fn1(*args1)
        finally:
            join_ev.record(aux_stream)
            cur_stream.wait_event(join_ev)
    else:
        fn0(*args0)
        fn1(*args1)


def _validate_varlen_contiguous_virtual_inputs(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    output: torch.Tensor,
    lse: torch.Tensor,
) -> int:
    if not q.is_cuda or not is_sm100(q.device):
        raise ValueError("Experimental Gemma FA4 varlen contiguous requires SM100")
    if q.ndim != 3 or tuple(q.shape[1:]) != (16, 512) or q.shape[0] < 1:
        raise ValueError("Expected Q[total_q,16,512] with total_q >= 1")
    if k.ndim != 3 or k.shape != v.shape or tuple(k.shape[1:]) != (2, 512) or k.shape[0] < 1:
        raise ValueError("Expected contiguous K/V[total_k,2,512] with total_k >= 1")
    if any(t.dtype != torch.bfloat16 or t.device != q.device for t in (q, k, v, output)):
        raise ValueError("Q/K/V/output must be BF16 on one device")
    if (
        not q.is_contiguous()
        or not output.is_contiguous()
        or q.data_ptr() % 16
        or output.data_ptr() % 16
        or output.shape != q.shape
    ):
        raise ValueError("Q/output must be aligned contiguous BF16 with matching shape")
    for tensor in (k, v):
        if tensor.data_ptr() % 16 or tensor.stride(-1) != 1 or any(s <= 0 or s % 8 for s in tensor.stride()[:-1]):
            raise ValueError("K/V require aligned positive outer strides and unit D stride")
    if (
        lse.shape != (q.shape[0], 16)
        or lse.dtype != torch.float32
        or lse.device != q.device
        or not lse.is_contiguous()
        or lse.data_ptr() % 4
    ):
        raise ValueError("lse must be aligned contiguous FP32 [total_q,16] on Q device")
    for name, cu in (("cu_seqlens_q", cu_seqlens_q), ("cu_seqlens_k", cu_seqlens_k)):
        if (
            cu.ndim != 1
            or cu.dtype != torch.int32
            or cu.device != q.device
            or not cu.is_contiguous()
            or cu.shape[0] < 2
        ):
            raise ValueError(f"{name} must be contiguous device int32 [B+1]")
    if cu_seqlens_q.shape != cu_seqlens_k.shape:
        raise ValueError("cu_seqlens_q and cu_seqlens_k must have identical shapes")
    return int(cu_seqlens_q.shape[0] - 1)


def run_varlen_contiguous_virtual(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    output: torch.Tensor,
    lse: torch.Tensor,
    config: "Config | None" = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch ragged varlen (cu_seqlens_q/k) contiguous KV virtual-split forward.

    Runs Gemma 4's QK512/PV256 fixed-region virtual split across all packed
    sequences in one varlen launch per PV256 slice, preserving exact 0-ULP
    parity with single-sequence contiguous FA4 and paged rollout.
    """
    if config is None:
        config = Config()
    if config.tile_n != 32:
        raise ValueError("Phase family supports KV32 only")
    batch = _validate_varlen_contiguous_virtual_inputs(
        q, k, v, cu_seqlens_q, cu_seqlens_k, output=output, lse=lse
    )

    torch.cuda.set_device(q.device)
    out_2d = output.view(-1, 512)
    lse_1d = lse.view(-1)
    args0 = (
        q, k, v[..., :256], output[..., :256], None, 1.0,
        cu_seqlens_q, cu_seqlens_k, None, None, None,
        None, None, None, None, None, _AUX_EMPTY,
        out_2d[:, :256], lse_1d,
        None, None, None,
    )
    args1 = (
        q, k, v[..., 256:], output[..., 256:], None, 1.0,
        cu_seqlens_q, cu_seqlens_k, None, None, None,
        None, None, None, None, None, _AUX_EMPTY,
        out_2d[:, 256:], None,
        None, None, None,
    )
    dev_idx = q.device.index if q.device.index is not None else torch.cuda.current_device()
    has_broadcast = any(
        0 in t.stride()
        for t in (q, k, v, output, lse, cu_seqlens_q, cu_seqlens_k)
    )
    k_total_is_1 = k.shape[0] == 1
    q_total_is_1 = q.shape[0] == 1

    def _get_slice_fn(slice_args, write_lse: bool):
        use_2cta = True
        qk_n_factor = 2 if config.tile_n == 32 else 1
        use_dual_corr = True
        g_tmem_cols = 0
        sm_regs, cr_regs, ot_regs = (120, 184, 24)
        return _get_or_compile_varlen_producer(
            _VARLEN_CONTIG_PRODUCER_CACHE,
            fast_key=(
                None
                if (has_broadcast or q_total_is_1 or k_total_is_1)
                else (config, write_lse, dev_idx)
            ),
            slice_args=slice_args,
            compile_key_prefix=(
                "virtual_varlen_contig_v2",
                config,
                use_2cta,
                qk_n_factor,
                use_dual_corr,
                write_lse,
            ),
            cached_compile_fn=_cached_compile,
            build_producer=lambda: FixedRegionForwardSm100(
                512, 256, qhead_per_kvhead=8,
                is_causal=True, is_split_kv=True, pack_gqa=config.pack_gqa,
                m_block_size=128, n_block_size=config.tile_n, q_stage=1,
                is_persistent=False,
                mask_mod=None, has_aux_tensors=False,
                paged_kv_non_tma=False,
                is_varlen_q=True, use_2cta_instrs=use_2cta,
                region_size=config.region_size, clip_causal=True, stream_store=True,
                s_double_buffer=True,
                virtual_g_tmem_cols=g_tmem_cols,
                virtual_g_smem_cols=0,
                virtual_correction_regs=cr_regs,
                virtual_softmax_regs=sm_regs,
                virtual_other_regs=ot_regs,
                qk_n_factor=qk_n_factor,
                dual_v_chunk=False,
                dual_correction=use_dual_corr,
                sm_stats_ping_pong=use_dual_corr,
                q_evict=0x12F0000000000000,
            ),
            align_out_arg3=True,
        )

    fn0 = _get_slice_fn(args0, True)
    fn1 = _get_slice_fn(args1, False)
    sm_count = _arch_sm_count(q.device)
    est_ctas_per_slice = (((q.shape[0] + 15) // 16) + batch) * (2 if config.pack_gqa else 16)
    _launch_varlen_virtual_slices(
        q.device,
        fn0,
        args0,
        fn1,
        args1,
        parallel=est_ctas_per_slice <= sm_count,
    )
    return output, lse


def workspace_size_bytes(batch, queries, capacity, region, debug=False):
    return 2 * ((capacity + region - 1) // region) * batch * queries * 16 * (257 + (258 if debug else 0)) * 4


@dataclass(frozen=True)
class Config:
    region_size: int = 256
    tile_n: int = 32
    pack_gqa: bool = True
    warp_merge: bool = True

    def __post_init__(self):
        if self.region_size not in (256, 512) or self.tile_n not in (32, 64):
            raise ValueError('Experimental global family supports R256/512 and KV32/64 only')


class Attention:
    def __init__(self, q, k, v, *, config=Config(), page_table=None,
                 seqused_q=None, seqused_k=None,
                 workspace_limit_bytes=8 << 30, debug=False, route=None,
                 workspace=None, output=None, kv_capacity=None, validate_metadata=True):
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('Warm Gemma FA4 plan before capture')
        if not q.is_cuda or not is_sm100(q.device):
            raise ValueError('Experimental Gemma FA4 requires SM100')
        torch.cuda.set_device(q.device)
        if q.ndim != 4 or q.shape[-2:] != (16, 512) or k.ndim != 4:
            raise ValueError('Expected Q[B,Q,16,512], K/V[...,2,512]')
        if k.shape != v.shape or k.shape[-2:] != (2, 512):
            raise ValueError('Expected matching K/V[...,2,512]')
        for t in (q,k,v):
            if t.dtype != torch.bfloat16 or t.device != q.device or t.stride(-1) != 1 or t.data_ptr() % 16:
                raise ValueError('Aligned BF16 Q/K/V with contiguous D on one device required')
        if not q.is_contiguous():
            raise ValueError('Contiguous Q required')
        if any(stride <= 0 or stride % 8 for t in (k,v) for stride in t.stride()[:-1]):
            raise ValueError('K/V outer strides must be positive multiples of eight BF16 values')
        b, nq = q.shape[:2]
        if min(b,nq,k.shape[0],k.shape[1]) <= 0:
            raise ValueError('Positive capacities required')
        if page_table is None:
            if k.shape[0] != b:
                raise ValueError('Mismatched contiguous batch')
            capacity = k.shape[1]
        else:
            if (page_table.device != q.device or page_table.dtype != torch.int32
                    or page_table.ndim != 2 or page_table.shape[0] != b
                    or not page_table.is_contiguous() or k.shape[1] not in (32,64,128)):
                raise ValueError('Expected int32[B,pages] with page32/64/128')
            if validate_metadata:
                ids = page_table.cpu()
                if bool((ids < 0).any()) or bool((ids >= k.shape[0]).any()):
                    raise ValueError('All page-table entries must be allocated')
            capacity = k.shape[1] * page_table.shape[1]
        if kv_capacity is not None:
            if type(kv_capacity) is not int or not 0 < kv_capacity <= capacity:
                raise ValueError('Invalid logical KV capacity')
            capacity = kv_capacity
        for name, t, bound in [('Q',seqused_q,nq),('K',seqused_k,capacity)]:
            if t is not None:
                if t.device != q.device or t.dtype != torch.int32 or t.shape != (b,) or not t.is_contiguous():
                    raise ValueError(f'Expected int32[B] used-{name}')
                if validate_metadata:
                    vals=t.cpu()
                    if bool((vals < 0).any()) or bool((vals > bound).any()):
                        raise ValueError(f'Invalid used-{name}')
        splits=(capacity+config.region_size-1)//config.region_size
        route=route or ("decode" if nq==1 else "virtual")
        if route=="virtual":
            if config.tile_n!=32:
                raise ValueError("Phase family supports KV32 only")
            self._plan_virtual(q,k,v,page_table,seqused_q,seqused_k,
                               capacity,splits,config,debug,output)
            return
        needed=workspace_size_bytes(b,nq,capacity,config.region_size,debug)
        if needed > workspace_limit_bytes:
            raise ValueError(f'Workspace {needed} exceeds limit {workspace_limit_bytes}')
        if route!="decode" or config.tile_n!=32:
            raise ValueError("Phase family supports KV32 virtual and decode routes only")
        self.route=route
        self.inputs=(q,k,v,page_table,seqused_q,seqused_k)
        verify_fa4_source()
        self.config=config
        if output is not None and (output.shape != q.shape or output.dtype != q.dtype or output.device != q.device
                or not output.is_contiguous() or output.data_ptr() % 16):
            raise ValueError('Output must have aligned contiguous Q layout')
        if workspace is not None and (debug or workspace.dtype != torch.uint8 or workspace.device != q.device
                or not workspace.is_contiguous() or workspace.data_ptr() % 16 or workspace.numel() < needed):
            raise ValueError('Invalid external FA4 workspace')
        self.output=torch.empty_like(q) if output is None else output
        self._binding_signature=tuple(_signature(t) for t in (q,k,v,self.output,page_table,seqused_q,seqused_k))
        self.lse=torch.empty((b,nq,16),device=q.device,dtype=torch.float32)
        self._lse_out=self.lse.permute(0,2,1)
        self.slices=[]
        self.workspace_bytes=needed
        from .decode_sm100 import Sm100Decode, is_sm100_decode_eligible
        if is_sm100_decode_eligible(q,k,v,self.output,page_table,config.region_size,config.tile_n,debug,config.warp_merge):
            self.decode=Sm100Decode(b,capacity,config.region_size,seqused_k is not None,seqused_q is not None,q.device)
            self._sm100_decode=True
            self._fast_mode=2 if self.decode.needs_workspace else 1
            self._num_warps=0
            rows=b*nq*16
            if self._fast_mode==2:
                self._sm100_p0, self._sm100_l0 = _allocate_sm100_decode_workspace(
                    workspace, rows=rows, splits=splits, head_dim=512, device=q.device,
                )
            else:
                self._sm100_p0=None
                self._sm100_l0=None
            self.decode.bind(self.inputs,self.output,self.lse,p0=self._sm100_p0,l0=self._sm100_l0)
            return
        self._sm100_decode=False
        self._sm100_p0=None
        self._sm100_l0=None
        self._fast_mode=(1 if splits==1 else 2) if (not debug and config.warp_merge) else 0
        self._num_warps=16 if (b*nq*2*splits < 128) else 8
        if self._fast_mode:
            rows=b*nq*16
            empty0=torch.empty((0,),device=q.device,dtype=torch.float32)
            if self._fast_mode==2:
                if workspace is None:
                    partial=torch.empty((splits,rows,512),device=q.device,dtype=torch.float32)
                    plse=torch.empty((rows,splits),device=q.device,dtype=torch.float32)
                else:
                    p_bytes=splits*rows*512*4
                    l_bytes=rows*splits*4
                    partial=workspace[:p_bytes].view(torch.float32).view(splits,rows,512)
                    plse=workspace[p_bytes:p_bytes+l_bytes].view(torch.float32).view(rows,splits)
                self.slices=[
                    (None,(q,k,v[...,:256],partial,plse),None,(None,)*6,None),
                    (None,(q,k,v[...,256:],empty0,empty0),None,(None,)*6,None),
                ]
            else:
                self.slices=[
                    (None,(q,k,v[...,:256],empty0,empty0),None,(None,)*6,None),
                    (None,(q,k,v[...,256:],empty0,empty0),None,(None,)*6,None),
                ]
        else:
            stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
            for chunk in range(2):
                vv=v[...,chunk*256:(chunk+1)*256]
                if workspace is None:
                    partial=torch.empty((splits,b,nq,16,256),device=q.device,dtype=torch.float32)
                    plse=torch.empty((splits,b,16,nq),device=q.device,dtype=torch.float32)
                else:
                    count=splits*b*nq*16
                    start=chunk*count*257*4
                    partial=workspace[start:start+count*256*4].view(torch.float32).view(splits,b,nq,16,256)
                    plse=workspace[start+count*256*4:start+count*257*4].view(torch.float32).view(splits,b,16,nq)
                prefixes=torch.empty((splits,b*nq*16,258),device=q.device,dtype=torch.float32) if debug else None
                # The warp decode writes this slice's partials (args[3:5]).
                args=(q,k,vv,partial,plse)
                out=self.output.view(-1,512)[:,chunk*256:(chunk+1)*256]
                merge_args=(partial.view(splits,-1,256),plse,None,out,self.lse.view(-1),prefixes)
                merge_fn=ordered_merge_warp if config.warp_merge else ordered_merge
                merge_key=('merge',merge_fn.__name__,tuple(_compile_signature(t) for t in merge_args))
                reducer=_cached_compile(merge_key,lambda:cute.compile(merge_fn,
                    *(to_cute_tensor(t) if t is not None else None for t in merge_args),stream,options='--enable-tvm-ffi'))
                self.slices.append((None,args,reducer,merge_args,None))

        from .decode import WarpDecode
        self.decode=WarpDecode(b,nq,capacity,config.region_size)

    def _plan_virtual(self,q,k,v,page_table,seqused_q,seqused_k,
                      capacity,splits,config,debug,output):
        """One virtual producer per PV256 slice, each writing its output columns.

        With debug, each slice also writes every visited region's partial,
        partial LSE and merge prefix in the explicit route's layouts.
        """
        b,nq=q.shape[:2]
        verify_fa4_source()
        self.route="virtual"
        self._fast_mode=0
        self._sm100_decode=False
        self._virtual_debug=bool(debug)
        self.config=config
        self.inputs=(q,k,v,page_table,seqused_q,seqused_k)
        if output is not None and (output.shape != q.shape or output.dtype != q.dtype or output.device != q.device
                or not output.is_contiguous() or output.data_ptr() % 16):
            raise ValueError('Output must have aligned contiguous Q layout')
        self.output=torch.empty_like(q) if output is None else output
        self._binding_signature=tuple(_signature(t) for t in (q,k,v,self.output,page_table,seqused_q,seqused_k))
        self.lse=torch.empty((b,nq,16),device=q.device,dtype=torch.float32)
        self._lse_out=self.lse.permute(0,2,1)
        self._sm100_decode=False
        self._sm100_p0=None
        self._sm100_l0=None
        self.workspace_bytes=0
        self.debug=[]
        paged_kv_non_tma=page_table is not None and k.shape[1]%config.tile_n!=0
        use_2cta=True
        qk_n_factor=2 if (use_2cta and not paged_kv_non_tma and config.tile_n==32 and (page_table is None or k.shape[1]==config.tile_n)) else 1
        dual_v=(use_2cta and not debug and seqused_q is None and not paged_kv_non_tma
                and v.stride(-1)==1 and v.stride(-2)==512)
        prefill_rollout=(not debug and seqused_q is None and not paged_kv_non_tma)
        if dual_v and prefill_rollout and capacity >= 65536:
            dual_v=False
        use_dual_corr=use_2cta and not paged_kv_non_tma
        is_persistent=(seqused_q is None) and (dual_v or capacity < 65536)
        k_evict,v_evict,q_evict=0,0,0
        if use_dual_corr:
            sm_regs,cr_regs,ot_regs=(120,184,24)
            g_tmem_cols=0
            if prefill_rollout and not dual_v and (capacity >= 196608 or (65536 <= capacity < 131072)):
                q_evict=0x12F0000000000000
            elif prefill_rollout and dual_v and capacity >= 32768:
                q_evict=0x12F0000000000000
        else:
            if prefill_rollout and not dual_v and capacity >= 196608:
                sm_regs,cr_regs,ot_regs=(184,200,64)
                q_evict=0x12F0000000000000
            elif prefill_rollout and not dual_v and capacity >= 131072:
                sm_regs,cr_regs,ot_regs=(184,200,64)
            elif prefill_rollout and not dual_v and capacity >= 65536:
                sm_regs,cr_regs,ot_regs=(192,208,56)
                q_evict=0x12F0000000000000
            elif prefill_rollout and dual_v and capacity >= 32768:
                sm_regs,cr_regs,ot_regs=(192,208,56)
                q_evict=0x12F0000000000000
            elif prefill_rollout and not dual_v and capacity >= 32768:
                sm_regs,cr_regs,ot_regs=(200,200,56)
            elif prefill_rollout and dual_v and capacity >= 16384:
                sm_regs,cr_regs,ot_regs=(192,208,56)
            else:
                sm_regs,cr_regs,ot_regs=(None,208,None)
            g_tmem_cols=128 if qk_n_factor==2 else 192
        self._virtual_dual=dual_v
        q_rows=nq*8 if config.pack_gqa else nq
        kv_heads=2 if config.pack_gqa else 16
        total_ctas_per_slice=b*((q_rows+127)//128)*kv_heads
        sm_count=_arch_sm_count(q.device)
        self._virtual_parallel=(not debug) and (not dual_v) and (total_ctas_per_slice<=sm_count)
        if self._virtual_parallel:
            self._aux_stream=_get_aux_stream(q.device)
            self._fork_event=torch.cuda.Event()
            self._join_event=torch.cuda.Event()
        stream=cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
        self.slices=[]
        num_launches=1 if dual_v else 2
        for chunk in range(num_launches):
            if debug:
                self.debug.append((
                    torch.zeros((splits,b,nq,16,256),device=q.device,dtype=torch.float32),
                    torch.full((splits,b,16,nq),-float('inf'),device=q.device,dtype=torch.float32),
                    torch.full((splits,b*nq*16,258),float('nan'),device=q.device,dtype=torch.float32)))
            producer=FixedRegionForwardSm100(512,256,qhead_per_kvhead=8,
                is_causal=True,is_split_kv=True,pack_gqa=config.pack_gqa,
                m_block_size=128,n_block_size=config.tile_n,q_stage=1,is_persistent=is_persistent,
                mask_mod=None,
                has_aux_tensors=False,
                paged_kv_non_tma=paged_kv_non_tma,
                is_varlen_q=seqused_q is not None,use_2cta_instrs=use_2cta,
                region_size=config.region_size,clip_causal=True,stream_store=True,
                s_double_buffer=not paged_kv_non_tma,
                virtual_g_tmem_cols=g_tmem_cols,
                virtual_g_smem_cols=0,
                virtual_correction_regs=cr_regs,
                virtual_softmax_regs=sm_regs,
                virtual_other_regs=ot_regs,
                qk_n_factor=qk_n_factor,
                dual_v_chunk=dual_v,
                dual_correction=use_dual_corr,
                sm_stats_ping_pong=use_dual_corr,
                k_evict=k_evict,
                v_evict=v_evict,
                q_evict=q_evict)
            args=self._virtual_args_dual() if dual_v else self._virtual_args(chunk)
            cargs=tuple(_shared_virtual_cute_arg(t, i, align_out_arg3=True) for i, t in enumerate(args))
            key=('virtual',config,debug,is_persistent,paged_kv_non_tma,use_2cta,qk_n_factor,dual_v,use_dual_corr,(sm_regs,cr_regs,ot_regs),(k_evict,v_evict,q_evict),tuple(_compile_signature(t) for t in args))
            fn=_cached_compile(key,lambda:cute.compile(producer,*cargs,stream,options='--enable-tvm-ffi'))
            self.slices.append((fn,None,None,None,producer))
        self._refresh_virtual_args()

    def _refresh_virtual_args(self):
        if self._virtual_dual:
            self._virtual_cached_args=self._virtual_args_dual()
        elif self._virtual_parallel:
            self._virtual_cached_args=(self._virtual_args(0),self._virtual_args(1))
        else:
            self._virtual_cached_args=[self._virtual_args(chunk) for chunk in range(len(self.slices))]

    def _virtual_args_dual(self):
        q,k,v,page_table,seqused_q,seqused_k=self.inputs
        aux=AuxData()
        v_dual=None if v is None else torch.as_strided(
            v,(v.shape[0],v.shape[1],4,256),(v.stride(0),v.stride(1),256,1))
        v_out=None if self.output is None else self.output.view(-1,512)
        return (q,k,v_dual,self.output,None,1.0,None,None,
                seqused_q,seqused_k,page_table,None,None,None,None,None,aux,
                v_out,self.lse.view(-1),None,None,None)

    def _virtual_args(self,chunk):
        q,k,v,page_table,seqused_q,seqused_k=self.inputs
        cols=slice(chunk*256,(chunk+1)*256)
        out=None if self.output is None else self.output[...,cols]
        aux=AuxData()
        partial,plse,prefix=self.debug[chunk] if self.debug else (None,None,None)
        v_lse=None if (chunk==1 and not self._virtual_debug) else self.lse.view(-1)
        return (q,k,None if v is None else v[...,cols],out,None,1.0,None,None,
                seqused_q,seqused_k,page_table,None,None,None,None,None,aux,
                None if out is None else self.output.view(-1,512)[:,cols],v_lse,
                None if partial is None else partial.view(partial.shape[0],-1,256),plse,prefix)

    def debug_state(self,chunk):
        """(partial, partial LSE, merge prefixes) of one PV256 slice, either route."""
        if self.route=='virtual':
            return self.debug[chunk]
        _,args,_,merge_args,_=self.slices[chunk]
        return args[3],args[4],merge_args[5]

    def run(self):
        torch.cuda.set_device(self.output.device)
        if self.route=='virtual':
            # Debug slots a run does not visit must not keep an earlier run's
            # values: reset them to the split route's +0 / -inf (prefix NaN).
            for partial,plse,prefix in self.debug:
                partial.zero_();plse.fill_(-float('inf'));prefix.fill_(float('nan'))
            if self._virtual_dual:
                self.slices[0][0](*self._virtual_cached_args)
                return self.output,self._lse_out
            if self._virtual_parallel and not torch.cuda.is_current_stream_capturing():
                cur_stream=torch.cuda.current_stream(self.output.device)
                aux_stream=self._aux_stream
                self._fork_event.record(cur_stream)
                aux_stream.wait_event(self._fork_event)
                fn0=self.slices[0][0]
                fn1=self.slices[1][0]
                args0,args1=self._virtual_cached_args
                for t in args1:
                    if isinstance(t,torch.Tensor):
                        t.record_stream(aux_stream)
                try:
                    fn0(*args0)
                    with torch.cuda.stream(aux_stream):
                        fn1(*args1)
                finally:
                    self._join_event.record(aux_stream)
                    cur_stream.wait_event(self._join_event)
                return self.output,self._lse_out
            for chunk,(fn,_,_,_,_) in enumerate(self.slices):
                fn(*self._virtual_cached_args[chunk])
            return self.output,self._lse_out
        if self._sm100_decode:
            self.decode.run()
            return self.output,self._lse_out
        if self._fast_mode:
            self.decode(self.inputs,self.slices,self.output,self.lse,self._fast_mode,self._num_warps)
            return self.output,self._lse_out
        self.decode(self.inputs,self.slices)
        for _,_,reducer,merge_args,_ in self.slices:reducer(*merge_args)
        return self.output,self._lse_out

    def bind(self, q, k, v, output, page_table=None, seqused_q=None, seqused_k=None):
        values=(q,k,v,output,page_table,seqused_q,seqused_k)
        if tuple(_signature(t) for t in values) != self._binding_signature:
            raise ValueError('FA4 rebind requires identical layouts and metadata capacities')
        self.inputs=(q,k,v,page_table,seqused_q,seqused_k)
        self.output=output
        if self.route=='virtual':
            self._refresh_virtual_args()
            return
        if self._sm100_decode:
            self.decode.bind(self.inputs,output,self.lse,p0=self._sm100_p0,l0=self._sm100_l0)
            return
        for chunk,(fn,args,reducer,merge_args,producer) in enumerate(self.slices):
            args=(q,k,v[...,chunk*256:(chunk+1)*256],*args[3:5])
            if not self._fast_mode:
                merge_args=(*merge_args[:3],output.view(-1,512)[:,chunk*256:(chunk+1)*256],*merge_args[4:])
            self.slices[chunk]=(fn,args,reducer,merge_args,producer)

    def release_bindings(self):
        self.inputs=(None,)*6
        self.output=None
        if self.route=='virtual':
            self._virtual_cached_args=None
            return
        if self._sm100_decode:
            self.decode.release_bindings()
            return
        for chunk,(fn,args,reducer,merge_args,producer) in enumerate(self.slices):
            args=(None,None,None,*args[3:5])
            if not self._fast_mode:
                merge_args=(*merge_args[:3],None,*merge_args[4:])
            self.slices[chunk]=(fn,args,reducer,merge_args,producer)
