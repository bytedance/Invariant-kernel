# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Copy independent private CPR rows into native prefix pages in one launch.

No cross-layer arithmetic: FP32 state words copy verbatim and convolution
state uses exactly the existing elementwise dtype conversion. The Q38 driver
owns row/page validity and refreshes this descriptor when allocations change.
"""
from __future__ import annotations
import torch
import triton
import triton.language as tl


@triton.jit(do_not_specialize=['M'])
def _publish_prefix(D, Rows, Pages, M, SS: tl.constexpr, CS: tl.constexpr,
                    C_SRC32: tl.constexpr, C_DST32: tl.constexpr, BLOCK: tl.constexpr):
    tile, layer = tl.program_id(0), tl.program_id(1)
    ns = tl.cdiv(M * SS, BLOCK)
    if tile < ns:
        component, off, size = 0, tile * BLOCK + tl.arange(0, BLOCK), SS
    elif tile < 2 * ns:
        component, off, size = 1, (tile - ns) * BLOCK + tl.arange(0, BLOCK), SS
    else:
        component, off, size = 2, (tile - 2 * ns) * BLOCK + tl.arange(0, BLOCK), CS
    off = off.to(tl.int64)
    valid = off < M * size
    row = tl.load(Rows + layer * M + off // size, valid, -1)
    page = tl.load(Pages + layer * M + off // size, valid, -1)
    valid = valid & (row >= 0) & (page >= 0)
    d = D + layer * 27 + component * 9
    src, dst = tl.load(d), tl.load(d + 1)
    s0, s1, s2 = tl.load(d + 2), tl.load(d + 3), tl.load(d + 4)
    d0, d1, d2 = tl.load(d + 5), tl.load(d + 6), tl.load(d + 7)
    width = tl.load(d + 8)
    x = off % size
    si, di = row * s0 + x // width * s1 + x % width * s2, page * d0 + x // width * d1 + x % width * d2
    if component < 2:
        state_word = tl.load(src.to(tl.pointer_type(tl.uint32)) + si, valid, 0)
        tl.store(dst.to(tl.pointer_type(tl.uint32)) + di, state_word, valid)
    else:
        if C_SRC32 and C_DST32:
            value = tl.load(src.to(tl.pointer_type(tl.uint32)) + si, valid, 0)
            tl.store(dst.to(tl.pointer_type(tl.uint32)) + di, value, valid)
        elif not C_SRC32 and not C_DST32:
            value = tl.load(src.to(tl.pointer_type(tl.uint16)) + si, valid, 0)
            tl.store(dst.to(tl.pointer_type(tl.uint16)) + di, value, valid)
        elif C_SRC32:
            value = tl.load(src.to(tl.pointer_type(tl.float32)) + si, valid, 0)
            tl.store(dst.to(tl.pointer_type(tl.bfloat16)) + di, value.to(tl.bfloat16), valid)
        else:
            value = tl.load(src.to(tl.pointer_type(tl.bfloat16)) + si, valid, 0)
            tl.store(dst.to(tl.pointer_type(tl.float32)) + di, value.to(tl.float32), valid)


class PrivatePrefixCopies:
    """Allocation-bound copy descriptor; current row/page maps are inputs."""
    @staticmethod
    def tensors(states):
        return tuple((s.entry_state, s.ssm_state, s.conv_state,
                      s._prefix_cache_entry, s._prefix_cache_running, s._prefix_cache_conv)
                     for s in states)

    @staticmethod
    def signature(tensors):
        return tuple((t.data_ptr(), tuple(t.shape), t.stride(), t.dtype, t.device)
                     for group in tensors for t in group)

    def __init__(self, states):
        self.states = tuple(states)
        self.references = self.tensors(states)
        self.identity = self.signature(self.references)
        self.device = states[0].ssm_state.device
        self.ss = states[0].entry_state[0].numel()
        self.cs = states[0].conv_state[0].numel()
        self.src32 = states[0].conv_state.dtype == torch.float32
        self.dst32 = states[0]._prefix_cache_conv.dtype == torch.float32
        records = []
        for group in self.references:
            record = []
            for i, (src, dst) in enumerate(zip(group[:3], group[3:], strict=True)):
                size = self.ss if i < 2 else self.cs
                if (src.shape[1:] != dst.shape[1:] or src[0].numel() != size
                        or src.device != self.device or dst.device != self.device
                        or src.device.type != 'cuda' or src.data_ptr() == dst.data_ptr()):
                    raise ValueError('Prefix copy requires separate matching CUDA row payloads')
                if i < 2:
                    if src.dtype != torch.float32 or dst.dtype != torch.float32:
                        raise ValueError('Prefix entry/running states must remain FP32')
                    if any(t.stride()[1:] != (t.shape[2]*t.shape[3],t.shape[3],1) for t in (src,dst)):
                        raise ValueError('Prefix state row payload must be compact HV/V/K')
                elif (src.ndim != 3 or dst.ndim != 3
                      or src.dtype != (torch.float32 if self.src32 else torch.bfloat16)
                      or dst.dtype != (torch.float32 if self.dst32 else torch.bfloat16)):
                    raise ValueError('Prefix convolution copy requires homogeneous BF16/FP32 2D rows')
                record += [src.data_ptr(),dst.data_ptr(),src.stride(0),src.stride(-2),src.stride(-1),
                           dst.stride(0),dst.stride(-2),dst.stride(-1),src.shape[-1]]
            records.append(record)
        self.descriptor = torch.tensor(records, device=self.device, dtype=torch.int64)

    def matches(self, states):
        return (len(states)==len(self.states) and all(a is b for a,b in zip(states,self.states))
                and self.signature(self.tensors(states)) == self.identity)

    def publish(self, rows, pages):
        if (rows.shape != pages.shape or rows.ndim != 2 or rows.shape[0] != len(self.states)
                or any(t.device != self.device or t.dtype != torch.int64 or not t.is_contiguous()
                       for t in (rows,pages))):
            raise ValueError('Prefix row/page matrices must be contiguous int64 [layers,items]')
        m = rows.shape[1]
        if m:
            grid = (2*triton.cdiv(m*self.ss,1024)+triton.cdiv(m*self.cs,1024),len(self.states))
            _publish_prefix[grid](self.descriptor,rows,pages,m,self.ss,self.cs,self.src32,self.dst32,1024,num_warps=4)
