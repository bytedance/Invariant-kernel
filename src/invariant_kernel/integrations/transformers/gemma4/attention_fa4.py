# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Contiguous Gemma FA4 forward adapter; autograd stays in invariant_attention."""
from collections import OrderedDict

import torch

from ....kernels.gemma4.attention_config import GEMMA4_FULL_ATTENTION_REGION_SIZE
from ....kernels.gemma4.attention.fa4.runtime import (
    Attention,
    Config,
    _signature,
    run_varlen_contiguous_virtual,
)


class Gemma4FA4ContiguousAttention:
    """One virtual-split launch per row and PV256 slice, no persistent scratch.

    The regions fold inside the CTA, so the complete query range of a row runs
    at once against its full causal KV prefix; there is no partial workspace
    to bound.
    """
    # Scratch this frontend holds between calls.
    workspace_bytes = 0

    def __init__(self, device):
        self.config = Config(region_size=GEMMA4_FULL_ATTENTION_REGION_SIZE)
        self.plans = OrderedDict()

    def run(self, q, k, v, *, query_start=0, scale=1.0, output=None, lse=None):
        if scale != 1.0 or q.ndim != 4 or q.shape[1] != 16 or q.shape[-1] != 512:
            raise ValueError('Gemma full FA4 requires pre-scaled Q[B,16,Q,512]')
        if k.shape != v.shape or k.shape[0] != q.shape[0] or k.shape[1] != 2 or k.shape[-1] != 512:
            raise ValueError('Gemma full FA4 requires K/V[B,2,K,512]')
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError('HF FA4 row planning is outside CUDA Graph capture')
        batch, _, nq, _ = q.shape
        if query_start < 0 or query_start + nq > k.shape[2]:
            raise ValueError('Query positions exceed KV')
        output = q.new_empty((batch, nq, 16, 512)).transpose(1, 2) if output is None else output
        lse = torch.empty((batch, 16, nq), device=q.device, dtype=torch.float32) if lse is None else lse
        # Positions use the actual contiguous origin; no KV-region reset.
        right = query_start + nq
        for row in range(batch):
            qq = q[row:row+1].transpose(1, 2).contiguous()
            kk = k[row:row+1, :, :right].transpose(1, 2)
            vv = v[row:row+1, :, :right].transpose(1, 2)
            oo = output[row:row+1].transpose(1, 2)
            direct_output = oo.is_contiguous()
            target = oo if direct_output else torch.empty_like(qq)
            signature = tuple(_signature(t) for t in (qq, kk, vv, target))
            plan = self.plans.get(signature)
            if plan is None:
                plan = Attention(qq, kk, vv, output=target, config=self.config,
                                 route='virtual')
                self.plans[signature] = plan
                if len(self.plans) > 32:
                    self.plans.popitem(last=False)
            else:
                self.plans.move_to_end(signature)
                plan.bind(qq, kk, vv, target)
            try:
                _, state = plan.run()
                if not direct_output:
                    oo.copy_(target)
                lse[row:row+1].copy_(state)
            finally:
                plan.release_bindings()
        return output, lse, self


_FRONTENDS = {}


def gemma4_fa4_contiguous_forward(q, k, v, *, query_start=0, scale=1.0,
                                  output=None, lse=None):
    device = (q.device.type, q.device.index)
    if device not in _FRONTENDS:
        _FRONTENDS[device] = Gemma4FA4ContiguousAttention(q.device)
    return _FRONTENDS[device].run(q, k, v, query_start=query_start, scale=scale,
                                output=output, lse=lse)


def _as_contig_thd(t: torch.Tensor) -> torch.Tensor:
    v = t.detach().squeeze(0).transpose(0, 1)
    if not v.is_contiguous() or (v.data_ptr() % 16) != 0:
        v = v.clone() if v.is_contiguous() else v.contiguous()
    return v


def gemma4_fa4_varlen_forward(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens_q: torch.Tensor,
    cu_seqlens_k: torch.Tensor,
    *,
    scale: float = 1.0,
    output: torch.Tensor | None = None,
    lse: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Single-launch SM100 varlen contiguous Gemma 4 full FA4 (D=512, R=512) forward."""
    if scale != 1.0 or q.ndim != 4 or q.shape[0] != 1 or q.shape[1] != 16 or q.shape[-1] != 512:
        raise ValueError("Gemma full FA4 varlen requires pre-scaled Q[1,16,T,512]")
    total_q = q.shape[2]
    if k.shape != v.shape or k.shape != (1, 2, total_q, 512):
        raise ValueError("Gemma full FA4 varlen requires K/V[1,2,T,512]")
    output = (
        q.new_empty((1, total_q, 16, 512)).transpose(1, 2)
        if output is None
        else output
    )
    qq = _as_contig_thd(q)
    kk = _as_contig_thd(k)
    vv = _as_contig_thd(v)
    oo = output.squeeze(0).transpose(0, 1)
    direct_output = oo.is_contiguous() and (oo.data_ptr() % 16) == 0
    target = oo if direct_output else torch.empty_like(qq)
    lse_th = torch.empty((total_q, 16), device=q.device, dtype=torch.float32)
    cu_q = cu_seqlens_q.detach().contiguous()
    cu_k = cu_seqlens_k.detach().contiguous()
    run_varlen_contiguous_virtual(
        qq,
        kk,
        vv,
        cu_q,
        cu_k,
        output=target,
        lse=lse_th,
        config=Config(region_size=GEMMA4_FULL_ATTENTION_REGION_SIZE),
    )
    if not direct_output:
        oo.copy_(target)
    lse_bh = lse_th.transpose(0, 1).unsqueeze(0).contiguous()
    if lse is not None:
        lse.copy_(lse_bh)
        lse_bh = lse
    return output, lse_bh
