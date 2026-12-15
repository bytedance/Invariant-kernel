# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Compile-visible complete MoE forward shared by vLLM and HF adapters."""
import torch


@torch.library.custom_op('invariant_kernel::canonical_qwen_moe', mutates_args=())
def canonical_qwen_moe(x: torch.Tensor, router: torch.Tensor, w13: torch.Tensor,
                        w2: torch.Tensor, gate: torch.Tensor, up: torch.Tensor,
                        down: torch.Tensor, scalar: torch.Tensor, family: int,
                        owner: int, max_tokens: int
                        ) -> tuple[torch.Tensor,torch.Tensor,torch.Tensor,torch.Tensor]:
    if family == 35 and owner == 0:
        from invariant_kernel.kernels.qwen35.moe_cute import qwen35_canonical_moe_forward
        return qwen35_canonical_moe_forward(x,router,w13,w2,gate,up,down,scalar,max_tokens=max_tokens)
    if family in (38, 40):
        from invariant_kernel.kernels.qwen38.moe_complete import (
            qwen38_complete_moe_forward, qwen38_local_moe_forward)
        if owner == -1:
            if family == 40 or int(router.shape[0]) == 256:
                return qwen38_complete_moe_forward(
                    x, router, w13, w2, gate, up, down, scalar,
                    max_tokens=max_tokens, ep_tree_leaves=0,
                )
            return qwen38_complete_moe_forward(x,router,w13,w2,gate,up,down,scalar,max_tokens=max_tokens)
        return qwen38_local_moe_forward(x,router,w13,w2,gate,up,down,scalar,
                                         owner=owner,max_tokens=max_tokens)
    raise ValueError('unsupported canonical MoE model/topology')


@canonical_qwen_moe.register_fake
def _fake(x,router,w13,w2,gate,up,down,scalar,family,owner,max_tokens):
    if (
        family not in (35, 38, 40)
        or (family == 35 and owner != 0)
        or (family in (38, 40) and owner not in range(-1, 8))
    ):
        raise ValueError('unsupported canonical MoE model/topology')
    m = x.shape[0]
    if family == 35:
        e, k = 256, 8
    elif family == 40 or int(router.shape[0]) == 256:
        e, k = 256, 8
    else:
        e, k = 512, 10
    return (torch.empty_like(x),torch.empty((m,e),device=x.device,dtype=torch.float32 if family == 35 else x.dtype),
            torch.empty((m,k),device=x.device,dtype=torch.float32),
            torch.empty((m,k),device=x.device,dtype=torch.int32))
