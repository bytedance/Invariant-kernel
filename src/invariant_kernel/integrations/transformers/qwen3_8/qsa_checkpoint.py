# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Standard nonreentrant selective checkpoint for unchanged QSA O/LSE.

Cache ownership and mutation checks belong to PyTorch, separately per checkpoint
invocation. Torch 2.11+ permits one backward per selectively checkpointed graph.
"""
from collections import defaultdict

import torch
from torch.utils.checkpoint import (
    CheckpointPolicy,
    _CachedTorchDispatchMode,
    _CachingTorchDispatchMode,
    checkpoint,
)


@torch.library.custom_op('invariant_kernel::qwen38_saved_qsa_core',mutates_args=())
def saved_qsa_core(q:torch.Tensor,k:torch.Tensor,v:torch.Tensor,
                   routes:torch.Tensor,starts:torch.Tensor,lengths:torch.Tensor,
                   requests:torch.Tensor,sequence:int)->tuple[torch.Tensor,torch.Tensor]:
    from invariant_kernel.kernels.qwen38.qsa.backward._forward_lse import attention_with_lse
    return attention_with_lse(q,k,v,routes,starts,lengths,requests)


@saved_qsa_core.register_fake
def _fake(q,k,v,routes,starts,lengths,requests,sequence):
    return torch.empty_like(q),torch.empty(q.shape[:2],device=q.device,dtype=torch.float32)


_QSA_SAVED_OP = torch.ops.invariant_kernel.qwen38_saved_qsa_core.default


class _QsaCachingTorchDispatchMode(_CachingTorchDispatchMode):
    """Track only ``qwen38_saved_qsa_core`` so nested FSDP2 prefetch unshards cannot skew SAC."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is not _QSA_SAVED_OP and func != _QSA_SAVED_OP:
            return func(*args, **({} if kwargs is None else kwargs))
        return super().__torch_dispatch__(func, types, args, kwargs)


class _QsaCachedTorchDispatchMode(_CachedTorchDispatchMode):
    """Replay only ``qwen38_saved_qsa_core``; run all other ops (incl. FSDP2 unshards) natively."""

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        if func is not _QSA_SAVED_OP and func != _QSA_SAVED_OP:
            return func(*args, **({} if kwargs is None else kwargs))
        return super().__torch_dispatch__(func, types, args, kwargs)


def checkpoint_context(*,min_sequence=2048):
    if min_sequence < 1:
        raise ValueError('QSA checkpoint minimum sequence must be positive')

    def policy(ctx,func,*args,**kwargs):
        if (func is _QSA_SAVED_OP or func == _QSA_SAVED_OP) and args[-1] >= min_sequence:
            return CheckpointPolicy.MUST_SAVE
        return CheckpointPolicy.PREFER_RECOMPUTE

    storage = defaultdict(dict)
    return (
        _QsaCachingTorchDispatchMode(policy, storage),
        _QsaCachedTorchDispatchMode(None, storage, False),
    )


def qsa_layer_checkpoint(function, *args, min_sequence=2048, **kwargs):
    """Keep short QSA layers on ordinary HF nonreentrant checkpointing.

    HF GradientCheckpointingLayer supplies hidden_states positionally, or
    captures keyword inputs in its partial __call__. Decide before installing
    dispatch modes so short layers pay no selective-checkpoint mode overhead.
    """
    hidden = args[0] if args else getattr(function, 'keywords', {}).get('hidden_states')
    if not isinstance(hidden, torch.Tensor) or hidden.ndim != 3:
        raise ValueError('QSA checkpoint requires dense [B,S,H] hidden_states')
    options = {'use_reentrant': False}
    if hidden.shape[1] >= min_sequence:
        from functools import partial
        options['context_fn'] = partial(checkpoint_context, min_sequence=min_sequence)
    return checkpoint(function, *args, **options, **kwargs)
