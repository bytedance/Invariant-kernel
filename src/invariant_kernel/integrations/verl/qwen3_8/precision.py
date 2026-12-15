# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Persistent FP32 state and BF16 computation on native HF/FSDP2.

All Parameters, including A_log, retain the existing BF16 materialization
and BF16 publication boundary. The frozen CPU PLE ngram table stays BF16
regardless of model_dtype: it is excluded from FSDP sharding so every rank
holds a full copy, and halving its size (BF16 vs FP32) is critical to fit
within node RAM at 32-GPU scale. Selected lookup rows were already cast.
"""
import torch


def resolve_storage_dtype(config):
    from verl.utils.torch_dtypes import PrecisionType

    configured = getattr(config, 'model_dtype', None) or 'fp32'
    dtype = PrecisionType.to_dtype(configured)
    if dtype not in (torch.float32, torch.bfloat16):
        raise RuntimeError('Q38 parameter storage requires FP32 or historical BF16')
    mixed = getattr(config, 'mixed_precision', None) or {}
    if PrecisionType.to_dtype(mixed.get('param_dtype', 'bf16')) is not torch.bfloat16:
        raise RuntimeError('Q38 requires BF16 forward materialization')
    if PrecisionType.to_dtype(mixed.get('reduce_dtype', 'fp32')) is not torch.float32:
        raise RuntimeError('Q38 requires FP32 gradient reduction')
    object.__setattr__(config, 'model_dtype', configured)
    return dtype


def audit_storage(model, expected):
    from .fsdp import frozen, NG
    # NG is intentionally BF16 regardless of model_dtype (see module docstring).
    wrong = [(n, str(p.dtype)) for n, p in model.named_parameters()
             if p.dtype is not expected and n != NG]
    if wrong:
        raise RuntimeError(f'Q38 persistent Parameter dtype mismatch: {wrong[:8]}')
    return dict(storage=str(expected), parameters=sum(1 for _ in model.parameters()),
                frozen_parameters=sum(frozen(n) for n, _ in model.named_parameters()),
                cpu_table_dtype=str(model.get_parameter(NG).dtype),
                ordinary_compute='torch.bfloat16', gradient_reduction='torch.float32',
                a_log_materialization='torch.bfloat16', publication='torch.bfloat16')
