# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Unsupported rollout sampling fails at startup; FP32 values survive the FSDP input cast."""
import functools

import pytest
import torch
from omegaconf import OmegaConf

from invariant_kernel.integrations.verl.rollout_sampling import as_fp32, check_rollout_sampling, fp32_bits


def rollout(**kw):
    base = dict(temperature=1.0, top_k=-1, top_p=1.0, logprobs_mode='processed_logprobs')
    base.update(kw)
    return OmegaConf.create(base)


@pytest.mark.parametrize('kw', [{}, dict(temperature=0.7), dict(temperature=1.3), dict(top_k=0)])
def test_admitted_rollout_sampling(kw):
    check_rollout_sampling(rollout(**kw), 'M')
    check_rollout_sampling(dict(rollout(**kw)), 'M')


@pytest.mark.parametrize('kw', [dict(temperature=0), dict(top_p=0.9), dict(top_k=50),
                                dict(logprobs_mode='raw_logprobs'), dict(logprobs_mode='processed_logits')])
def test_rejected_rollout_sampling(kw):
    with pytest.raises(RuntimeError, match='^M invariant RL'):
        check_rollout_sampling(rollout(**kw), 'M')


def test_fp32_bits_survive_fsdp_forward_input_cast():
    from dataclasses import dataclass
    from torch.distributed.utils import _apply_to_tensors
    from torch.distributed.fsdp._fully_shard._fsdp_common import _cast_fp_tensor

    @dataclass(frozen=True)
    class Request:
        plain: torch.Tensor
        carried: torch.Tensor

    t = torch.tensor([.7, 1.3, 1.0])
    cast = _apply_to_tensors(functools.partial(_cast_fp_tensor, torch.bfloat16), Request(t, fp32_bits(t)))
    assert cast.plain.dtype == torch.bfloat16
    with pytest.raises(ValueError, match='forward-input cast'):
        as_fp32(cast.plain, 'temperatures')
    assert torch.equal(as_fp32(cast.carried, 'temperatures'), t)
    assert as_fp32(t, 'temperatures') is t
