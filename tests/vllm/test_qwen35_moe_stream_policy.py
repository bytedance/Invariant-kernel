# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Native stream-policy selection; numerical/lifetime checks use the GPU probe."""
import sys
from types import ModuleType, SimpleNamespace

import pytest

from invariant_kernel.integrations.vllm.moe_streams import qwen35_shared_expert_stream


@pytest.mark.parametrize('tokens,disabled,selected,initialized', [
    (0, False, False, False), (64, False, True, True),
    (256, False, True, True), (257, False, True, True),
    (512, False, True, True), (513, False, False, True),
    (64, True, False, False),
])
def test_native_policy_and_warmup_stream_initialization(monkeypatch, tokens, disabled, selected, initialized):
    monkeypatch.delenv('VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD', raising=False)
    native = ModuleType('vllm')
    native.envs = SimpleNamespace(VLLM_DISABLE_SHARED_EXPERTS_STREAM=disabled,
                                 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=256)
    utils = ModuleType('vllm.utils.torch_utils')
    calls = []
    stream = object()
    utils.aux_stream = lambda: calls.append(True) or stream
    monkeypatch.setitem(sys.modules, 'vllm', native)
    monkeypatch.setitem(sys.modules, 'vllm.utils.torch_utils', utils)
    result = qwen35_shared_expert_stream(SimpleNamespace(is_cuda=True, shape=(tokens, 2048)))
    assert (result is stream) == selected
    assert bool(calls) == initialized


def test_explicit_engine_threshold_is_preserved(monkeypatch):
    monkeypatch.setenv('VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD', '128')
    native = ModuleType('vllm')
    native.envs = SimpleNamespace(VLLM_DISABLE_SHARED_EXPERTS_STREAM=False,
                                 VLLM_SHARED_EXPERTS_STREAM_TOKEN_THRESHOLD=128)
    utils = ModuleType('vllm.utils.torch_utils')
    stream = object()
    utils.aux_stream = lambda: stream
    monkeypatch.setitem(sys.modules, 'vllm', native)
    monkeypatch.setitem(sys.modules, 'vllm.utils.torch_utils', utils)
    assert qwen35_shared_expert_stream(SimpleNamespace(is_cuda=True, shape=(128, 2048))) is stream
    assert qwen35_shared_expert_stream(SimpleNamespace(is_cuda=True, shape=(129, 2048))) is None
