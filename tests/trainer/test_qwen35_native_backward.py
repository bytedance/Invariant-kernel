# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU wiring contracts; numerical/FSDP results live in the operator handoff."""
from types import SimpleNamespace

import pytest
import torch


def test_conv_keeps_the_qualified_forward_and_saved_tensor_owner():
    from invariant_kernel.integrations.transformers.qwen3_5.native_backward import _NativeConvBackward
    from invariant_kernel.kernels.gdn.ops import _GdnNativeConvAutograd

    assert _NativeConvBackward.forward is _GdnNativeConvAutograd.forward


def test_q35_native_vjp_dispatch_preserves_invocation_route_identity(monkeypatch):
    from invariant_kernel.integrations.transformers import moe_backward, moe_native_backward

    received = []
    marker = object()
    def native(saved, needs, grad, ids):
        received.append((saved, needs, grad, ids))
        return marker
    monkeypatch.setattr(moe_native_backward, "native_moe_vjp", native)
    saved = [SimpleNamespace(is_cuda=True)]
    needs, grad = [True], object()
    routes = [torch.tensor([[4, 2]]), torch.tensor([[1, 5]])]
    for ids in routes:
        assert moe_backward.dispatch_qwen_moe_vjp(saved, needs, grad, ids) is marker
    assert received[0][3] is routes[0]
    assert received[1][3] is routes[1]


def test_unknown_fla_auxiliary_fails_before_import_or_gpu_warmup(monkeypatch):
    from invariant_kernel.kernels.gdn import fla_backward as gdn_fla_backward

    def forbidden():
        pytest.fail("invalid auxiliary must fail before loading FLA")
    monkeypatch.setattr(gdn_fla_backward, "get_fla_chunk_backward", forbidden)
    with pytest.raises(ValueError, match="unknown FLA"):
        gdn_fla_backward.get_fla_auxiliary_backward("not-a-provider")
