# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

import pytest
import torch
from torch.utils.checkpoint import checkpoint

from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import (
    install_gemma4_invariant_rms_norms,
)
from invariant_kernel.integrations.transformers.gemma4.rms_norm_backward import (
    install_gemma4_rms_norm_backward,
)


class Gemma4RMSNorm(torch.nn.Module):
    def __init__(self, scale=True, width=256):
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(width)) if scale else None
        self.eps = 1e-6
        self.with_scale = scale

    def forward(self, x):
        raise AssertionError("must install invariant norm")


@pytest.mark.parametrize("scale", [True, False])
def test_installer_state_hooks_and_cpu_checkpoint_fallback(scale):
    torch.manual_seed(9)
    norm = Gemma4RMSNorm(scale)
    with pytest.raises(RuntimeError, match="invariant"):
        install_gemma4_rms_norm_backward(norm)
    install_gemma4_invariant_rms_norms(norm, allow_reference_on_cpu=True)
    x = torch.randn(2, 17, 256, requires_grad=True)
    inputs = (x, norm.weight) if scale else (x,)
    keys, ids = tuple(norm.state_dict()), [id(p) for p in norm.parameters()]
    reference = norm(x)
    grad = torch.randn_like(reference)
    gradients = torch.autograd.grad(reference, inputs, grad)
    assert install_gemma4_rms_norm_backward(norm) == {"installed": 1, "already_installed": 0}
    assert install_gemma4_rms_norm_backward(norm) == {"installed": 0, "already_installed": 1}
    calls = []
    handle = norm.register_forward_pre_hook(lambda *args: calls.append(1))
    try:
        actual = checkpoint(norm, x, use_reentrant=False)
        assert torch.equal(actual, reference)
        for a, b in zip(torch.autograd.grad(actual, inputs, grad), gradients):
            assert torch.equal(a, b)
        assert len(calls) == 2
    finally:
        handle.remove()
    assert keys == tuple(norm.state_dict())
    assert ids == [id(p) for p in norm.parameters()]


def test_atomic_install_rejects_custom_norm():
    root = torch.nn.Module()
    root.language_model = torch.nn.ModuleList([Gemma4RMSNorm(), Gemma4RMSNorm()])
    install_gemma4_invariant_rms_norms(root, allow_reference_on_cpu=True)
    original = root.language_model[0].forward
    root.language_model[1].forward = lambda x: x
    with pytest.raises(RuntimeError):
        install_gemma4_rms_norm_backward(root)
    assert root.language_model[0].forward == original


def test_kernel_rejects_cpu():
    from invariant_kernel.kernels.gemma4.rms_norm import gemma4_rms_norm_backward
    with pytest.raises(ValueError, match="CUDA BF16"):
        gemma4_rms_norm_backward(torch.zeros(1, 256), torch.zeros(1, 256), None, 1e-6,
                                needs_input_grad=True, needs_weight_grad=False)


def _assert_fidelity(actual, expected):
    assert (actual is None) == (expected is None)
    if actual is None:
        return
    assert actual.shape == expected.shape and actual.dtype == expected.dtype
    a, b = actual.double().flatten(), expected.double().flatten()
    assert a.isfinite().all() and b.isfinite().all()
    if not a.numel():
        return
    assert (a-b).abs().mean() <= 1e-4
    if not torch.count_nonzero(a) or not torch.count_nonzero(b):
        assert torch.equal(a, b)
    else:
        assert torch.nn.functional.cosine_similarity(a, b, dim=0, eps=0) >= .99999


def test_fidelity_gate_rejects_zero_nonfinite_and_orthogonal_gradients():
    with pytest.raises(AssertionError):
        _assert_fidelity(torch.zeros(2), torch.ones(2) * 1e-6)
    with pytest.raises(AssertionError):
        _assert_fidelity(torch.tensor([float("nan")]), torch.ones(1))
    with pytest.raises(AssertionError):
        _assert_fidelity(torch.tensor([1e-6, 0]), torch.tensor([0., 1e-6]))
    _assert_fidelity(torch.zeros(2), torch.zeros(2))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned B200")
@pytest.mark.parametrize("width", [256, 512, 2816])
@pytest.mark.parametrize("scale_dtype", [None, torch.bfloat16, torch.float32])
def test_gpu_rms_edges_gradients_frozen_operands_and_no_mutation(width, scale_dtype):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires B200")
    from types import SimpleNamespace
    from invariant_kernel.kernels.gemma4.rms_norm import gemma4_rms_norm_backward
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import _InvariantRMSNorm

    torch.manual_seed(23)
    for rows in (0, 1, 3, 17, 31, 32, 33, 255, 256, 257, 1023, 1024, 1025):
        # Sliced storage exercises the dispatcher's explicit contiguous adapter.
        x = torch.randn(rows, width * 2, device="cuda", dtype=torch.bfloat16)[:, ::2]
        g = (torch.randn_like(x) / max(rows, 1) ** .5).contiguous()
        weight = None if scale_dtype is None else torch.randn(width, device="cuda", dtype=scale_dtype)
        original = (x.clone(), g.clone(), None if weight is None else weight.clone())
        for need_x, need_w in ((False, False), (True, False), (False, True), (True, True)):
            ctx = SimpleNamespace(saved_tensors=(x, weight), has_weight=weight is not None,
                                  eps=1e-6, needs_input_grad=(need_x, need_w, False, False))
            expected = _InvariantRMSNorm.backward(ctx, g)[:2]
            actual = gemma4_rms_norm_backward(x, g, weight, 1e-6,
                                            needs_input_grad=need_x, needs_weight_grad=need_w)
            for found, reference in zip(actual, expected):
                _assert_fidelity(found, reference)
        assert torch.equal(x, original[0]) and torch.equal(g, original[1])
        assert weight is None or torch.equal(weight, original[2])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned B200")
@pytest.mark.parametrize("width", [256, 512, 2816])
def test_gpu_rms_zero_constant_and_scaled_activation_distributions(width):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires B200")
    from types import SimpleNamespace
    from invariant_kernel.kernels.gemma4.rms_norm import gemma4_rms_norm_backward
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import _InvariantRMSNorm

    torch.manual_seed(37)
    random = torch.randn(33, width, device="cuda", dtype=torch.bfloat16)
    weight = torch.randn(width * 2, device="cuda", dtype=torch.float32)[::2]
    gradient = torch.randn_like(random) * .01
    for x in (torch.zeros_like(random), torch.ones_like(random), random * 2**-8, random * 2**8):
        ctx = SimpleNamespace(saved_tensors=(x, weight), has_weight=True,
                              eps=1e-6, needs_input_grad=(True, True, False, False))
        expected = _InvariantRMSNorm.backward(ctx, gradient)[:2]
        actual = gemma4_rms_norm_backward(x, gradient, weight, 1e-6,
                                        needs_input_grad=True, needs_weight_grad=True)
        for found, reference in zip(actual, expected):
            _assert_fidelity(found, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned B200")
@pytest.mark.parametrize("width", [256, 512, 2816])
def test_gpu_rms_forward_all_rows_permutation_checkpoint_and_parameter_identity(width):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires B200")
    torch.manual_seed(29)
    module = Gemma4RMSNorm(width=width).cuda()
    install_gemma4_invariant_rms_norms(module)
    state, parameter = {key: value.clone() for key, value in module.state_dict().items()}, module.weight
    pieces = [torch.randn(n, width, device="cuda", dtype=torch.bfloat16) for n in (1, 17, 33)]
    independent = [module(piece).detach() for piece in pieces]
    x = torch.cat(pieces).requires_grad_()
    dy = (torch.randn_like(x) / x.shape[0] ** .5).contiguous()
    baseline = module(x)
    refs = torch.autograd.grad(baseline, (x, module.weight), dy)
    install_gemma4_rms_norm_backward(module)
    for order in ((0, 1, 2), (2, 0, 1), (1, 2, 0)):
        actual = module(torch.cat([pieces[i] for i in order]))
        expected = torch.cat([independent[i] for i in order])
        assert torch.equal(actual.view(torch.uint8), expected.view(torch.uint8))
    for reentrant in (False, True):
        x.grad = module.weight.grad = None
        actual = checkpoint(module, x, use_reentrant=reentrant)
        assert torch.equal(actual.view(torch.uint8), baseline.view(torch.uint8))
        actual.backward(dy, retain_graph=True)
        for value, reference in zip((x, module.weight), refs):
            _assert_fidelity(value.grad, reference)
        first = (x.grad.clone(), module.weight.grad.clone())
        x.grad = module.weight.grad = None
        actual.backward(dy)
        assert all(torch.equal(value.grad, reference) for value, reference in zip((x, module.weight), first))
    module.load_state_dict(state)
    assert module.weight is parameter
    assert torch.equal(module.weight, state["weight"])


def test_math_backward_cpu_fallback_and_validation():
    from types import SimpleNamespace
    from invariant_kernel.kernels.gemma4.rms_norm import gemma4_26b_a4b_rms_norm_math_backward
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import (
        _InvariantRMSNorm,
        _reference_rms_norm_backward,
    )

    with pytest.raises(RuntimeError, match="CUDA BF16"):
        gemma4_26b_a4b_rms_norm_math_backward(torch.zeros(1, 256), torch.zeros(1, 256), None, 1e-6)

    torch.manual_seed(41)
    for scale_dtype in (None, torch.bfloat16, torch.float32):
        weight = None if scale_dtype is None else torch.randn(256, dtype=scale_dtype)
        for rows in (0, 1, 17):
            x = torch.randn(rows, 256, dtype=torch.bfloat16)
            g = torch.randn_like(x)
            for need_x, need_w in ((False, False), (True, False), (False, True), (True, True)):
                ctx = SimpleNamespace(
                    saved_tensors=(x, weight if weight is not None else torch.empty(0, dtype=x.dtype)),
                    has_weight=weight is not None,
                    eps=1e-6,
                    needs_input_grad=(need_x, need_w, False, False),
                )
                actual = _InvariantRMSNorm.backward(ctx, g)[:2]
                expected = _reference_rms_norm_backward(
                    x, g, weight, 1e-6, needs_input_grad=need_x, needs_weight_grad=need_w
                )
                for found, reference in zip(actual, expected):
                    assert (found is None) == (reference is None)
                    if found is not None:
                        assert torch.equal(found, reference)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires assigned B200")
@pytest.mark.parametrize("width", [256, 512, 2816])
@pytest.mark.parametrize("scale_dtype", [None, torch.bfloat16, torch.float32])
def test_gpu_rms_math_and_fused_backward_match_reference(width, scale_dtype):
    if torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
        pytest.skip("requires assigned B200")
    from types import SimpleNamespace
    from invariant_kernel.kernels.gemma4.rms_norm import gemma4_rms_norm_backward
    from invariant_kernel.integrations.transformers.gemma4.invariant_rms_norm import (
        _InvariantRMSNorm,
        _reference_rms_norm_backward,
    )

    torch.manual_seed(53)
    weight = None if scale_dtype is None else torch.randn(width * 2, device="cuda", dtype=scale_dtype)[::2]
    for shape in ((0, width), (1, width), (17, width), (257, width), (1025, width), (2, 17, width)):
        rows = max(shape[0] if len(shape) == 2 else shape[0] * shape[1], 1)
        x = torch.randn(*shape[:-1], width * 2, device="cuda", dtype=torch.bfloat16)[..., ::2]
        g = torch.randn(shape, device="cuda", dtype=torch.bfloat16) / (rows ** 0.5)
        for need_x, need_w in ((False, False), (True, False), (False, True), (True, True)):
            ctx = SimpleNamespace(
                saved_tensors=(x, weight if weight is not None else torch.empty(0, device=x.device, dtype=x.dtype)),
                has_weight=weight is not None,
                eps=1e-6,
                needs_input_grad=(need_x, need_w, False, False),
            )
            reference = _reference_rms_norm_backward(
                x, g, weight, 1e-6, needs_input_grad=need_x, needs_weight_grad=need_w
            )
            math_out = _InvariantRMSNorm.backward(ctx, g)[:2]
            math_out_2 = _InvariantRMSNorm.backward(ctx, g)[:2]
            fused_out = gemma4_rms_norm_backward(
                x, g, weight, 1e-6, needs_input_grad=need_x, needs_weight_grad=need_w
            )
            for out in (math_out, fused_out):
                for found, expected in zip(out, reference):
                    _assert_fidelity(found, expected)
            for a, b in zip(math_out, math_out_2):
                assert (a is None) == (b is None)
                if a is not None:
                    assert torch.equal(a, b)

    random = torch.randn(33, width, device="cuda", dtype=torch.bfloat16)
    gradient = torch.randn_like(random) * 0.01
    for x_edge in (torch.zeros_like(random), torch.ones_like(random), random * 2**-8, random * 2**8):
        ctx = SimpleNamespace(
            saved_tensors=(x_edge, weight if weight is not None else torch.empty(0, device=random.device, dtype=random.dtype)),
            has_weight=weight is not None,
            eps=1e-6,
            needs_input_grad=(True, weight is not None, False, False),
        )
        reference = _reference_rms_norm_backward(
            x_edge, gradient, weight, 1e-6, needs_input_grad=True, needs_weight_grad=weight is not None
        )
        for found, expected in zip(_InvariantRMSNorm.backward(ctx, gradient)[:2], reference):
            _assert_fidelity(found, expected)
        for found, expected in zip(
            gemma4_rms_norm_backward(
                x_edge, gradient, weight, 1e-6, needs_input_grad=True, needs_weight_grad=weight is not None
            ),
            reference,
        ):
            _assert_fidelity(found, expected)
