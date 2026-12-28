# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU frontend/custom-op contracts and SM100 GPU cross-stack parity for vLLM Qwen3.5 FP8 W8A8."""

from __future__ import annotations

import inspect
from types import MethodType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from _shared.cuda import require_sm100
from _shared.numerics import assert_zero_ulp


# ===========================================================================
# 1. CPU Contract Tests (run cleanly with CUDA_VISIBLE_DEVICES="")
# ===========================================================================


def test_qwen35_fp8_policy_defaults_and_overrides() -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5.modeling import _qwen35_fp8_policy

    assert _qwen35_fp8_policy(SimpleNamespace()) == (False, True, False, False)
    assert _qwen35_fp8_policy(SimpleNamespace(additional_config=None)) == (
        False,
        True,
        False,
        False,
    )
    assert _qwen35_fp8_policy(SimpleNamespace(additional_config={})) == (
        False,
        True,
        False,
        False,
    )
    assert _qwen35_fp8_policy(
        SimpleNamespace(additional_config={"qwen35_fp8_w8a8": True})
    ) == (True, True, False, False)
    assert _qwen35_fp8_policy(
        SimpleNamespace(
            additional_config={
                "qwen35_fp8_w8a8": True,
                "qwen35_fp8_use_ue8m0": False,
                "qwen35_fp8_include_gdn": True,
                "qwen35_fp8_include_lm_head": True,
            }
        )
    ) == (True, False, True, True)


def test_qwen35_fp8_custom_ops_registered_with_meta_and_fake_shapes() -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5 import operators as q35_ops

    assert hasattr(torch.ops.vllm, "qwen35_invariant_fp8_linear")
    assert hasattr(torch.ops.vllm, "qwen35_invariant_fp8_moe_parts_packed")
    assert not hasattr(q35_ops, "qwen35_invariant_fp8_moe_parts_impl")
    assert not hasattr(q35_ops, "qwen35_invariant_fp8_complete_moe")
    assert inspect.signature(q35_ops.qwen35_invariant_fp8_linear_impl) == inspect.signature(
        q35_ops.qwen35_invariant_fp8_linear_fake
    )
    assert inspect.signature(
        q35_ops.qwen35_invariant_fp8_moe_parts_packed_impl
    ) == inspect.signature(q35_ops.qwen35_invariant_fp8_moe_parts_packed_fake)

    # Meta tensor dispatch check.
    x_meta = torch.empty((17, 2048), dtype=torch.bfloat16, device="meta")
    w_meta = torch.empty((9216, 2048), dtype=torch.float8_e4m3fn, device="meta")
    ws_meta = torch.empty((72, 16), dtype=torch.float32, device="meta")
    lin_meta = torch.ops.vllm.qwen35_invariant_fp8_linear(x_meta, w_meta, ws_meta, True)
    assert lin_meta.shape == (17, 9216)
    assert lin_meta.dtype == torch.bfloat16

    moe_meta_args = (
        x_meta,
        torch.empty((256, 2048), dtype=torch.bfloat16, device="meta"),
        torch.empty((256, 1024, 2048), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((256, 1024, 4), dtype=torch.int32, device="meta"),
        torch.empty((256, 2048, 512), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((256, 2048, 1), dtype=torch.int32, device="meta"),
        torch.empty((1024, 2048), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((1024, 4), dtype=torch.int32, device="meta"),
        torch.empty((2048, 512), dtype=torch.float8_e4m3fn, device="meta"),
        torch.empty((2048, 1), dtype=torch.int32, device="meta"),
        torch.empty((1, 2048), dtype=torch.bfloat16, device="meta"),
        True,
    )
    routed_meta, shared_meta = torch.ops.vllm.qwen35_invariant_fp8_moe_parts_packed(*moe_meta_args)
    assert routed_meta.shape == (17, 2048) and routed_meta.dtype == torch.bfloat16
    assert shared_meta.shape == (17, 2048) and shared_meta.dtype == torch.bfloat16

    # FakeTensorMode dispatch check (mirrors torch.compile / Inductor tracing).
    with FakeTensorMode() as mode:
        fx = mode.from_tensor(torch.empty((9, 2048), dtype=torch.bfloat16))
        fw = mode.from_tensor(torch.empty((512, 2048), dtype=torch.float8_e4m3fn))
        fs = mode.from_tensor(torch.empty((4, 16), dtype=torch.float32))
        f_lin = torch.ops.vllm.qwen35_invariant_fp8_linear(fx, fw, fs, False)
        assert f_lin.shape == (9, 512)
        assert f_lin.dtype == torch.bfloat16

        f_moe_args = (
            fx,
            mode.from_tensor(torch.empty((256, 2048), dtype=torch.bfloat16)),
            mode.from_tensor(torch.empty((256, 1024, 2048), dtype=torch.float8_e4m3fn)),
            mode.from_tensor(torch.empty((256, 1024, 4), dtype=torch.int32)),
            mode.from_tensor(torch.empty((256, 2048, 512), dtype=torch.float8_e4m3fn)),
            mode.from_tensor(torch.empty((256, 2048, 1), dtype=torch.int32)),
            mode.from_tensor(torch.empty((1024, 2048), dtype=torch.float8_e4m3fn)),
            mode.from_tensor(torch.empty((1024, 4), dtype=torch.int32)),
            mode.from_tensor(torch.empty((2048, 512), dtype=torch.float8_e4m3fn)),
            mode.from_tensor(torch.empty((2048, 1), dtype=torch.int32)),
            mode.from_tensor(torch.empty((1, 2048), dtype=torch.bfloat16)),
            True,
        )
        f_routed, f_shared = torch.ops.vllm.qwen35_invariant_fp8_moe_parts_packed(*f_moe_args)
        assert f_routed.shape == (9, 2048) and f_routed.dtype == torch.bfloat16
        assert f_shared.shape == (9, 2048) and f_shared.dtype == torch.bfloat16


def test_qwen35_fp8_moe_add_norm_fx_fusion_cpu() -> None:
    """fuse_qwen35_moe_add_norm matches qwen35_invariant_fp8_moe_parts_packed + add + add_norm."""
    import operator

    pytest.importorskip("vllm")
    from torch._dynamo.utils import counters
    from invariant_kernel.integrations.vllm.qwen3_5 import operators as _q35_ops  # noqa: F401
    from invariant_kernel.integrations.vllm.qwen3_5.moe_fusion import (
        fuse_qwen35_moe_add_norm,
    )

    def _build_fx_graph(*, extra_sum_consumer: bool, with_view: bool = False) -> torch.fx.Graph:
        g = torch.fx.Graph()
        x = g.placeholder("x")
        residual = g.placeholder("residual")
        norm_w = g.placeholder("norm_w")
        extras = [g.placeholder(f"arg{i}") for i in range(10)]
        parts = g.call_function(
            torch.ops.vllm.qwen35_invariant_fp8_moe_parts_packed.default,
            (x, *extras, True),
        )
        left = g.call_function(operator.getitem, (parts, 0))
        right = g.call_function(operator.getitem, (parts, 1))
        summed = g.call_function(torch.ops.aten.add.Tensor, (left, right))
        norm_in = summed
        bf16_meta = torch.empty((8, 2048), dtype=torch.bfloat16, device="meta")
        if with_view:
            view_node = g.call_function(torch.ops.aten.view.default, (summed, [8, 2048]))
            view_node.meta["val"] = bf16_meta
            view_node.meta["eager_input_vals"] = ((bf16_meta, [8, 2048]), {})
            norm_in = view_node
        norm = g.call_function(
            torch.ops.vllm.qwen35_invariant_add_norm.default,
            (norm_in, residual, norm_w, 1e-6),
        )
        for n in (left, right, summed, norm):
            n.meta["val"] = bf16_meta
        # Torch 2.14 Inductor checks eager_input_vals against the op schema; stale 4-arg
        # metadata on the 5-arg fused op crashes normalize_function if not stripped.
        norm.meta["eager_input_vals"] = ((bf16_meta, bf16_meta, bf16_meta, 1e-6), {})
        if extra_sum_consumer:
            g.output((norm, summed))
        else:
            g.output(norm)
        return g

    before = counters["qwen35_moe_fusion"]["add_norm"]
    g_fuse = _build_fx_graph(extra_sum_consumer=False, with_view=True)
    fuse_qwen35_moe_add_norm(g_fuse)
    assert counters["qwen35_moe_fusion"]["add_norm"] == before + 1
    targets = [n.target for n in g_fuse.nodes if n.op == "call_function"]
    assert torch.ops.vllm.qwen35_invariant_moe_add_norm.default in targets
    assert torch.ops.vllm.qwen35_invariant_add_norm.default not in targets
    assert torch.ops.aten.add.Tensor not in targets
    fused_node = next(
        n
        for n in g_fuse.nodes
        if n.op == "call_function"
        and n.target == torch.ops.vllm.qwen35_invariant_moe_add_norm.default
    )
    assert len(fused_node.args) == 5
    assert fused_node.args[2].name == "residual"
    assert fused_node.args[3].name == "norm_w"
    assert fused_node.args[4] == 1e-6
    assert "eager_input_vals" not in fused_node.meta
    assert "val" in fused_node.meta
    view_nodes = [
        n
        for n in g_fuse.nodes
        if n.op == "call_function" and n.target == torch.ops.aten.view.default
    ]
    assert len(view_nodes) == 2
    for vn in view_nodes:
        assert "eager_input_vals" not in vn.meta
        assert "val" in vn.meta

    # Extra consumer on the sum node must inhibit fusion cleanly.
    g_keep = _build_fx_graph(extra_sum_consumer=True)
    fuse_qwen35_moe_add_norm(g_keep)
    assert counters["qwen35_moe_fusion"]["add_norm"] == before + 1
    keep_targets = [n.target for n in g_keep.nodes if n.op == "call_function"]
    assert torch.ops.vllm.qwen35_invariant_moe_add_norm.default not in keep_targets
    assert torch.ops.vllm.qwen35_invariant_add_norm.default in keep_targets


def test_move_fp8_buffers_unpack_and_layout_lifecycle_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_move_fp8_buffers unpacks packed INT32 UE8M0 scales to finite FP32 and preserves MN-major layout."""
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5 import modeling as vllm_q35
    from invariant_kernel.kernels.common.fp8.quant import (
        fp8_quantize_weight_128x128,
        unpack_fp8_weight_ue8m0_scales,
    )

    torch.manual_seed(23)
    # 1. Exact bit-level unpack roundtrip for 2D & 3D (aligned and non-multiple-of-128 N / non-multiple-of-512 K).
    for shape in ((256, 512), (64, 128), (192, 640), (3, 256, 640)):
        w = torch.randn(shape, dtype=torch.bfloat16) * 0.2
        q, s_fp32 = fp8_quantize_weight_128x128(w, use_ue8m0=True, transform_for_deepgemm=False)
        n, k = shape[-2], shape[-1]
        k_tiles = s_fp32.shape[-1]
        k_packed = (k_tiles + 3) // 4
        exp = (s_fp32.view(torch.int32) >> 23) & 0xFF
        if k_packed * 4 > k_tiles:
            exp = torch.nn.functional.pad(exp, (0, k_packed * 4 - k_tiles), value=0)
        exp4 = exp.reshape(*s_fp32.shape[:-1], k_packed, 4)
        packed_tile = (
            exp4[..., 0] | (exp4[..., 1] << 8) | (exp4[..., 2] << 16) | (exp4[..., 3] << 24)
        ).to(torch.int32)
        packed_full = packed_tile.repeat_interleave(128, dim=-2)[..., :n, :].contiguous()
        unpacked = unpack_fp8_weight_ue8m0_scales(packed_full, n=n, k=k)
        assert unpacked.dtype is torch.float32
        assert torch.isfinite(unpacked).all()
        assert torch.equal(unpacked.view(torch.int32), s_fp32.view(torch.int32))

    # 2. Verify _move_fp8_buffers unpacks packed INT32 scales when moving loaded buffers -> CPU FP32.
    shape_2d = (256, 512)
    w2d = torch.randn(shape_2d, dtype=torch.bfloat16) * 0.1
    q2d, s2d_fp32 = fp8_quantize_weight_128x128(w2d, use_ue8m0=True, transform_for_deepgemm=False)
    exp2d = ((s2d_fp32.view(torch.int32) >> 23) & 0xFF).reshape(2, 1, 4)
    packed2d = (
        exp2d[..., 0] | (exp2d[..., 1] << 8) | (exp2d[..., 2] << 16) | (exp2d[..., 3] << 24)
    ).to(torch.int32).repeat_interleave(128, dim=0)

    class _DummyTarget(nn.Module):
        def __init__(self, q_buf: torch.Tensor, s_buf: torch.Tensor) -> None:
            super().__init__()
            self._q = q_buf
            self._s = s_buf

    mod = _DummyTarget(q2d.clone(), packed2d.clone())
    # Simulate device change probe returning cpu while source reports a distinct device marker.
    real_alloc = vllm_q35._alloc_fp8_weight_buffers
    alloc_calls: list[tuple[tuple[int, ...], torch.device, bool]] = []

    def _spy_alloc(shape, *, device, use_ue8m0):
        alloc_calls.append((shape, device, use_ue8m0))
        return real_alloc(shape, device=torch.device("cpu"), use_ue8m0=use_ue8m0)

    monkeypatch.setattr(vllm_q35, "_alloc_fp8_weight_buffers", _spy_alloc)
    # Force probe.device != q.device via meta->cpu probe while keeping real CPU storage on q/s.
    probe_dev = torch.device("meta")
    vllm_q35._move_fp8_buffers(
        mod,
        (("_q", "_s", shape_2d),),
        lambda _t: torch.empty((), device=probe_dev),
        use_ue8m0=True,
        loaded=True,
    )
    assert len(alloc_calls) == 1
    assert mod._s.dtype is torch.float32 and torch.isfinite(mod._s).all()

    # Now test loaded packed INT32 -> unpacked FP32 directly via a distinct probe device that stays non-meta.
    mod2 = _DummyTarget(q2d.clone(), packed2d.clone())
    monkeypatch.setattr(
        vllm_q35,
        "_alloc_fp8_weight_buffers",
        lambda shape, *, device, use_ue8m0: (
            torch.empty(shape, dtype=torch.float8_e4m3fn, device="cpu"),
            torch.full((2, 4), float("nan"), dtype=torch.float32, device="cpu"),
        ),
    )

    class _FakeDevTensor:
        """Minimal probe forcing probe.device != q.device while keeping .to() on CPU."""

        def __init__(self) -> None:
            self.device = SimpleNamespace(type="cpu_target")

    orig_to = torch.Tensor.to

    def _cpu_safe_to(self, *args, **kwargs):
        if args and getattr(args[0], "type", None) == "cpu_target":
            return self.clone()
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(torch.Tensor, "to", _cpu_safe_to)
    vllm_q35._move_fp8_buffers(
        mod2,
        (("_q", "_s", shape_2d),),
        lambda _t: _FakeDevTensor(),
        use_ue8m0=True,
        loaded=True,
    )
    assert mod2._s.dtype is torch.float32
    assert torch.isfinite(mod2._s).all()
    assert torch.equal(mod2._s.view(torch.int32), s2d_fp32.view(torch.int32))
    assert torch.equal(mod2._q.view(torch.uint8), q2d.view(torch.uint8))

    # 3. Unloaded move must initialize finite unit-scale zeros (never NaN/uninitialized memory).
    mod3 = _DummyTarget(q2d.clone(), packed2d.clone())
    vllm_q35._move_fp8_buffers(
        mod3,
        (("_q", "_s", shape_2d),),
        lambda _t: _FakeDevTensor(),
        use_ue8m0=True,
        loaded=False,
    )
    assert torch.all(mod3._q.float() == 0)
    assert torch.all(mod3._s == 1.0)


def test_invariant_linear_fp8_lifecycle_state_dict_and_inplace_refit() -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5.modeling import _InvariantLinear
    from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128

    torch.manual_seed(7)
    layer_bf16 = _InvariantLinear(2048, 512, fp8_w8a8=False)
    assert set(layer_bf16.state_dict().keys()) == {"weight"}

    layer = _InvariantLinear(2048, 512, fp8_w8a8=True, fp8_use_ue8m0=True)
    # Single-copy FP8: NO BF16 Parameter in state_dict, only pre-allocated FP8 buffers.
    assert set(layer.state_dict().keys()) == set()
    assert not dict(layer.named_buffers())
    assert layer._fp8_weight is not None and layer._fp8_weight.shape == (512, 2048)
    assert layer._fp8_weight.dtype == torch.float8_e4m3fn
    assert layer._fp8_scale is not None and layer._fp8_scale.shape == (4, 16)
    assert layer._fp8_scale.dtype == torch.float32

    # Calling forward before post-load runtime preparation must fail closed.
    x = torch.randn((4, 2048), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="post-load runtime preparation"):
        layer(x)

    w_ptr = layer._fp8_weight.data_ptr()
    s_ptr = layer._fp8_scale.data_ptr()

    # Dummy startup (refresh_runtime_buffers before any load_weights) must populate finite unit-scale zeros.
    layer.refresh_runtime_buffers()
    assert layer._fp8_weight.data_ptr() == w_ptr
    assert layer._fp8_scale.data_ptr() == s_ptr
    assert torch.all(layer._fp8_weight.float() == 0)
    assert torch.all(layer._fp8_scale == 1.0)

    # Stream real weights via load_weights -> refresh_runtime_buffers without changing addresses.
    w1 = torch.randn((512, 2048), dtype=torch.bfloat16) * 0.05
    loaded = layer.load_weights([("weight", w1)])
    assert loaded == {"weight"}
    with pytest.raises(RuntimeError, match="post-load runtime preparation"):
        layer(x)
    layer.refresh_runtime_buffers()
    assert layer._fp8_weight.data_ptr() == w_ptr
    assert layer._fp8_scale.data_ptr() == s_ptr
    prev_q = layer._fp8_weight.view(torch.uint8).clone()
    prev_s = layer._fp8_scale.clone()

    # Subsequent RL refit via load_weights + refresh_runtime_buffers must keep data_ptr() fixed.
    w2 = w1 * 3.0 + 0.25
    assert layer.load_weights([("weight", w2)]) == {"weight"}
    layer.refresh_runtime_buffers()

    assert layer._fp8_weight.data_ptr() == w_ptr
    assert layer._fp8_scale.data_ptr() == s_ptr
    assert not torch.equal(layer._fp8_weight.view(torch.uint8), prev_q)
    assert not torch.equal(layer._fp8_scale, prev_s)

    expected_q, expected_s = fp8_quantize_weight_128x128(
        w2, use_ue8m0=True, transform_for_deepgemm=False
    )
    assert torch.equal(layer._fp8_weight.view(torch.uint8), expected_q.view(torch.uint8))
    assert torch.equal(layer._fp8_scale, expected_s)


def test_invariant_moe_and_full_attention_fp8_policy_and_mark_weights_updated(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5 import modeling as vllm_q35
    from invariant_kernel.integrations.vllm.qwen3_5.modeling import (
        _InvariantFullAttention,
        _InvariantLinear,
        _InvariantMoE,
    )

    def _mk_vllm_cfg(additional_config: dict | None):
        return SimpleNamespace(
            additional_config=additional_config,
            cache_config=SimpleNamespace(),
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=(1, 8, 64)),
        )

    # 1. _InvariantMoE init policy parsing on meta device (zero RAM) and single-copy FP8 state_dict.
    with torch.device("meta"):
        moe_bf16 = _InvariantMoE(_mk_vllm_cfg(None))
        moe_fp8 = _InvariantMoE(
            _mk_vllm_cfg({"qwen35_fp8_w8a8": True, "qwen35_fp8_use_ue8m0": False})
        )
    assert moe_bf16._fp8_w8a8 is False
    assert moe_bf16._fp8_use_ue8m0 is True
    assert moe_bf16._moe_runtime_ready is False
    assert "experts.gate_up_proj" in moe_bf16.state_dict()
    assert moe_fp8._fp8_w8a8 is True
    assert moe_fp8._fp8_use_ue8m0 is False
    assert moe_fp8._moe_runtime_ready is False
    # Duplicate BF16 parameters for experts & shared_expert must be absent in FP8 mode.
    assert set(moe_fp8.state_dict().keys()) == {"gate.weight", "shared_expert_gate.weight"}
    assert all(isinstance(getattr(moe_fp8, attr), torch.Tensor) for attr in _InvariantMoE._FP8_ATTRS)

    # 2. _InvariantMoE CPU streaming load_weights / dummy init / mark_weights_updated / fixed pointers.
    from invariant_kernel.integrations.vllm.qwen3_5.modeling import (
        _Experts,
        _SharedExpert,
        _alloc_fp8_weight_buffers,
    )

    torch.manual_seed(13)
    tiny_moe = _InvariantMoE.__new__(_InvariantMoE)
    nn.Module.__init__(tiny_moe)
    tiny_moe.gate = nn.Linear(256, 2, bias=False)
    tiny_moe.experts = _Experts(fp8_w8a8=True)
    tiny_moe.shared_expert = _SharedExpert(fp8_w8a8=True)
    tiny_moe.shared_expert_gate = _InvariantLinear(256, 1)
    tiny_moe._moe_max_tokens = 64
    tiny_moe._moe_runtime_ready = False
    tiny_moe._fp8_loaded = False
    tiny_moe._fp8_w8a8 = True
    tiny_moe._fp8_use_ue8m0 = True
    tiny_moe._w13_fp8, tiny_moe._w13_scale = _alloc_fp8_weight_buffers(
        (2, 256, 256), device=torch.device("cpu"), use_ue8m0=True
    )
    tiny_moe._w2_fp8, tiny_moe._w2_scale = _alloc_fp8_weight_buffers(
        (2, 256, 128), device=torch.device("cpu"), use_ue8m0=True
    )
    tiny_moe._sgu_fp8, tiny_moe._sgu_scale = _alloc_fp8_weight_buffers(
        (256, 256), device=torch.device("cpu"), use_ue8m0=True
    )
    tiny_moe._sd_fp8, tiny_moe._sd_scale = _alloc_fp8_weight_buffers(
        (256, 128), device=torch.device("cpu"), use_ue8m0=True
    )
    assert set(tiny_moe.state_dict().keys()) == {"gate.weight", "shared_expert_gate.weight"}

    with pytest.raises(RuntimeError, match="post-load runtime preparation"):
        tiny_moe(torch.randn(2, 256, dtype=torch.bfloat16))

    ptrs_before = {attr: getattr(tiny_moe, attr).data_ptr() for attr in _InvariantMoE._FP8_ATTRS}
    # Dummy init (before any load_weights) fills unit scales + zero weights at fixed addresses.
    tiny_moe.refresh_runtime_buffers()
    assert tiny_moe._moe_runtime_ready is True
    assert not dict(tiny_moe.named_buffers())
    for attr in _InvariantMoE._FP8_ATTRS:
        assert getattr(tiny_moe, attr).data_ptr() == ptrs_before[attr], attr

    # Streaming load_weights (per-expert split + shared split + router) must quantize in-place.
    w13_ref = torch.randn(2, 256, 256, dtype=torch.bfloat16) * 0.05
    w2_ref = torch.randn(2, 256, 128, dtype=torch.bfloat16) * 0.05
    sg_ref = torch.randn(128, 256, dtype=torch.bfloat16) * 0.05
    su_ref = torch.randn(128, 256, dtype=torch.bfloat16) * 0.05
    sd_ref = torch.randn(256, 128, dtype=torch.bfloat16) * 0.05
    updates = [
        ("experts.0.gate_proj.weight", w13_ref[0, :128]),
        ("experts.0.up_proj.weight", w13_ref[0, 128:]),
        ("experts.1.gate_up_proj.weight", w13_ref[1]),
        ("experts.0.down_proj.weight", w2_ref[0]),
        ("experts.1.down_proj.weight", w2_ref[1]),
        ("shared_expert.gate_proj.weight", sg_ref),
        ("shared_expert.up_proj.weight", su_ref),
        ("shared_expert.down_proj.weight", sd_ref),
    ]
    loaded_moe = tiny_moe.load_weights(updates)
    assert "experts.gate_up_proj" in loaded_moe and "experts.down_proj" in loaded_moe
    assert tiny_moe._moe_runtime_ready is False
    tiny_moe.refresh_runtime_buffers()
    assert tiny_moe._moe_runtime_ready is True
    for attr in _InvariantMoE._FP8_ATTRS:
        assert getattr(tiny_moe, attr).data_ptr() == ptrs_before[attr], attr
    w13_before = tiny_moe._w13_fp8.view(torch.uint8).clone()

    # Refit via load_weights must keep every FP8 buffer pointer unchanged while updating contents.
    loaded_refit = tiny_moe.load_weights([("experts.gate_up_proj", w13_ref * 2.0 + 0.1)])
    assert loaded_refit == {"experts.gate_up_proj"}
    assert tiny_moe._moe_runtime_ready is False
    with pytest.raises(RuntimeError, match="post-load runtime preparation"):
        tiny_moe(torch.randn(2, 256, dtype=torch.bfloat16))
    tiny_moe.refresh_runtime_buffers()
    assert tiny_moe._moe_runtime_ready is True
    for attr in _InvariantMoE._FP8_ATTRS:
        assert getattr(tiny_moe, attr).data_ptr() == ptrs_before[attr], attr
    assert not torch.equal(tiny_moe._w13_fp8.view(torch.uint8), w13_before)

    # 3. _InvariantFullAttention init policy parsing + refresh_runtime_buffers lifecycle.
    class _FakeQKV(nn.Module):
        def __init__(self, *_args, **_kwargs) -> None:
            super().__init__()
            self.weight = nn.Parameter(torch.empty(9216, 2048))

    class _FakeAttention(nn.Module):
        def __init__(self, *_args, **_kwargs) -> None:
            super().__init__()

    monkeypatch.setattr(vllm_q35, "QKVParallelLinear", _FakeQKV)
    monkeypatch.setattr(vllm_q35, "Attention", _FakeAttention)

    hf_cfg = SimpleNamespace(
        rms_norm_eps=1e-6,
        head_dim=256,
        rope_parameters={
            "partial_rotary_factor": 0.25,
            "rope_type": "default",
            "rope_theta": 10_000_000.0,
        },
    )
    with torch.device("meta"):
        attn_bf16 = _InvariantFullAttention(hf_cfg, _mk_vllm_cfg(None), "model.layers.3.self_attn")
        attn_fp8 = _InvariantFullAttention(
            hf_cfg,
            _mk_vllm_cfg({"qwen35_fp8_w8a8": True, "qwen35_fp8_use_ue8m0": False}),
            "model.layers.3.self_attn",
        )
    assert attn_bf16._fp8_w8a8 is False
    assert attn_bf16.o_proj._fp8_w8a8 is False
    assert "qkv_proj.weight" in attn_bf16.state_dict()
    assert attn_fp8._fp8_w8a8 is True
    assert attn_fp8._fp8_use_ue8m0 is False
    assert attn_fp8.qkv_proj is None
    assert attn_fp8.o_proj._fp8_w8a8 is True
    assert attn_fp8.o_proj._fp8_use_ue8m0 is False
    assert set(attn_fp8.state_dict().keys()) == {"q_norm.weight", "k_norm.weight"}
    assert attn_fp8._qkv_fp8 is not None and attn_fp8._qkv_scale is not None

    # Mock CPU _InvariantFullAttention forward guard & split Q/K/V FP8 streaming refresh.
    tiny_attn = _InvariantFullAttention.__new__(_InvariantFullAttention)
    nn.Module.__init__(tiny_attn)
    tiny_attn._fp8_w8a8 = True
    tiny_attn._fp8_use_ue8m0 = True
    tiny_attn._qkv_fp8_loaded = False
    tiny_attn._qkv_fp8_ready = False
    tiny_attn._qkv_fp8, tiny_attn._qkv_scale = _alloc_fp8_weight_buffers(
        (256, 256), device=torch.device("cpu"), use_ue8m0=True
    )

    with pytest.raises(RuntimeError, match="qkv_proj ran before post-load runtime preparation"):
        tiny_attn.forward(torch.zeros(2, dtype=torch.long), torch.randn(2, 256, dtype=torch.bfloat16))

    qkv_w_ptr = tiny_attn._qkv_fp8.data_ptr()
    qkv_s_ptr = tiny_attn._qkv_scale.data_ptr()
    w_qkv = torch.randn((256, 256), dtype=torch.bfloat16) * 0.05
    assert tiny_attn.load_weights([("qkv_proj.weight", w_qkv)]) == {"qkv_proj.weight"}
    tiny_attn.refresh_runtime_buffers()
    assert tiny_attn._qkv_fp8 is not None and tiny_attn._qkv_scale is not None
    assert "_qkv_fp8" not in tiny_attn.state_dict()
    assert "_qkv_scale" not in tiny_attn.state_dict()
    assert tiny_attn._qkv_fp8.data_ptr() == qkv_w_ptr
    assert tiny_attn._qkv_scale.data_ptr() == qkv_s_ptr
    assert tiny_attn.load_weights([("qkv_proj.weight", w_qkv * 2.0 + 0.2)]) == {"qkv_proj.weight"}
    tiny_attn.refresh_runtime_buffers()
    assert tiny_attn._qkv_fp8.data_ptr() == qkv_w_ptr
    assert tiny_attn._qkv_scale.data_ptr() == qkv_s_ptr


@pytest.mark.parametrize("sm100_flag,expected_len", [(True, 2), (False, 3)])
def test_qwen35_fp8_gdn_inherits_sm100_compact_two_payload_spec(
    monkeypatch: pytest.MonkeyPatch,
    sm100_flag: bool,
    expected_len: int,
) -> None:
    """FP8 W8A8 Qwen3.5 uses the same compact 2-payload SM100 / 3-payload fallback MambaSpec."""
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5.modeling import (
        Qwen3_5MoeForCausalLM,
        Qwen3_5MoeForConditionalGeneration,
        _InvariantGDN,
    )
    from invariant_kernel.kernels.common import arch as arch_mod

    monkeypatch.setattr(arch_mod, "is_sm100", lambda device=None: sm100_flag)
    hf_text = SimpleNamespace(
        linear_num_key_heads=16,
        linear_num_value_heads=32,
        linear_key_head_dim=128,
        linear_value_head_dim=128,
        linear_conv_kernel_dim=4,
    )
    vllm_cfg = SimpleNamespace(
        additional_config={"qwen35_fp8_w8a8": True, "qwen35_fp8_include_gdn": True},
        parallel_config=SimpleNamespace(tensor_parallel_size=1),
        model_config=SimpleNamespace(hf_text_config=hf_text, dtype=torch.bfloat16),
        cache_config=SimpleNamespace(
            mamba_cache_dtype="auto",
            mamba_ssm_cache_dtype="float32",
            use_replayssm=False,
        ),
        speculative_config=None,
        device_config=SimpleNamespace(device=torch.device("cpu")),
    )
    for model_cls in (Qwen3_5MoeForCausalLM, Qwen3_5MoeForConditionalGeneration):
        shapes = model_cls.get_mamba_state_shape_from_config(vllm_cfg)
        dtypes = model_cls.get_mamba_state_dtype_from_config(vllm_cfg)
        copies = model_cls.get_mamba_state_copy_func()
        assert len(shapes) == len(dtypes) == len(copies) == expected_len
        assert dtypes == (torch.bfloat16,) + (torch.float32,) * (expected_len - 1)
        assert shapes[-1] == (32, 128, 128)

    gdn = _InvariantGDN.__new__(_InvariantGDN)
    nn.Module.__init__(gdn)
    gdn.tp_size = 1
    gdn.num_k_heads = 16
    gdn.num_v_heads = 32
    gdn.head_k_dim = 128
    gdn.head_v_dim = 128
    gdn.conv_kernel_size = 4
    gdn.num_spec = 0
    gdn.model_config = vllm_cfg.model_config
    gdn.cache_config = vllm_cfg.cache_config
    gdn._fp8_gdn_w8a8 = True
    assert len(gdn.get_state_shape()) == expected_len
    assert len(gdn.get_state_dtype()) == expected_len
    assert gdn.get_state_dtype() == (torch.bfloat16,) + (torch.float32,) * (expected_len - 1)


# ===========================================================================
# 2. SM100 GPU Tests (Cross-stack 0-ULP parity + CUDA-Graph refit stability)
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_fp8_cross_stack_hf_vs_vllm_0ulp_parity_sm100() -> None:
    use_ue8m0 = True
    require_sm100("SM100 CUDA required")
    pytest.importorskip("vllm")

    from invariant_kernel.integrations.transformers.qwen3_5.modeling import (
        _fp8_linear_forward,
        _moe_forward,
        _run_multi_shared_linears,
    )
    from invariant_kernel.integrations.vllm.qwen3_5.modeling import (
        _InvariantLinear,
        _InvariantMoE,
    )
    from invariant_kernel.integrations.vllm.qwen3_5.operators import (
        qwen35_invariant_fp8_linear,
    )
    from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128

    device = torch.device("cuda")
    torch.manual_seed(3509)

    with torch.no_grad():
        # 1. qkv_proj [9216, 2048] (HF split _run_multi_shared_linears vs vLLM packed FP8 linear).
        q_proj = nn.Linear(2048, 8192, bias=False, device=device, dtype=torch.bfloat16)
        k_proj = nn.Linear(2048, 512, bias=False, device=device, dtype=torch.bfloat16)
        v_proj = nn.Linear(2048, 512, bias=False, device=device, dtype=torch.bfloat16)
        o_proj_hf = nn.Linear(4096, 2048, bias=False, device=device, dtype=torch.bfloat16)
        for mod in (q_proj, k_proj, v_proj, o_proj_hf):
            mod.weight.normal_(mean=0.0, std=0.02)
            mod.forward = MethodType(_fp8_linear_forward, mod)
            mod._qwen35_invariant_linear = True
            mod._qwen35_fp8_w8a8 = True
            mod._qwen35_fp8_use_ue8m0 = use_ue8m0

        w_qkv = torch.cat([q_proj.weight, k_proj.weight, v_proj.weight], dim=0)
        w_qkv_fp8, w_qkv_scale = fp8_quantize_weight_128x128(w_qkv, use_ue8m0=use_ue8m0)

        o_proj_vllm = _InvariantLinear(
            4096, 2048, fp8_w8a8=True, fp8_use_ue8m0=use_ue8m0
        ).to(device=device, dtype=torch.bfloat16)
        assert o_proj_vllm.load_weights([("weight", o_proj_hf.weight)]) == {"weight"}
        o_proj_vllm.refresh_runtime_buffers()

        x_full = torch.randn((129, 2048), device=device, dtype=torch.bfloat16) * 0.5
        att_full = torch.randn((129, 4096), device=device, dtype=torch.bfloat16) * 0.5
        for m in (1, 7, 65, 129):
            q_hf, k_hf, v_hf = _run_multi_shared_linears(x_full[:m], (q_proj, k_proj, v_proj))
            qkv_hf = torch.cat([q_hf, k_hf, v_hf], dim=-1)
            qkv_vllm = qwen35_invariant_fp8_linear(
                x_full[:m], w_qkv_fp8, w_qkv_scale, use_ue8m0=use_ue8m0
            )
            assert_zero_ulp(qkv_vllm, qkv_hf, label=f"qkv_proj HF vs vLLM M={m}")

            o_hf = o_proj_hf(att_full[:m])
            o_vllm = o_proj_vllm(att_full[:m])
            assert_zero_ulp(o_vllm, o_hf, label=f"o_proj HF vs vLLM M={m}")

        # 2. Complete Qwen3.5 MoE (HF _moe_forward vs vLLM single-copy FP8 _InvariantMoE).
        vllm_cfg = SimpleNamespace(
            additional_config={
                "qwen35_fp8_w8a8": True,
                "qwen35_fp8_use_ue8m0": use_ue8m0,
            },
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=(1, 8, 64)),
        )
        vllm_moe = _InvariantMoE(vllm_cfg).to(device=device, dtype=torch.bfloat16)
        assert set(vllm_moe.state_dict().keys()) == {"gate.weight", "shared_expert_gate.weight"}

        hf_moe = nn.Module()
        hf_moe.gate = nn.Linear(2048, 256, bias=False, device=device, dtype=torch.bfloat16)
        hf_moe.experts = nn.Module()
        w13_ref = torch.randn(256, 1024, 2048, device=device, dtype=torch.bfloat16) * 0.02
        w2_ref = torch.randn(256, 2048, 512, device=device, dtype=torch.bfloat16) * 0.02
        hf_moe.experts.gate_up_proj = nn.Parameter(w13_ref.clone())
        hf_moe.experts.down_proj = nn.Parameter(w2_ref.clone())
        hf_moe.shared_expert = nn.Module()
        hf_moe.shared_expert.gate_proj = nn.Linear(
            2048, 512, bias=False, device=device, dtype=torch.bfloat16
        )
        hf_moe.shared_expert.up_proj = nn.Linear(
            2048, 512, bias=False, device=device, dtype=torch.bfloat16
        )
        hf_moe.shared_expert.down_proj = nn.Linear(
            512, 2048, bias=False, device=device, dtype=torch.bfloat16
        )
        hf_moe.shared_expert_gate = nn.Linear(
            2048, 1, bias=False, device=device, dtype=torch.bfloat16
        )
        for p in hf_moe.parameters():
            p.normal_(mean=0.0, std=0.02)
        vllm_moe.load_weights(
            [
                ("gate.weight", hf_moe.gate.weight),
                ("experts.gate_up_proj", hf_moe.experts.gate_up_proj),
                ("experts.down_proj", hf_moe.experts.down_proj),
                ("shared_expert.gate_proj.weight", hf_moe.shared_expert.gate_proj.weight),
                ("shared_expert.up_proj.weight", hf_moe.shared_expert.up_proj.weight),
                ("shared_expert.down_proj.weight", hf_moe.shared_expert.down_proj.weight),
                ("shared_expert_gate.weight", hf_moe.shared_expert_gate.weight),
            ]
        )
        vllm_moe.refresh_runtime_buffers()
        hf_moe.forward = MethodType(_moe_forward, hf_moe)
        hf_moe._qwen35_invariant_moe = True
        hf_moe._qwen35_fp8_w8a8 = True
        hf_moe._qwen35_fp8_use_ue8m0 = use_ue8m0

        for m in (1, 7, 65):
            out_hf = hf_moe(x_full[:m])
            out_vllm = vllm_moe(x_full[:m])
            assert_zero_ulp(out_vllm, out_hf, label=f"complete MoE HF vs vLLM M={m}")


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen35_fp8_cudagraph_refit_inplace_address_stability_sm100() -> None:
    require_sm100("SM100 CUDA required")
    pytest.importorskip("vllm")

    from invariant_kernel.integrations.vllm.qwen3_5.modeling import (
        _InvariantLinear,
        _InvariantMoE,
    )

    device = torch.device("cuda")
    torch.manual_seed(3510)

    with torch.no_grad():
        # 1. _InvariantLinear CUDA-Graph capture + in-place RL refit replay.
        lin = _InvariantLinear(2048, 512, fp8_w8a8=True, fp8_use_ue8m0=True).to(
            device=device, dtype=torch.bfloat16
        )
        lin.load_weights([("weight", torch.randn((512, 2048), device=device, dtype=torch.bfloat16) * 0.02)])
        lin.refresh_runtime_buffers()
        w_ptr = lin._fp8_weight.data_ptr()
        s_ptr = lin._fp8_scale.data_ptr()

        static_x = torch.randn((17, 2048), device=device, dtype=torch.bfloat16) * 0.5
        for _ in range(3):
            _ = lin(static_x)
        torch.cuda.synchronize()

        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            g_out = lin(static_x)

        g_out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        ref_w1 = lin(static_x).clone()
        assert_zero_ulp(g_out, ref_w1, label="linear cudagraph replay W1")

        # Simulate in-place weight publication & refresh without recapturing graph.
        lin.load_weights([("weight", torch.randn((512, 2048), device=device, dtype=torch.bfloat16) * 0.05)])
        lin.refresh_runtime_buffers()
        assert lin._fp8_weight.data_ptr() == w_ptr
        assert lin._fp8_scale.data_ptr() == s_ptr

        g_out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        ref_w2 = lin(static_x).clone()
        assert_zero_ulp(g_out, ref_w2, label="linear cudagraph replay after refit W2")
        assert not torch.equal(ref_w1.view(torch.uint16), ref_w2.view(torch.uint16))

        # Changed-input CUDA Graph replay must track static_x mutations bit-exactly.
        x2 = torch.randn_like(static_x) * 0.75 + 0.1
        static_x.copy_(x2)
        g_out.zero_()
        graph.replay()
        torch.cuda.synchronize()
        ref_x2 = lin(static_x).clone()
        assert_zero_ulp(g_out, ref_x2, label="linear cudagraph replay changed input")
        assert not torch.equal(ref_w2.view(torch.uint16), ref_x2.view(torch.uint16))

        # 2. _InvariantMoE CUDA-Graph capture + load_weights + in-place refit replay.
        vllm_cfg = SimpleNamespace(
            additional_config={"qwen35_fp8_w8a8": True, "qwen35_fp8_use_ue8m0": True},
            scheduler_config=SimpleNamespace(max_num_batched_tokens=4096),
            compilation_config=SimpleNamespace(cudagraph_capture_sizes=(1, 8, 64)),
        )
        moe = _InvariantMoE(vllm_cfg).to(device=device, dtype=torch.bfloat16)
        moe.load_weights(
            [
                ("gate.weight", torch.randn(256, 2048, device=device, dtype=torch.bfloat16) * 0.02),
                ("experts.gate_up_proj", torch.randn(256, 1024, 2048, device=device, dtype=torch.bfloat16) * 0.02),
                ("experts.down_proj", torch.randn(256, 2048, 512, device=device, dtype=torch.bfloat16) * 0.02),
                ("shared_expert.gate_proj.weight", torch.randn(512, 2048, device=device, dtype=torch.bfloat16) * 0.02),
                ("shared_expert.up_proj.weight", torch.randn(512, 2048, device=device, dtype=torch.bfloat16) * 0.02),
                ("shared_expert.down_proj.weight", torch.randn(2048, 512, device=device, dtype=torch.bfloat16) * 0.02),
                ("shared_expert_gate.weight", torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * 0.02),
            ]
        )
        moe.refresh_runtime_buffers()
        moe_ptrs = {attr: getattr(moe, attr).data_ptr() for attr in _InvariantMoE._FP8_ATTRS}

        for _ in range(3):
            _ = moe(static_x)
        torch.cuda.synchronize()

        moe_graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(moe_graph):
            g_moe_out = moe(static_x)

        g_moe_out.zero_()
        moe_graph.replay()
        torch.cuda.synchronize()
        ref_moe_w1 = moe(static_x).clone()
        assert_zero_ulp(g_moe_out, ref_moe_w1, label="moe cudagraph replay W1")

        moe.load_weights(
            [
                ("gate.weight", torch.randn(256, 2048, device=device, dtype=torch.bfloat16) * 0.05),
                ("experts.gate_up_proj", torch.randn(256, 1024, 2048, device=device, dtype=torch.bfloat16) * 0.05),
                ("experts.down_proj", torch.randn(256, 2048, 512, device=device, dtype=torch.bfloat16) * 0.05),
                ("shared_expert.gate_proj.weight", torch.randn(512, 2048, device=device, dtype=torch.bfloat16) * 0.05),
                ("shared_expert.up_proj.weight", torch.randn(512, 2048, device=device, dtype=torch.bfloat16) * 0.05),
                ("shared_expert.down_proj.weight", torch.randn(2048, 512, device=device, dtype=torch.bfloat16) * 0.05),
                ("shared_expert_gate.weight", torch.randn(1, 2048, device=device, dtype=torch.bfloat16) * 0.05),
            ]
        )
        assert moe._moe_runtime_ready is False
        moe.refresh_runtime_buffers()
        for attr in _InvariantMoE._FP8_ATTRS:
            assert getattr(moe, attr).data_ptr() == moe_ptrs[attr], attr

        g_moe_out.zero_()
        moe_graph.replay()
        torch.cuda.synchronize()
        ref_moe_w2 = moe(static_x).clone()
        assert_zero_ulp(g_moe_out, ref_moe_w2, label="moe cudagraph replay after refit W2")
        assert not torch.equal(ref_moe_w1.view(torch.uint16), ref_moe_w2.view(torch.uint16))

        # Changed-input CUDA Graph replay on _InvariantMoE must track static_x mutations bit-exactly.
        moe_x2 = torch.randn_like(static_x) * 0.75 - 0.1
        static_x.copy_(moe_x2)
        g_moe_out.zero_()
        moe_graph.replay()
        torch.cuda.synchronize()
        ref_moe_x2 = moe(static_x).clone()
        assert_zero_ulp(g_moe_out, ref_moe_x2, label="moe cudagraph replay changed input")
        assert not torch.equal(ref_moe_w2.view(torch.uint16), ref_moe_x2.view(torch.uint16))


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_move_fp8_buffers_cuda_cpu_roundtrip_sm100() -> None:
    """Moving loaded FP8 modules CUDA -> CPU -> CUDA (and cross-CUDA when available) preserves scales & layout."""
    require_sm100("SM100 CUDA required")
    pytest.importorskip("vllm")

    from invariant_kernel.integrations.vllm.qwen3_5.modeling import _InvariantLinear

    dev0 = torch.device("cuda:0")
    torch.manual_seed(3511)
    with torch.no_grad():
        lin = _InvariantLinear(2048, 512, fp8_w8a8=True, fp8_use_ue8m0=True).to(
            device=dev0, dtype=torch.bfloat16
        )
        w = torch.randn((512, 2048), device=dev0, dtype=torch.bfloat16) * 0.03
        lin.load_weights([("weight", w)])
        lin.refresh_runtime_buffers()
        x = torch.randn((17, 2048), device=dev0, dtype=torch.bfloat16) * 0.5
        ref_out = lin(x).clone()
        orig_s = lin._fp8_scale.clone()
        orig_stride = lin._fp8_scale.stride()

        lin.to("cpu")
        assert lin._fp8_weight.device.type == "cpu"
        assert lin._fp8_scale.device.type == "cpu"
        assert lin._fp8_scale.dtype is torch.float32
        assert torch.isfinite(lin._fp8_scale).all()

        lin.to(dev0)
        assert lin._fp8_scale.dtype is torch.int32
        assert lin._fp8_scale.stride() == orig_stride
        assert torch.equal(lin._fp8_scale, orig_s)
        assert_zero_ulp(lin(x), ref_out, label="linear CUDA->CPU->CUDA roundtrip")

        if torch.cuda.device_count() >= 2:
            dev1 = torch.device("cuda:1")
            lin.to(dev1)
            assert lin._fp8_scale.device == dev1
            assert lin._fp8_scale.stride() == orig_stride
            assert_zero_ulp(lin(x.to(dev1)).to(dev0), ref_out, label="linear cuda:0->cuda:1")


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_sm100_compact_two_payload_causal_wy_zero_ulp_cow_and_cudagraph() -> None:
    """Real SM100 2-payload (conv, entry) bind + COW resume + inline j==63 + CUDA Graph == 0-ULP."""
    require_sm100("SM100 CUDA required")
    pytest.importorskip("vllm")
    from vllm.v1.attention.backends.registry import MambaAttentionBackendEnum
    from vllm.v1.kv_cache_interface import MambaSpec

    from invariant_kernel.integrations.vllm.qwen3_5.modeling import _InvariantGDN
    from invariant_kernel.integrations.vllm.qwen3_5.native_gdn import NativeGDNWorkspace

    dev = torch.device("cuda")
    torch.manual_seed(20261202)
    hk, hv, kd, vd, w_conv = 16, 32, 128, 128, 4
    d_conv = 2 * hk * kd + hv * vd
    num_pages = 6
    block_size = 1152
    page_stride_bytes = block_size * 2048  # exact Qwen3.5 2-payload hybrid page stride

    gdn = _InvariantGDN.__new__(_InvariantGDN)
    nn.Module.__init__(gdn)
    gdn.tp_size = 1
    gdn.num_k_heads = hk
    gdn.num_v_heads = hv
    gdn.head_k_dim = kd
    gdn.head_v_dim = vd
    gdn.conv_kernel_size = w_conv
    gdn.num_spec = 0
    gdn.activation = "silu"
    gdn.model_config = SimpleNamespace(dtype=torch.bfloat16)
    gdn.cache_config = SimpleNamespace(
        mamba_cache_dtype="auto",
        mamba_ssm_cache_dtype="float32",
        use_replayssm=False,
    )
    gdn.A_log = nn.Parameter(torch.randn(hv, device=dev, dtype=torch.float32) * 0.25 - 1.5)
    gdn.dt_bias = nn.Parameter(torch.randn(hv, device=dev, dtype=torch.float32) * 0.25)
    gdn.conv1d = SimpleNamespace(
        weight=torch.randn(d_conv, 1, w_conv, device=dev, dtype=torch.bfloat16) * 0.1,
        bias=torch.randn(d_conv, device=dev, dtype=torch.bfloat16) * 0.05,
    )

    shapes = tuple(gdn.get_state_shape())
    dtypes = gdn.get_state_dtype()
    assert len(shapes) == len(dtypes) == 2
    assert dtypes == (torch.bfloat16, torch.float32)

    raw_kv = torch.zeros((num_pages, 1, 1, page_stride_bytes), dtype=torch.uint8, device=dev)
    gdn.bind_kv_cache(raw_kv)
    assert len(gdn.kv_cache) == 2

    import inspect

    mamba_kw = dict(
        shapes=shapes,
        dtypes=dtypes,
        block_size=block_size,
        mamba_type=MambaAttentionBackendEnum.GDN_ATTN,
    )
    if "mamba_cache_mode" in inspect.signature(MambaSpec.__init__).parameters:
        mamba_kw["mamba_cache_mode"] = "align"
    spec = MambaSpec(**mamba_kw)
    runner = SimpleNamespace(
        scheduler_config=SimpleNamespace(max_num_seqs=4),
        compilation_config=SimpleNamespace(static_forward_context={"gdn0": gdn}),
        kv_cache_config=SimpleNamespace(
            kv_cache_groups=[SimpleNamespace(kv_cache_spec=spec, layer_names=["gdn0"])]
        ),
    )
    ws = NativeGDNWorkspace(runner)
    ws.bind(runner)
    state = ws.states["gdn0"]
    assert state.ssm_state is None
    assert state._causal_wy_mode is True
    assert state._cwy_state is not None
    assert ws._resync_copy_plan is None
    assert state.entry_state.data_ptr() % 16 == 0
    assert state.entry_state.stride(0) % 4 == 0

    total_len = 198  # 128 prefill + 70 decode (crosses j==63 inline commit at token 192!)
    split_pos = 128
    x = torch.randn((total_len, d_conv), device=dev, dtype=torch.bfloat16) * 0.25
    a = torch.randn((total_len, hv), device=dev, dtype=torch.bfloat16) * 0.5
    b = torch.randn((total_len, hv), device=dev, dtype=torch.bfloat16) * 0.5

    # 1. Single-pass contiguous prefill oracle on page 1 / row 1.
    state.group.update({1: 1})
    o_ref = state._prefill_native(
        torch.tensor([1], device=dev, dtype=torch.int32),
        [1],
        x.clone(),
        a.clone(),
        b.clone(),
        [0, total_len],
        has_initial_state=[False],
    ).clone()
    e_ref = state.entry_state[1].clone()

    # 2. Split path: prefill 128 tokens on page 2 / row 2 -> 2-payload COW page 2 -> page 3 ->
    #    fresh prefix resume on row 3 -> 70 single-token decodes (last 8 via CUDA Graph replay).
    state.group.update({2: 2})
    o_p1 = state._prefill_native(
        torch.tensor([2], device=dev, dtype=torch.int32),
        [2],
        x[:split_pos].clone(),
        a[:split_pos].clone(),
        b[:split_pos].clone(),
        [0, split_pos],
        has_initial_state=[False],
    ).clone()

    # Native 2-payload COW copies only (conv, entry); no running_state payload exists.
    gdn.kv_cache[0][3].copy_(gdn.kv_cache[0][2])
    gdn.kv_cache[1][3].copy_(gdn.kv_cache[1][2])
    # Poison source page 2 so any stale alias would fail immediately.
    gdn.kv_cache[0][2].fill_(float("nan"))
    gdn.kv_cache[1][2].fill_(float("nan"))

    # Fresh request resume on row 3 mapped to COW page 3.
    state.group.update({3: 3})
    r3 = torch.tensor([3], device=dev, dtype=torch.long)
    state.pos[3] = split_pos
    state._entry_pos[3] = split_pos
    state._cwy_state.sync_h_from_e(r3, state.entry_state, state.state_rows(r3))

    dec_outs = []
    # Eager decode tokens 128..189 (62 tokens, leaving j=62 -> Graph replay hits j==63 inline commit!).
    slots_dec = torch.tensor([3, 0], device=dev, dtype=torch.int32)
    for t in range(split_pos, 190):
        x_step = torch.cat([x[t : t + 1].clone(), torch.zeros((1, d_conv), device=dev, dtype=torch.bfloat16)], dim=0)
        a_step = torch.cat([a[t : t + 1].clone(), torch.zeros((1, hv), device=dev, dtype=torch.bfloat16)], dim=0)
        b_step = torch.cat([b[t : t + 1].clone(), torch.zeros((1, hv), device=dev, dtype=torch.bfloat16)], dim=0)
        out_step = torch.empty((2, hv, vd), device=dev, dtype=torch.bfloat16)
        state.decode(slots_dec, x_step, a_step, b_step, output=out_step)
        dec_outs.append(out_step[0:1].clone())

    # Capture CUDA Graph on a warm dummy slot [0, 0], then replay real tokens 190..197 (crossing j==63!).
    g_slots = torch.tensor([0, 0], device=dev, dtype=torch.int32)
    g_x = torch.zeros((2, d_conv), device=dev, dtype=torch.bfloat16)
    g_a = torch.zeros((2, hv), device=dev, dtype=torch.bfloat16)
    g_b = torch.zeros((2, hv), device=dev, dtype=torch.bfloat16)
    g_out = torch.empty((2, hv, vd), device=dev, dtype=torch.bfloat16)
    for _ in range(2):
        state.decode(g_slots, g_x, g_a, g_b, output=g_out)
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        state.decode(g_slots, g_x, g_a, g_b, output=g_out)

    g_slots.copy_(slots_dec)
    for t in range(190, total_len):
        g_x[0].copy_(x[t])
        g_x[1].zero_()
        g_a[0].copy_(a[t])
        g_a[1].zero_()
        g_b[0].copy_(b[t])
        g_b[1].zero_()
        graph.replay()
        dec_outs.append(g_out[0:1].clone())

    torch.cuda.synchronize()
    o_split = torch.cat([o_p1, *dec_outs], dim=0)
    assert_zero_ulp(o_split, o_ref, label="compact 2-payload prefill+COW+decode+graph output")
    assert_zero_ulp(state.entry_state[3], e_ref, label="compact 2-payload entry_state")
    assert int(state.pos[3].item()) == total_len
