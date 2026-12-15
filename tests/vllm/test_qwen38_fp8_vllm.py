# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU frontend/custom-op contracts and SM100 GPU parity for vLLM Qwen3.8 FP8 W8A8."""

from __future__ import annotations

import sys
from types import ModuleType, SimpleNamespace

import pytest
import torch
from torch import nn
from torch._subclasses.fake_tensor import FakeTensorMode

from _shared.cuda import require_sm100
from _shared.numerics import assert_zero_ulp


# ===========================================================================
# Helpers: lightweight mock vLLM QSA / GDN / Row / RoutedExperts modules
# ===========================================================================


class _MockQuantMethod:
    def __init__(self) -> None:
        self.orig_postload_calls = 0

    def process_weights_after_loading(self, layer: nn.Module) -> None:
        self.orig_postload_calls += 1


class _MockQsaQkvIndexerLinear(nn.Module):
    """Minimal replica of vLLM Qwen4ExpQSAQKVIndexerLinear for unit testing."""

    def __init__(
        self,
        *,
        hidden_size: int = 2560,
        q_total: int = 12288,
        kv_total: int = 512,
        index_size: int = 640,
        tp_size: int = 4,
        tp_rank: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.input_size = hidden_size
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        num_kv_heads_total = kv_total // 256
        if tp_size >= num_kv_heads_total:
            self.num_kv_head_replicas = tp_size // num_kv_heads_total
            kv_output_size = (kv_total * self.num_kv_head_replicas)
        else:
            self.num_kv_head_replicas = 1
            kv_output_size = kv_total
        self.output_sizes = [
            q_total,
            kv_output_size,
            kv_output_size,
            index_size * tp_size,
        ]
        n_local = sum(self.output_sizes) // tp_size
        self.weight = nn.Parameter(
            torch.empty((n_local, hidden_size), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.bias = None
        self.quant_method = _MockQuantMethod()
        self.prefix = "model.layers.0.self_attn.qkv_proj"


class _MockMergedColumnLinear(nn.Module):
    """Minimal replica of vLLM MergedColumnParallelLinear (e.g. GDN in_proj_qkvz)."""

    def __init__(
        self,
        *,
        input_size: int = 2560,
        output_sizes: list[int] | None = None,
        tp_size: int = 4,
        tp_rank: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_sizes = list(output_sizes or [2048, 2048, 6144, 6144])
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        n_local = sum(self.output_sizes) // tp_size
        self.weight = nn.Parameter(
            torch.empty((n_local, input_size), dtype=torch.bfloat16, device=device),
            requires_grad=False,
        )
        self.bias = None
        self.quant_method = _MockQuantMethod()
        self.prefix = "model.layers.0.linear_attn.in_proj_qkvz"


class _MockRowParallelLinear(nn.Module):
    """Minimal replica of vLLM RowParallelLinear (e.g. QSA o_proj / GDN out_proj)."""

    def __init__(
        self,
        *,
        input_size: int = 6144,
        output_size: int = 2560,
        tp_size: int = 4,
        tp_rank: int = 0,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.input_size = input_size
        self.output_size = output_size
        self.tp_size = tp_size
        self.tp_rank = tp_rank
        self.input_size_per_partition = input_size // tp_size
        self.output_size_per_partition = output_size
        self.reduce_results = True
        self.weight = nn.Parameter(
            torch.empty(
                (output_size, self.input_size_per_partition),
                dtype=torch.bfloat16,
                device=device,
            ),
            requires_grad=False,
        )
        self.bias = None
        self.quant_method = _MockQuantMethod()
        self.prefix = "model.layers.0.self_attn.o_proj"


class _MockRoutedExperts(nn.Module):
    """Minimal replica of vLLM RoutedExperts for single-copy FP8 tests."""

    def __init__(
        self,
        *,
        local_experts: int = 4,
        hidden_size: int = 2560,
        intermediate_size: int = 640,
        device: torch.device | str = "cpu",
    ) -> None:
        super().__init__()
        self.local_num_experts = local_experts
        self.w13_weight = nn.Parameter(
            torch.empty(
                (local_experts, 2 * intermediate_size, hidden_size),
                dtype=torch.bfloat16,
                device=device,
            ),
            requires_grad=False,
        )
        self.w2_weight = nn.Parameter(
            torch.empty(
                (local_experts, hidden_size, intermediate_size),
                dtype=torch.bfloat16,
                device=device,
            ),
            requires_grad=False,
        )
        self.quant_method = _MockQuantMethod()


# ===========================================================================
# 1. CPU Contract Tests (run cleanly with CUDA_VISIBLE_DEVICES="")
# ===========================================================================


def test_qwen38_fp8_policy_defaults_and_overrides() -> None:
    from invariant_kernel.integrations.vllm.qwen3_8.fp8 import qwen38_fp8_policy

    assert qwen38_fp8_policy(SimpleNamespace()) == (False, True, False)
    assert qwen38_fp8_policy(SimpleNamespace(additional_config=None)) == (
        False,
        True,
        False,
    )
    assert qwen38_fp8_policy(SimpleNamespace(additional_config={})) == (
        False,
        True,
        False,
    )
    assert qwen38_fp8_policy(
        SimpleNamespace(additional_config={"qwen38_fp8_w8a8": True})
    ) == (True, True, False)
    assert qwen38_fp8_policy(
        SimpleNamespace(
            additional_config={
                "qwen38_fp8_w8a8": True,
                "qwen38_fp8_use_ue8m0": False,
                "qwen38_fp8_include_gdn": True,
            }
        )
    ) == (True, False, True)


def test_fp8_weights_shared_helpers_cpu_slice_and_dummy_init() -> None:
    from invariant_kernel.integrations.vllm.fp8_weights import (
        alloc_fp8_weight_buffers,
        copy_fp8_slice,
        init_dummy_fp8_buffers,
        quantize_for_fp8_dst,
    )

    with pytest.raises(ValueError, match="2D or 3D"):
        alloc_fp8_weight_buffers((128,), device=torch.device("cpu"), use_ue8m0=True)

    # 2D allocation + dummy init + row-aligned streaming slice copy.
    dst_q, dst_s = alloc_fp8_weight_buffers(
        (256, 256), device=torch.device("cpu"), use_ue8m0=True
    )
    assert dst_q.shape == (256, 256) and dst_q.dtype is torch.float8_e4m3fn
    assert dst_s.shape == (2, 2) and dst_s.dtype is torch.float32
    init_dummy_fp8_buffers(dst_q, dst_s)
    assert torch.all(dst_q.to(torch.float32) == 0.0)
    assert torch.all(dst_s == 1.0)

    q_ptr, s_ptr = dst_q.data_ptr(), dst_s.data_ptr()
    gen = torch.Generator(device="cpu").manual_seed(11)
    w_full = (torch.randn((256, 256), generator=gen, dtype=torch.bfloat16) * 0.25)
    q_top, s_top = quantize_for_fp8_dst(w_full[:128], dst_q, use_ue8m0=True)
    q_bot, s_bot = quantize_for_fp8_dst(w_full[128:], dst_q, use_ue8m0=True)
    copy_fp8_slice(dst_q, dst_s, q_top, s_top, row_start=0)
    copy_fp8_slice(dst_q, dst_s, q_bot, s_bot, row_start=128)

    assert dst_q.data_ptr() == q_ptr
    assert dst_s.data_ptr() == s_ptr
    q_ref, s_ref = quantize_for_fp8_dst(w_full, dst_q, use_ue8m0=True)
    assert torch.equal(dst_q.view(torch.uint8), q_ref.view(torch.uint8))
    assert torch.equal(dst_s, s_ref)

    with pytest.raises(ValueError, match="multiple of 128"):
        copy_fp8_slice(dst_q, dst_s, q_top, s_top, row_start=64)

    # 3D expert slice copy parity vs full 3D quantization.
    dst3_q, dst3_s = alloc_fp8_weight_buffers(
        (2, 256, 256), device=torch.device("cpu"), use_ue8m0=True
    )
    w3 = torch.randn((2, 256, 256), generator=gen, dtype=torch.bfloat16) * 0.25
    for e in range(2):
        qe0, se0 = quantize_for_fp8_dst(w3[e, :128], dst3_q, use_ue8m0=True)
        qe1, se1 = quantize_for_fp8_dst(w3[e, 128:], dst3_q, use_ue8m0=True)
        copy_fp8_slice(dst3_q, dst3_s, qe0, se0, expert_idx=e, row_start=0)
        copy_fp8_slice(dst3_q, dst3_s, qe1, se1, expert_idx=e, row_start=128)
    q3_ref, s3_ref = quantize_for_fp8_dst(w3, dst3_q, use_ue8m0=True)
    assert torch.equal(dst3_q.view(torch.uint8), q3_ref.view(torch.uint8))
    assert torch.equal(dst3_s, s3_ref)


def test_qwen38_fp8_custom_ops_registered_with_meta_and_fake_shapes() -> None:
    from invariant_kernel.integrations.vllm.qwen3_8 import fp8 as q38_fp8

    assert hasattr(torch.ops.invariant_kernel, "qwen38_rollout_fp8_moe")
    assert hasattr(torch.ops.invariant_kernel, "qwen38_sm100_fp8_linear")

    # Linear fake/meta shapes (2D and 3D).
    with FakeTensorMode():
        x2 = torch.empty((17, 2560), dtype=torch.bfloat16)
        w = torch.empty((4224, 2560), dtype=torch.float8_e4m3fn)
        s = torch.empty((4224, 5), dtype=torch.int32)
        out2 = q38_fp8.qwen38_sm100_fp8_linear(x2, w, s, True)
        assert tuple(out2.shape) == (17, 4224) and out2.dtype is torch.bfloat16

        x3 = torch.empty((2, 9, 1536), dtype=torch.bfloat16)
        wo = torch.empty((2560, 1536), dtype=torch.float8_e4m3fn)
        so = torch.empty((2560, 3), dtype=torch.int32)
        out3 = q38_fp8.qwen38_sm100_fp8_linear(x3, wo, so, True)
        assert tuple(out3.shape) == (2, 9, 2560) and out3.dtype is torch.bfloat16

    # MoE fake/meta validation across EP={1, 2, 4, 8}.
    with FakeTensorMode():
        x = torch.empty((11, 2560), dtype=torch.bfloat16)
        router = torch.empty((512, 2560), dtype=torch.bfloat16)
        scalar = torch.empty((1, 2560), dtype=torch.bfloat16)
        for ep_size in (1, 2, 4, 8):
            loc_e = 512 // ep_size
            sh_i = 640 // ep_size
            w13_q = torch.empty((loc_e, 1280, 2560), dtype=torch.float8_e4m3fn)
            w13_s = torch.empty((loc_e, 1280, 5), dtype=torch.int32)
            w2_q = torch.empty((loc_e, 2560, 640), dtype=torch.float8_e4m3fn)
            w2_s = torch.empty((loc_e, 2560, 2), dtype=torch.int32)
            gate = torch.empty((sh_i, 2560), dtype=torch.bfloat16)
            up = torch.empty((sh_i, 2560), dtype=torch.bfloat16)
            down = torch.empty((2560, sh_i), dtype=torch.bfloat16)

            out = q38_fp8.qwen38_rollout_fp8_moe(
                x, router, w13_q, w13_s, w2_q, w2_s, gate, up, down, scalar, ep_size - 1, 128, True
            )
            assert tuple(out.shape) == (11, 2560) and out.dtype is torch.bfloat16

            with pytest.raises(ValueError, match="EP owner"):
                q38_fp8.qwen38_rollout_fp8_moe(
                    x, router, w13_q, w13_s, w2_q, w2_s, gate, up, down, scalar, ep_size, 128, True
                )

        bad_w13 = torch.empty((32, 1280, 2560), dtype=torch.float8_e4m3fn)
        bad_s = torch.empty((32, 1280, 5), dtype=torch.int32)
        with pytest.raises(ValueError, match="local_experts"):
            q38_fp8.qwen38_rollout_fp8_moe(
                x,
                router,
                bad_w13,
                bad_s,
                torch.empty((32, 2560, 640), dtype=torch.float8_e4m3fn),
                torch.empty((32, 2560, 2), dtype=torch.int32),
                torch.empty((160, 2560), dtype=torch.bfloat16),
                torch.empty((160, 2560), dtype=torch.bfloat16),
                torch.empty((2560, 160), dtype=torch.bfloat16),
                scalar,
                0,
                128,
                True,
            )


def test_qwen38_single_copy_fp8_linear_loading_and_fixed_ptr_cpu() -> None:
    from invariant_kernel.integrations.vllm.fp8_weights import quantize_for_fp8_dst
    from invariant_kernel.integrations.vllm.qwen3_8.fp8 import (
        convert_linear_to_fp8,
        maybe_run_qwen38_sm100_fp8_linear,
    )

    gen = torch.Generator(device="cpu").manual_seed(38)
    wq = torch.randn((12288, 2560), generator=gen, dtype=torch.bfloat16) * 0.25
    wk = torch.randn((512, 2560), generator=gen, dtype=torch.bfloat16) * 0.25
    wv = torch.randn((512, 2560), generator=gen, dtype=torch.bfloat16) * 0.25
    wi = torch.randn((640, 2560), generator=gen, dtype=torch.bfloat16) * 0.25

    for tp_rank in range(4):
        layer = _MockQsaQkvIndexerLinear(tp_size=4, tp_rank=tp_rank, device="cpu")
        convert_linear_to_fp8(layer, use_ue8m0=True)
        # Permanent 2D BF16 weight is dropped (0-element placeholder only).
        assert layer.weight.numel() == 0
        assert layer._fp8_weight.shape == (4224, 2560)
        assert layer._fp8_loaded is False and layer._fp8_ready is False

        # Fail closed before post-load finalize.
        with pytest.raises(RuntimeError, match="post-load"):
            maybe_run_qwen38_sm100_fp8_linear(
                layer, torch.zeros((4, 2560), dtype=torch.bfloat16), None
            )

        q_ptr, s_ptr = layer._fp8_weight.data_ptr(), layer._fp8_scale.data_ptr()
        layer.weight.weight_loader(layer.weight, wq, "q")
        layer.weight.weight_loader(layer.weight, wk, "k")
        layer.weight.weight_loader(layer.weight, wv, "v")
        layer.weight.weight_loader(layer.weight, wi, 3)
        assert layer._fp8_weight.data_ptr() == q_ptr
        assert layer._fp8_scale.data_ptr() == s_ptr
        assert layer._fp8_loaded is True and layer._fp8_ready is False

        # Finalize via quant_method.process_weights_after_loading.
        layer.quant_method.process_weights_after_loading(layer)
        assert layer._fp8_ready is True
        assert layer.quant_method.orig_postload_calls == 0

        # Exact slice parity vs concatenating the rank's expected HF slices.
        kv_rank = tp_rank // 2
        expected_local = torch.cat(
            [
                wq[tp_rank * 3072 : (tp_rank + 1) * 3072],
                wk[kv_rank * 256 : (kv_rank + 1) * 256],
                wv[kv_rank * 256 : (kv_rank + 1) * 256],
                wi,
            ],
            dim=0,
        )
        ref_q, ref_s = quantize_for_fp8_dst(
            expected_local, layer._fp8_weight, use_ue8m0=True
        )
        assert torch.equal(layer._fp8_weight.view(torch.uint8), ref_q.view(torch.uint8))
        assert torch.equal(layer._fp8_scale, ref_s)

        # RL update_weights overwrite keeps exact fixed data_ptr() and requires post-load.
        wq2 = wq * 0.5
        layer.weight.weight_loader(layer.weight, wq2, 0)
        assert layer._fp8_weight.data_ptr() == q_ptr
        assert layer._fp8_scale.data_ptr() == s_ptr
        assert layer._fp8_ready is False
        layer.quant_method.process_weights_after_loading(layer)
        assert layer._fp8_ready is True

    # GDN MergedColumnParallelLinear tuple shard (0, 1, 2) + int shard 3.
    gdn_in = _MockMergedColumnLinear(tp_size=4, tp_rank=2, device="cpu")
    convert_linear_to_fp8(gdn_in, use_ue8m0=True)
    assert gdn_in.weight.numel() == 0 and gdn_in._fp8_weight.shape == (4096, 2560)
    w_qkv = torch.randn((2048 + 2048 + 6144, 2560), generator=gen, dtype=torch.bfloat16) * 0.25
    w_z = torch.randn((6144, 2560), generator=gen, dtype=torch.bfloat16) * 0.25
    gdn_in.weight.weight_loader(gdn_in.weight, w_qkv, (0, 1, 2))
    gdn_in.weight.weight_loader(gdn_in.weight, w_z, 3)
    expected_gdn = torch.cat(
        [
            w_qkv[0:2048][2 * 512 : 3 * 512],
            w_qkv[2048:4096][2 * 512 : 3 * 512],
            w_qkv[4096:10240][2 * 1536 : 3 * 1536],
            w_z[2 * 1536 : 3 * 1536],
        ],
        dim=0,
    )
    ref_gq, ref_gs = quantize_for_fp8_dst(
        expected_gdn, gdn_in._fp8_weight, use_ue8m0=True
    )
    assert torch.equal(gdn_in._fp8_weight.view(torch.uint8), ref_gq.view(torch.uint8))
    assert torch.equal(gdn_in._fp8_scale, ref_gs)

    # RowParallelLinear (o_proj) narrows along K=dim 1.
    o_proj = _MockRowParallelLinear(tp_size=4, tp_rank=3, device="cpu")
    convert_linear_to_fp8(o_proj, use_ue8m0=True)
    assert o_proj.weight.numel() == 0 and o_proj._fp8_weight.shape == (2560, 1536)
    wo_full = torch.randn((2560, 6144), generator=gen, dtype=torch.bfloat16) * 0.25
    o_proj.weight.weight_loader(o_proj.weight, wo_full)
    ref_oq, ref_os = quantize_for_fp8_dst(
        wo_full[:, 3 * 1536 : 4 * 1536], o_proj._fp8_weight, use_ue8m0=True
    )
    assert torch.equal(o_proj._fp8_weight.view(torch.uint8), ref_oq.view(torch.uint8))
    assert torch.equal(o_proj._fp8_scale, ref_os)

    # Dummy init path when never loaded.
    unloaded = _MockRowParallelLinear(tp_size=4, tp_rank=0, device="cpu")
    convert_linear_to_fp8(unloaded, use_ue8m0=True)
    unloaded.quant_method.process_weights_after_loading(unloaded)
    assert unloaded._fp8_ready is True
    assert torch.all(unloaded._fp8_weight.to(torch.float32) == 0.0)
    assert torch.all(unloaded._fp8_scale == 1.0)


def test_qwen38_single_copy_fp8_routed_experts_per_expert_vs_fused_and_moe_dispatch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.vllm.qwen3_8 import moe_complete as vllm_moe
    from invariant_kernel.integrations.vllm.qwen3_8.fp8 import (
        convert_qwen38_routed_experts_to_fp8,
    )

    gen = torch.Generator(device="cpu").manual_seed(91)
    # Toy 8 global experts, EP=2, owner=1 owns experts [4..7].
    w13_global = torch.randn((8, 1280, 2560), generator=gen, dtype=torch.bfloat16) * 0.2
    w2_global = torch.randn((8, 2560, 640), generator=gen, dtype=torch.bfloat16) * 0.2

    re_fused = _MockRoutedExperts(local_experts=4, device="cpu")
    convert_qwen38_routed_experts_to_fp8(
        re_fused, owner=1, local_experts=4, global_experts=8, use_ue8m0=True
    )
    assert re_fused.w13_weight.numel() == 0 and re_fused.w2_weight.numel() == 0
    w13_ptr, w13s_ptr = re_fused._w13_fp8.data_ptr(), re_fused._w13_scale.data_ptr()
    w2_ptr, w2s_ptr = re_fused._w2_fp8.data_ptr(), re_fused._w2_scale.data_ptr()

    loaded_fused = list(
        re_fused.load_weights(
            [("gate_up_proj", w13_global), ("down_proj", w2_global)]
        )
    )
    assert loaded_fused == ["w13_weight", "w2_weight"]
    assert re_fused._w13_fp8.data_ptr() == w13_ptr
    assert re_fused._w13_scale.data_ptr() == w13s_ptr
    assert re_fused._w2_fp8.data_ptr() == w2_ptr
    assert re_fused._w2_scale.data_ptr() == w2s_ptr

    # Per-expert loading (skipping remote experts 0..3) matches fused 3D bit-for-bit.
    re_split = _MockRoutedExperts(local_experts=4, device="cpu")
    convert_qwen38_routed_experts_to_fp8(
        re_split, owner=1, local_experts=4, global_experts=8, use_ue8m0=True
    )
    per_expert_items = []
    for e in range(8):
        per_expert_items.append((f"{e}.gate_proj.weight", w13_global[e, :640]))
        per_expert_items.append((f"{e}.up_proj.weight", w13_global[e, 640:]))
        per_expert_items.append((f"{e}.down_proj.weight", w2_global[e]))
    loaded_split = list(re_split.load_weights(per_expert_items))
    assert loaded_split.count("w13_weight") == 8  # 4 local experts * (gate + up)
    assert loaded_split.count("w2_weight") == 4
    assert torch.equal(
        re_fused._w13_fp8.view(torch.uint8), re_split._w13_fp8.view(torch.uint8)
    )
    assert torch.equal(re_fused._w13_scale, re_split._w13_scale)
    assert torch.equal(
        re_fused._w2_fp8.view(torch.uint8), re_split._w2_fp8.view(torch.uint8)
    )
    assert torch.equal(re_fused._w2_scale, re_split._w2_scale)

    # Dummy-init via process_weights_after_loading when unloaded.
    re_dummy = _MockRoutedExperts(local_experts=4, device="cpu")
    convert_qwen38_routed_experts_to_fp8(
        re_dummy, owner=0, local_experts=4, global_experts=8, use_ue8m0=True
    )
    re_dummy.quant_method.process_weights_after_loading(re_dummy)
    assert re_dummy._fp8_ready is True
    assert torch.all(re_dummy._w13_fp8.to(torch.float32) == 0.0)
    assert torch.all(re_dummy._w13_scale == 1.0)

    # Wire check through moe_complete._init and _forward with qwen38_fp8_w8a8=True.
    captured: list[dict[str, object]] = []
    fake_moe_fp8_mod = ModuleType("invariant_kernel.kernels.qwen38.moe_fp8")

    def _stub_qwen38_fp8_local_moe_forward(
        x,
        router,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        gate,
        up,
        down,
        scalar_gate,
        *,
        owner,
        ep_size=None,
        max_tokens=None,
        shared_expert_stream=None,
        is_padding=None,
        use_ue8m0=True,
    ):
        captured.append(
            {
                "x_shape": tuple(x.shape),
                "w13_fp8_shape": tuple(w13_fp8.shape),
                "w2_fp8_shape": tuple(w2_fp8.shape),
                "owner": owner,
                "max_tokens": max_tokens,
                "use_ue8m0": use_ue8m0,
            }
        )
        out = torch.full_like(x, 3.0)
        return out, out, out, torch.zeros((x.shape[0], 10), dtype=torch.int64)

    fake_moe_fp8_mod.qwen38_fp8_local_moe_forward = _stub_qwen38_fp8_local_moe_forward
    monkeypatch.setitem(
        sys.modules, "invariant_kernel.kernels.qwen38.moe_fp8", fake_moe_fp8_mod
    )

    def _fake_orig_init(self, vllm_config, prefix=""):
        self.shared_expert = SimpleNamespace(
            gate_up_proj=SimpleNamespace(weight=torch.zeros((320, 2560), dtype=torch.bfloat16)),
            down_proj=SimpleNamespace(weight=torch.zeros((2560, 160), dtype=torch.bfloat16)),
        )
        self.shared_expert_gate = SimpleNamespace(
            weight=torch.zeros((1, 2560), dtype=torch.bfloat16)
        )
        self.gate = SimpleNamespace(weight=torch.zeros((512, 2560), dtype=torch.bfloat16))
        self.replicate_shared_expert = False
        self.is_fused_shared_expert_enabled = False
        re_mod = _MockRoutedExperts(local_experts=128, device="cpu")
        self.experts = SimpleNamespace(routed_experts=re_mod)

    monkeypatch.setattr(vllm_moe, "_ORIGINAL_INIT", _fake_orig_init)
    monkeypatch.setitem(
        sys.modules,
        "vllm.distributed",
        SimpleNamespace(
            get_ep_group=lambda: SimpleNamespace(world_size=4, rank_in_group=2),
            tensor_model_parallel_all_reduce=lambda t: t,
        ),
    )
    cfg = SimpleNamespace(
        additional_config={"qwen38_fp8_w8a8": True, "qwen38_fp8_use_ue8m0": True},
        parallel_config=SimpleNamespace(
            tensor_parallel_size=4,
            enable_expert_parallel=True,
            data_parallel_size=1,
            use_sequence_parallel_moe=False,
            enable_eplb=False,
            enable_dbo=False,
            expert_placement_strategy="linear",
        ),
        model_config=SimpleNamespace(
            dtype=torch.bfloat16,
            hf_text_config=SimpleNamespace(
                hidden_size=2560,
                num_experts=512,
                num_experts_per_tok=10,
                moe_intermediate_size=640,
                shared_expert_intermediate_size=640,
                norm_topk_prob=True,
                hidden_act="silu",
            ),
        ),
        quant_config=None,
        kernel_config=SimpleNamespace(moe_backend="auto"),
        scheduler_config=SimpleNamespace(max_num_batched_tokens=2048),
        compilation_config=SimpleNamespace(max_cudagraph_capture_size=128),
    )

    block = SimpleNamespace()
    vllm_moe._init(block, cfg, reduce_results=True)
    assert block._qwen38_fp8_w8a8 is True
    assert block.experts.routed_experts.w13_weight.numel() == 0
    assert block.experts.routed_experts._w13_fp8.shape == (128, 1280, 2560)

    x_in = torch.zeros((5, 2560), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="post-load"):
        vllm_moe._forward(block, x_in)

    block.experts.routed_experts.quant_method.process_weights_after_loading(
        block.experts.routed_experts
    )
    out = vllm_moe._forward(block, x_in)
    assert tuple(out.shape) == (5, 2560) and torch.all(out == 3.0)
    assert captured == [
        {
            "x_shape": (5, 2560),
            "w13_fp8_shape": (128, 1280, 2560),
            "w2_fp8_shape": (128, 2560, 640),
            "owner": 2,
            "max_tokens": 2048,
            "use_ue8m0": True,
        }
    ]


def test_qwen38_linear_configs_dispatches_fp8_before_bf16(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from invariant_kernel.integrations.vllm.qwen3_8 import (
        fp8 as q38_fp8,
        linear_configs as q38_lc,
    )

    fp8_calls: list[tuple[tuple[int, ...], tuple[int, ...]]] = []
    bf16_calls: list[tuple[int, int]] = []

    def _fake_fp8_dispatch(layer, x, bias):
        del bias
        fp8_calls.append((tuple(x.shape), tuple(layer._fp8_weight.shape)))
        return torch.full(
            (*x.shape[:-1], layer._fp8_weight.shape[0]), 7.0, dtype=torch.bfloat16
        )

    def _fake_bf16_dispatch(x, weight, bias):
        del x, bias
        bf16_calls.append(tuple(weight.shape))
        return torch.full((4, weight.shape[0]), 2.0, dtype=torch.bfloat16)

    class _FakeLinearMethod:
        def apply(self, layer, x, bias=None):
            del layer, bias
            return torch.zeros((x.shape[0], 1), dtype=torch.bfloat16)

    class _FakeEmbedMethod:
        def apply(self, layer, x, bias=None):
            del layer, bias
            return torch.zeros((x.shape[0], 1), dtype=torch.bfloat16)

    import vllm

    fake_envs = SimpleNamespace(VLLM_BATCH_INVARIANT=True)
    monkeypatch.setattr(q38_lc, "_SM100_DISPATCH_INSTALLED", False)
    monkeypatch.setattr(q38_lc, "maybe_run_qwen38_sm100_fp8_linear", _fake_fp8_dispatch)
    monkeypatch.setattr(q38_lc, "_maybe_run_qwen38_sm100_linear", _fake_bf16_dispatch)
    monkeypatch.setitem(sys.modules, "vllm.envs", fake_envs)
    monkeypatch.setattr(vllm, "envs", fake_envs)
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.linear",
        SimpleNamespace(UnquantizedLinearMethod=_FakeLinearMethod),
    )
    monkeypatch.setitem(
        sys.modules,
        "vllm.model_executor.layers.vocab_parallel_embedding",
        SimpleNamespace(UnquantizedEmbeddingMethod=_FakeEmbedMethod),
    )

    assert q38_lc._install_qwen38_sm100_vllm_linear_dispatch() is True
    method = _FakeLinearMethod()
    x = torch.zeros((4, 2560), dtype=torch.bfloat16)

    fp8_layer = _MockQsaQkvIndexerLinear(tp_size=4, tp_rank=0, device="cpu")
    q38_fp8.convert_linear_to_fp8(fp8_layer, use_ue8m0=True)
    fp8_layer.refresh_fp8_buffers()
    out_fp8 = method.apply(fp8_layer, x, None)
    assert tuple(out_fp8.shape) == (4, 4224) and torch.all(out_fp8 == 7.0)
    assert fp8_calls == [((4, 2560), (4224, 2560))]
    assert bf16_calls == []

    bf16_layer = SimpleNamespace(weight=torch.zeros((4224, 2560), dtype=torch.bfloat16))
    out_bf16 = method.apply(bf16_layer, x, None)
    assert tuple(out_bf16.shape) == (4, 4224) and torch.all(out_bf16 == 2.0)
    assert bf16_calls == [(4224, 2560)]


def test_qwen38_fp8_linear_hooks_and_moe_creation_context_cpu() -> None:
    from invariant_kernel.integrations.vllm.qwen3_8 import fp8 as q38_fp8

    # Verify _maybe_convert_projection converts eligible QSA/GDN layers and keeps in_proj_ba BF16.
    qkv = _MockQsaQkvIndexerLinear(tp_size=4, tp_rank=0, device="cpu")
    oproj = _MockRowParallelLinear(tp_size=4, tp_rank=0, device="cpu")
    gdn_in = _MockMergedColumnLinear(tp_size=4, tp_rank=0, device="cpu")
    gdn_ba = _MockMergedColumnLinear(
        input_size=2560, output_sizes=[48, 48], tp_size=4, tp_rank=0, device="cpu"
    )
    assert q38_fp8._maybe_convert_projection(
        qkv, "model.layers.0.self_attn.qkv_proj", use_ue8m0=True, include_gdn=False
    ) is True
    assert q38_fp8._maybe_convert_projection(
        oproj, "model.layers.0.self_attn.o_proj", use_ue8m0=True, include_gdn=False
    ) is True
    assert q38_fp8._maybe_convert_projection(
        gdn_in, "model.layers.0.linear_attn.in_proj_qkvz", use_ue8m0=True, include_gdn=False
    ) is False
    assert getattr(gdn_in, "_qwen38_fp8_w8a8", False) is False
    assert q38_fp8._maybe_convert_projection(
        gdn_in, "model.layers.0.linear_attn.in_proj_qkvz", use_ue8m0=True, include_gdn=True
    ) is True
    assert q38_fp8._maybe_convert_projection(
        gdn_ba, "model.layers.0.linear_attn.in_proj_ba", use_ue8m0=True, include_gdn=True
    ) is False
    assert gdn_ba.weight.shape == (24, 2560)

    # Verify fp8_routed_experts_creation_context avoids allocating full BF16 weights.
    from vllm.model_executor.layers.fused_moe.unquantized_fused_moe_method import (
        UnquantizedFusedMoEMethod,
    )

    dummy_method = object.__new__(UnquantizedFusedMoEMethod)
    dummy_method.moe = SimpleNamespace(
        is_act_and_mul=True,
        has_bias=False,
        intermediate_size_per_partition_unpadded=640,
        hidden_dim_unpadded=2560,
    )
    re_layer = nn.Module()
    with q38_fp8.fp8_routed_experts_creation_context():
        dummy_method.create_weights(
            layer=re_layer,
            num_experts=128,
            hidden_size=2560,
            intermediate_size_per_partition=640,
            params_dtype=torch.bfloat16,
        )
    assert re_layer.w13_weight.numel() == 0
    assert re_layer.w2_weight.numel() == 0
    assert re_layer._fp8_w13_shape == (128, 1280, 2560)
    assert re_layer._fp8_w2_shape == (128, 2560, 640)


# ===========================================================================
# 2. SM100 GPU Tests (0-ULP QSA packed vs split, CUDA Graph refit, sleep/wake)
# ===========================================================================


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_qsa_packed_qkv_indexer_vs_split_hf_zero_ulp_sm100() -> None:
    require_sm100("SM100 CUDA required")
    from invariant_kernel.integrations.vllm.qwen3_8.fp8 import (
        convert_linear_to_fp8,
        qwen38_sm100_fp8_linear,
    )
    from invariant_kernel.kernels.common.fp8.linear import (
        sm100_fp8_linear_forward_prequant,
    )
    from invariant_kernel.kernels.common.fp8.quant import (
        fp8_quantize_act_1x128,
        fp8_quantize_weight_128x128,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(3801)
    wq_full = (torch.randn((12288, 2560), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
    wk_full = (torch.randn((512, 2560), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
    wv_full = (torch.randn((512, 2560), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
    wi_full = (torch.randn((640, 2560), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)

    # 1) Real Qwen3.8 TP4 QSA geometry: [3072, 256, 256, 640] = [4224, 2560] (KV replicated 2x).
    for tp_rank in (0, 3):
        layer = _MockQsaQkvIndexerLinear(tp_size=4, tp_rank=tp_rank, device=device)
        convert_linear_to_fp8(layer, use_ue8m0=True, device=device)
        layer.weight.weight_loader(layer.weight, wq_full, "q")
        layer.weight.weight_loader(layer.weight, wk_full, "k")
        layer.weight.weight_loader(layer.weight, wv_full, "v")
        layer.weight.weight_loader(layer.weight, wi_full, 3)
        layer.quant_method.process_weights_after_loading(layer)

        kv_rank = tp_rank // 2
        splits = (
            wq_full[tp_rank * 3072 : (tp_rank + 1) * 3072],
            wk_full[kv_rank * 256 : (kv_rank + 1) * 256],
            wv_full[kv_rank * 256 : (kv_rank + 1) * 256],
            wi_full,
        )
        split_fp8 = [
            fp8_quantize_weight_128x128(
                w, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True
            )
            for w in splits
        ]

        for m in (1, 7, 65, 129):
            x = (torch.randn((m, 2560), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
            x_q, x_s = fp8_quantize_act_1x128(x, use_ue8m0=True, pack_ue8m0=True)
            ref = torch.cat(
                [
                    sm100_fp8_linear_forward_prequant(x_q, x_s, w_q, w_s)
                    for w_q, w_s in split_fp8
                ],
                dim=-1,
            )
            packed_prequant = sm100_fp8_linear_forward_prequant(
                x_q, x_s, layer._fp8_weight, layer._fp8_scale
            )
            packed_op = qwen38_sm100_fp8_linear(
                x, layer._fp8_weight, layer._fp8_scale, True
            )
            assert_zero_ulp(
                packed_prequant,
                ref,
                label=f"QSA 4224 prequant tp_rank={tp_rank} M={m}",
            )
            assert_zero_ulp(
                packed_op,
                ref,
                label=f"QSA 4224 custom_op tp_rank={tp_rank} M={m}",
            )

    # 2) Explicit [3072, 128, 128, 640] = [3968, 2560] packed vs split HF 0-ULP check.
    parts_3968 = (
        wq_full[:3072],
        wk_full[:128],
        wv_full[:128],
        wi_full,
    )
    w_packed_3968 = torch.cat(parts_3968, dim=0)
    wp_q, wp_s = fp8_quantize_weight_128x128(
        w_packed_3968, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True
    )
    parts_fp8 = [
        fp8_quantize_weight_128x128(
            w, use_ue8m0=True, round_bf16=True, transform_for_deepgemm=True
        )
        for w in parts_3968
    ]
    for m in (1, 7, 65, 129):
        x = (torch.randn((m, 2560), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
        x_q, x_s = fp8_quantize_act_1x128(x, use_ue8m0=True, pack_ue8m0=True)
        out_packed = sm100_fp8_linear_forward_prequant(x_q, x_s, wp_q, wp_s)
        out_split = torch.cat(
            [
                sm100_fp8_linear_forward_prequant(x_q, x_s, w_q, w_s)
                for w_q, w_s in parts_fp8
            ],
            dim=-1,
        )
        assert_zero_ulp(
            out_packed, out_split, label=f"QSA 3968 packed vs split M={m}"
        )


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_fp8_cudagraph_fixed_ptr_refit_and_sleep_wake_roundtrip_sm100() -> None:
    require_sm100("SM100 CUDA required")
    from invariant_kernel.integrations.vllm.qwen3_8.fp8 import (
        convert_linear_to_fp8,
        convert_qwen38_routed_experts_to_fp8,
        maybe_run_qwen38_sm100_fp8_linear,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(3802)

    # --- A. Linear CUDA Graph capture + RL in-place overwrite at fixed data_ptr() ---
    o_proj = _MockRowParallelLinear(tp_size=4, tp_rank=1, device=device)
    convert_linear_to_fp8(o_proj, use_ue8m0=True, device=device)
    w1 = (torch.randn((2560, 6144), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
    w2 = (torch.randn((2560, 6144), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)

    q_ptr_orig = o_proj._fp8_weight.data_ptr()
    s_ptr_orig = o_proj._fp8_scale.data_ptr()
    scale_stride_orig = o_proj._fp8_scale.stride()
    assert o_proj._fp8_scale.dtype is torch.int32 and scale_stride_orig == (1, 2560)

    o_proj.weight.weight_loader(o_proj.weight, w1)
    o_proj.quant_method.process_weights_after_loading(o_proj)

    x_buf = (torch.randn((17, 1536), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    # Warmup outside capture so DeepGEMM JIT & workspace init finish cleanly.
    ref1 = maybe_run_qwen38_sm100_fp8_linear(o_proj, x_buf, None)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        y_graph = maybe_run_qwen38_sm100_fp8_linear(o_proj, x_buf, None)
    graph.replay()
    torch.cuda.synchronize()
    assert_zero_ulp(
        y_graph, ref1, label="FP8 o_proj CUDA Graph replay before refit"
    )

    # RL update_weights in-place overwrite at identical virtual addresses -> replay same graph.
    o_proj.weight.weight_loader(o_proj.weight, w2)
    o_proj.quant_method.process_weights_after_loading(o_proj)
    assert o_proj._fp8_weight.data_ptr() == q_ptr_orig
    assert o_proj._fp8_scale.data_ptr() == s_ptr_orig

    ref2 = maybe_run_qwen38_sm100_fp8_linear(o_proj, x_buf, None)
    graph.replay()
    torch.cuda.synchronize()
    assert_zero_ulp(
        y_graph, ref2, label="FP8 o_proj CUDA Graph replay after in-place RL refit"
    )
    assert not torch.equal(ref1, ref2)

    # --- B. Sleep/wake _apply CUDA -> CPU -> CUDA round-trip on Linear & RoutedExperts ---
    q_before = o_proj._fp8_weight.clone()
    s_before = o_proj._fp8_scale.clone()
    o_proj.to("cpu")
    assert o_proj._fp8_weight.device.type == "cpu"
    assert o_proj._fp8_scale.device.type == "cpu"
    assert o_proj._fp8_scale.dtype is torch.float32
    assert o_proj._fp8_scale.shape == (20, 12)

    o_proj.to(device)
    assert o_proj._fp8_weight.device.type == "cuda"
    assert o_proj._fp8_scale.device.type == "cuda"
    assert o_proj._fp8_scale.dtype is torch.int32
    assert o_proj._fp8_scale.stride() == scale_stride_orig
    assert torch.equal(o_proj._fp8_weight.view(torch.uint8), q_before.view(torch.uint8))
    assert torch.equal(o_proj._fp8_scale, s_before)
    ref_after_wake = maybe_run_qwen38_sm100_fp8_linear(o_proj, x_buf, None)
    assert_zero_ulp(
        ref_after_wake, ref2, label="FP8 o_proj 0-ULP parity after sleep/wake"
    )

    # RoutedExperts 3D sleep/wake round-trip.
    re_mod = _MockRoutedExperts(local_experts=4, device=device)
    convert_qwen38_routed_experts_to_fp8(
        re_mod, owner=0, local_experts=4, global_experts=4, use_ue8m0=True, device=device
    )
    w13_in = (torch.randn((4, 1280, 2560), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
    w2_in = (torch.randn((4, 2560, 640), generator=gen, dtype=torch.bfloat16) * 0.2).to(device)
    list(re_mod.load_weights([("gate_up_proj", w13_in), ("down_proj", w2_in)]))
    re_mod.quant_method.process_weights_after_loading(re_mod)

    w13_q_ref = re_mod._w13_fp8.clone()
    w13_s_ref = re_mod._w13_scale.clone()
    w13_s_stride = re_mod._w13_scale.stride()
    w2_q_ref = re_mod._w2_fp8.clone()
    w2_s_ref = re_mod._w2_scale.clone()
    w2_s_stride = re_mod._w2_scale.stride()

    re_mod.to("cpu")
    assert re_mod._w13_scale.device.type == "cpu" and re_mod._w13_scale.dtype is torch.float32
    assert re_mod._w2_scale.device.type == "cpu" and re_mod._w2_scale.dtype is torch.float32

    re_mod.to(device)
    assert re_mod._w13_scale.dtype is torch.int32 and re_mod._w13_scale.stride() == w13_s_stride
    assert re_mod._w2_scale.dtype is torch.int32 and re_mod._w2_scale.stride() == w2_s_stride
    assert torch.equal(re_mod._w13_fp8.view(torch.uint8), w13_q_ref.view(torch.uint8))
    assert torch.equal(re_mod._w13_scale, w13_s_ref)
    assert torch.equal(re_mod._w2_fp8.view(torch.uint8), w2_q_ref.view(torch.uint8))
    assert torch.equal(re_mod._w2_scale, w2_s_ref)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_qwen38_fp8_custom_ops_torch_compile_fullgraph_sm100(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    require_sm100("SM100 CUDA required")
    from invariant_kernel.integrations.vllm.qwen3_8.fp8 import (
        convert_linear_to_fp8,
        qwen38_rollout_fp8_moe,
        qwen38_sm100_fp8_linear,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(3803)

    # 1) Compile qwen38_sm100_fp8_linear with Inductor fullgraph=True and verify 0-ULP.
    layer = _MockRowParallelLinear(tp_size=4, tp_rank=0, device=device)
    convert_linear_to_fp8(layer, use_ue8m0=True, device=device)
    w_full = (torch.randn((2560, 6144), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
    layer.weight.weight_loader(layer.weight, w_full)
    layer.quant_method.process_weights_after_loading(layer)

    def _linear_fn(x: torch.Tensor) -> torch.Tensor:
        return qwen38_sm100_fp8_linear(x, layer._fp8_weight, layer._fp8_scale, True) + x.new_zeros(1)

    compiled_lin = torch.compile(_linear_fn, backend="inductor", fullgraph=True)
    x = (torch.randn((19, 1536), generator=gen, dtype=torch.bfloat16) * 0.5).to(device)
    eager_lin = _linear_fn(x)
    comp_lin = compiled_lin(x)
    assert_zero_ulp(
        comp_lin,
        eager_lin,
        label="torch.compile fullgraph qwen38_sm100_fp8_linear",
    )

    # 2) Compile qwen38_rollout_fp8_moe with Inductor fullgraph=True.
    w13_q = torch.zeros((128, 1280, 2560), dtype=torch.float8_e4m3fn, device=device)
    w13_s = torch.empty_strided((128, 1280, 5), (1280 * 5, 1, 1280), dtype=torch.int32, device=device)
    w13_s.fill_(0x7F7F7F7F)
    w2_q = torch.zeros((128, 2560, 640), dtype=torch.float8_e4m3fn, device=device)
    w2_s = torch.empty_strided((128, 2560, 2), (2560 * 2, 1, 2560), dtype=torch.int32, device=device)
    w2_s.fill_(0x7F7F7F7F)
    router = torch.zeros((512, 2560), dtype=torch.bfloat16, device=device)
    gate = torch.zeros((160, 2560), dtype=torch.bfloat16, device=device)
    up = torch.zeros((160, 2560), dtype=torch.bfloat16, device=device)
    down = torch.zeros((2560, 160), dtype=torch.bfloat16, device=device)
    scalar = torch.zeros((1, 2560), dtype=torch.bfloat16, device=device)

    def _moe_fn(h: torch.Tensor) -> torch.Tensor:
        return qwen38_rollout_fp8_moe(
            h, router, w13_q, w13_s, w2_q, w2_s, gate, up, down, scalar, 0, 128, True, None
        )

    compiled_moe = torch.compile(_moe_fn, backend="inductor", fullgraph=True)
    h = (torch.randn((8, 2560), generator=gen, dtype=torch.bfloat16) * 0.25).to(device)
    eager_moe = _moe_fn(h)
    comp_moe = compiled_moe(h)
    assert_zero_ulp(
        comp_moe,
        eager_moe,
        label="torch.compile fullgraph qwen38_rollout_fp8_moe",
    )
