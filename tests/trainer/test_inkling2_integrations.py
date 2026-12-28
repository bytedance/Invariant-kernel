# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU contract & unit tests for Inkling-2 pure-FP8 VeOmni, FSDP2, and SymmP2P integration."""

from __future__ import annotations

import ast
import inspect
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
import torch
import torch.nn as nn
from torch.distributed._composable.fsdp import MixedPrecisionPolicy
from torch.distributed.fsdp import FSDPModule

from invariant_kernel.integrations.transformers.inkling2 import modeling as ink_modeling
from invariant_kernel.integrations.transformers.inkling2.modeling import (
    _inkling2_experts_forward,
    install_inkling2_hf_forward,
    is_inkling2_fp32_param_name,
)
from invariant_kernel.integrations.veomni import _common as veomni_common
from invariant_kernel.integrations.veomni import compat as veomni_compat
from invariant_kernel.integrations.veomni import fp8_all_gather as fp8_ag
from invariant_kernel.integrations.veomni import fsdp2_cpu_offload_opt as offload_opt
from invariant_kernel.integrations.veomni import inkling2 as veomni_inkling2
from invariant_kernel.kernels.common import dist_p2p


@pytest.mark.trainer
@pytest.mark.contract
def test_inkling2_fp32_optimizer_state_preservation_cpu() -> None:
    """Inkling-2 2D AttnRes queries, 3D static sconv, router, embed/lm_head stay FP32; experts/attn BF16."""

    class _FakeInkling2Model(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            # FP32-contract 2D/3D/1D parameters (AttnRes queries, static sconv, router, embed/unembed, norm)
            self.register_parameter(
                "model_attn_res_q", nn.Parameter(torch.randn(3, 64, dtype=torch.float32))
            )
            self._param_map: dict[str, nn.Parameter] = {
                "model.language_model.layers.0.attention_input.query": nn.Parameter(
                    torch.randn(3, 64, dtype=torch.float32)
                ),
                "model.language_model.layers.0.mlp_input.query": nn.Parameter(
                    torch.randn(3, 64, dtype=torch.float32)
                ),
                "model.language_model.final_input.query": nn.Parameter(
                    torch.randn(2, 64, dtype=torch.float32)
                ),
                "model.language_model.layers.0.mlp.gate.weight": nn.Parameter(
                    torch.randn(16, 64, dtype=torch.float32)
                ),
                "model.language_model.layers.0.post_attention_convolution.conv1d.weight": nn.Parameter(
                    torch.randn(64, 1, 4, dtype=torch.float32)
                ),
                "model.language_model.layers.0.post_mlp_convolution.conv1d.weight": nn.Parameter(
                    torch.randn(64, 1, 4, dtype=torch.float32)
                ),
                "model.language_model.layers.0.self_attn.k_proj.sconv.conv1d.weight": nn.Parameter(
                    torch.randn(32, 1, 4, dtype=torch.float32)
                ),
                "model.language_model.embed_tokens.weight": nn.Parameter(
                    torch.randn(64, 64, dtype=torch.float32)
                ),
                "lm_head.weight": nn.Parameter(torch.randn(64, 64, dtype=torch.float32)),
                "model.language_model.layers.0.input_layernorm.weight": nn.Parameter(
                    torch.randn(64, dtype=torch.float32)
                ),
                # BF16-moment eligible 3D experts and 2D attention/linear projections
                "model.language_model.layers.0.mlp.experts.gate_up_proj": nn.Parameter(
                    torch.randn(4, 128, 64, dtype=torch.float32)
                ),
                "model.language_model.layers.0.mlp.experts.down_proj": nn.Parameter(
                    torch.randn(4, 64, 64, dtype=torch.float32)
                ),
                "model.language_model.layers.0.self_attn.q_proj.weight": nn.Parameter(
                    torch.randn(64, 64, dtype=torch.float32)
                ),
                "model.language_model.layers.0.self_attn.o_proj.gate_proj.weight": nn.Parameter(
                    torch.randn(64, 64, dtype=torch.float32)
                ),
                "model.language_model.layers.0.self_attn.o_proj.linear.weight": nn.Parameter(
                    torch.randn(64, 64, dtype=torch.float32)
                ),
            }

        def named_parameters(self, prefix: str = "", recurse: bool = True, remove_duplicate: bool = True):
            del prefix, recurse, remove_duplicate
            yield from self._param_map.items()

    model = _FakeInkling2Model()
    expected_fp32_names = {
        "model.language_model.layers.0.attention_input.query",
        "model.language_model.layers.0.mlp_input.query",
        "model.language_model.final_input.query",
        "model.language_model.layers.0.mlp.gate.weight",
        "model.language_model.layers.0.post_attention_convolution.conv1d.weight",
        "model.language_model.layers.0.post_mlp_convolution.conv1d.weight",
        "model.language_model.layers.0.self_attn.k_proj.sconv.conv1d.weight",
        "model.language_model.embed_tokens.weight",
        "lm_head.weight",
        "model.language_model.layers.0.input_layernorm.weight",
    }
    expected_bf16_names = {
        "model.language_model.layers.0.mlp.experts.gate_up_proj",
        "model.language_model.layers.0.mlp.experts.down_proj",
        "model.language_model.layers.0.self_attn.q_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.gate_proj.weight",
        "model.language_model.layers.0.self_attn.o_proj.linear.weight",
    }

    # Both default predicate and explicit is_inkling2_fp32_param_name must match identically.
    ids_default = fp8_ag._collect_fp32_optimizer_state_param_ids(model)
    ids_explicit = fp8_ag._collect_fp32_optimizer_state_param_ids(
        model, is_fp32_param_name_fn=is_inkling2_fp32_param_name
    )
    assert ids_default == ids_explicit

    for name in expected_fp32_names:
        assert id(model._param_map[name]) in ids_default, f"Missing FP32 optimizer state for {name}"
    for name in expected_bf16_names:
        assert id(model._param_map[name]) not in ids_default, f"Unexpected FP32 state for {name}"

    # Verify optimizer state dtypes realized after configure_cpu_offload_adamw + hook_optimizer_fp8_cache_invalidation.
    params = list(model._param_map.values())
    opt = torch.optim.AdamW(params, lr=1e-3)
    offload_opt.configure_cpu_offload_adamw(opt, forward_pipelined_step=False)
    fp8_ag.hook_optimizer_fp8_cache_invalidation(
        opt,
        model,
        bf16_optimizer_states=True,
        is_fp32_param_name_fn=is_inkling2_fp32_param_name,
    )
    for p in params:
        p.grad = torch.randn_like(p)
    opt.step()

    for name, p in model._param_map.items():
        st = opt.state[p]
        want_dtype = torch.float32 if name in expected_fp32_names else torch.bfloat16
        assert st["exp_avg"].dtype is want_dtype, f"{name} exp_avg got {st['exp_avg'].dtype}"
        assert st["exp_avg_sq"].dtype is want_dtype, f"{name} exp_avg_sq got {st['exp_avg_sq'].dtype}"

    # Anti-regression: stacked wrapper (configure_cpu_offload_adamw + hook_optimizer_fp8_cache_invalidation)
    # on a flat AdamW with forward_pipelined_step=True must unwrap _original_step without RecursionError.
    p_flat = nn.Parameter(torch.randn(16, 16, dtype=torch.float32))
    opt_flat = torch.optim.AdamW([p_flat], lr=1e-3)
    offload_opt.configure_cpu_offload_adamw(opt_flat, forward_pipelined_step=True)
    fp8_ag.hook_optimizer_fp8_cache_invalidation(opt_flat, nn.Module(), bf16_optimizer_states=False)
    p_flat.grad = torch.randn_like(p_flat)
    opt_flat.step()
    assert p_flat in opt_flat.state


@pytest.mark.trainer
@pytest.mark.contract
def test_inkling2_vlm_language_model_layers_prefetch_and_fp32_rs_contract_cpu() -> None:
    """configure_glm5_fsdp2_comm_overlap discovers model.model.language_model.layers and keeps FP32 RS."""

    class _FakeGroup:
        def __init__(self, mp: MixedPrecisionPolicy) -> None:
            self.mp_policy = mp
            self._reset_sharded_params = False
            self.fsdp_params: list[Any] = []
            self.reduce_scatter_comm_ctx = SimpleNamespace(
                reduce_scatter_max_input_buffers=1,
            )

    class _FakeState:
        def __init__(self, groups: list[_FakeGroup]) -> None:
            self._fsdp_param_groups = groups
            self._states_to_forward_prefetch: list[Any] = [object()]

    class _FakeLayer(nn.Module, FSDPModule):
        def __new__(cls, *_args: Any, **_kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self) -> None:
            super().__init__()
            self.fp32_grp = _FakeGroup(MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32))
            self.bf16_grp = _FakeGroup(
                MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
            )
            self._state = _FakeState([self.fp32_grp, self.bf16_grp])
            self.prefetched: list[Any] = []

        def _get_fsdp_state(self) -> Any:
            return self._state

        def set_modules_to_forward_prefetch(self, modules: list[Any]) -> None:
            self.prefetched = list(modules)

    class _FakeTextBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_FakeLayer() for _ in range(4)])

    class _FakeVlmInner(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _FakeTextBackbone()

    class _FakeInkling2Vlm(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _FakeVlmInner()

    vlm = _FakeInkling2Vlm()
    summary = fp8_ag.configure_glm5_fsdp2_comm_overlap(vlm, forward_prefetch_blocks=2)

    assert summary["fsdp_modules"] == 4
    assert summary["bf16_rs_groups"] == 4
    assert summary["bf16_rs_fp32_groups"] == 0
    assert summary["forward_prefetch_blocks_configured"] == 3

    layers = list(vlm.model.language_model.layers)
    assert layers[0].prefetched == [layers[1], layers[2]]
    assert layers[1].prefetched == [layers[2], layers[3]]
    assert layers[2].prefetched == [layers[3]]
    assert layers[3].prefetched == []
    for layer in layers:
        assert layer.fp32_grp.mp_policy.reduce_dtype is torch.float32
        assert layer.bf16_grp.mp_policy.reduce_dtype is torch.bfloat16


@pytest.mark.trainer
@pytest.mark.contract
def test_inkling2_fp8_all_gather_ep_fsdp_geometry_and_experts_discovery_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Validate Inkling-2 ep_fsdp=1 (Tier-B) and ep_fsdp=4 (48L) shard geometry, 64-GPU guard, and Inkling2Experts."""
    fake_dev = torch.device("cuda", 0)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(fp8_ag, "is_sm100", lambda _d=None: True)

    # Tier-B 6L: FSDP=8, EP=8 -> ep_fsdp=1 (local [48, 4608, 4608] and [48, 4608, 2304])
    for name, orig_shape, local_shape, shard_dim, ws in (
        ("experts.gate_up_proj", (48, 4608, 4608), (48, 4608, 4608), 1, 1),
        ("experts.down_proj", (48, 4608, 2304), (48, 4608, 2304), 1, 1),
        # Production 48L: FSDP=32, EP=8 -> ep_fsdp=4, Shard(1) (local N_shard=1152=9*128)
        ("experts.gate_up_proj", (48, 4608, 4608), (48, 1152, 4608), 1, 4),
        ("experts.down_proj", (48, 4608, 2304), (48, 1152, 2304), 1, 4),
        # 64-GPU Shard(0) alternative: ep_fsdp=8, Shard(0) (local E=6, N_shard=4608)
        ("experts.gate_up_proj", (48, 4608, 4608), (6, 4608, 4608), 0, 8),
    ):
        local = torch.empty(local_shape, dtype=torch.float32, device="meta")
        ok, reason = fp8_ag._validate_fp8_shard_geometry(
            name=name,
            local=local,
            orig_shape=orig_shape,
            shard_dim=shard_dim,
            world_size=ws,
            target_device=fake_dev,
            is_expert=True,
        )
        assert ok, f"Expected valid geometry for {name} ws={ws} dim={shard_dim}: {reason}"

    # 64-GPU default Shard(1): N_shard = 4608 / 8 = 576 (576 % 128 == 64) -> MUST fail cleanly.
    bad_local = torch.empty((48, 576, 4608), dtype=torch.float32, device="meta")
    ok_bad, reason_bad = fp8_ag._validate_fp8_shard_geometry(
        name="experts.gate_up_proj",
        local=bad_local,
        orig_shape=(48, 4608, 4608),
        shard_dim=1,
        world_size=8,
        target_device=fake_dev,
        is_expert=True,
    )
    assert not ok_bad and "128x128" in reason_bad

    # Verify Inkling2Experts discovery + world_size==1 vs world_size==4 registration & pre_from_local.
    orig_empty = torch.empty

    def _cpu_safe_empty(*args: Any, **kwargs: Any) -> torch.Tensor:
        if kwargs.get("pin_memory", False):
            kwargs = dict(kwargs)
            kwargs["pin_memory"] = False
        return orig_empty(*args, **kwargs)

    monkeypatch.setattr(torch, "empty", _cpu_safe_empty)
    monkeypatch.setattr(
        torch.cuda,
        "get_device_properties",
        lambda _d=None: SimpleNamespace(total_memory=178 * (1024**3)),
    )
    monkeypatch.setattr(fp8_ag, "_DEFAULT_OFFLOAD_GPU_FP8_CACHE_MAX_BYTES", 1024)

    class _FakeMesh:
        def __init__(self, ws: int) -> None:
            self._ws = ws

        def size(self) -> int:
            return self._ws

    class _FakeFsdpParam:
        def __init__(self, param: nn.Parameter, ws: int, shard_dim: int) -> None:
            self.sharded_param = param
            self._sharded_local_tensor = param.data
            orig = list(param.shape)
            orig[shard_dim] *= ws
            self._orig_size = torch.Size(orig)
            self.fsdp_placement = SimpleNamespace(dim=shard_dim)
            self.shard_mesh_from_root = _FakeMesh(ws)
            self.post_forward_mesh_info = None
            self.mesh_info = object()
            self.mp_policy = MixedPrecisionPolicy(
                param_dtype=torch.bfloat16, reduce_dtype=torch.bfloat16
            )
            self.offload_to_cpu = True
            self.device = fake_dev

        def reset_sharded_param(self) -> None:
            return None

        def _init_extensions(self) -> None:
            return None

    class Inkling2Experts(nn.Module, FSDPModule):
        def __new__(cls, *_args: Any, **_kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self, ws: int) -> None:
            super().__init__()
            self._inkling2_fp8_w8a8 = True
            self.gate_up_proj = nn.Parameter(torch.randn((2, 256, 256), dtype=torch.float32))
            self.down_proj = nn.Parameter(torch.randn((2, 128, 256), dtype=torch.float32))
            grp = SimpleNamespace(
                _reset_sharded_params=False,
                fsdp_params=[
                    _FakeFsdpParam(self.gate_up_proj, ws=ws, shard_dim=1),
                    _FakeFsdpParam(self.down_proj, ws=ws, shard_dim=1),
                ],
            )
            self._state = SimpleNamespace(_fsdp_param_groups=[grp])

        def _get_fsdp_state(self) -> Any:
            return self._state

    for ws in (1, 4):
        wrapper = nn.Module()
        wrapper.moe_block = Inkling2Experts(ws=ws)
        assert fp8_ag._is_glm5_fp8_expert_module("moe_block", wrapper.moe_block)
        reg_count = fp8_ag.register_glm5_fp8_all_gather(
            wrapper,
            gpu_fp8_cache=True,
            gpu_l2_cache=False,
            is_fp32_param_name_fn=is_inkling2_fp32_param_name,
        )
        assert reg_count == 2
        assert getattr(wrapper, "_fp8_all_gather_enabled", False) is True
        assert getattr(wrapper, "_glm5_fp8_all_gather_enabled", False) is True
        stats = fp8_ag.glm5_fp8_cache_stats(wrapper)
        assert stats["cpu_cache_enabled_params"] == 2
        assert stats["gpu_l2_cache_enabled_params"] == 0
        assert stats["valid_cpu_cached_params"] == 2

        hook = wrapper.moe_block.gate_up_proj._glm5_fp8_ag_hook
        # Verify world_size==1 packs 1-tuple for PyTorch wait_for_unshard while ws==4 coalesces (q_u8, tw).
        fake_q = torch.empty((2, 256, 256), dtype=torch.uint8)
        fake_tw = torch.empty((2, 2, 1), dtype=torch.int32)
        monkeypatch.setattr(hook, "_get_or_quantize_local", lambda _l, target_device=None: (fake_q, fake_tw))
        ag_in, ag_meta = hook.pre_from_local(
            wrapper.moe_block.gate_up_proj.data,
            _FakeMesh(ws),
            torch.Size((2, 256 * ws, 256)),
            (256 * 256 * ws, 256, 1),
            wrapper.moe_block,
            None,
            target_device=torch.device("cpu"),
        )
        if ws == 1:
            assert len(ag_in) == 1 and ag_in[0] is fake_q
            assert ag_meta[1] is fake_tw
        else:
            assert len(ag_in) == 2 and ag_in[0] is fake_q and ag_in[1] is fake_tw
            assert ag_meta == ()


@pytest.mark.trainer
@pytest.mark.contract
def test_inkling2_compat_gpu_only_cache_release_and_common_spec_hooks_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify compat.py releases GPU FP8 cache (gpu_only=True) and _INKLING2_FP8_SPEC wires hooks."""
    calls: list[tuple[Any, bool]] = []
    monkeypatch.setattr(
        fp8_ag,
        "release_glm5_fp8_weight_cache",
        lambda mod, *, gpu_only=False: calls.append((mod, bool(gpu_only))) or 2,
    )
    monkeypatch.setattr(veomni_compat, "_reclaim_training_caches", lambda: {})
    monkeypatch.setattr(veomni_compat, "drain_async_cpu_grad_acc", lambda: None)
    monkeypatch.setattr(veomni_compat, "drain_forward_pipelined_cpu_adamw", lambda: None)

    fake_mod = nn.Module()
    fake_mod._fp8_all_gather_enabled = True
    veomni_compat._reclaim_veomni_actor_hbm(fake_mod)
    assert calls == [(fake_mod, True)]

    # Verify _INKLING2_FP8_SPEC wires post_parallelize_fn, post_optimizer_fn, extra_audit_fn.
    spec = veomni_inkling2._INKLING2_FP8_SPEC
    assert spec.post_parallelize_fn is veomni_inkling2._inkling2_fp8_post_parallelize
    assert spec.post_optimizer_fn is veomni_inkling2._inkling2_fp8_post_optimizer
    assert spec.extra_audit_fn is veomni_inkling2._inkling2_fp8_extra_audit
    assert "post_optimizer_fn" in veomni_common.VeOmniModelSpec.__dataclass_fields__

    # Verify _inkling2_fp8_post_optimizer forwards bf16_optimizer_states=True + is_inkling2_fp32_param_name.
    opt_calls: list[dict[str, Any]] = []
    monkeypatch.setattr(
        fp8_ag,
        "hook_optimizer_fp8_cache_invalidation",
        lambda opt, mod, **kw: opt_calls.append({"opt": opt, "mod": mod, **kw}) or True,
    )
    monkeypatch.setattr(
        offload_opt,
        "summarize_cpu_offload_adamw_state_config",
        lambda _opt: {"state_dtype": "bfloat16_mixed_fp32_small", "bf16_state_elems_pct": 99.7},
    )
    dummy_opt = object()
    veomni_inkling2._inkling2_fp8_post_optimizer(dummy_opt, fake_mod, None)
    assert opt_calls == [
        {
            "opt": dummy_opt,
            "mod": fake_mod,
            "bf16_optimizer_states": True,
            "is_fp32_param_name_fn": is_inkling2_fp32_param_name,
        }
    ]
    audit = veomni_inkling2._inkling2_fp8_extra_audit(None, fake_mod)
    assert audit["fp8_w8a8"] is True
    assert audit["fp8_backward"] is True
    assert audit["cpu_adamw_state_dtype"] == "bfloat16_mixed_fp32_small"

    # Verify _common.py drains async CPU grad acc and forward-pipelined CPU AdamW before refit export.
    common_src = Path(inspect.getsourcefile(veomni_common) or "").read_text(encoding="utf-8")
    assert "drain_async_cpu_grad_acc()" in common_src
    assert "drain_forward_pipelined_cpu_adamw()" in common_src


@pytest.mark.trainer
@pytest.mark.contract
def test_inkling2_modeling_fp8_backward_wiring_and_carrier_passthrough_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_inkling2_experts_forward forwards fp8_backward and passes Glm5Fp8Weight carriers without BF16 cast."""
    # Reject invalid fp8_w8a8=False, fp8_backward=True combination.
    with pytest.raises(ValueError, match="fp8_backward=True requires fp8_w8a8=True"):
        install_inkling2_hf_forward(nn.Module(), fp8_w8a8=False, fp8_backward=True)

    # Build a synthetic Glm5Fp8Weight carrier (CPU-only wrapper) and verify it arrives intact at inkling2_moe_autograd.
    w13_q = torch.empty((2, 128, 128), dtype=torch.float8_e4m3fn)
    w13_s = torch.ones((2, 128, 1), dtype=torch.int32)
    w2_q = torch.empty((2, 128, 128), dtype=torch.float8_e4m3fn)
    w2_s = torch.ones((2, 128, 1), dtype=torch.int32)
    w13_carrier = fp8_ag.Glm5Fp8Weight(w13_q, w13_s)
    w2_carrier = fp8_ag.Glm5Fp8Weight(w2_q, w2_s)
    assert w13_carrier.to_local() is w13_carrier

    captured: list[dict[str, Any]] = []

    def _fake_moe_autograd(x, w13, w2, weights, topk_ids, **kwargs):
        captured.append({"w13": w13, "w2": w2, **kwargs})
        return x

    monkeypatch.setattr(ink_modeling, "inkling2_moe_autograd", _fake_moe_autograd)

    experts = SimpleNamespace(
        num_experts=2,
        gate_up_proj=w13_carrier,
        down_proj=w2_carrier,
        _inkling2_fp8_w8a8=True,
        _inkling2_fp8_use_ue8m0=True,
        _inkling2_ep_tree_leaves=0,
        _inkling2_ep_state_fn=lambda: (1, 0, None),
        act_fn=None,
    )
    x = torch.randn(4, 128, dtype=torch.bfloat16)
    topk_ids = torch.zeros(4, 2, dtype=torch.int32)
    topk_w = torch.full((4, 2), 0.5, dtype=torch.float32)

    _inkling2_experts_forward(experts, x, topk_ids, topk_w)
    assert len(captured) == 1
    assert captured[0]["w13"] is w13_carrier
    assert captured[0]["w2"] is w2_carrier
    assert captured[0]["fp8_w8a8"] is True
    assert captured[0]["fp8_backward"] is True

    # Explicit _inkling2_fp8_backward=False disables FP8 backward cleanly.
    experts._inkling2_fp8_backward = False
    _inkling2_experts_forward(experts, x, topk_ids, topk_w)
    assert captured[1]["fp8_w8a8"] is True
    assert captured[1]["fp8_backward"] is False


@pytest.mark.trainer
@pytest.mark.contract
def test_dist_p2p_hybrid_nccl_backend_and_posix_vmm_handle_cpu() -> None:
    """dist_p2p accepts VeRL hybrid 'cpu:gloo,cuda:nccl' backend and exposes _PosixVmmSymmHandle."""
    assert hasattr(dist_p2p, "_PosixVmmSymmHandle")
    assert dist_p2p._is_cuda_nccl_backend("nccl") is True
    assert dist_p2p._is_cuda_nccl_backend("cuda:nccl") is True
    assert dist_p2p._is_cuda_nccl_backend("cpu:gloo,cuda:nccl") is True
    assert dist_p2p._is_cuda_nccl_backend("gloo") is False
    assert dist_p2p._is_cuda_nccl_backend("cpu:gloo") is False


@pytest.mark.trainer
@pytest.mark.contract
def test_bench_veomni_train_standalone_inkling2_fp8_wiring_contract() -> None:
    """Standalone SFT benchmark wires FP8 AllGather (gpu_l2_cache=True) + BF16 CPU AdamW for Inkling-2."""
    from tools import bench_veomni_train_standalone as bench

    repo_root = Path(inspect.getsourcefile(fp8_ag) or "").resolve().parents[4]
    bench_src = (repo_root / "tools" / "bench_veomni_train_standalone.py").read_text(encoding="utf-8")
    assert {"glm5", "inkling2", "deepseek_v41"}.issubset(set(bench._FP8_ALL_GATHER_PROFILES))
    assert 'model_profile in _FP8_ALL_GATHER_PROFILES and arm == "invariant_veomni_fp8"' in bench_src
    assert 'cfg["model_profile"] in _FP8_ALL_GATHER_PROFILES' in bench_src
    assert "backward_overlapped_cpu_adamw_step" in bench_src

    bench_tree = ast.parse(bench_src)
    reg_calls = [
        node
        for node in ast.walk(bench_tree)
        if isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "register_glm5_fp8_all_gather"
    ]
    assert len(reg_calls) == 1
    kw_map = {kw.arg: kw.value for kw in reg_calls[0].keywords if kw.arg is not None}
    assert isinstance(kw_map.get("gpu_l2_cache"), ast.Constant) and kw_map["gpu_l2_cache"].value is True


@pytest.mark.trainer
@pytest.mark.contract
def test_inkling2_per_layer_fp32_coalescing_and_prefetch_pruning_cpu() -> None:
    """Per-layer FP32 coalescing collapses 5-7 child FP32 groups/layer -> 1, prunes prefetch, & leaves 1-group GLM-5 intact."""
    shared_pg = object()

    class _FakeMeshInfo:
        def __init__(self) -> None:
            self.shard_process_group = shared_pg
            self.replicate_process_group = None
            self.shard_mesh_size = 32

    class _FakeOffload:
        pin_memory = True

    class _FakeFSDPParam:
        def __init__(self, shape: tuple[int, ...], mp: MixedPrecisionPolicy) -> None:
            self._orig_size = torch.Size(shape)
            self.sharded_param = nn.Parameter(torch.empty((1, shape[-1]), dtype=torch.float32))
            self.mp_policy = mp
            self.post_forward_mesh_info: Any = object()

        def init_dtype_attrs(self, mp: MixedPrecisionPolicy) -> None:
            self.mp_policy = mp

    class _FakeGroup:
        def __init__(
            self,
            mp: MixedPrecisionPolicy,
            shapes: list[tuple[int, ...]],
            owner: nn.Module,
        ) -> None:
            self.mp_policy = mp
            self._reset_sharded_params = False
            self.modules = (owner,)
            self.mesh_info = _FakeMeshInfo()
            self.offload_policy = _FakeOffload()
            self.device = torch.device("cpu")
            self.gradient_divide_factor = None
            self.reduce_grads = True
            self.reshard_after_backward = True
            self.reduce_scatter_unused_params = False
            self.force_sum_reduction_for_comms = False
            self.post_forward_mesh_info: Any = None
            self.fsdp_params = [_FakeFSDPParam(s, mp) for s in shapes]

    class _FakeState:
        def __init__(self, owner: nn.Module, groups: list[_FakeGroup]) -> None:
            self._is_root = None
            self._modules = (owner,)
            self._fsdp_param_groups = groups
            self._states_to_forward_prefetch: list[Any] = []
            self._states_to_backward_prefetch: list[Any] = []

    class _FakeFsdpMod(nn.Module, FSDPModule):
        def __new__(cls, *_args: Any, **_kwargs: Any) -> Any:
            return object.__new__(cls)

        def __init__(self, mp: MixedPrecisionPolicy, shapes: list[tuple[int, ...]]) -> None:
            super().__init__()
            self._state = _FakeState(self, [_FakeGroup(mp, shapes, self)])

        def _get_fsdp_state(self) -> Any:
            return self._state

        def set_modules_to_forward_prefetch(self, modules: list[Any]) -> None:
            self._state._states_to_forward_prefetch = [m._get_fsdp_state() for m in modules]

    mp_bf16 = MixedPrecisionPolicy(param_dtype=torch.bfloat16, reduce_dtype=torch.float32)
    mp_fp32 = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32)

    # 1. Inkling-2-like 4-layer VLM: 3 local layers (7 FP32 child groups each) + 1 global layer (5 FP32 child groups) = 26 -> 4!
    layers = nn.ModuleList()
    experts_per_layer: list[_FakeFsdpMod] = []
    for layer_idx in range(4):
        layer = _FakeFsdpMod(mp_bf16, [(4608, 4608)])
        exp = _FakeFsdpMod(mp_bf16, [(12, 4608, 4608)])
        layer.experts = exp
        experts_per_layer.append(exp)
        n_fp32 = 7 if layer_idx < 3 else 5
        fp32_subs: list[_FakeFsdpMod] = []
        for s_idx in range(n_fp32):
            sub = _FakeFsdpMod(mp_fp32, [(3, 4608) if s_idx == 0 else (384, 4608)])
            setattr(layer, f"fp32_sub_{s_idx}", sub)
            fp32_subs.append(sub)
        layer._fsdp_modules = [exp, *fp32_subs, layer]
        layers.append(layer)

    # Simulate VeOmni's flat layer_pairs_list cross-tower leak: language_model.layers[-1] <-> vision_tower.layers[0]!
    vit_layer0 = _FakeFsdpMod(mp_bf16, [(1280, 1280)])

    # Wire VeOmni-style 1-block forward & backward prefetch including all child FP32 states + cross-tower leak.
    for cur_l, next_l in zip(layers[:-1], layers[1:]):
        cur_l._get_fsdp_state()._states_to_forward_prefetch = [
            m._get_fsdp_state() for m in reversed(next_l._fsdp_modules)
        ]
        next_l._get_fsdp_state()._states_to_backward_prefetch = [
            m._get_fsdp_state() for m in reversed(cur_l._fsdp_modules)
        ]
    layers[-1]._get_fsdp_state()._states_to_forward_prefetch = [vit_layer0._get_fsdp_state()]
    vit_layer0._get_fsdp_state()._states_to_backward_prefetch = [
        m._get_fsdp_state() for m in reversed(layers[-1]._fsdp_modules)
    ]

    vlm = _FakeFsdpMod(mp_bf16, [(200058, 4608)])
    vlm.model = nn.Module()
    vlm.model.language_model = nn.Module()
    vlm.model.language_model.layers = layers
    vlm.model.vision_tower = nn.Module()
    vlm.model.vision_tower.layers = nn.ModuleList([vit_layer0])

    summary = fp8_ag.configure_glm5_fsdp2_comm_overlap(vlm)
    assert summary["fp32_groups_coalesced_from"] == 26
    assert summary["fp32_groups_coalesced_to"] == 4
    assert summary["fp32_params_coalesced"] == 26
    assert summary["fp32_prefetch_pruned"] > 0
    assert summary["bf16_rs_fp32_groups"] == 0
    assert summary["forward_prefetch_blocks_configured"] == 3

    for layer_idx, layer in enumerate(layers):
        groups = layer._get_fsdp_state()._fsdp_param_groups
        assert len(groups) == 2
        bf16_g, fp32_g = groups
        assert bf16_g.mp_policy.reduce_dtype == torch.bfloat16
        assert fp32_g.mp_policy.param_dtype is None
        assert fp32_g.mp_policy.reduce_dtype == torch.float32
        assert fp32_g.modules == (layer,)
        assert fp32_g.post_forward_mesh_info is None
        assert len(fp32_g.fsdp_params) == (7 if layer_idx < 3 else 5)
        assert all(fp.post_forward_mesh_info is None for fp in fp32_g.fsdp_params)
        # Emptied FP32 child submodules pruned from _fsdp_modules -> only [experts, layer] remain.
        assert layer._fsdp_modules == [experts_per_layer[layer_idx], layer]

    for idx in range(3):
        fwd_pref = layers[idx]._get_fsdp_state()._states_to_forward_prefetch
        assert fwd_pref == [layers[idx + 1]._get_fsdp_state(), experts_per_layer[idx + 1]._get_fsdp_state()]
        bwd_pref = layers[idx + 1]._get_fsdp_state()._states_to_backward_prefetch
        assert bwd_pref == [layers[idx]._get_fsdp_state(), experts_per_layer[idx]._get_fsdp_state()]
    # Last decoder layer must NOT prefetch frozen vision_tower.layers[0], and vice versa!
    assert layers[-1]._get_fsdp_state()._states_to_forward_prefetch == []
    assert vit_layer0._get_fsdp_state()._states_to_backward_prefetch == []

    # 2. GLM-5-style 1 FP32 child group per layer (mlp.gate only) must remain untouched (0 -> 0).
    glm_layers = nn.ModuleList()
    for _ in range(3):
        gl = _FakeFsdpMod(mp_bf16, [(256, 256)])
        gl.gate = _FakeFsdpMod(mp_fp32, [(8, 256)])
        glm_layers.append(gl)
    glm_root = _FakeFsdpMod(mp_bf16, [(256, 256)])
    glm_root.model = nn.Module()
    glm_root.model.layers = glm_layers
    glm_summary = fp8_ag.configure_glm5_fsdp2_comm_overlap(glm_root)
    assert glm_summary["fp32_groups_coalesced_from"] == 0
    assert glm_summary["fp32_groups_coalesced_to"] == 0
    assert glm_summary["fp32_prefetch_pruned"] == 0


@pytest.mark.trainer
@pytest.mark.contract
def test_inkling2_verl_multimodal_inputs_skip_special_tokens_recovery_cpu() -> None:
    """Patched build_multimodal_processor_inputs recovers Inkling2Processor after skip_special_tokens=True."""
    from PIL import Image
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel
    from tokenizers.pre_tokenizers import Whitespace
    from transformers import PreTrainedTokenizerFast
    from transformers.models.inkling2.image_processing_inkling2 import Inkling2ImageProcessor
    from transformers.models.inkling2.processing_inkling2 import Inkling2Processor
    import verl.experimental.agent_loop.agent_loop as verl_agent_loop
    import verl.utils.tokenizer.tokenizer as verl_tok_mod

    veomni_inkling2._patch_verl_inkling2_multimodal_inputs()
    assert getattr(verl_tok_mod.build_multimodal_processor_inputs, "_inkling2_mm_inputs_patched", False)
    assert verl_agent_loop.build_multimodal_processor_inputs is verl_tok_mod.build_multimodal_processor_inputs

    # Build a hermetic Inkling2Processor with a minimal fast tokenizer.
    vocab = {"<|endoftext|>": 0, "<|unused_200054|>": 1, "find": 2, "x": 3}
    raw_tok = Tokenizer(WordLevel(vocab=vocab, unk_token="<|endoftext|>"))
    raw_tok.pre_tokenizer = Whitespace()
    tok = PreTrainedTokenizerFast(
        tokenizer_object=raw_tok,
        pad_token="<|endoftext|>",
        eos_token="<|endoftext|>",
        additional_special_tokens=["<|unused_200054|>"],
    )
    proc = Inkling2Processor(image_processor=Inkling2ImageProcessor(), tokenizer=tok)

    img1 = Image.new("RGB", (64, 64), color=(128, 64, 32))
    img2 = Image.new("RGB", (96, 64), color=(32, 128, 64))

    # 1. Exact AgentLoopWorker._compute_multi_modal_inputs case: skip_special_tokens=True stripped <|unused_200054|>.
    stripped_text = "Find the area of triangle ABC."
    assert proc.image_token not in stripped_text
    out1 = verl_agent_loop.build_multimodal_processor_inputs(
        proc,
        text=[stripped_text],
        images=[img1],
    )
    assert "pixel_values" in out1 and "image_grid_thw" in out1
    assert tuple(out1["image_grid_thw"].shape) == (1, 3)

    # 2. Multi-image stripped prompt injects exact len(images) placeholders cleanly.
    out2 = verl_agent_loop.build_multimodal_processor_inputs(
        proc,
        text=[stripped_text],
        images=[img1, img2],
    )
    assert "pixel_values" in out2 and "image_grid_thw" in out2
    assert tuple(out2["image_grid_thw"].shape) == (2, 3)

    # 3. Already-tagged prompt passes through untouched (preserving exact text / input_ids).
    tagged = f"Question: {proc.image_token} solve for x"
    out_tagged = verl_agent_loop.build_multimodal_processor_inputs(
        proc,
        text=[tagged],
        images=[img1],
    )
    assert "pixel_values" in out_tagged and "input_ids" in out_tagged
    assert int((out_tagged["input_ids"] == proc.image_token_id).sum().item()) > 0

    # 4. Processor without special image_token attribute is completely untouched.
    seen_calls: list[dict[str, Any]] = []

    class _OtherProcessor:
        image_token = None

        def __call__(self, **kwargs: Any) -> dict[str, Any]:
            seen_calls.append(kwargs)
            return kwargs

    verl_agent_loop.build_multimodal_processor_inputs(
        _OtherProcessor(),
        text=[stripped_text],
        images=[img1],
    )
    assert seen_calls[-1]["text"] == [stripped_text]


