# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU unit and contract tests for HBM-derived partial-layer async activation offload."""

from __future__ import annotations

from types import SimpleNamespace
from unittest import mock

import pytest
import torch
import torch.nn as nn

from invariant_kernel.integrations.veomni import fsdp2_cpu_offload_opt as opt_mod
from invariant_kernel.integrations.veomni.activation_offload import (
    _DEFAULT_B200_HBM_BYTES,
    _DEFAULT_MULTIMODAL_VISION_HBM_RESERVE_BYTES,
    CapacityReusingPinnedBufferPool,
    PartialActivationOffloadPlan,
    apply_partial_async_activation_offload,
    compute_partial_activation_offload_plan,
    compute_pow2_optimal_slab_chunks,
    estimate_available_ckpt_hbm_budget_bytes,
    extract_layer_boundary_geometry,
    next_pow2_bytes,
    query_rank_invariant_hbm_bytes,
    resolve_decoder_layer_container,
)
from invariant_kernel.kernels.common.degradation import (
    reset_degradations,
    snapshot_degradations,
)
import tools.bench_veomni_train_standalone as bench

_GIB = 1024**3
_B200_HBM_BYTES = int(178.35 * _GIB)


class _ToyLayer(nn.Module):
    def __init__(self, hidden: int, *, return_tuple: bool = False) -> None:
        super().__init__()
        self.proj = nn.Linear(hidden, hidden, bias=False)
        self.return_tuple = return_tuple

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        out = hidden_states + torch.tanh(self.proj(hidden_states)) * 0.1
        if self.return_tuple:
            return out, out.detach().mean()
        return out


class _ToyLM(nn.Module):
    def __init__(
        self,
        num_layers: int,
        hidden: int,
        *,
        hc_mult: int = 1,
        nested_language_model: bool = False,
        return_tuple: bool = False,
    ) -> None:
        super().__init__()
        layers = nn.ModuleList(
            [_ToyLayer(hidden, return_tuple=return_tuple) for _ in range(num_layers)]
        )
        inner = nn.Module()
        if nested_language_model:
            lm = nn.Module()
            lm.layers = layers
            inner.language_model = lm
        else:
            inner.layers = layers
        self.model = inner
        self.config = SimpleNamespace(
            text_config=SimpleNamespace(
                num_hidden_layers=num_layers,
                hidden_size=hidden,
                hc_mult=hc_mult,
                num_experts_per_tok=6,
            )
        )

    def _layers(self) -> nn.ModuleList:
        _, layers = resolve_decoder_layer_container(self)
        return layers

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = x
        for layer in self._layers():
            out = layer(h)
            h = out[0] if isinstance(out, tuple) else out
        return h


class TestPartialActivationOffloadPlanMath:
    def test_deepseek_v41_40l_b200_auto_hbm_scaling(self) -> None:
        dsv41_cfg = {
            "text_config": {
                "num_hidden_layers": 40,
                "hidden_size": 5120,
                "hc_mult": 4,
                "num_experts_per_tok": 6,
            }
        }
        # 32K: 40L * 1.25 GiB = 50.0 GiB fits cleanly in HBM (~71 GiB budget) -> K=0.
        geom_32k = extract_layer_boundary_geometry(dsv41_cfg, tokens_per_gpu=32768)
        assert geom_32k.boundary_bytes_per_layer == int(1.25 * _GIB)
        budget_32k = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_B200_HBM_BYTES,
            tokens_per_gpu=32768,
            hidden_size=geom_32k.hidden_size,
            num_layers=geom_32k.num_layers,
            top_k=geom_32k.top_k,
            fsdp_cpu_offload=True,
        )
        plan_32k = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=geom_32k.boundary_bytes_per_layer,
            available_ckpt_hbm_budget_bytes=budget_32k,
        )
        assert plan_32k.offloaded_layers == 0
        assert plan_32k.kept_on_hbm_layers == 40
        assert plan_32k.source == "disabled_fits_hbm"
        assert plan_32k.module_patterns == ()
        assert plan_32k.sentinel_layer_index is None

        # 49K: 40L * 1.875 GiB = 75.0 GiB -> partial offload, early layers only.
        geom_49k = extract_layer_boundary_geometry(dsv41_cfg, tokens_per_gpu=49152)
        assert geom_49k.boundary_bytes_per_layer == int(1.875 * _GIB)
        budget_49k = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_B200_HBM_BYTES,
            tokens_per_gpu=49152,
            hidden_size=geom_49k.hidden_size,
            num_layers=geom_49k.num_layers,
            top_k=geom_49k.top_k,
            fsdp_cpu_offload=True,
        )
        plan_49k = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=geom_49k.boundary_bytes_per_layer,
            available_ckpt_hbm_budget_bytes=budget_49k,
        )
        assert 1 <= plan_49k.offloaded_layers <= 10
        assert plan_49k.kept_on_hbm_layers == 40 - plan_49k.offloaded_layers
        assert plan_49k.source == "auto_hbm"
        assert plan_49k.host_cache_underprovisioned is False
        assert plan_49k.effective_host_cache_limit_bytes >= plan_49k.live_offload_bytes

        # 65K: 40L * 2.50 GiB = 100.0 GiB -> offloads early ~18/40, keeps late ~22/40 in HBM.
        geom_65k = extract_layer_boundary_geometry(dsv41_cfg, tokens_per_gpu=65536)
        assert geom_65k.boundary_bytes_per_layer == int(2.50 * _GIB)
        budget_65k = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_B200_HBM_BYTES,
            tokens_per_gpu=65536,
            hidden_size=geom_65k.hidden_size,
            num_layers=geom_65k.num_layers,
            top_k=geom_65k.top_k,
            fsdp_cpu_offload=True,
        )
        plan_65k = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=geom_65k.boundary_bytes_per_layer,
            available_ckpt_hbm_budget_bytes=budget_65k,
        )
        assert plan_65k.source == "auto_hbm"
        assert 16 <= plan_65k.offloaded_layers <= 22
        assert plan_65k.offloaded_layer_indices == tuple(range(plan_65k.offloaded_layers))
        assert plan_65k.kept_hbm_layer_indices == tuple(range(plan_65k.offloaded_layers, 40))
        assert plan_65k.sentinel_layer_index == plan_65k.offloaded_layers
        assert len(plan_65k.module_patterns) == plan_65k.offloaded_layers + 1
        assert plan_65k.module_patterns[0] == "model.layers.0"
        assert plan_65k.module_patterns[-1] == f"model.layers.{plan_65k.offloaded_layers}"
        assert plan_65k.effective_host_cache_limit_bytes >= plan_65k.live_offload_bytes
        assert plan_65k.host_cache_underprovisioned is False

        # 98K: ramps up near full offload (<= L - 1 = 39).
        geom_98k = extract_layer_boundary_geometry(dsv41_cfg, tokens_per_gpu=98304)
        budget_98k = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_B200_HBM_BYTES,
            tokens_per_gpu=98304,
            hidden_size=geom_98k.hidden_size,
            num_layers=geom_98k.num_layers,
            top_k=geom_98k.top_k,
            fsdp_cpu_offload=True,
        )
        plan_98k = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=geom_98k.boundary_bytes_per_layer,
            available_ckpt_hbm_budget_bytes=budget_98k,
        )
        assert plan_98k.offloaded_layers > plan_65k.offloaded_layers
        assert plan_98k.offloaded_layers <= 39

    def test_pure_gpu_vs_fsdp_cpu_offload_and_tierb_6l(self) -> None:
        # 6L Tier-B with FSDP CPU offload fits in HBM at 65K -> K=0.
        budget_6l_offload = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_B200_HBM_BYTES,
            tokens_per_gpu=65536,
            hidden_size=5120,
            num_layers=6,
            top_k=6,
            fsdp_cpu_offload=True,
        )
        plan_6l = compute_partial_activation_offload_plan(
            num_layers=6,
            boundary_bytes_per_layer=int(2.50 * _GIB),
            available_ckpt_hbm_budget_bytes=budget_6l_offload,
        )
        assert plan_6l.offloaded_layers == 0

        # Without FSDP CPU offload, large sharded parameter/opt state reduces HBM ckpt budget.
        budget_pure_gpu = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_B200_HBM_BYTES,
            tokens_per_gpu=65536,
            hidden_size=5120,
            num_layers=6,
            top_k=6,
            fsdp_cpu_offload=False,
            fsdp_size=8,
            total_params=75_000_000_000,
            include_optimizer_step=True,
            use_swap_adamw=False,
        )
        assert budget_pure_gpu < budget_6l_offload

    def test_explicit_layers_override_clamping_and_validation(self) -> None:
        plan_22 = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=int(2.50 * _GIB),
            available_ckpt_hbm_budget_bytes=0,
            layer_prefix="model.language_model.layers",
            explicit_offload_layers=22,
        )
        assert plan_22.source == "explicit_layers"
        assert plan_22.offloaded_layers == 22
        assert plan_22.kept_on_hbm_layers == 18
        assert plan_22.sentinel_layer_index == 22
        assert plan_22.module_patterns[0] == "model.language_model.layers.0"
        assert plan_22.module_patterns[-1] == "model.language_model.layers.22"
        assert len(plan_22.module_patterns) == 23
        assert plan_22.live_offload_bytes == int(55.0 * _GIB)
        assert plan_22.effective_host_cache_limit_bytes >= int(55.0 * _GIB)

        # explicit_offload_layers=40 clamps to max offloadable L-1=39 (sentinel stays on HBM).
        plan_40 = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=int(2.50 * _GIB),
            available_ckpt_hbm_budget_bytes=0,
            explicit_offload_layers=40,
        )
        assert plan_40.offloaded_layers == 39
        assert plan_40.sentinel_layer_index == 39
        assert len(plan_40.module_patterns) == 40

        plan_0 = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=int(2.50 * _GIB),
            available_ckpt_hbm_budget_bytes=0,
            explicit_offload_layers=0,
        )
        assert plan_0.offloaded_layers == 0
        assert plan_0.module_patterns == ()

        for bad_k in (-1, 41, True):
            with pytest.raises(ValueError):
                compute_partial_activation_offload_plan(
                    num_layers=40,
                    boundary_bytes_per_layer=int(2.50 * _GIB),
                    available_ckpt_hbm_budget_bytes=0,
                    explicit_offload_layers=bad_k,  # type: ignore[arg-type]
                )

        with pytest.raises(ValueError):
            compute_partial_activation_offload_plan(
                num_layers=40,
                boundary_bytes_per_layer=int(2.50 * _GIB),
                available_ckpt_hbm_budget_bytes=0,
                host_cache_limit_gb=0.0,
            )


class TestRankInvarianceAndDegradationGuardrail:
    def test_rank_invariant_hbm_min_reduction_across_ranks(self) -> None:
        # Simulate rank with 180 GiB reduced against cluster min 176 GiB via dist.all_reduce(MIN).
        cluster_min = int(176.0 * _GIB)

        def _fake_all_reduce(tensor: torch.Tensor, op=None) -> None:
            assert op == torch.distributed.ReduceOp.MIN
            tensor.fill_(min(int(tensor.item()), cluster_min))

        with (
            mock.patch.object(torch.cuda, "is_available", return_value=False),
            mock.patch.object(torch.distributed, "is_available", return_value=True),
            mock.patch.object(torch.distributed, "is_initialized", return_value=True),
            mock.patch.object(torch.distributed, "get_world_size", return_value=32),
            mock.patch.object(torch.distributed, "get_backend", return_value="gloo"),
            mock.patch.object(torch.distributed, "all_reduce", side_effect=_fake_all_reduce),
        ):
            reduced = query_rank_invariant_hbm_bytes(fallback_bytes=int(180.0 * _GIB))
        assert reduced == cluster_min

        # Verify all 32 ranks compute bit-identical plans from identical reduced HBM.
        plans: list[PartialActivationOffloadPlan] = [
            compute_partial_activation_offload_plan(
                num_layers=40,
                boundary_bytes_per_layer=int(2.50 * _GIB),
                available_ckpt_hbm_budget_bytes=estimate_available_ckpt_hbm_budget_bytes(
                    total_hbm_bytes=reduced,
                    tokens_per_gpu=65536,
                    hidden_size=5120,
                    num_layers=40,
                    top_k=6,
                    fsdp_cpu_offload=True,
                ),
            )
            for _ in range(32)
        ]
        assert len(set(plans)) == 1

    def test_underprovisioned_host_cache_emits_degradation_warning(self) -> None:
        reset_degradations()
        try:
            model_ok = _ToyLM(num_layers=8, hidden=5120, hc_mult=4)
            plan_ok = apply_partial_async_activation_offload(
                model_ok,
                tokens_per_gpu=65536,
                explicit_offload_layers=4,
                host_cache_limit_gb=None,  # Auto-sized >= 10 GiB
                total_hbm_bytes=_B200_HBM_BYTES,
                rank=1,  # suppress rank0 print
            )
            assert plan_ok.host_cache_underprovisioned is False
            assert plan_ok.effective_host_cache_limit_bytes >= plan_ok.live_offload_bytes
            assert snapshot_degradations() == []

            model_bad = _ToyLM(num_layers=8, hidden=5120, hc_mult=4)
            plan_bad = apply_partial_async_activation_offload(
                model_bad,
                tokens_per_gpu=65536,
                explicit_offload_layers=4,  # 4 * 2.50 = 10.0 GiB live
                host_cache_limit_gb=4.0,  # < 10.0 GiB -> triggers eviction stall warning!
                total_hbm_bytes=_B200_HBM_BYTES,
                rank=1,
            )
            assert plan_bad.host_cache_underprovisioned is True
            degs = snapshot_degradations()
            assert len(degs) == 1
            rec = degs[0]
            assert rec["category"] == "activation_offload"
            assert rec["code"] == "host_cache_underprovisioned"
            assert rec["severity"] == "warning"
            assert rec["metadata"]["offloaded_layers"] == 4
            assert rec["metadata"]["live_offload_gib"] == pytest.approx(10.0, abs=1e-2)
            assert rec["metadata"]["host_cache_limit_gib"] == pytest.approx(4.0, abs=1e-2)
            assert rec["metadata"]["recommended_host_cache_limit_gib"] >= 10.0

            anomalies = bench.detect_sft_profile_anomalies([], degradations=degs)
            assert any(
                a["code"] == "activation_offload/host_cache_underprovisioned"
                and a["bucket"] == "Degradation/activation_offload/host_cache_underprovisioned"
                for a in anomalies
            )
        finally:
            reset_degradations()


class TestRealVeOmniPartialOffloadAndSentinelPrefetchCpu:
    @pytest.mark.parametrize("return_tuple", [False, True])
    @pytest.mark.parametrize("nested_lm", [False, True])
    def test_early_offload_late_hbm_0ulp_and_sentinel_prefetch_order(
        self,
        return_tuple: bool,
        nested_lm: bool,
        capsys: pytest.CaptureFixture[str],
    ) -> None:
        torch.manual_seed(17)
        ref_model = _ToyLM(
            num_layers=8,
            hidden=16,
            hc_mult=2,
            nested_language_model=nested_lm,
            return_tuple=return_tuple,
        )
        off_model = _ToyLM(
            num_layers=8,
            hidden=16,
            hc_mult=2,
            nested_language_model=nested_lm,
            return_tuple=return_tuple,
        )
        off_model.load_state_dict(ref_model.state_dict())

        plan = apply_partial_async_activation_offload(
            off_model,
            tokens_per_gpu=64,
            explicit_offload_layers=4,
            host_cache_limit_gb=None,
            total_hbm_bytes=_B200_HBM_BYTES,
            rank=0,
        )
        captured_err = capsys.readouterr().err
        assert "[activation-offload]" in captured_err
        assert "offloaded_layers=4/8 (0..3)" in captured_err
        assert "kept_on_hbm=4 (4..7)" in captured_err
        assert "sentinel=4" in captured_err

        assert plan.offloaded_layers == 4
        assert plan.kept_on_hbm_layers == 4
        assert plan.sentinel_layer_index == 4

        _, off_layers = resolve_decoder_layer_container(off_model)
        # Layers 0..3 offloaded, layer 4 sentinel (depth=5), layers 5..7 completely unwrapped.
        managers = set()
        for idx in range(5):
            assert getattr(off_layers[idx], "_veomni_offload_layer_idx") == idx
            assert getattr(off_layers[idx], "_veomni_offload_depth") == 5
            managers.add(id(getattr(off_layers[idx], "_veomni_offload_manager")))
        assert len(managers) == 1
        assert getattr(off_layers[4], "_invrl_sentinel_prefetch_hook_installed", False) is True
        for idx in range(5, 8):
            assert getattr(off_layers[idx], "_veomni_offload_manager", None) is None

        # Track exact backward ordering + sentinel prefetch trigger.
        events: list[str] = []
        manager = getattr(off_layers[4], "_veomni_offload_manager")
        # Populate a dummy active item so sentinel prefetch guard sees an active offload schedule
        # even on CPU where VeOmni's base_check_fn keeps CPU tensors in-place.
        orig_prefetch = manager.prefetch_get

        def _spy_prefetch(block_idx, h2d_stream, d2h_stream):
            events.append(f"prefetch:{block_idx}")
            return orig_prefetch(block_idx, h2d_stream, d2h_stream)

        manager.prefetch_get = _spy_prefetch

        for idx in range(8):
            off_layers[idx].proj.weight.register_hook(
                lambda _g, i=idx: events.append(f"bwd_layer:{i}") or None
            )

        x_ref = torch.randn(4, 16, requires_grad=True)
        x_off = x_ref.detach().clone().requires_grad_(True)

        y_ref = ref_model(x_ref)
        y_off = off_model(x_off)
        assert torch.equal(y_ref, y_off)

        # Ensure manager.items is non-empty when backward enters sentinel layer 4 (as on CUDA).
        # WeakValueDictionary needs a weakref-able object with a strong ref held for the test.
        class _DummySwap:
            pass

        dummy_swap = _DummySwap()
        manager.items["3_0"] = dummy_swap  # type: ignore[assignment]

        (y_ref.square().sum()).backward()
        (y_off.square().sum()).backward()

        # Bitwise exact gradients (0-ULP).
        assert x_ref.grad is not None and x_off.grad is not None
        assert torch.equal(x_ref.grad, x_off.grad)
        for p_ref, p_off in zip(ref_model.parameters(), off_model.parameters()):
            assert p_ref.grad is not None and p_off.grad is not None
            assert torch.equal(p_ref.grad, p_off.grad)

        # Sentinel prefetch(4) MUST fire after layers 7, 6, 5 backward and BEFORE layer 4/3 backward!
        assert "prefetch:4" in events
        pos_prefetch = events.index("prefetch:4")
        assert events.index("bwd_layer:7") < pos_prefetch
        assert events.index("bwd_layer:6") < pos_prefetch
        assert events.index("bwd_layer:5") < pos_prefetch
        assert pos_prefetch < events.index("bwd_layer:4")
        assert pos_prefetch < events.index("bwd_layer:3")
        del dummy_swap

    def test_checkpoint_non_reentrant_sentinel_prefetch_before_recompute(self) -> None:
        from torch.utils.checkpoint import checkpoint as ckpt_fn

        events: list[str] = []

        class _CheckpointedLayer(nn.Module):
            def __init__(self, idx: int, hidden: int) -> None:
                super().__init__()
                self.idx = idx
                self.proj = nn.Linear(hidden, hidden, bias=False)
                self._calls = 0

            def _body(self, hidden_states: torch.Tensor) -> torch.Tensor:
                self._calls += 1
                if self._calls > 1:
                    events.append(f"recompute:{self.idx}")
                return hidden_states + torch.tanh(self.proj(hidden_states)) * 0.1

            def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
                return ckpt_fn(self._body, hidden_states, use_reentrant=False)

        class _CheckpointedLM(nn.Module):
            def __init__(self, num_layers: int, hidden: int) -> None:
                super().__init__()
                inner = nn.Module()
                inner.layers = nn.ModuleList(
                    [_CheckpointedLayer(i, hidden) for i in range(num_layers)]
                )
                self.model = inner
                self.config = SimpleNamespace(
                    text_config=SimpleNamespace(
                        num_hidden_layers=num_layers,
                        hidden_size=hidden,
                        hc_mult=2,
                        num_experts_per_tok=6,
                    )
                )

            def forward(self, x: torch.Tensor) -> torch.Tensor:
                h = x
                for layer in self.model.layers:
                    h = layer(h)
                return h

        torch.manual_seed(29)
        ref_model = _CheckpointedLM(num_layers=8, hidden=16)
        off_model = _CheckpointedLM(num_layers=8, hidden=16)
        off_model.load_state_dict(ref_model.state_dict())

        apply_partial_async_activation_offload(
            off_model,
            tokens_per_gpu=64,
            explicit_offload_layers=4,
            host_cache_limit_gb=None,
            total_hbm_bytes=_B200_HBM_BYTES,
            rank=1,
        )

        manager = getattr(off_model.model.layers[4], "_veomni_offload_manager")
        orig_prefetch = manager.prefetch_get

        def _spy_prefetch(block_idx, h2d_stream, d2h_stream):
            events.append(f"prefetch:{block_idx}")
            return orig_prefetch(block_idx, h2d_stream, d2h_stream)

        manager.prefetch_get = _spy_prefetch
        for idx in range(8):
            off_model.model.layers[idx].proj.weight.register_hook(
                lambda _g, i=idx: events.append(f"bwd_w:{i}") or None
            )

        x_ref = torch.randn(4, 16, requires_grad=True)
        x_off = x_ref.detach().clone().requires_grad_(True)
        y_ref = ref_model(x_ref)
        y_off = off_model(x_off)
        assert torch.equal(y_ref, y_off)

        class _DummySwap:
            pass

        dummy_swap = _DummySwap()
        manager.items["3_0"] = dummy_swap  # type: ignore[assignment]

        events.clear()
        (y_ref.square().sum()).backward()
        events.clear()
        (y_off.square().sum()).backward()

        assert x_ref.grad is not None and x_off.grad is not None
        assert torch.equal(x_ref.grad, x_off.grad)
        for p_ref, p_off in zip(ref_model.parameters(), off_model.parameters()):
            assert p_ref.grad is not None and p_off.grad is not None
            assert torch.equal(p_ref.grad, p_off.grad)

        assert "prefetch:4" in events
        assert "recompute:4" in events
        pos_prefetch = events.index("prefetch:4")
        assert events.index("bwd_w:5") < pos_prefetch
        assert pos_prefetch < events.index("recompute:4")
        assert events.index("recompute:4") < events.index("bwd_w:4")
        del dummy_swap


class TestCliWiringCpu:
    def test_bench_cli_partial_offload_flags_and_markdown(self) -> None:
        parser = bench.build_parser()
        defaults = parser.parse_args([])
        assert defaults.async_activation_offload is False
        assert defaults.activation_offload_layers is None
        assert defaults.activation_offload_host_cache_limit_gb is None

        parsed = parser.parse_args(
            [
                "--model-profile",
                "deepseek_v41",
                "--async-activation-offload",
                "--activation-offload-layers",
                "22",
                "--activation-offload-host-cache-limit-gb",
                "64",
                "--seq-len",
                "16384",
                "--tokens-per-gpu",
                "65536",
                "--fsdp-size",
                "32",
                "--ep-sizes",
                "8",
                "--nnodes",
                "4",
                "--dry-run",
            ]
        )
        cfg = bench.validate_args(parsed)
        assert cfg["async_activation_offload"] is True
        assert cfg["activation_offload_layers"] == 22
        assert cfg["activation_offload_host_cache_limit_gb"] == pytest.approx(64.0)

        dsv41_cfg = {
            "model_type": "deepseek_v41",
            "text_config": {
                "model_type": "deepseek_v41_text",
                "vocab_size": 129280,
                "hidden_size": 5120,
                "num_hidden_layers": 40,
                "num_attention_heads": 64,
                "num_key_value_heads": 1,
                "head_dim": 512,
                "q_lora_rank": 1280,
                "o_lora_rank": 1024,
                "o_groups": 8,
                "n_routed_experts": 384,
                "n_shared_experts": 1,
                "num_experts_per_tok": 6,
                "moe_intermediate_size": 2304,
                "sliding_window": 128,
                "index_topk": 512,
                "index_n_heads": 32,
                "index_head_dim": 128,
                "candidate_topk_blocks": 2048,
                "candidate_block_size": 8,
                "compress_ratios": [0, 0] + [2] * 18 + [1] * 20,
                "kv_source_layer_ids": [2, 8, 14, 20],
                "index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
                "hc_mult": 4,
                "engram_layer_ids": [1, 14],
                "engram_max_ngram_size": 4,
                "engram_n_heads": 8,
                "engram_head_dim": 256,
            },
        }
        plan_report = bench.build_benchmark_plan(parsed, model_config=dsv41_cfg)
        plan_report["activation_offload_plan"] = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=int(2.50 * _GIB),
            available_ckpt_hbm_budget_bytes=0,
            explicit_offload_layers=22,
            host_cache_limit_gb=64.0,
        ).to_dict()
        md = bench.render_markdown_report(plan_report)
        assert "**Activation Offload Plan**" in md
        assert "offloaded_layers=22/40" in md
        assert "host_pool_cap=64.00 GiB" in md

        bad_layers = parser.parse_args(["--activation-offload-layers", "-1"])
        with pytest.raises(ValueError, match="activation-offload-layers"):
            bench.validate_args(bad_layers)

        bad_cap = parser.parse_args(["--activation-offload-host-cache-limit-gb", "0"])
        with pytest.raises(ValueError, match="activation-offload-host-cache-limit-gb"):
            bench.validate_args(bad_cap)

    def test_spec_threads_4_and_hbm_calibrated_k18_65k_k24_73k_with_prefetch(self) -> None:
        with mock.patch.object(opt_mod, "_optimal_avx512_pipelined_threads", return_value=9):
            assert opt_mod._optimal_speculative_avx512_threads(local_world_size=8) == 4
        with mock.patch.object(opt_mod, "_optimal_avx512_pipelined_threads", return_value=4):
            assert opt_mod._optimal_speculative_avx512_threads(local_world_size=8) == 4

        b_per_65k = 65536 * 4 * 5120 * 2
        for pf in (1, 2):
            b_65k = estimate_available_ckpt_hbm_budget_bytes(
                total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
                tokens_per_gpu=65536,
                hidden_size=5120,
                num_layers=40,
                top_k=6,
                fsdp_cpu_offload=True,
                keep_dense_unsharded_after_forward=False,
                multimodal_vision_reserve_bytes=_DEFAULT_MULTIMODAL_VISION_HBM_RESERVE_BYTES,
                forward_prefetch_blocks=pf,
            )
            p_65k = compute_partial_activation_offload_plan(
                num_layers=40,
                boundary_bytes_per_layer=b_per_65k,
                available_ckpt_hbm_budget_bytes=b_65k,
            )
            assert p_65k.offloaded_layers == 18
            assert p_65k.kept_on_hbm_layers == 22
            chunks_65k = compute_pow2_optimal_slab_chunks(p_65k.offloaded_layers, b_per_65k)
            slab_65k_gib = sum(next_pow2_bytes(c * b_per_65k) for c in chunks_65k) / _GIB
            assert slab_65k_gib == pytest.approx(48.0, abs=0.1)

        b_73k_pf2 = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
            tokens_per_gpu=73728,
            hidden_size=5120,
            num_layers=40,
            top_k=6,
            fsdp_cpu_offload=True,
            keep_dense_unsharded_after_forward=False,
            multimodal_vision_reserve_bytes=_DEFAULT_MULTIMODAL_VISION_HBM_RESERVE_BYTES,
            forward_prefetch_blocks=2,
        )
        b_per_73k = 73728 * 4 * 5120 * 2
        p_73k_pf2 = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=b_per_73k,
            available_ckpt_hbm_budget_bytes=b_73k_pf2,
        )
        assert p_73k_pf2.offloaded_layers == 24
        assert p_73k_pf2.kept_on_hbm_layers == 16

        b_32k = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
            tokens_per_gpu=32768,
            hidden_size=5120,
            num_layers=40,
            top_k=6,
            fsdp_cpu_offload=True,
            keep_dense_unsharded_after_forward=False,
            multimodal_vision_reserve_bytes=_DEFAULT_MULTIMODAL_VISION_HBM_RESERVE_BYTES,
            forward_prefetch_blocks=2,
        )
        p_32k = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=32768 * 4 * 5120 * 2,
            available_ckpt_hbm_budget_bytes=b_32k,
        )
        assert p_32k.offloaded_layers == 0

        b_ink = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
            tokens_per_gpu=131072,
            hidden_size=4608,
            num_layers=64,
            top_k=8,
            fsdp_cpu_offload=True,
            keep_dense_unsharded_after_forward=True,
            forward_prefetch_blocks=2,
        )
        p_ink = compute_partial_activation_offload_plan(
            num_layers=64,
            boundary_bytes_per_layer=131072 * 1 * 4608 * 2,
            available_ckpt_hbm_budget_bytes=b_ink,
        )
        assert p_ink.offloaded_layers == 63

        for bad_pf in (0, -1, True):
            with pytest.raises(ValueError, match="forward_prefetch_blocks"):
                estimate_available_ckpt_hbm_budget_bytes(
                    total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
                    tokens_per_gpu=65536,
                    hidden_size=5120,
                    num_layers=40,
                    forward_prefetch_blocks=bad_pf,  # type: ignore[arg-type]
                )

    def test_fp8_gpu_l2_reserve_bytes_lowers_budget_and_raises_k18_to_k25_at_65k(self) -> None:
        from invariant_kernel.integrations.veomni.fp8_all_gather import (
            estimate_fp8_gpu_l2_planned_slab_bytes,
        )

        b_per_65k = 65536 * 4 * 5120 * 2
        l2_slab_bytes = int(15.82 * _GIB)

        # Default (0 GiB L2 reserve, e.g. ds41 SFT with gpu_l2_cache=False): bit-exact K=18.
        b_no_l2 = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
            tokens_per_gpu=65536,
            hidden_size=5120,
            num_layers=40,
            top_k=6,
            fsdp_cpu_offload=True,
            keep_dense_unsharded_after_forward=True,
            fp8_gpu_l2_reserve_bytes=0,
        )
        p_no_l2 = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=b_per_65k,
            available_ckpt_hbm_budget_bytes=b_no_l2,
        )
        assert p_no_l2.offloaded_layers == 18
        assert p_no_l2.kept_on_hbm_layers == 22

        # Subtracting planned 15.82 GiB lazy L2 slab lowers budget by exact 15.82 GiB -> K=25!
        b_with_l2 = estimate_available_ckpt_hbm_budget_bytes(
            total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
            tokens_per_gpu=65536,
            hidden_size=5120,
            num_layers=40,
            top_k=6,
            fsdp_cpu_offload=True,
            keep_dense_unsharded_after_forward=True,
            fp8_gpu_l2_reserve_bytes=l2_slab_bytes,
        )
        assert b_no_l2 - b_with_l2 == l2_slab_bytes
        p_with_l2 = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=b_per_65k,
            available_ckpt_hbm_budget_bytes=b_with_l2,
            fp8_gpu_l2_reserve_bytes=l2_slab_bytes,
        )
        assert p_with_l2.offloaded_layers == 25
        assert p_with_l2.kept_on_hbm_layers == 15
        assert p_with_l2.fp8_gpu_l2_reserve_bytes == l2_slab_bytes
        assert p_with_l2.to_dict()["fp8_gpu_l2_reserve_gib"] == pytest.approx(15.82, abs=0.01)

        # Invalid reserve values fail closed.
        for bad_l2 in (-1, True):
            with pytest.raises(ValueError, match="fp8_gpu_l2_reserve_bytes"):
                estimate_available_ckpt_hbm_budget_bytes(
                    total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
                    tokens_per_gpu=65536,
                    hidden_size=5120,
                    num_layers=40,
                    fp8_gpu_l2_reserve_bytes=bad_l2,  # type: ignore[arg-type]
                )

        # Pre-FSDP2 meta-tensor estimator returns exact planned slab bytes (> 0 when gpu_l2_cache=True,
        # 0 when gpu_l2_cache=False or fsdp_cpu_offload=False).
        class _MetaExperts(nn.Module):
            def __init__(self) -> None:
                super().__init__()
                self._dsv41_fp8_w8a8 = True
                self.gate_up_proj = nn.Parameter(
                    torch.empty((256, 4096, 5120), dtype=torch.float32, device="meta")
                )
                self.down_proj = nn.Parameter(
                    torch.empty((256, 5120, 2048), dtype=torch.float32, device="meta")
                )

        meta_model = nn.Module()
        meta_model.layers = nn.ModuleList([_MetaExperts() for _ in range(40)])
        planned_on = estimate_fp8_gpu_l2_planned_slab_bytes(
            meta_model,
            fsdp_size=32,
            fsdp_cpu_offload=True,
            gpu_fp8_cache=True,
            gpu_l2_cache=True,
            total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
        )
        planned_off = estimate_fp8_gpu_l2_planned_slab_bytes(
            meta_model,
            fsdp_size=32,
            fsdp_cpu_offload=True,
            gpu_fp8_cache=True,
            gpu_l2_cache=False,
            total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
        )
        planned_no_offload = estimate_fp8_gpu_l2_planned_slab_bytes(
            meta_model,
            fsdp_size=32,
            fsdp_cpu_offload=False,
            gpu_fp8_cache=True,
            gpu_l2_cache=True,
            total_hbm_bytes=_DEFAULT_B200_HBM_BYTES,
        )
        # 40 layers * (256/32=8) * (4096*5120 + 5120*2048) = ~9.38 GiB FP8 + tiny scale tiles.
        assert planned_on > 9 * _GIB
        assert planned_on < 10 * _GIB
        assert planned_off == 0
        assert planned_no_offload == 0


class TestInfeasibleBudgetAndPageableFallbackContracts:
    def test_budget_smaller_than_sentinel_marks_infeasible_including_single_layer(self) -> None:
        """Anti-regression (P1-24): budget < b_per_layer reports budget_infeasible and deficit; L=1 never claims fits."""
        b_per_layer = int(2.50 * _GIB)
        partial_budget = int(1.00 * _GIB)

        # 1. Multi-layer model with budget < 1 boundary: sentinel stays resident, plan marked infeasible.
        plan_multi = compute_partial_activation_offload_plan(
            num_layers=40,
            boundary_bytes_per_layer=b_per_layer,
            available_ckpt_hbm_budget_bytes=partial_budget,
        )
        assert plan_multi.offloaded_layers == 39
        assert plan_multi.kept_on_hbm_layers == 1
        assert plan_multi.source == "auto_hbm_infeasible"
        assert plan_multi.budget_infeasible is True
        assert plan_multi.budget_deficit_bytes == b_per_layer - partial_budget
        plan_dict = plan_multi.to_dict()
        assert plan_dict["budget_infeasible"] is True
        assert plan_dict["budget_deficit_bytes"] == b_per_layer - partial_budget
        assert plan_dict["budget_deficit_gib"] == pytest.approx(1.5, abs=1e-3)

        # 2. Single-layer model over budget MUST NOT claim source == "disabled_fits_hbm".
        plan_single = compute_partial_activation_offload_plan(
            num_layers=1,
            boundary_bytes_per_layer=b_per_layer,
            available_ckpt_hbm_budget_bytes=0,
        )
        assert plan_single.offloaded_layers == 0
        assert plan_single.kept_on_hbm_layers == 1
        assert plan_single.source == "auto_hbm_infeasible"
        assert plan_single.source != "disabled_fits_hbm"
        assert plan_single.budget_infeasible is True
        assert plan_single.budget_deficit_bytes == b_per_layer

        # 3. Single-layer model that actually fits stays feasible with source == "disabled_fits_hbm".
        plan_single_fit = compute_partial_activation_offload_plan(
            num_layers=1,
            boundary_bytes_per_layer=b_per_layer,
            available_ckpt_hbm_budget_bytes=b_per_layer,
        )
        assert plan_single_fit.source == "disabled_fits_hbm"
        assert plan_single_fit.budget_infeasible is False
        assert plan_single_fit.budget_deficit_bytes == 0

        # 4. apply_partial_async_activation_offload emits structured degradation on infeasible budget.
        reset_degradations()
        try:
            model_1l = _ToyLM(num_layers=1, hidden=5120, hc_mult=4)
            applied = apply_partial_async_activation_offload(
                model_1l,
                tokens_per_gpu=65536,
                available_ckpt_hbm_budget_bytes=0,
                rank=1,
            )
            assert applied.budget_infeasible is True
            assert applied.source == "auto_hbm_infeasible"
            degs = snapshot_degradations()
            assert any(
                d["category"] == "activation_offload" and d["code"] == "hbm_budget_infeasible"
                for d in degs
            )
        finally:
            reset_degradations()

    def test_pinned_pool_pageable_fallback_excludes_pinned_bytes_and_records_degradation(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Anti-regression (P2-8): pinned alloc RuntimeError fallback counts pageable bytes & emits degradation."""
        from invariant_kernel.integrations.veomni import activation_offload as ao_mod

        orig_empty = torch.empty
        src = torch.ones((64,), dtype=torch.float32)  # 256 bytes

        # 1. Pinned alloc raises RuntimeError -> falls back to pageable host memory.
        reset_degradations()
        try:
            def _fail_pin_empty(*args, **kwargs):
                if kwargs.get("pin_memory"):
                    raise RuntimeError("cudaHostAlloc failed: out of pinned memory")
                return orig_empty(*args, **kwargs)

            monkeypatch.setattr(ao_mod, "_veomni_is_active_accelerator_tensor", lambda _t: True)
            monkeypatch.setattr(torch, "empty", _fail_pin_empty)

            pool = CapacityReusingPinnedBufferPool(
                max_cached_bytes=4096,
                slot_capacity_bytes=256,
                planned_num_slots=2,
            )
            buf, key = pool.acquire(src)
            assert buf.shape == src.shape
            st = pool.stats()
            assert st["physical_pow2_pinned_bytes"] == 0
            assert st["physical_pageable_bytes"] == 512
            assert st["pageable_fallback_allocations"] == 1
            degs = snapshot_degradations()
            assert any(
                d["category"] == "activation_offload"
                and d["code"] == "pinned_host_alloc_fallback_pageable"
                for d in degs
            )
            pool.release(buf, key)
        finally:
            reset_degradations()

        # 2. Successful pinned allocation (simulated pinned tensor) counts physical_pow2_pinned_bytes only.
        reset_degradations()
        try:
            class _FakePinnedTensor(torch.Tensor):
                def is_pinned(self, device=None) -> bool:
                    del device
                    return True

            def _fake_pinned_empty(*args, **kwargs):
                is_pin = bool(kwargs.pop("pin_memory", False))
                t = orig_empty(*args, **kwargs)
                return t.as_subclass(_FakePinnedTensor) if is_pin else t

            monkeypatch.setattr(ao_mod, "_veomni_is_active_accelerator_tensor", lambda _t: True)
            monkeypatch.setattr(torch, "empty", _fake_pinned_empty)

            pool_ok = CapacityReusingPinnedBufferPool(
                max_cached_bytes=4096,
                slot_capacity_bytes=300,
                planned_num_slots=1,
            )
            buf_ok, key_ok = pool_ok.acquire(src)
            st_ok = pool_ok.stats()
            assert st_ok["physical_pow2_pinned_bytes"] == next_pow2_bytes(300)
            assert st_ok["physical_pageable_bytes"] == 0
            assert st_ok["pageable_fallback_allocations"] == 0
            assert snapshot_degradations() == []
            pool_ok.release(buf_ok, key_ok)
        finally:
            reset_degradations()

        # 3. Ordinary CPU tensor (pin_memory=False) tracks physical_pageable_bytes with zero degradations.
        reset_degradations()
        try:
            monkeypatch.setattr(ao_mod, "_veomni_is_active_accelerator_tensor", lambda _t: False)
            monkeypatch.setattr(torch, "empty", orig_empty)
            pool_cpu = CapacityReusingPinnedBufferPool(
                max_cached_bytes=4096,
                slot_capacity_bytes=256,
                planned_num_slots=1,
            )
            buf_cpu, key_cpu = pool_cpu.acquire(src)
            st_cpu = pool_cpu.stats()
            assert st_cpu["physical_pow2_pinned_bytes"] == 0
            assert st_cpu["physical_pageable_bytes"] == 256
            assert st_cpu["pageable_fallback_allocations"] == 0
            assert snapshot_degradations() == []
            pool_cpu.release(buf_cpu, key_cpu)
        finally:
            reset_degradations()
