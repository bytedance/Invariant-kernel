# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Layer-1 (kernel realism) & Layer-2 (SFT benchmark / recipe) anti-regression contracts.

Fast CPU tests run in default ``pytest --contract`` with zero GPU requirements:
  1. Qwen3.8 QSA benchmark routes for ``seq_len > 2048`` must be genuinely per-query
     heterogeneous (never trivially identical across consecutive queries / 8-query tiles)
     and bit-exact with ``_qsa_flex_mask_mod``.
  2. Standalone VeOmni SFT benchmark defaults (``async_activation_offload=False``,
     ``chunk_loss`` native CE, zero ``torch.autocast`` wrapper around FSDP2 forward) and
     8-GPU Qwen3.8 RL recipes (``enable_async_activation_offload: false``) stay clean.
  3. ``--profile-breakdown`` strictly filters to pure GPU device kernels (excluding CPU
     autograd wrappers such as ``_EPAllToAllSwiGLUMoEFunction``) and triggers SFT-layer
     anomaly warnings above budget thresholds.

``@pytest.mark.full`` 1-GPU tests lock cross-model runtime cliff ceilings across Qwen3.8,
Qwen3.5, and Gemma 4 (GDN packed/ragged, FA4/SWA, MoE skewed/empty-expert, and QSA
heterogeneous-vs-homogeneous target ceiling).
"""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import yaml

from _shared.loaders import REPO_ROOT
from tools import bench_veomni_train_standalone as bench
from tools.kernel_benchmark import qwen38_qsa


# ---------------------------------------------------------------------------
# Explicit Anti-Cliff Threshold Constants (Single Source of Truth)
# ---------------------------------------------------------------------------

GDN_PACKED_VARLEN_MAX_RATIO = 1.35
GDN_RAGGED_MAX_RATIO = 1.50
FA4_SWA_PACKED_MAX_RATIO = 1.35
QWEN35_FA4_PACKED_VS_STOCK_MAX_RATIO = 1.50
MOE_SKEWED_MAX_RATIO = 1.50
QSA_HETERO_CLIFF_MAX_RATIO = 3.5


# ---------------------------------------------------------------------------
# Layer 1 & Layer 2 Fast CPU Structural Contracts (Default pytest --contract)
# ---------------------------------------------------------------------------


class TestQsaRouteRealismCpu:
    @pytest.mark.parametrize("length", [2049, 4096, 8192])
    def test_qwen38_qsa_routes_are_heterogeneous_and_match_flex_mask(self, length: int) -> None:
        torch = pytest.importorskip("torch")
        routes, counts = qwen38_qsa._build_heterogeneous_routes(torch, length, "cpu")
        assert routes.shape == (length, qwen38_qsa.OUTPUT_WIDTH)
        assert counts.shape == (length,)

        valid = routes >= 0
        assert torch.equal(valid.sum(dim=-1).to(torch.int32), counts)
        q_idx = torch.arange(length, dtype=torch.int32)
        assert bool((routes <= q_idx.unsqueeze(1)).all())

        # Dense prefix [0..2047] selects all causal tokens 0..q.
        assert torch.equal(counts[:2048], torch.arange(1, 2049, dtype=torch.int32))

        # Sparse tail [2048..length-1] selects 2045..2048 unique sorted tokens.
        sp_counts = counts[2048:]
        assert int(sp_counts.min().item()) >= 2045
        assert int(sp_counts.max().item()) <= qwen38_qsa.TOKEN_TOPK

        if length > 2049:
            sp_routes = routes[2048:]
            consec_identical = (sp_routes[:-1] == sp_routes[1:]).all(dim=-1).float().mean().item()
            assert consec_identical < 0.05, (
                f"QSA routes at L={length} have {consec_identical:.1%} identical consecutive rows; "
                "must stay heterogeneous across queries to prevent masking the r_q=8 cliff"
            )
            # Check 8-query r_q=8 tiles are NOT trivially uniform.
            n_tiles = sp_routes.shape[0] // 8
            tiled = sp_routes[: n_tiles * 8].view(n_tiles, 8, -1)
            tile_all_same = (tiled == tiled[:, :1, :]).all(dim=(1, 2)).float().mean().item()
            assert tile_all_same < 0.05, (
                f"QSA routes at L={length} have {tile_all_same:.1%} uniform 8-query tiles"
            )

        # Bit-exact parity against _qsa_flex_mask_mod across key boundaries.
        sample_qs = sorted(
            {
                q
                for q in (0, 1, 127, 128, 2047, 2048, 2049, 2055, 2175, 2176, 2177, length - 2, length - 1)
                if 0 <= q < length
            }
        )
        q_t = torch.tensor(sample_qs, dtype=torch.int32).unsqueeze(1)
        kv_t = torch.arange(length, dtype=torch.int32).unsqueeze(0)
        flex_mask = qwen38_qsa._qsa_flex_mask_mod(None, None, q_t, kv_t)
        route_mask = torch.zeros((len(sample_qs), length), dtype=torch.bool)
        for row_i, qv in enumerate(sample_qs):
            cnt = int(counts[qv].item())
            sel = routes[qv, :cnt].long()
            if cnt > 1:
                assert bool((sel[1:] > sel[:-1]).all()), f"routes not strictly sorted at q={qv}"
            route_mask[row_i, sel] = True
        assert torch.equal(flex_mask, route_mask), f"flex_mask != routes at L={length}"

    def test_qwen38_qsa_builders_and_canary_bind_heterogeneous_routes(self) -> None:
        qsa_src = (REPO_ROOT / "tools" / "kernel_benchmark" / "qwen38_qsa.py").read_text(encoding="utf-8")
        tree = ast.parse(qsa_src)
        by_name = {
            node.name: node
            for node in tree.body
            if isinstance(node, ast.FunctionDef)
        }
        for fn_name in ("_bind_rollout_prefill", "_bind_train"):
            fn_src = ast.get_source_segment(qsa_src, by_name[fn_name]) or ""
            assert "_build_heterogeneous_routes" in fn_src, (
                f"qwen38_qsa.{fn_name} must use _build_heterogeneous_routes (not homogeneous sink+window)"
            )
            assert "_build_sink_window_routes" not in fn_src

        camp_src = (REPO_ROOT / "tools" / "kernel_benchmark" / "campaign.py").read_text(encoding="utf-8")
        assert "qwen38_qsa._build_heterogeneous_routes" in camp_src
        assert "qwen38_qsa._build_sink_window_routes" not in camp_src


class TestSftBenchmarkAndRecipeContractsCpu:
    def test_bench_sft_defaults_and_no_autocast_wrapper(self) -> None:
        parser = bench.build_parser()
        defaults = parser.parse_args([])
        assert defaults.async_activation_offload is False
        assert defaults.grad_ckpt is True
        assert defaults.profile_breakdown is False

        # Ensure native_veomni uses chunk_loss (avoiding liger-kernel 0.8.5 7-tuple unpack bug).
        for prof in ("qwen38", "qwen35"):
            ops_cfg, attn_impl = bench._build_native_veomni_ops_config(prof)
            assert ops_cfg.cross_entropy_loss_implementation == "chunk_loss"
            assert attn_impl == "veomni_flash_attention_4"

        # Ensure _run_worker_slice does not call torch.autocast (which promotes
        # Qwen4ExpTextPLELayer.sum() to FP32 and breaks quack BF16 MoE GEMM).
        src = (REPO_ROOT / "tools" / "bench_veomni_train_standalone.py").read_text(encoding="utf-8")
        tree = ast.parse(src)
        worker_fn = next(
            node for node in tree.body if isinstance(node, ast.FunctionDef) and node.name == "_run_worker_slice"
        )
        autocast_calls = [
            n for n in ast.walk(worker_fn)
            if (isinstance(n, ast.Attribute) and n.attr == "autocast")
            or (isinstance(n, ast.Name) and n.id == "autocast")
        ]
        assert not autocast_calls, f"_run_worker_slice must not call torch.autocast; found {autocast_calls}"

    @pytest.mark.parametrize(
        "recipe_rel",
        [
            "configs/rl/recipes/qwen38_geo3k_8gpu.yaml",
            "configs/rl/recipes/qwen38_dapo_8gpu.yaml",
        ],
    )
    def test_qwen38_8gpu_recipes_disable_async_activation_offload(self, recipe_rel: str) -> None:
        cfg = yaml.safe_load((REPO_ROOT / recipe_rel).read_text(encoding="utf-8"))
        veomni_cfg = cfg["actor_rollout_ref"]["actor"]["veomni"]
        assert veomni_cfg["enable_async_activation_offload"] is False
        assert veomni_cfg["expert_parallel_size"] == 8
        assert veomni_cfg["fsdp_size"] == 8

    def test_profile_breakdown_pure_gpu_filtering_and_anomaly_detector(self) -> None:
        # Mix CPU autograd wrapper events (which MUST be excluded to prevent double-counting)
        # with true CUDA device kernels.
        mixed_events = [
            # CPU wrappers (must be excluded!)
            SimpleNamespace(key="_EPAllToAllSwiGLUMoEFunction", device_type="DeviceType.CPU", self_device_time_total=1_457_990.0, count=96),
            SimpleNamespace(key="_EPAllToAllSwiGLUMoEFunctionBackward", device_type="DeviceType.CPU", self_device_time_total=1_067_600.0, count=48),
            SimpleNamespace(key="SavedQsaBodyBackward", device_type="DeviceType.CPU", self_device_time_total=475_420.0, count=12),
            SimpleNamespace(key="_GdnNativeChunkSyncedAutograd", device_type="DeviceType.CPU", self_device_time_total=497_620.0, count=72),
            SimpleNamespace(key="aten::mm", device_type="DeviceType.CPU", self_device_time_total=437_150.0, count=1788),
            SimpleNamespace(key="record_param_comms", device_type="DeviceType.CPU", self_device_time_total=435_200.0, count=975),
            SimpleNamespace(key="nccl:_reduce_scatter_base", device_type="DeviceType.CPU", self_device_time_total=308_130.0, count=85),
            # True GPU device kernels (must be kept and bucketed accurately!)
            SimpleNamespace(
                key="kernel_cutlass_kernel_invariant_kernelkernelscommonmoeep_all2all_Sm100EpStreamP2pKernel",
                device_type="DeviceType.CUDA",
                self_device_time_total=1_600_000.0,  # 1600 ms = 20% of 8000ms wall -> EP P2P anomaly!
                count=2880,
            ),
            SimpleNamespace(
                key="kernel_cutlass_kernel_invariant_kernelkernelsqwen38qsa_cute_prefillQsaForwardSm100D256",
                device_type="DeviceType.CUDA",
                self_device_time_total=950_000.0,  # 950 ms = 11.88% of 8000ms wall -> QSA anomaly!
                count=12,
            ),
            SimpleNamespace(
                key="kernel_cutlass_kernel_quackgemm_default_epiGemmDefaultSm100",
                device_type="DeviceType.CUDA",
                self_device_time_total=2_000_000.0,
                count=1537,
            ),
            SimpleNamespace(
                key="void at::native::elementwise_kernel<128, 4, BinaryFunctor>",
                device_type="DeviceType.CUDA",
                self_device_time_total=1_300_000.0,  # 1300 ms = 16.25% of 8000ms wall -> Elementwise anomaly!
                count=820,
            ),
            SimpleNamespace(
                key="ncclDevKernel_ReduceScatter_Sum_f32_RING_LL",
                device_type="DeviceType.CUDA",
                self_device_time_total=300_000.0,
                count=85,
            ),
            SimpleNamespace(
                key="Memcpy DtoH (Device -> Pinned)",
                device_type="DeviceType.CUDA",
                self_device_time_total=500_000.0,  # 500 ms = 6.25% of 8000ms wall -> Memcpy anomaly!
                count=120,
            ),
        ]

        bd = bench.aggregate_gpu_kernel_breakdown(
            mixed_events,
            wall_ms=8000.0,
            arm="invariant_veomni",
            ep_size=8,
            tokens_per_gpu=32768,
        )
        assert bd["pure_gpu_only"] is True
        assert bd["excluded_cpu_events"] == 7
        assert bd["total_gpu_kernel_ms"] == pytest.approx(6650.0, abs=0.01)
        # No CPU wrapper appears in top_kernels
        top_names = [k["name"] for k in bd["top_kernels"]]
        assert not any("_EPAllToAllSwiGLUMoEFunction" in n for n in top_names)
        assert not any("aten::" in n for n in top_names)

        by_bucket = {row["bucket"]: row for row in bd["buckets"]}
        assert set(by_bucket) == {"GEMM", "EP P2P", "QSA", "Elementwise/Copy", "NCCL/FSDP", "Memcpy/Offload"}
        assert by_bucket["GEMM"]["cuda_ms"] == pytest.approx(2000.0)
        assert by_bucket["EP P2P"]["pct_of_wall"] == pytest.approx(20.0)
        assert by_bucket["QSA"]["pct_of_wall"] == pytest.approx(11.88, abs=0.02)

        anom_buckets = {a["bucket"] for a in bd["anomalies"]}
        assert anom_buckets == {"EP P2P", "Elementwise/Copy", "QSA", "Memcpy/Offload"}

        # Healthy GEMM-dominated step emits zero anomalies.
        healthy = bench.aggregate_gpu_kernel_breakdown(
            [
                SimpleNamespace(
                    key="nvjet_sm100_tst_128x256_64x6_2x1_2cta_v_bz_NNT",
                    device_type="DeviceType.CUDA",
                    self_device_time_total=5_000_000.0,
                    count=1000,
                ),
                SimpleNamespace(
                    key="kernel_cutlass_kernel_invariant_kernelkernelsqwen38qsa_cute_prefillQsaForwardSm100D256",
                    device_type="DeviceType.CUDA",
                    self_device_time_total=300_000.0,
                    count=12,
                ),
            ],
            wall_ms=6000.0,
        )
        assert healthy["anomalies"] == []


class TestInkling2RealismContractsCpu:
    def test_inkling2_moe_routing_balanced_skewed_and_hot_expert_distributions(self) -> None:
        """Inkling-2 E=384, K=8 MoE routing benchmarks & router stay realistic under skew and hot experts."""
        torch = pytest.importorskip("torch")
        from invariant_kernel.kernels.inkling2.moe import (
            INKLING2_LOCAL_SM100_MOE,
            INKLING2_MOE_NUM_EXPERTS,
            INKLING2_MOE_TOP_K,
        )
        from invariant_kernel.kernels.inkling2.router import inkling2_moe_router
        from tools.kernel_benchmark._bases import make_moe_routing

        experts = INKLING2_MOE_NUM_EXPERTS  # 384
        top_k = INKLING2_MOE_TOP_K  # 8
        tokens = 4096
        mean_load = (tokens * top_k) / float(experts)

        # 1. Balanced uniform distribution: unique top-8 IDs, low imbalance, all 384 experts active.
        u_ids, u_rw = make_moe_routing("uniform", tokens, 42, experts=experts, top_k=top_k)
        assert tuple(u_ids.shape) == (tokens, top_k)
        assert int(u_ids.min().item()) >= 0 and int(u_ids.max().item()) < experts
        u_sorted = torch.sort(u_ids, dim=-1).values
        assert bool((u_sorted[:, 1:] > u_sorted[:, :-1]).all()), "duplicate expert IDs in uniform routing"
        assert torch.allclose(u_rw.sum(dim=-1), torch.ones(tokens), atol=1e-5)
        u_counts = torch.bincount(u_ids.reshape(-1).long(), minlength=experts)
        assert int((u_counts > 0).sum().item()) == experts
        assert float(u_counts.max().item()) / mean_load < 1.8

        # 2. Zipf-skewed distribution (zipf=1.1): genuine heavy-tailed imbalance (never trivially flat).
        s_ids, s_rw = make_moe_routing("skewed", tokens, 42, experts=experts, top_k=top_k, zipf=1.1)
        s_sorted = torch.sort(s_ids, dim=-1).values
        assert bool((s_sorted[:, 1:] > s_sorted[:, :-1]).all()), "duplicate expert IDs in skewed routing"
        assert torch.allclose(s_rw.sum(dim=-1), torch.ones(tokens), atol=1e-5)
        s_counts = torch.bincount(s_ids.reshape(-1).long(), minlength=experts)
        assert float(s_counts.max().item()) / mean_load > 4.0
        top10_share = float(torch.topk(s_counts, k=experts // 10).values.sum().item()) / float(tokens * top_k)
        assert top10_share > 0.40, f"Zipf-1.1 top-10% expert share too flat: {top10_share:.3f}"

        # 3. Empty-50% / hot-expert stress across full E=384 and EP=8 local slice (E_local=48).
        e_ids, _ = make_moe_routing("skewed", tokens, 42, experts=experts // 2, top_k=top_k, zipf=1.3)
        e_ids = (e_ids * 2).to(torch.int32)
        e_counts = torch.bincount(e_ids.reshape(-1).long(), minlength=experts)
        assert int((e_counts == 0).sum().item()) >= experts // 2
        assert float(e_counts.max().item()) / mean_load > 6.0
        assert experts % INKLING2_LOCAL_SM100_MOE.local_experts == 0

        # 4. Live Inkling-2 router handles both balanced and extreme hot-expert correction biases cleanly.
        gen = torch.Generator(device="cpu").manual_seed(77)
        x = (torch.randn((64, 64), generator=gen, dtype=torch.float32) * 0.25).bfloat16()
        w = (torch.randn((experts, 64), generator=gen, dtype=torch.float32) * 0.05).bfloat16()
        bal_bias = torch.zeros((experts,), dtype=torch.float32)
        w_bal, ids_bal = inkling2_moe_router(x, w, bal_bias, top_k=top_k)
        assert tuple(ids_bal.shape) == (64, top_k) and torch.isfinite(w_bal).all()
        assert bool((torch.sort(ids_bal, dim=-1).values[:, 1:] > torch.sort(ids_bal, dim=-1).values[:, :-1]).all())

        hot_bias = torch.zeros((experts,), dtype=torch.float32)
        hot_bias[:top_k] = 10.0
        w_hot, ids_hot = inkling2_moe_router(x, w, hot_bias, top_k=top_k)
        assert torch.isfinite(w_hot).all()
        assert set(ids_hot.reshape(-1).tolist()) == set(range(top_k))

    def test_inkling2_campaign_realism_and_recipe_settings(self) -> None:
        """inkling2.toml declares realistic controls, baselines, and full 10-family geometry; recipes stay safe."""
        from tools.kernel_benchmark import campaign

        toml_path = REPO_ROOT / "tools" / "kernel_benchmark" / "campaigns" / "inkling2.toml"
        cfg = campaign.load_config(toml_path)
        assert cfg["campaign"]["name"] == "inkling2_small_594b"
        assert cfg["campaign"]["aa_band"] == [0.985, 1.015]
        assert cfg["campaign"]["known_2x_band"] == [0.475, 0.525]

        by_name = {f["name"]: f for f in cfg["families"]}
        expected_families = {
            "inkling2_rms_norm",
            "inkling2_swa_attention",
            "inkling2_full_attention",
            "inkling2_sconv",
            "inkling2_attn_res",
            "inkling2_moe_route",
            "inkling2_moe",
            "inkling2_linear",
            "inkling2_vision",
            "inkling2_selected_head",
        }
        assert expected_families.issubset(set(by_name)), (
            f"Missing Inkling-2 families in inkling2.toml: {sorted(expected_families - set(by_name))}"
        )
        for name in expected_families:
            fam = by_name[name]
            assert fam["model"] == "inkling2"
            assert fam["controls"] == ["aa", "known_2x"]
            assert fam["controls_first"] is True

        rms = by_name["inkling2_rms_norm"]
        assert rms["enabled"] is True
        assert set(rms["baselines"]) >= {"liger_rms", "quack_rms"}
        assert rms["concurrencies"][0] == 1 and rms["concurrencies"][-1] >= 256

        moe_fam = by_name["inkling2_moe"]
        for tok in ("E=384", "E_local=48", "K=8", "H=4608", "I=2304", "SiTU"):
            assert tok in moe_fam["baseline_name"], (tok, moe_fam["baseline_name"])

        # Model profile & 8-GPU Tier-B recipe guardrails (frozen ViT, BF16 KV cache, FULL_AND_PIECEWISE, no async offload).
        model_cfg = yaml.safe_load((REPO_ROOT / "configs/rl/models/inkling2.yaml").read_text(encoding="utf-8"))
        assert model_cfg["actor_rollout_ref"]["actor"]["freeze_vision_tower"] is True
        vllm_kw = model_cfg["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]
        assert vllm_kw["kv_cache_dtype"] == "bfloat16"
        assert vllm_kw["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"
        for arm in ("native_veomni", "invariant_veomni"):
            veomni_arm = model_cfg["_arm_overrides"][arm]["actor_rollout_ref"]["actor"]["veomni"]
            assert veomni_arm["enable_async_activation_offload"] is False
            assert veomni_arm["expert_parallel_size"] == 8
        fp8_vllm = model_cfg["_arm_overrides"]["invariant_veomni_fp8"]["actor_rollout_ref"]["rollout"]["engine_kwargs"]["vllm"]
        assert fp8_vllm["additional_config"]["inkling2_fp8_w8a8"] is True

        tierb_cfg = yaml.safe_load(
            (REPO_ROOT / "configs/rl/recipes/inkling2_small_tierb_8gpu.yaml").read_text(encoding="utf-8")
        )
        tierb_v = tierb_cfg["actor_rollout_ref"]["actor"]["veomni"]
        assert tierb_v["enable_async_activation_offload"] is False
        assert tierb_v["expert_parallel_size"] == 8
        assert tierb_v["fsdp_size"] == 8


# ---------------------------------------------------------------------------
# Layer 1 GPU Cliff Guardrail Tests (@pytest.mark.full — 1x SM100/B200 GPU)
# ---------------------------------------------------------------------------


def _gpu_bench_ms(torch, fn, *, warmup: int = 3, iters: int = 10) -> float:
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    samples: list[float] = []
    for _ in range(iters):
        e0 = torch.cuda.Event(enable_timing=True)
        e1 = torch.cuda.Event(enable_timing=True)
        e0.record()
        fn()
        e1.record()
        torch.cuda.synchronize()
        samples.append(float(e0.elapsed_time(e1)))
    samples.sort()
    return samples[len(samples) // 2]


@pytest.mark.full
class TestCrossModelKernelCliffsGpu:
    @pytest.mark.parametrize("model_name,hq,hv", [("qwen35", 16, 32), ("qwen38", 16, 48)])
    def test_gdn_packed_varlen_and_ragged_cliffs_bounded(self, model_name: str, hq: int, hv: int) -> None:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for @pytest.mark.full kernel cliff test")

        from invariant_kernel.kernels.gdn import ops as gdn_ops

        class _Ctx:
            state_mode = "bf16"
            backward_mode = "fla"

            def save_for_backward(self, *tensors):
                self.saved_tensors = tensors

        dev = torch.device("cuda")
        total = 32768
        q = torch.randn((1, total, hq, 128), device=dev, dtype=torch.bfloat16)
        k = torch.randn((1, total, hq, 128), device=dev, dtype=torch.bfloat16)
        v = torch.randn((1, total, hv, 128), device=dev, dtype=torch.bfloat16)
        a = torch.randn((1, total, hv), device=dev, dtype=torch.bfloat16)
        b = torch.randn((1, total, hv), device=dev, dtype=torch.bfloat16)
        a_log = torch.randn((hv,), device=dev, dtype=torch.float32) * 0.1 - 1.0
        dt_bias = torch.randn((hv,), device=dev, dtype=torch.float32) * 0.1
        do = torch.randn((1, total, hv, 128), device=dev, dtype=torch.bfloat16)

        def _measure(lens: list[int]) -> tuple[float, float]:
            cu_vals = [0]
            for s in lens:
                cu_vals.append(cu_vals[-1] + s)
            cu = torch.tensor(cu_vals, dtype=torch.int32, device=dev)

            def _fwd():
                ctx = _Ctx()
                return gdn_ops._GdnNativeChunkSyncedAutograd.forward(ctx, q, k, v, a, b, a_log, dt_bias, cu, 64)

            ms_f = _gpu_bench_ms(torch, _fwd)
            ctx0 = _Ctx()
            gdn_ops._GdnNativeChunkSyncedAutograd.forward(ctx0, q, k, v, a, b, a_log, dt_bias, cu, 64)
            ms_b = _gpu_bench_ms(torch, lambda: gdn_ops._GdnNativeChunkSyncedAutograd.backward(ctx0, do))
            return ms_f, ms_b

        f_1x32k, b_1x32k = _measure([32768])
        f_8x4k, b_8x4k = _measure([4096] * 8)
        f_rag, b_rag = _measure([193, 4097, 8193, 20285])

        assert (f_8x4k / f_1x32k) <= GDN_PACKED_VARLEN_MAX_RATIO, f"{model_name} GDN 8x4K fwd cliff"
        assert (b_8x4k / b_1x32k) <= GDN_PACKED_VARLEN_MAX_RATIO, f"{model_name} GDN 8x4K bwd cliff"
        assert (f_rag / f_1x32k) <= GDN_RAGGED_MAX_RATIO, f"{model_name} GDN ragged fwd cliff"
        assert (b_rag / b_1x32k) <= GDN_RAGGED_MAX_RATIO, f"{model_name} GDN ragged bwd cliff"

    def test_gemma4_swa_and_global_packed_and_plus1_cliffs_bounded(self) -> None:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for @pytest.mark.full kernel cliff test")

        from invariant_kernel.kernels.gemma4.swa import backward_cute as g4_swa_b, fused as g4_swa_f

        dev = torch.device("cuda")
        base_f = base_b = None
        for bsz, seqlen in ((1, 32768), (8, 4096), (4, 8193)):
            q = torch.randn((bsz, 16, seqlen, 256), device=dev, dtype=torch.bfloat16)
            k = torch.randn((bsz, 8, seqlen, 256), device=dev, dtype=torch.bfloat16)
            v = torch.randn((bsz, 8, seqlen, 256), device=dev, dtype=torch.bfloat16)
            do = torch.randn((bsz, 16, seqlen, 256), device=dev, dtype=torch.bfloat16)
            ms_f = _gpu_bench_ms(torch, lambda: g4_swa_f.gemma4_swa_contiguous_fused_forward(q, k, v, scale=1.0))
            o0, lse0, _ = g4_swa_f.gemma4_swa_contiguous_fused_forward(q, k, v, scale=1.0)
            ms_b = _gpu_bench_ms(torch, lambda: g4_swa_b.gemma4_swa_backward_cute(q, k, v, o0, lse0, do))
            if base_f is None:
                base_f, base_b = ms_f, ms_b
            else:
                assert (ms_f / base_f) <= FA4_SWA_PACKED_MAX_RATIO, f"Gemma4 SWA fwd cliff at {bsz}x{seqlen}"
                assert (ms_b / base_b) <= FA4_SWA_PACKED_MAX_RATIO, f"Gemma4 SWA bwd cliff at {bsz}x{seqlen}"

    def test_qwen35_fa4_packed_varlen_vs_stock_bounded(self) -> None:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for @pytest.mark.full kernel cliff test")

        from flash_attn.cute import interface as fa4_iface
        from invariant_kernel.integrations.transformers.qwen3_5.attention_fa4 import (
            Qwen35FA4RaggedAttention,
        )

        dev = torch.device("cuda")
        total = 32768
        q = torch.randn((total, 16, 256), device=dev, dtype=torch.bfloat16)
        k = torch.randn((total, 2, 256), device=dev, dtype=torch.bfloat16)
        v = torch.randn((total, 2, 256), device=dev, dtype=torch.bfloat16)
        gate = torch.randn((total, 16, 256), device=dev, dtype=torch.bfloat16)
        runner = Qwen35FA4RaggedAttention(dev)

        for lens in ([32768], [4096] * 8, [193, 4097, 8193, 20285]):
            cu_vals = [0]
            for s in lens:
                cu_vals.append(cu_vals[-1] + s)
            cu = torch.tensor(cu_vals, dtype=torch.int32, device=dev)
            max_l = max(lens)
            ms_cand = _gpu_bench_ms(torch, lambda: runner.run(q, k, v, gate, cu, return_aux=True, lengths=lens))
            ms_stock = _gpu_bench_ms(
                torch,
                lambda: fa4_iface._flash_attn_fwd(
                    q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=max_l, max_seqlen_k=max_l,
                    softmax_scale=1.0 / 16.0, causal=True, return_lse=True,
                ),
            )
            assert (ms_cand / ms_stock) <= QWEN35_FA4_PACKED_VS_STOCK_MAX_RATIO, (
                f"Qwen3.5 FA4 packed varlen cliff at {lens}: {ms_cand:.3f}ms vs stock {ms_stock:.3f}ms"
            )

    @pytest.mark.parametrize(
        "model_name,experts,top_k,hidden,inter",
        [
            ("qwen38", 512, 10, 2560, 640),
            ("qwen35", 256, 8, 2048, 512),
            ("gemma4", 128, 8, 2816, 704),
            ("inkling2", 48, 8, 4608, 2304),
        ],
    )
    def test_moe_skewed_and_empty_expert_cliffs_bounded(
        self,
        model_name: str,
        experts: int,
        top_k: int,
        hidden: int,
        inter: int,
    ) -> None:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for @pytest.mark.full kernel cliff test")

        from tools.kernel_benchmark._bases import make_moe_routing
        from invariant_kernel.kernels.common.moe import (
            sm100_swiglu as sm100_moe,
            sm100_swiglu_backward as sm100_moe_bwd,
        )
        from invariant_kernel.kernels.gemma4.moe import (
            backward_gather as g4_moe_bwd,
            moe as g4_moe,
        )

        dev = torch.device("cuda")
        tokens = 16384
        x = torch.randn((tokens, hidden), device=dev, dtype=torch.bfloat16)
        dy = torch.randn((tokens, hidden), device=dev, dtype=torch.bfloat16)
        w13 = torch.randn((experts, 2 * inter, hidden), device=dev, dtype=torch.bfloat16) * 0.02
        w2 = torch.randn((experts, hidden, inter), device=dev, dtype=torch.bfloat16) * 0.02

        def _measure_routing(ids_cpu, rw_cpu) -> tuple[float, float]:
            ids_d = ids_cpu.to(dev)
            if model_name == "gemma4":
                rw_d = rw_cpu.to(dev, dtype=torch.float32)
                ms_f = _gpu_bench_ms(torch, lambda: g4_moe.gemma4_moe_forward_with_state(x, w13, w2, rw_d, ids_d))
                _, st = g4_moe.gemma4_moe_forward_with_state(x, w13, w2, rw_d, ids_d)
                ms_b = _gpu_bench_ms(
                    torch, lambda: g4_moe_bwd.gemma4_moe_gather_backward_from_state(st, dy, dw_dtype=torch.bfloat16)
                )
            elif model_name == "inkling2":
                rw_d = rw_cpu.to(dev, dtype=torch.float32)
                fwd_kw = {
                    "activation": sm100_moe.W13_ACTIVATION_SITU,
                    "gate_softcap": sm100_moe.INKLING2_GATE_SOFTCAP,
                    "up_softcap": sm100_moe.INKLING2_UP_SOFTCAP,
                }
                bwd_kw = {
                    "act": "situ",
                    "gate_softcap": sm100_moe.INKLING2_GATE_SOFTCAP,
                    "up_softcap": sm100_moe.INKLING2_UP_SOFTCAP,
                }
                ms_f = _gpu_bench_ms(
                    torch, lambda: sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13, w2, rw_d, ids_d, **fwd_kw)
                )
                _, st = sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13, w2, rw_d, ids_d, **fwd_kw)
                ms_b = _gpu_bench_ms(
                    torch,
                    lambda: sm100_moe_bwd.sm100_swiglu_moe_backward_from_state(
                        st, dy, dw_dtype=torch.bfloat16, droute_dtype=torch.float32, release_state=False, **bwd_kw
                    ),
                )
            else:
                rw_d = rw_cpu.to(dev, dtype=torch.bfloat16)
                ms_f = _gpu_bench_ms(
                    torch, lambda: sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13, w2, rw_d, ids_d)
                )
                _, st = sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13, w2, rw_d, ids_d)
                ms_b = _gpu_bench_ms(
                    torch,
                    lambda: sm100_moe_bwd.sm100_swiglu_moe_backward_from_state(
                        st, dy, dw_dtype=torch.bfloat16, droute_dtype=torch.bfloat16, release_state=False
                    ),
                )
            return ms_f, ms_b

        u_ids, u_rw = make_moe_routing("uniform", tokens, 42, experts=experts, top_k=top_k)
        s_ids, s_rw = make_moe_routing("skewed", tokens, 42, experts=experts, top_k=top_k, zipf=1.1)
        e_ids, e_rw = make_moe_routing("skewed", tokens, 42, experts=experts // 2, top_k=top_k, zipf=1.3)
        e_ids = (e_ids * 2).to(torch.int32)

        uf, ub = _measure_routing(u_ids, u_rw)
        sf, sb = _measure_routing(s_ids, s_rw)
        ef, eb = _measure_routing(e_ids, e_rw)

        assert (sf / uf) <= MOE_SKEWED_MAX_RATIO, f"{model_name} MoE skewed fwd cliff ({sf/uf:.2f}x)"
        assert (sb / ub) <= MOE_SKEWED_MAX_RATIO, f"{model_name} MoE skewed bwd cliff ({sb/ub:.2f}x)"
        assert (ef / uf) <= MOE_SKEWED_MAX_RATIO, f"{model_name} MoE empty50 fwd cliff ({ef/uf:.2f}x)"
        assert (eb / ub) <= MOE_SKEWED_MAX_RATIO, f"{model_name} MoE empty50 bwd cliff ({eb/ub:.2f}x)"

    def test_inkling2_moe_fp8_skewed_and_empty_expert_cliffs_bounded(self) -> None:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for @pytest.mark.full kernel cliff test")

        from invariant_kernel.kernels.inkling2 import moe as ink_moe
        from tools.kernel_benchmark._bases import make_moe_routing

        dev = torch.device("cuda")
        experts, top_k, hidden, inter = 48, 8, 4608, 2304
        tokens = 16384
        x = torch.randn((tokens, hidden), device=dev, dtype=torch.bfloat16)
        w13 = torch.randn((experts, 2 * inter, hidden), device=dev, dtype=torch.bfloat16) * 0.02
        w2 = torch.randn((experts, hidden, inter), device=dev, dtype=torch.bfloat16) * 0.02
        (w13_fp8, w13_sc), (w2_fp8, w2_sc) = ink_moe.fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)

        def _measure(ids_cpu, rw_cpu) -> float:
            ids_d = ids_cpu.to(dev)
            rw_d = rw_cpu.to(dev, dtype=torch.float32)
            return _gpu_bench_ms(
                torch,
                lambda: ink_moe.inkling2_moe_forward(
                    x, w13_fp8, w2_fp8, rw_d, ids_d,
                    fp8_w8a8=True, use_ue8m0=True, gate_up_scale=w13_sc, down_scale=w2_sc,
                ),
            )

        u_ids, u_rw = make_moe_routing("uniform", tokens, 42, experts=experts, top_k=top_k)
        s_ids, s_rw = make_moe_routing("skewed", tokens, 42, experts=experts, top_k=top_k, zipf=1.1)
        e_ids, e_rw = make_moe_routing("skewed", tokens, 42, experts=experts // 2, top_k=top_k, zipf=1.3)
        e_ids = (e_ids * 2).to(torch.int32)

        uf = _measure(u_ids, u_rw)
        sf = _measure(s_ids, s_rw)
        ef = _measure(e_ids, e_rw)
        assert (sf / uf) <= MOE_SKEWED_MAX_RATIO, f"inkling2 FP8 MoE skewed fwd cliff ({sf/uf:.2f}x)"
        assert (ef / uf) <= MOE_SKEWED_MAX_RATIO, f"inkling2 FP8 MoE empty50 fwd cliff ({ef/uf:.2f}x)"

    def test_qwen38_qsa_heterogeneous_route_cliff_target_gate(self) -> None:
        torch = pytest.importorskip("torch")
        if not torch.cuda.is_available():
            pytest.skip("CUDA required for @pytest.mark.full kernel cliff test")

        from invariant_kernel.kernels.qwen38.qsa import contiguous as qsa_c

        dev = torch.device("cuda")
        length = 32768
        q = torch.randn((length, 24, 256), device=dev, dtype=torch.bfloat16)
        k = torch.randn((length, 2, 256), device=dev, dtype=torch.bfloat16)
        v = torch.randn((length, 2, 256), device=dev, dtype=torch.bfloat16)
        gate = torch.randn((length, 24, 256), device=dev, dtype=torch.bfloat16)
        r_homo, _ = qwen38_qsa._build_sink_window_routes(torch, length, dev)
        r_het, _ = qwen38_qsa._build_heterogeneous_routes(torch, length, dev)

        ms_homo = _gpu_bench_ms(
            torch,
            lambda: qsa_c.qwen38_qsa_fixed_sparse_contiguous_attention(
                q, k, v, r_homo, gate=gate, scale=qwen38_qsa.SCALE, return_aux=True
            ),
        )
        ms_het = _gpu_bench_ms(
            torch,
            lambda: qsa_c.qwen38_qsa_fixed_sparse_contiguous_attention(
                q, k, v, r_het, gate=gate, scale=qwen38_qsa.SCALE, return_aux=True
            ),
        )
        assert (ms_het / ms_homo) <= QSA_HETERO_CLIFF_MAX_RATIO, (
            f"QSA heterogeneous fwd cliff: {ms_het:.2f}ms vs homogeneous {ms_homo:.2f}ms "
            f"({ms_het / ms_homo:.2f}x > {QSA_HETERO_CLIFF_MAX_RATIO:.1f}x target)"
        )
