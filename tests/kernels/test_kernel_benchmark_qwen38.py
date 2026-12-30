# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contract tests for the Qwen3.8-Flash-Next kernel-vs-OSS benchmark suite."""
from __future__ import annotations

import json
from pathlib import Path
import re
import types

import pytest

from _kbench_helpers import (
    BENCH_DIR,
    REPO_ROOT,
    assert_no_module_level_imports,
    dry_run_args,
    dry_run_host,
    stub_full_site_and_fla as _stub_site_and_fla,
)
from tools.kernel_benchmark import (
    adapters,
    campaign,
    contract,
    coverage,
    manifests,
    qwen38_gdn,
    qwen38_gr,
    qwen38_head,
    qwen38_leaves,
    qwen38_linear,
    qwen38_moe,
    qwen38_o_proj,
    qwen38_qsa,
    registry,
    runner,
)

QWEN38_FAMILIES = (
    "rms_norm",
    "linear",
    "o_projection",
    "gated_residual",
    "moe",
    "gdn",
    "qsa",
    "selected_head",
    "moe_route",
    "rope",
)


def test_qwen38_modules_have_no_module_level_torch_or_vllm_imports():
    names = (
        "qwen38_gdn.py",
        "qwen38_gr.py",
        "qwen38_head.py",
        "qwen38_leaves.py",
        "qwen38_linear.py",
        "qwen38_moe.py",
        "qwen38_o_proj.py",
        "qwen38_qsa.py",
    )
    for name in names:
        src = (BENCH_DIR / name).read_text()
        assert "BATCH_INVARIANT_" not in src, f"{name} must not toggle BATCH_INVARIANT_* env switches"
        assert "environ.setdefault" not in src and "environ[" not in src, f"{name} must not mutate os.environ"
    assert_no_module_level_imports([BENCH_DIR / name for name in names], ("torch", "vllm"))


def test_qwen38_moe_single_pass_with_state_contract():
    torch = pytest.importorskip("torch")
    calls = []

    sm100_moe = types.SimpleNamespace(
        _patch_quack_sm100=lambda: calls.append(("patch",)),
        sm100_cast_expert_weights_bf16=lambda w13, w2: (
            calls.append(("cast",)) or (w13.to(torch.bfloat16), w2.to(torch.bfloat16))
        ),
        sm100_swiglu_moe_forward=lambda x, w13, w2, weights, ids: (
            calls.append(("fwd", w13.dtype)) or torch.zeros_like(x)
        ),
        sm100_swiglu_moe_forward_with_state=lambda x, w13, w2, weights, ids: (
            calls.append(("fwd_state", w13.dtype)) or (torch.zeros_like(x), {"saved": True})
        ),
    )
    bwd_mod = types.SimpleNamespace(
        sm100_swiglu_moe_backward_from_state=lambda state, dy, *, dw_dtype, droute_dtype, release_state=False: (
            calls.append(("bwd_state", dw_dtype, droute_dtype, release_state, state["saved"]))
            or (
                torch.zeros_like(dy),
                torch.zeros((2, 4, 4), dtype=dw_dtype),
                torch.zeros((2, 4, 2), dtype=dw_dtype),
                torch.zeros((dy.shape[0], 10), dtype=droute_dtype),
            )
        ),
    )
    named = {
        "sm100_swiglu": sm100_moe,
        "moe_complete": types.SimpleNamespace(QWEN38_COMPLETE_SM100_MOE=True),
        "moe": types.SimpleNamespace(),
        "sm100_swiglu_backward": bwd_mod,
    }
    inputs = {
        "x": torch.zeros((4, 2560), dtype=torch.bfloat16),
        "w13": torch.zeros((2, 4, 4), dtype=torch.float32),
        "w2": torch.zeros((2, 4, 2), dtype=torch.float32),
        "ids": torch.zeros((4, 10), dtype=torch.int32),
        "weights": torch.zeros((4, 10), dtype=torch.float32),
        "dy": torch.zeros((4, 2560), dtype=torch.bfloat16),
    }

    # F_inference: single-pass 512E forward, no cast.
    calls.clear()
    run_inf = qwen38_moe.bind_candidate("F_inference", named, {**inputs, "w13": inputs["w13"].bfloat16(), "w2": inputs["w2"].bfloat16()}, {})
    assert len(run_inf()) == 1
    assert [c[0] for c in calls if c[0] != "patch"] == ["fwd"]

    # B: pre-casts and builds state0 outside timed body; timed body runs backward_from_state(release_state=False) only.
    calls.clear()
    run_b = qwen38_moe.bind_candidate("B", named, inputs, {})
    assert [c[0] for c in calls] == ["cast", "fwd_state"]
    assert run_b._saved_state == {"saved": True}
    calls.clear()
    outs_b = run_b()
    assert len(outs_b) == 4
    assert calls == [("bwd_state", torch.bfloat16, torch.bfloat16, False, True)]

    # F+B: single wire() cast, forward_with_state, backward_from_state(release_state=True).
    calls.clear()
    run_fb = qwen38_moe.bind_candidate("F+B", named, inputs, route := {})
    assert calls == []
    outs_fb = run_fb()
    assert len(outs_fb) == 5
    assert calls == [
        ("cast",),
        ("fwd_state", torch.bfloat16),
        ("bwd_state", torch.bfloat16, torch.bfloat16, True, True),
    ]
    assert route["configuration"]["with_state"] is True
    assert route["configuration"]["quack_cutoff"] == 512

    # Runtime token-cap guard matches QWEN38_MOE_CALL_CAP (83886).
    over_cap = {**inputs, "x": torch.empty((qwen38_moe.QWEN38_MOE_CALL_CAP + 1, 1), dtype=torch.bfloat16)}
    with pytest.raises(qwen38_moe.Unsupported, match=str(qwen38_moe.QWEN38_MOE_CALL_CAP)):
        qwen38_moe.bind_candidate("F_inference", named, over_cap, {})


def test_qwen38_gdn_candidate_training_cu_seqlens_and_output_shape():
    torch = pytest.importorskip("torch")
    from tools.kernel_benchmark import gdn as qwen35_gdn

    t, hq, hv, hd = 64, 16, 48, 128
    conv_d = (2 * hq + hv) * hd
    seen_cu_ptrs = []
    seen_mixed_ids = []

    class _FakeGdnNativeChunkSyncedMixedAutograd:
        @staticmethod
        def forward(ctx, mixed, a, b, a_log, dt_bias, Hk, Hv, cu, chunk_size):
            assert mixed.shape == (t, conv_d)
            assert (Hk, Hv) == (hq, hv)
            assert chunk_size == qwen38_gdn.CHUNK
            seen_cu_ptrs.append(id(cu))
            seen_mixed_ids.append(id(mixed))
            ctx.save_for_backward(mixed, a, b, a_log, dt_bias)
            ctx.cu_seqlens = cu
            ctx.chunk_size = chunk_size
            ctx.mark_non_differentiable(cu)
            ctx.set_materialize_grads(False)
            # Real _GdnNativeChunkSyncedMixedAutograd.forward returns a single [1, T, hv, HD] tensor.
            return torch.zeros((1, t, hv, hd), dtype=torch.bfloat16)

        @staticmethod
        def backward(ctx, do):
            assert do.shape == (1, t, hv, hd)
            mixed, a, b, a_log, dt_bias = ctx.saved_tensors
            return (
                torch.zeros_like(mixed),
                torch.zeros_like(a),
                torch.zeros_like(b),
                torch.zeros_like(a_log),
                torch.zeros_like(dt_bias),
                None,
                None,
                None,
                None,
            )

    ops_mod = types.ModuleType("invariant_kernel.kernels.gdn.ops")
    ops_mod._GdnNativeChunkSyncedMixedAutograd = _FakeGdnNativeChunkSyncedMixedAutograd
    inputs = qwen38_gdn.make_gdn_inputs(
        {"instance": "scan_train", "length": t, "concurrency": 1, "mode": "F+B", "phase": "prefill"},
        seed=11,
    )

    for mode in ("F_training", "B", "F+B"):
        case = {"instance": "scan_train", "length": t, "concurrency": 1, "mode": mode, "phase": "prefill"}
        run = qwen38_gdn.bind_gdn("qwen38_gdn", case, [ops_mod], inputs, route := {})
        if mode == "B":
            assert run._saved_state[0] is inputs["y"]
        outs = run()
        expected = qwen38_gdn.expected_outputs_gdn(case, "qwen38_gdn")
        assert len(outs) == len(expected), mode
        for out_t, spec in zip(outs, expected, strict=True):
            assert list(out_t.shape) == spec["shape"], (mode, out_t.shape, spec["shape"])
            assert str(out_t.dtype) == spec["dtype"], (mode, out_t.dtype, spec["dtype"])
        if mode in ("B", "F+B"):
            qkv_outs = outs[:3] if mode == "B" else outs[1:4]
            assert (
                qkv_outs[0].untyped_storage().data_ptr()
                == qkv_outs[1].untyped_storage().data_ptr()
                == qkv_outs[2].untyped_storage().data_ptr()
            )
            assert adapters.unique_storage_bytes(qkv_outs) == t * conv_d * 2
        assert route["configuration"]["hq"] == hq and route["configuration"]["hv"] == hv
        assert route["configuration"]["glue"] == "zero-copy mixed y (no split)"

    # Verify zero-copy y pass-through and exact memoized _cu_seqlens object identity.
    expected_cu = qwen35_gdn._cu_seqlens(t, inputs["y"].device)
    assert len(seen_cu_ptrs) >= 3
    assert set(seen_cu_ptrs) == {id(expected_cu)}
    assert set(seen_mixed_ids) == {id(inputs["y"])}


def test_qwen38_gdn_flash_qla_tp4_and_train_gqa_and_report_info():
    torch = pytest.importorskip("torch")
    from tools.kernel_benchmark import gdn as qwen35_gdn

    calls = []

    def make_qla_mods(hq, hv):
        bf = torch.bfloat16

        def gdn_gate_fwd(g, A_log, dt_bias=None, output_dtype=torch.float32):
            calls.append(("gate_fwd", g.shape))
            return torch.zeros(g.shape, dtype=output_dtype)

        def gdn_gate_bwd(g, A_log, dt_bias, dyg):
            calls.append(("gate_bwd", g.shape, dyg.shape))
            return torch.zeros_like(g), torch.zeros_like(A_log), torch.zeros_like(dt_bias)

        def fused_beta_sigmoid_fwd(x, scale=1.0):
            calls.append(("beta_fwd", x.shape))
            return torch.zeros(x.shape, dtype=torch.float32)

        def fused_beta_sigmoid_bwd(x, dy, scale=1.0):
            calls.append(("beta_bwd", x.shape, dy.shape))
            return torch.zeros_like(x)

        def chunk_gated_delta_rule(q, k, v, **kw):
            calls.append(("qla_chunk", q.shape, k.shape, v.shape, kw["state_v_first"]))
            return torch.zeros(1, q.shape[1], hv, 128, dtype=bf), torch.zeros(1, hv, 128, 128, dtype=torch.float32)

        class Function:
            @staticmethod
            def forward(ctx, q, k, v, g, beta, *rest):
                calls.append(("qla_fn_fwd", q.shape, k.shape, v.shape))
                ctx.save_for_backward(q, k, v, g, beta)
                ctx.cp_cache = types.SimpleNamespace(h0=torch.zeros(2, hv, 128, 128, dtype=torch.float32))
                return torch.zeros(1, q.shape[1], hv, 128, dtype=bf), None

            @staticmethod
            def backward(ctx, do, dht):
                calls.append(("qla_fn_bwd", do.shape))
                t = do.shape[1]
                return (
                    torch.zeros(1, t, hq, 128, dtype=bf),
                    torch.zeros(1, t, hq, 128, dtype=bf),
                    torch.zeros(1, t, hv, 128, dtype=bf),
                    torch.zeros(1, t, hv, dtype=torch.float32),
                    torch.zeros(1, t, hv, dtype=torch.float32),
                    *(None,) * 11,
                )

        def _mod(name, **kw):
            m = types.ModuleType(name)
            for k, v in kw.items():
                setattr(m, k, v)
            return m

        return [
            _mod("flash_qla", __version__="0.1.3+a14dbf3"),
            _mod("flash_qla.ops.gated_delta_rule.chunk", chunk_gated_delta_rule=chunk_gated_delta_rule,
                 ChunkGatedDeltaRuleFunction=Function),
            _mod("fla.ops.gated_delta_rule.gate", gdn_gate_fwd=gdn_gate_fwd, gdn_gate_bwd=gdn_gate_bwd),
            _mod("fla.ops.common.gate", fused_beta_sigmoid_fwd=fused_beta_sigmoid_fwd,
                 fused_beta_sigmoid_bwd=fused_beta_sigmoid_bwd),
        ]

    # 1. Decode raises Unsupported
    dec_case = {"instance": "scan_rollout_tp4", "length": 1, "concurrency": 4, "mode": "F_inference", "phase": "decode"}
    with pytest.raises(qwen38_gdn.Unsupported, match="chunked prefill F/B only"):
        qwen38_gdn.bind_gdn("flash_qla_gdn", dec_case, make_qla_mods(4, 12), {}, {})

    # 2. TP4 rollout F_inference prefill: native GQA Hq=4, Hv=12 (no repeat_interleave)
    calls.clear()
    tp4_case = {"instance": "scan_rollout_tp4", "length": 64, "concurrency": 1, "mode": "F_inference", "phase": "prefill"}
    tp4_in = qwen38_gdn.make_gdn_inputs(tp4_case, seed=5)
    o, st = qwen38_gdn.bind_gdn("flash_qla_gdn", tp4_case, make_qla_mods(4, 12), tp4_in, route_tp4 := {})()
    assert o.shape == (64, 12, 128) and st.shape == (1, 12, 128, 128)
    assert calls[-1] == ("qla_chunk", (1, 64, 4, 128), (1, 64, 4, 128), (1, 64, 12, 128), True)
    assert route_tp4["configuration"]["hq"] == 4 and route_tp4["configuration"]["hv"] == 12
    assert (qwen35_gdn.HQ, qwen35_gdn.HV, qwen35_gdn.CONV_D) == (16, 32, 8192)

    # 3. Full-head training (Hq=16, Hv=48): F_training, stateful B (with _saved_state), and F+B
    train_mods = make_qla_mods(16, 48)
    for mode in ("F_training", "B", "F+B"):
        calls.clear()
        tr_case = {"instance": "scan_train", "length": 64, "concurrency": 1, "mode": mode, "phase": "prefill"}
        tr_in = qwen38_gdn.make_gdn_inputs(tr_case, seed=5)
        run = qwen38_gdn.bind_gdn("flash_qla_gdn", tr_case, train_mods, tr_in, {})
        if mode == "B":
            assert [c[0] for c in calls] == ["gate_fwd", "beta_fwd", "qla_fn_fwd"]
            assert getattr(run, "_saved_state", None) is not None
            calls.clear()
        outs = run()
        expected = qwen38_gdn.expected_outputs_gdn(tr_case, "flash_qla_gdn")
        assert len(outs) == len(expected)
        for out_t, spec in zip(outs, expected, strict=True):
            assert list(out_t.shape) == spec["shape"] and str(out_t.dtype) == spec["dtype"]
    assert (qwen35_gdn.HQ, qwen35_gdn.HV, qwen35_gdn.CONV_D) == (16, 32, 8192)

    # 4. Report info: flash_qla_gdn never carries FLA backward reuse note; fla_gdn does.
    fam = {"baseline_name": "FLA @ebf3a0cf"}
    info_qla = qwen38_gdn.report_info(fam=fam, instance="scan_train", mode="F+B", phase="prefill", baseline="flash_qla_gdn")
    info_fla = qwen38_gdn.report_info(fam=fam, instance="scan_train", mode="F+B", phase="prefill", baseline="fla_gdn")
    assert info_qla["reuse"] is None and "FlashQLA" in info_qla["blurb"]
    assert info_fla["reuse"] == qwen35_gdn.GDN_BWD_NOTE


def test_qwen38_qsa_vectorized_sink_window_routes_byte_exact():
    torch = pytest.importorskip("torch")

    def _ref_loop(length):
        routes = torch.full((length, qwen38_qsa.OUTPUT_WIDTH), -1, dtype=torch.int32)
        counts = torch.empty((length,), dtype=torch.int32)
        for q in range(length):
            if q < qwen38_qsa.TOKEN_TOPK:
                cnt = q + 1
                routes[q, :cnt] = torch.arange(cnt, dtype=torch.int32)
                counts[q] = cnt
            else:
                win_start = ((q // 128) - 14) * 128
                win_len = q - win_start + 1
                cnt = qwen38_qsa.SINK_TOKENS + win_len
                routes[q, :qwen38_qsa.SINK_TOKENS] = torch.arange(qwen38_qsa.SINK_TOKENS, dtype=torch.int32)
                routes[q, qwen38_qsa.SINK_TOKENS:cnt] = torch.arange(win_start, q + 1, dtype=torch.int32)
                counts[q] = cnt
        return routes, counts

    assert "for q in range(length):" not in (BENCH_DIR / "qwen38_qsa.py").read_text()
    for length in (64, 512, 2048, 2049, 4096):
        vec_r, vec_c = qwen38_qsa._build_sink_window_routes(torch, length, "cpu")
        ref_r, ref_c = _ref_loop(length)
        assert torch.equal(vec_r, ref_r), f"routes mismatch at L={length}"
        assert torch.equal(vec_c, ref_c), f"counts mismatch at L={length}"


def test_qwen38_head_4_gemm_fb_and_precast_b_symmetry():
    torch = pytest.importorskip("torch")
    v_small, h_small = 128, 32
    events = []

    class _TrackedWeight(torch.Tensor):
        def to(self, *args, **kwargs):
            events.append(("weight_to",))
            return super().to(*args, **kwargs).as_subclass(torch.Tensor)

    w_fp32 = torch.zeros((v_small, h_small), dtype=torch.float32).as_subclass(_TrackedWeight)
    d = {
        "x": torch.zeros((8, h_small), dtype=torch.bfloat16),
        "weight": w_fp32,
        "labels": torch.zeros((8,), dtype=torch.int64),
        "dlp": torch.ones((8,), dtype=torch.float32),
    }

    def mp_fn(xc, wt, block_k=128):
        assert block_k == 128
        events.append(("mp_gemm", xc.shape[0]))
        return torch.zeros((xc.shape[0], v_small), dtype=torch.bfloat16)

    named = {
        "training_vision": types.SimpleNamespace(matmul_persistent=mp_fn),
        "log_softmax": types.SimpleNamespace(
            qwen38_selected_logprobs=lambda logits, yc: torch.zeros((logits.shape[0],), dtype=torch.float32)
        ),
        "invariant_logprob": types.SimpleNamespace(
            _InvariantSelectedLogprobs=types.SimpleNamespace(
                backward=lambda ctx, dlp: (torch.zeros((dlp.shape[0], v_small), dtype=torch.bfloat16), None)
            )
        ),
    }
    def mock_mm(a, b, out=None):
        events.append(("mm_gemm",))
        res = (a.float() @ b.float()).to(a.dtype)
        if out is not None:
            out.copy_(res)
            return out
        return res

    def mock_addmm(inp, mat1, mat2, *, out_dtype=None, out=None):
        events.append(("addmm_gemm",))
        res = inp + (mat1.float() @ mat2.float())
        if out is not None:
            out.copy_(res)
            return out
        return res

    torch_proxy = types.SimpleNamespace(
        bfloat16=torch.bfloat16,
        float32=torch.float32,
        empty=torch.empty,
        empty_like=torch.empty_like,
        zeros=torch.zeros,
        mm=mock_mm,
        addmm=mock_addmm,
    )

    saved_vh = (qwen38_head.V, qwen38_head.H)
    qwen38_head.V, qwen38_head.H = v_small, h_small
    try:
        # Mode B: weight cast happens once at bind time, zero casts inside timed body, 3 GEMMs in B.
        events.clear()
        run_b = qwen38_head._bind_candidate(torch_proxy, "B", named, d, {})
        assert events == [("weight_to",)]
        events.clear()
        dx, dw = run_b()
        assert dx.shape == (8, h_small) and dw.shape == (v_small, h_small)
        assert ("weight_to",) not in events
        assert [e[0] for e in events] == ["mp_gemm", "mm_gemm", "addmm_gemm"]

        # Mode F+B: single wire() cast + 4 GEMMs (fwd mp_gemm + bwd recompute mp_gemm + mm_gemm + addmm_gemm).
        events.clear()
        run_fb = qwen38_head._bind_candidate(torch_proxy, "F+B", named, d, {})
        assert events == []
        lp, dx, dw = run_fb()
        assert lp.shape == (8,) and dx.shape == (8, h_small) and dw.shape == (v_small, h_small)
        assert [e[0] for e in events] == ["weight_to", "mp_gemm", "mp_gemm", "mm_gemm", "addmm_gemm"]
    finally:
        qwen38_head.V, qwen38_head.H = saved_vh


def test_qwen38_linear_and_oproj_preallocate_output_for_graph_capture():
    torch = pytest.importorskip("torch")
    seen_lin = []

    def fake_linear_fwd(a, w, *, output=None):
        assert output is not None, "qwen38_bf16_linear_forward requires preallocated output before graph capture"
        assert output.shape == (a.shape[0], w.shape[0]) and output.dtype is torch.bfloat16
        seen_lin.append((tuple(output.shape), output.data_ptr()))
        output.zero_()
        return output

    class _FakeControlledLinear:
        @staticmethod
        def forward(ctx, x, w, fn, _allow_cpu):
            ctx.save_for_backward(x, w)
            return fn(x, w.to(torch.bfloat16))

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            return torch.zeros_like(x), torch.zeros_like(w), None, None

    q38_lin_mod = types.ModuleType("invariant_kernel.kernels.qwen38.linear")
    q38_lin_mod.qwen38_bf16_linear_forward = fake_linear_fwd
    q38_lin_mod.qwen38_fsdp_attention_output_projection = fake_linear_fwd
    fake_cl = types.ModuleType("invariant_kernel.integrations.transformers.controlled_linear")
    fake_cl.ControlledLinear = _FakeControlledLinear

    # 1. qwen38_linear (dispatch == 'attention_sm100'): F_inference, F_training, F+B
    for mode in ("F_inference", "F_training", "F+B"):
        seen_lin.clear()
        case = {"instance": "n48k2560", "mode": mode, "length": 8, "concurrency": 1}
        inputs = {
            "x": torch.zeros((8, 2560), dtype=torch.bfloat16),
            "weight": torch.zeros((48, 2560), dtype=torch.bfloat16 if mode == "F_inference" else torch.float32),
            "dy": torch.zeros((8, 48), dtype=torch.bfloat16),
        }
        run = qwen38_linear.bind_linear("qwen38_linear", case, [q38_lin_mod, fake_cl], inputs, {})
        outs = run()
        assert len(seen_lin) == 1 and seen_lin[0][0] == (8, 48)
        assert outs[0].shape == (8, 48)

    # 2. qwen38_o_proj (qwen38_fsdp_attention_output_projection): F_inference, F_training, F+B
    for mode in ("F_inference", "F_training", "F+B"):
        seen_lin.clear()
        case = {"instance": "attn_o_4leaf", "mode": mode, "length": 8, "concurrency": 1}
        inputs = {
            "x": torch.zeros((8, 6144), dtype=torch.bfloat16),
            "weight": torch.zeros((2560, 6144), dtype=torch.bfloat16 if mode == "F_inference" else torch.float32),
            "dy": torch.zeros((8, 2560), dtype=torch.bfloat16),
        }
        run = qwen38_o_proj.bind_oproj("qwen38_o_proj", case, [q38_lin_mod, fake_cl], inputs, {})
        outs = run()
        assert len(seen_lin) == 1 and seen_lin[0][0] == (8, 2560)
        assert outs[0].shape == (8, 2560)


def test_qwen38_linear_configured_ple_and_tp4_lm_head_bind(monkeypatch):
    torch = pytest.importorskip("torch")
    from invariant_kernel.kernels.qwen38 import linear_configs as real_linear_configs

    launches = []
    sm100_calls = []

    class _FakePersistentKernel:
        def __getitem__(self, grid):
            def _launch(a, b, c, bias, m, n, k, *strides, **kwargs):
                launches.append((grid, (m, n, k), kwargs["BLOCK_SIZE_K"], kwargs["HAS_BIAS"]))
                c.zero_()
            return _launch

    class _FakeControlledLinear:
        @staticmethod
        def forward(ctx, x, w, fn, _allow_cpu):
            shape = x.shape
            flat = x.reshape(-1, shape[-1]).contiguous()
            ctx.save_for_backward(flat, w)
            out = fn(flat, w.to(torch.bfloat16).contiguous())
            return out.view(*shape[:-1], out.shape[-1])

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            return torch.zeros_like(x), torch.zeros_like(w), None, None

    def _make_fake_sm100_into(tag):
        def _into(a, w, out):
            assert a.is_contiguous() and w.is_contiguous() and out.is_contiguous()
            assert tuple(out.shape) == (a.shape[0], w.shape[0]) and out.dtype is torch.bfloat16
            out.fill_(2.5)
            sm100_calls.append((tag, tuple(a.shape), tuple(w.shape), out.data_ptr()))
            return None
        return _into

    tv_mod = types.ModuleType("invariant_kernel.kernels.common.training_vision")
    tv_mod.matmul_kernel_persistent = _FakePersistentKernel()
    fake_cl = types.ModuleType("invariant_kernel.integrations.transformers.controlled_linear")
    fake_cl.ControlledLinear = _FakeControlledLinear
    sm100_mod = types.ModuleType("invariant_kernel.kernels.qwen38.linear_sm100")
    sm100_mod.run_qwen38_ple_value_sm100_linear_into = _make_fake_sm100_into("ple")
    sm100_mod.run_qwen38_tp4_head_sm100_linear_into = _make_fake_sm100_into("tp4_head")
    arch_sm100 = types.ModuleType("invariant_kernel.kernels.common.arch")
    arch_sm100.is_sm100 = lambda _dev: True
    arch_off = types.ModuleType("invariant_kernel.kernels.common.arch")
    arch_off.is_sm100 = lambda _dev: False

    # 1. Off-SM100 / CPU fallback preserves configured persistent Triton (BLOCK_K=256 / 128).
    for inst, mode, want_n, want_bk in (
        ("n2560k2560", "F_inference", 2560, 256),
        ("n2560k2560", "F_training", 2560, 256),
        ("n2560k2560", "F+B", 2560, 256),
        ("n62080k2560", "F_inference", 62080, 128),
    ):
        launches.clear()
        case = {"instance": inst, "mode": mode, "length": 8, "concurrency": 1}
        inputs = {
            "x": torch.zeros((8, 2560), dtype=torch.bfloat16),
            "weight": torch.zeros((want_n, 2560), dtype=torch.bfloat16 if mode == "F_inference" else torch.float32),
            "dy": torch.zeros((8, want_n), dtype=torch.bfloat16),
        }
        route = {}
        run = qwen38_linear.bind_linear(
            "qwen38_linear", case, [sm100_mod, arch_off, real_linear_configs, tv_mod, fake_cl], inputs, route
        )
        outs = run()
        assert len(launches) == 1
        assert launches[0][1] == (8, want_n, 2560)
        assert launches[0][2] == want_bk
        assert launches[0][3] is False
        assert outs[0].shape == (8, want_n)
        assert "qwen38_linear_config" in route["call"]

    # 2. SM100 CUDA routes to run_qwen38_ple_value_sm100_linear_into / run_qwen38_tp4_head_sm100_linear_into.
    small_cases = (
        ("n2560k2560", "F_inference", "ple", "run_qwen38_ple_value_sm100_linear_into"),
        ("n2560k2560", "F_training", "ple", "run_qwen38_ple_value_sm100_linear_into"),
        ("n2560k2560", "F+B", "ple", "run_qwen38_ple_value_sm100_linear_into"),
        ("n62080k2560", "F_inference", "tp4_head", "run_qwen38_tp4_head_sm100_linear_into"),
    )
    monkeypatch.setitem(
        qwen38_linear.QWEN38_LINEAR_SHAPES,
        "n62080k2560",
        {**qwen38_linear.QWEN38_LINEAR_SHAPES["n62080k2560"], "n": 64, "k": 32},
    )
    monkeypatch.setitem(
        qwen38_linear.QWEN38_LINEAR_SHAPES,
        "n2560k2560",
        {**qwen38_linear.QWEN38_LINEAR_SHAPES["n2560k2560"], "n": 32, "k": 32},
    )
    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        for inst, mode, want_tag, want_call in small_cases:
            sm100_calls.clear()
            sh = qwen38_linear.QWEN38_LINEAR_SHAPES[inst]
            case = {"instance": inst, "mode": mode, "length": 8, "concurrency": 1}
            inputs = {
                "x": torch.zeros((8, sh["k"]), dtype=torch.bfloat16),
                "weight": torch.zeros(
                    (sh["n"], sh["k"]),
                    dtype=torch.bfloat16 if mode == "F_inference" else torch.float32,
                ),
                "dy": torch.zeros((8, sh["n"]), dtype=torch.bfloat16),
            }
            route = {}
            run = qwen38_linear.bind_linear(
                "qwen38_linear", case, [sm100_mod, arch_sm100, real_linear_configs, tv_mod, fake_cl], inputs, route
            )
            assert hasattr(run, "_prepared_buffers") and len(run._prepared_buffers) == 1
            out_buf = run._prepared_buffers[0]
            outs = run()
            assert outs[0] is not None and tuple(outs[0].shape) == (8, sh["n"])
            assert outs[0].data_ptr() == out_buf.data_ptr()
            assert torch.equal(outs[0], torch.full((8, sh["n"]), 2.5, dtype=torch.bfloat16))
            assert sm100_calls == [(want_tag, (8, sh["k"]), (sh["n"], sh["k"]), out_buf.data_ptr())]
            assert route["call"] == want_call


def test_qwen38_linear_full_lm_head_sm100_in_place_none_return_contract(monkeypatch):
    """Regression guard: run_qwen38_head_sm100_linear_into operates in-place and returns None."""
    torch = pytest.importorskip("torch")
    small_n, small_k = 64, 32
    monkeypatch.setitem(
        qwen38_linear.QWEN38_LINEAR_SHAPES,
        "n248320k2560",
        {**qwen38_linear.QWEN38_LINEAR_SHAPES["n248320k2560"], "n": small_n, "k": small_k},
    )

    calls = []

    def fake_head_into(a, w, out):
        assert a.is_contiguous() and w.is_contiguous() and out.is_contiguous()
        assert out.dtype is torch.bfloat16
        assert tuple(out.shape) == (a.shape[0], w.shape[0])
        out.fill_(1.25)
        calls.append((tuple(a.shape), tuple(w.shape), out.data_ptr()))
        return None  # Real run_qwen38_head_sm100_linear_into returns None.

    class _FakeControlledLinear:
        @staticmethod
        def forward(ctx, x, w, fn, _allow_cpu):
            shape = x.shape
            flat = x.reshape(-1, shape[-1]).contiguous()
            ctx.save_for_backward(flat, w)
            out = fn(flat, w.to(torch.bfloat16).contiguous())
            return out.view(*shape[:-1], out.shape[-1])

        @staticmethod
        def backward(ctx, dy):
            x, w = ctx.saved_tensors
            return torch.zeros_like(x), torch.zeros_like(w), None, None

    arch_sm100 = types.ModuleType("invariant_kernel.kernels.common.arch")
    arch_sm100.is_sm100 = lambda _dev: True
    head_mod = types.ModuleType("invariant_kernel.kernels.qwen38.linear_sm100")
    head_mod.run_qwen38_head_sm100_linear_into = fake_head_into
    tv_calls = []
    tv_mod = types.ModuleType("invariant_kernel.kernels.common.training_vision")
    tv_mod.matmul_persistent = lambda a, wt, block_k=128: (
        tv_calls.append((tuple(a.shape), tuple(wt.shape), block_k))
        or torch.zeros((a.shape[0], wt.shape[1]), dtype=a.dtype)
    )
    fake_cl = types.ModuleType("invariant_kernel.integrations.transformers.controlled_linear")
    fake_cl.ControlledLinear = _FakeControlledLinear

    with monkeypatch.context() as mp:
        mp.setattr(torch.Tensor, "is_cuda", property(lambda self: True))
        for mode in ("F_inference", "F_training", "F+B"):
            calls.clear()
            case = {"instance": "n248320k2560", "mode": mode, "length": 8, "concurrency": 1}
            inputs = {
                "x": torch.zeros((8, small_k), dtype=torch.bfloat16),
                "weight": torch.zeros(
                    (small_n, small_k),
                    dtype=torch.bfloat16 if mode == "F_inference" else torch.float32,
                ),
                "dy": torch.zeros((8, small_n), dtype=torch.bfloat16),
            }
            route = {}
            run = qwen38_linear.bind_linear(
                "qwen38_linear", case, [head_mod, arch_sm100, tv_mod, fake_cl], inputs, route
            )
            assert hasattr(run, "_prepared_buffers") and len(run._prepared_buffers) == 1
            out_buf = run._prepared_buffers[0]
            outs = run()
            assert outs[0] is not None
            assert tuple(outs[0].shape) == (8, small_n)
            assert outs[0].dtype is torch.bfloat16
            assert outs[0].data_ptr() == out_buf.data_ptr()
            assert torch.equal(outs[0], torch.full((8, small_n), 1.25, dtype=torch.bfloat16))
            assert len(calls) == 1 and calls[0] == ((8, small_k), (small_n, small_k), out_buf.data_ptr())
            assert route["call"] == "run_qwen38_head_sm100_linear_into"

    # Helper handles non-contiguous inputs and dynamic row counts cleanly without reusing mismatched out_buf.
    calls.clear()
    a_nc = torch.zeros((small_k, 5), dtype=torch.bfloat16).t()
    w_nc = torch.zeros((small_k, small_n), dtype=torch.bfloat16).t()
    assert not a_nc.is_contiguous() and not w_nc.is_contiguous()
    wrong_buf = torch.empty((8, small_n), dtype=torch.bfloat16)
    dyn_out = qwen38_linear._run_head_sm100(fake_head_into, a_nc, w_nc, wrong_buf)
    assert tuple(dyn_out.shape) == (5, small_n)
    assert dyn_out.data_ptr() != wrong_buf.data_ptr()
    assert torch.equal(dyn_out, torch.full((5, small_n), 1.25, dtype=torch.bfloat16))

    # Non-SM100 fallback keeps training_vision.matmul_persistent(..., block_k=128).
    arch_non_sm100 = types.ModuleType("invariant_kernel.kernels.common.arch")
    arch_non_sm100.is_sm100 = lambda _dev: False
    tv_calls.clear()
    route_fb = {}
    run_fb = qwen38_linear.bind_linear(
        "qwen38_linear",
        {"instance": "n248320k2560", "mode": "F_inference", "length": 4, "concurrency": 1},
        [head_mod, arch_non_sm100, tv_mod, fake_cl],
        {
            "x": torch.zeros((4, small_k), dtype=torch.bfloat16),
            "weight": torch.zeros((small_n, small_k), dtype=torch.bfloat16),
        },
        route_fb,
    )
    outs_fb = run_fb()
    assert tuple(outs_fb[0].shape) == (4, small_n)
    assert tv_calls == [((4, small_k), (small_k, small_n), 128)]
    assert route_fb["call"] == "training_vision.matmul_persistent(block_k=128)"


def test_qwen38_nvme_mmap_input_caches_preserve_exact_tensor_digest(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    cache_dir = tmp_path / "nvme_inputs"
    saved_v = qwen38_head.V
    saved_e = qwen38_moe.E
    qwen38_head.V = 512
    qwen38_moe.E = 16
    try:
        cases = (
            ("linear", lambda: qwen38_linear.make_linear_inputs(
                {"instance": "n48k2560", "length": 16, "concurrency": 1, "mode": "F+B"}, 7)),
            ("gdn", lambda: qwen38_gdn.make_gdn_inputs(
                {"instance": "scan_train", "length": 16, "concurrency": 1, "mode": "F+B", "phase": "prefill"}, 7)),
            ("gr", lambda: qwen38_gr.make_inputs(
                {"instance": "gr_inject_n4k10240", "length": 16, "concurrency": 1, "mode": "F+B"}, 7)),
            ("head", lambda: qwen38_head._make_inputs(
                torch, {"length": 16, "concurrency": 1, "mode": "F+B"}, 7)),
            ("moe", lambda: qwen38_moe.make_moe_inputs(
                {"length": 16, "concurrency": 1, "mode": "F+B", "routing": "uniform"}, 7)),
        )
        monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", "0")
        uncached_digests = {name: adapters.tensor_digest(fn()) for name, fn in cases}

        monkeypatch.setenv("KBENCH_CELL_INPUT_CACHE_DIR", str(cache_dir))
        first_digests = {name: adapters.tensor_digest(fn()) for name, fn in cases}
        second_digests = {name: adapters.tensor_digest(fn()) for name, fn in cases}
        assert first_digests == uncached_digests
        assert second_digests == uncached_digests
        pts = list(cache_dir.glob("*.pt"))
        assert len(pts) == 5
        assert len(list(cache_dir.glob("*.meta.json"))) == 5
        assert all((p.stat().st_mode & 0o222) == 0 for p in pts)
    finally:
        qwen38_head.V = saved_v
        qwen38_moe.E = saved_e


def test_qwen38_registry_and_axes():
    assert registry.axes("qwen38") == registry.AXES_INHERITED
    for fam in QWEN38_FAMILIES:
        assert (fam, "qwen38") in registry.ENTRIES
        assert (fam, "qwen38") in registry.GENERATES
        assert not registry.ENTRIES[(fam, "qwen38")].get("leaf")

    # New Qwen3.8-only families default to qwen38; existing defaults remain untouched.
    for fam in ("o_projection", "gated_residual", "qsa"):
        assert registry.entry(fam)["model"] == "qwen38"
    for fam in ("rms_norm", "moe", "linear", "gdn", "attention", "gdn_gated_norm", "moe_route", "fused_add_norm"):
        assert registry.entry(fam)["model"] == "qwen35"
    for fam in ("sliding_attention", "selected_head", "gated_gelu", "rope"):
        assert registry.entry(fam)["model"] == "gemma4"


@pytest.mark.parametrize("family", QWEN38_FAMILIES)
def test_qwen38_matrix_counts_and_fast_subsets(family):
    full = [c for ph in ("prefill", "decode") for c in contract.matrix(family, phase=ph, model="qwen38")]
    fast = [c for ph in ("prefill", "decode") for c in contract.matrix(family, phase=ph, model="qwen38", tier="fast")]
    runnable = [c for c in full if c.get("support") != "not_applicable"]
    not_app = [c for c in full if c.get("support") == "not_applicable"]
    fast_runnable = [c for c in fast if c.get("support") != "not_applicable"]
    assert len(runnable) > 0
    assert len(runnable) + len(not_app) == len(full)
    assert 0 < len(fast_runnable) <= len(runnable)
    assert {c["cell_id"] for c in fast} <= {c["cell_id"] for c in full}
    assert len({c["cell_id"] for c in full}) == len(full)
    assert sorted(c["cell_id"] for c in full if c.get("scope") == "all") == sorted(
        c["cell_id"] for c in fast if c.get("scope") == "all"
    )


def test_qwen38_sourced_shape_citations_exist():
    cite_re = re.compile(r"(src/invariant_kernel/[A-Za-z0-9_./]+\.py):(\d+)")
    checked = 0
    for fam in QWEN38_FAMILIES:
        table = registry.shapes(registry.entry(fam, "qwen38"))
        assert table, fam
        for inst, spec in table.items():
            sources = spec.get("sources") or ()
            assert sources, f"{fam}/{inst} missing sources"
            for item in sources:
                for rel_path, line_str in cite_re.findall(item):
                    path = REPO_ROOT / rel_path
                    assert path.is_file(), f"missing {rel_path} in {fam}/{inst}"
                    n_lines = len(path.read_text().splitlines())
                    assert 1 <= int(line_str) <= n_lines, f"line {line_str} out of range ({n_lines}) in {rel_path}"
                    checked += 1
    assert checked >= 50


def test_qwen38_manifests_and_provider_modules_pins_complete(tmp_path, monkeypatch):
    site, _ = _stub_site_and_fla(tmp_path, monkeypatch)
    python = "/tmp/kbench/golden/bin/python"
    art_dir = tmp_path / "artifacts"
    for fam in QWEN38_FAMILIES:
        fast_runnable = [
            c
            for ph in ("prefill", "decode")
            for c in contract.matrix(fam, phase=ph, model="qwen38", tier="fast")
            if c.get("support") != "not_applicable"
        ]
        out_dir = tmp_path / "manifests" / fam
        idx = manifests.generate(
            fam, "qwen38", out_dir,
            python=python, site=site, artifact_dir=art_dir, revision="deadbeef",
            controls=True, tier="fast",
        )
        regular = [e for e in idx if "control" not in e]
        ctls = [e for e in idx if "control" in e]
        assert len(regular) == len(fast_runnable), fam
        assert len(ctls) >= 5, fam
        assert (out_dir / "index.json").is_file()
        assert (out_dir / "queue.txt").is_file()
        for entry in idx:
            m = json.loads(Path(entry["manifest"]).read_text())
            contract.validate_manifest(m)
            assert m["case"]["model"] == "qwen38" and m["case"]["family"] == fam
            for arm in ("candidate", "baseline"):
                prov = m["arms"][arm]["provider"]
                assert prov in contract.PROVIDERS
                mods = adapters.provider_modules(prov.removesuffix("_twice"), m["case"])
                assert len(mods) >= 1
                files = m["arms"][arm]["files"]
                assert str((site / "torch/__init__.py").resolve()) in files
                assert str((site / "triton/__init__.py").resolve()) in files
                assert len(files) >= len(set(mods)) + 1


def test_qwen38_coverage_accounting(tmp_path):
    for fam in QWEN38_FAMILIES:
        full_cells = [c for ph in ("prefill", "decode") for c in contract.matrix(fam, phase=ph, model="qwen38")]
        run_n = sum(c.get("support") != "not_applicable" for c in full_cells)
        na_n = sum(c.get("support") == "not_applicable" for c in full_cells)
        cov = coverage.coverage(fam, "qwen38", tmp_path / fam)
        assert cov["required"] == len(full_cells)
        assert cov["not_applicable"] == na_n
        assert cov["missing"] == run_n
        assert cov["required"] == cov["missing"] + cov["not_applicable"]
        assert cov["done"] == 0
        assert cov["complete"] is False


def test_qwen38_submodule_contracts_and_report_infos():
    assert qwen38_o_proj.OPROJ_SHAPES["attn_o_4leaf"] == {
        **qwen38_o_proj.OPROJ_SHAPES["attn_o_4leaf"],
        "n": 2560, "k": 6144, "count": 48,
    }
    assert qwen38_gr.output_names({"instance": "hc_norm", "mode": "F+B"}) == ("y", "dx", "dw")
    assert qwen38_gr.output_names({"instance": "gr_combine_norm", "mode": "F_inference"}) == ("streams_next", "normed")
    assert qwen38_gr.output_names({"instance": "gr_gate_pdl", "mode": "F_inference"}) == ("y",)
    assert qwen38_head.output_names({"mode": "F+B"}) == ("lp", "dx", "dw")
    assert qwen38_moe.output_names({"mode": "B"}) == ("dx", "dw13", "dw2", "droute")
    assert [o["dtype"] for o in qwen38_moe.expected_outputs({"mode": "B", "length": 1024, "concurrency": 1}, "qwen38_moe")][-1] == "torch.bfloat16"
    assert [o["dtype"] for o in qwen38_moe.expected_outputs({"mode": "B", "length": 1024, "concurrency": 1}, "sonic_moe")][-1] == "torch.float32"
    assert qwen38_moe.baseline_of({"mode": "F_inference"}, {"arms": {"baseline": {"provider": "flashinfer_cutlass_moe"}}}) == "flashinfer_cutlass_moe"
    assert qwen38_moe.baseline_of({"mode": "F+B"}, {"arms": {"baseline": {"provider": "flashinfer_cutlass_moe"}}}) is None
    assert qwen38_moe.baseline_of({"mode": "F_inference"}, {"arms": {"baseline": {"provider": "trtllm_moe"}}}) == "trtllm_moe"
    assert qwen38_moe.baseline_of({"mode": "F+B"}, {"arms": {"baseline": {"provider": "trtllm_moe"}}}) is None
    assert qwen38_gdn.output_names_gdn({"mode": "F_inference", "phase": "decode"}) == ("y",)
    assert qwen38_gdn.output_names_gdn({"mode": "F_inference", "phase": "prefill"}) == ("y", "state")
    assert qwen38_qsa.output_names({"instance": "rollout", "mode": "F_inference"}) == ("o",)
    assert qwen38_qsa.output_names({"instance": "train", "mode": "F_training"}) == ("o", "lse")
    assert qwen38_qsa.output_names({"instance": "train", "mode": "F+B"}) == ("o", "dq", "dk", "dv", "dgate")
    assert qwen38_leaves.output_names({"family": "moe_route"}) == ("weights", "ids")
    assert qwen38_leaves.output_names({"family": "rope"}) == ("q", "k", "gate")
    assert qwen38_linear.report_info(
        fam={"baseline_name": "cuBLAS", "baseline": "cublas_linear"},
        instance="n10240k2560", mode="F+B", phase="prefill", version="2.13",
    )["reuse"]


def test_qwen38_qsa_graph_exact_required_and_pair_validation(tmp_path):
    import math

    base = {"family": "qsa", "model": "qwen38", "instance": "train", "phase": "prefill", "concurrency": 1, "length": 1024}
    assert qwen38_qsa.graph_exact_required({**base, "mode": "F_inference", "instance": "rollout"}) is True
    assert qwen38_qsa.graph_exact_required({**base, "mode": "F_training"}) is True
    assert qwen38_qsa.graph_exact_required({**base, "mode": "B"}) is False
    assert qwen38_qsa.graph_exact_required({**base, "mode": "F+B"}) is False

    m = qwen38_qsa.template(mode="F+B")
    m["arms"]["candidate"]["files"] = {"/dummy.py": "0" * 64}
    m["arms"]["baseline"]["files"] = {"/dummy.py": "0" * 64}
    m["measurement"]["invocations_per_sample"] = 1
    assert runner.graph_exact_required(m["case"]) is False

    def make_receipt(arm):
        out = tmp_path / f"{arm}.pt"
        out.write_bytes(b"qsa")
        expected = runner.expected_outputs(m["case"], m["arms"][arm]["provider"])
        totals = [math.prod(o["shape"]) * runner.DTYPE_BYTES[o["dtype"]] for o in expected]
        return {
            "schema_version": 1,
            "status": "measured",
            "manifest_sha256": contract.digest(m),
            "arm": arm,
            "round": 0,
            "stage": "complete",
            "case": m["case"],
            "scope": "CPU fixture",
            "route": {},
            "loaded_sources": {},
            "cache_policy": "cold_l2",
            "input_sha256": "1" * 64,
            "output_path": str(out),
            "output_sha256": contract.sha256(out),
            "output_validation": "saved_for_fidelity",
            "output_digest": ("c" if arm == "candidate" else "b") * 64,
            "output_contract": expected,
            "verified_files": m["arms"][arm]["files"],
            "provider_file": "/dummy.py",
            "runtime": {k: "same" for k in ("python", "versions", "torch_path", "torch_sha256", "cuda", "device", "capability", "visible_devices")},
            "measurement": {
                "samples_ms": [2.0 if arm == "candidate" else 1.0] * m["measurement"]["samples"],
                "invocations_per_sample": 1,
                "graph_exact_required": False,
                "timing_scope": "test",
                "memory": {k: 0 for k in ("pre_capture_allocated", "capture_peak_allocated", "post_capture_allocated", "reserved_bytes", "scope")},
                "kernel_names": [arm],
                "changed_input_graph": [{"exact": True, "equal": n, "total": n} for n in totals],
                "cache": {"policy": "cold_l2", "flush_bytes": 200, "l2_bytes": 100},
            },
        }

    a, b = make_receipt("candidate"), make_receipt("baseline")
    for chk in a["measurement"]["changed_input_graph"][1:]:
        chk.update(exact=False, equal=0)
    runner.validate_pair(m, a, b, 0)

    bad_fwd = make_receipt("candidate")
    bad_fwd["measurement"]["changed_input_graph"][0].update(exact=False, equal=0)
    with pytest.raises(ValueError, match="candidate forward Graph validation failed in F\\+B"):
        runner.validate_pair(m, bad_fwd, b, 0)


def test_qwen38_campaign_configs_valid_and_dry_run(tmp_path, monkeypatch):
    _stub_site_and_fla(tmp_path, monkeypatch)
    monkeypatch.setattr(campaign, "check_envs", lambda *a, **k: None)
    host = dry_run_host(revision="rev", now=1_800_000_000.0, smi=lambda: {0: [], 1: []})

    expected_sections = [
        ("qwen38_rms_norm", "rms_norm"),
        ("qwen38_linear", "linear"),
        ("qwen38_o_projection", "o_projection"),
        ("qwen38_gated_residual", "gated_residual"),
        ("qwen38_moe", "moe"),
        ("qwen38_moe_infer", "moe"),
        ("qwen38_gdn", "gdn"),
        ("qwen38_qsa", "qsa"),
        ("qwen38_selected_head", "selected_head"),
        ("qwen38_moe_route", "moe_route"),
        ("qwen38_rope", "rope"),
    ]
    cfg_path = BENCH_DIR / "campaigns" / "qwen38.toml"
    for tier_arg, expected_tier in ((None, "full"), ("full", "full"), ("fast", "fast")):
        cfg = campaign.load_config(cfg_path, tier=tier_arg)
        assert cfg["campaign"]["repo_root"] == str(REPO_ROOT.resolve())
        assert "flashqla" in cfg["env"]
        assert cfg["env"]["flashqla"]["imports"] == ["torch", "triton", "fla.modules.fused_norm_gate", "tilelang", "flash_qla"]
        assert cfg["campaign"]["aa_band"] == [0.985, 1.015]
        assert cfg["campaign"]["known_2x_band"] == [0.475, 0.525]
        assert cfg["campaign"]["runs_dir"].startswith(f"{campaign._resolve_kbench_root()}/qwen38/")
        assert cfg["campaign"]["log_dir"].startswith(f"{campaign._resolve_kbench_root()}/qwen38/")
        enabled = [f for f in cfg["families"] if f["enabled"]]
        assert [(f["name"], f["family"]) for f in enabled] == expected_sections
        for f in enabled:
            assert f["model"] == "qwen38"
            assert f["tier"] == expected_tier
            assert (f["family"], f["model"]) in campaign.SUPPORTED_FAMILIES
            assert {192, 256, 320, 384, 512}.issubset(set(f.get("concurrencies") or ()))
            if f["name"] == "qwen38_moe_infer":
                assert f["baseline"] == "trtllm_moe"
                assert f["baselines"] == ["trtllm_moe"]
                assert f["candidate_env"] == "flashinfer"
            if f["name"] == "qwen38_gdn":
                assert f["candidate_env"] == "flashqla" and f["baseline_env"] == "flashqla"
                assert f["baselines"] == ["fla_gdn", "vllm_gdn", "flash_qla_gdn"]
                assert "FLA_DISABLE_BACKEND_DISPATCH" not in f.get("env_vars", {})

    assert cfg["env"]["flashinfer"]["python"] == campaign._resolve_default_env_python(
        f"{campaign._resolve_kbench_root()}/rl_v32/bin/python",
        kbench_root=campaign._resolve_kbench_root(),
        repo_root=campaign.ROOT,
    )

    # Run full dry-run over sandboxed qwen38.toml --tier fast and verify zero filesystem writes.
    import sys

    sandbox_out = tmp_path / "qwen38_fast_sandbox"
    sandbox_toml = tmp_path / "qwen38_fast_sandbox.toml"
    toml_text = cfg_path.read_text().replace("${KBENCH_ROOT}/qwen38", str(sandbox_out))
    toml_text = re.sub(
        r"\$\{KBENCH_ROOT\}/[^/\"]+/bin/python",
        str(Path(sys.executable).resolve()),
        toml_text,
    )
    sandbox_toml.write_text(toml_text)
    args = dry_run_args(sandbox_toml, tier="fast")
    lines = []
    assert campaign.campaign_main(args, host=host, stdout=lines.append) == 0
    assert not sandbox_out.exists()
    text = "\n".join(lines)
    fast_cfg = campaign.load_config(sandbox_toml, tier="fast")
    for fam in [f for f in fast_cfg["families"] if f["enabled"]]:
        n_fast = len([c for c in campaign.select_cells(fam) if c.get("support") != "not_applicable"])
        assert n_fast > 0
        match = re.search(
            rf"manifests {re.escape(fam['name'])}: 0 unchanged, (\d+) missing, 0 with changed pins/config",
            text,
        )
        assert match is not None, f"missing manifest summary for {fam['name']}"
        assert int(match.group(1)) >= n_fast
        assert f"[{fam['name']}] plan fast-probe L0 sweep: {n_fast} cells in 1 process, {{'run': {n_fast}}}" in text


@pytest.mark.parametrize("mode", ("B", "F+B"))
@pytest.mark.parametrize("pre_transposed", (False, True))
def test_qwen38_qsa_flex_bwd_uses_contiguous_bhsd_layout(monkeypatch, mode, pre_transposed):
    """Anti-regression: flex_qsa B/F+B must feed contiguous BHSD [1,H,L,256] (stride_m=256) to avoid PyTorch int32 overflow."""
    torch = pytest.importorskip("torch")
    length = 16
    hq, hkv, hd = qwen38_qsa.TRAIN_HQ, qwen38_qsa.TRAIN_HKV, qwen38_qsa.HEAD_DIM

    seen_calls = []

    def _fake_flex(q, k, v, *, block_mask=None, scale=None, enable_gqa=False):
        assert block_mask == "mock_bm"
        assert enable_gqa is True
        assert q.shape == (1, hq, length, hd) and q.is_contiguous() and q.stride(2) == hd
        assert k.shape == (1, hkv, length, hd) and k.is_contiguous() and k.stride(2) == hd
        assert v.shape == (1, hkv, length, hd) and v.is_contiguous() and v.stride(2) == hd
        seen_calls.append((q.stride(), k.stride(), v.stride()))
        return 0.5 * q + 0.25 * k.repeat_interleave(hq // hkv, dim=1) + 0.125 * v.repeat_interleave(hq // hkv, dim=1)

    monkeypatch.setattr(qwen38_qsa, "_qsa_flex_block_mask", lambda *_a, **_kw: "mock_bm")
    monkeypatch.setattr(torch, "compile", lambda fn: fn)

    gen = torch.Generator(device="cpu").manual_seed(1234)
    host = {
        "q": torch.randn((length, hq, hd), generator=gen, dtype=torch.bfloat16),
        "k": torch.randn((length, hkv, hd), generator=gen, dtype=torch.bfloat16),
        "v": torch.randn((length, hkv, hd), generator=gen, dtype=torch.bfloat16),
        "gate": torch.randn((length, hq, hd), generator=gen, dtype=torch.bfloat16),
        "do": torch.randn((length, hq, hd), generator=gen, dtype=torch.bfloat16),
    }
    if pre_transposed:
        d = {name: t.unsqueeze(0).transpose(1, 2).contiguous() for name, t in host.items()}
    else:
        d = {name: t.clone() for name, t in host.items()}

    named = {"flex_attention": types.SimpleNamespace(flex_attention=_fake_flex)}
    shared = {}
    route = {"provider": qwen38_qsa.FLEX_BASELINE, "call": None, "configuration": {}, "workspace_bytes": None}
    run = qwen38_qsa._bind_train(torch, qwen38_qsa.FLEX_BASELINE, mode, named, d, shared, route)

    assert route["configuration"]["layout"] == "BHSD [1,H,L,256]"
    assert d["q"].shape == (1, hq, length, hd) and d["q"].is_contiguous()
    assert d["do"].shape == (1, hq, length, hd) and d["do"].is_contiguous()

    outs = run()
    expected = qwen38_qsa.expected_outputs(
        {"phase": "prefill", "mode": mode, "instance": "train", "length": length}
    )
    assert len(outs) == len(expected)
    for out_t, exp in zip(outs, expected):
        assert list(out_t.shape) == exp["shape"]
        assert str(out_t.dtype) == exp["dtype"]
    assert seen_calls

    # Reference computation in BSHD confirms exact logical element mapping.
    qr = host["q"].detach().requires_grad_(True)
    kr = host["k"].detach().requires_grad_(True)
    vr = host["v"].detach().requires_grad_(True)
    gr = host["gate"].detach().requires_grad_(True)
    ung_r = (
        0.5 * qr
        + 0.25 * kr.repeat_interleave(hq // hkv, dim=1)
        + 0.125 * vr.repeat_interleave(hq // hkv, dim=1)
    )
    out_r = ung_r * torch.sigmoid(gr)
    grads_r = torch.autograd.grad(out_r, (qr, kr, vr, gr), host["do"])
    ref = grads_r if mode == "B" else (out_r.detach(), *grads_r)
    for got_t, ref_t in zip(outs, ref):
        assert torch.allclose(got_t.float(), ref_t.float(), atol=1e-2, rtol=1e-2)

    # In-place mutation of mutable_inputs key ("do" for B, "q" for F+B) must take effect in run().
    mut_key = "do" if mode == "B" else "q"
    before = outs[0].clone()
    d[mut_key].reshape(-1)[0].add_(2.0)
    after = run()[0]
    assert not torch.equal(before, after), f"In-place mutation of d[{mut_key!r}] did not propagate to run()"


