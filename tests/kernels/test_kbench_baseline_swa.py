# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""CPU contract and SM100 GPU smoke tests for the cuDNN SWA training baseline (`cudnn_swa`)."""
from __future__ import annotations

import types

import pytest
import torch

from _kbench_helpers import BENCH_DIR, assert_no_module_level_imports
from tools.kernel_benchmark import adapters, contract, gemma4_swa
from tools.kernel_benchmark._bases import Unsupported


class _FakeCudnnNotSupported(RuntimeError):
    pass


class _FakeTensor:
    def __init__(self, name, shape=None, stride=None, dtype=None):
        self.name = name
        self.shape = list(shape) if shape is not None else None
        self.stride = list(stride) if stride is not None else None
        self.dtype = dtype
        self.is_output = False

    def set_output(self, flag):
        self.is_output = bool(flag)
        return self

    def set_dim(self, dim):
        self.shape = list(dim)
        return self

    def set_stride(self, stride):
        self.stride = list(stride)
        return self

    def set_data_type(self, dtype):
        self.dtype = dtype
        return self


def _make_fake_cudnn(*, fwd_ws=64, bwd_ws=128, fail_fwd=False, fail_bwd=False):
    events = {"sdpa": [], "sdpa_bwd": [], "exec": [], "streams": [], "handles": 0}

    class _FakeGraph:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.kind = None
            self.tensors = {}
            self.ws = 0
            self.plan_name = None

        def tensor_like(self, t):
            ft = _FakeTensor(f"in_{len(self.tensors)}", t.shape, t.stride(), t.dtype)
            self.tensors[ft] = ft
            return ft

        def sdpa(self, **kwargs):
            self.kind = "fwd"
            self.ws = fwd_ws
            self.plan_name = "eng3_k24=7"
            events["sdpa"].append(kwargs)
            o = _FakeTensor("O")
            st = _FakeTensor("Stats")
            self._ports = ("O", o, "Stats", st)
            return o, st

        def sdpa_backward(self, **kwargs):
            self.kind = "bwd"
            self.ws = bwd_ws
            self.plan_name = "eng5_bwd"
            events["sdpa_bwd"].append(kwargs)
            dq, dk, dv = _FakeTensor("dQ"), _FakeTensor("dK"), _FakeTensor("dV")
            self._ports = ("dQ", dq, "dK", dk, "dV", dv)
            return dq, dk, dv

        def validate(self):
            return None

        def build_operation_graph(self):
            return None

        def create_execution_plans(self, heurs):
            self.heurs = list(heurs)

        def check_support(self):
            if self.kind == "fwd" and fail_fwd:
                raise _FakeCudnnNotSupported("mock forward unsupported")
            if self.kind == "bwd" and fail_bwd:
                raise _FakeCudnnNotSupported("mock backward unsupported (d_qk=256)")

        def build_plans(self):
            return None

        def get_workspace_size(self):
            return self.ws

        def get_execution_plan_count(self):
            return 1

        def get_plan_name_at_index(self, idx):
            assert idx == 0
            return self.plan_name

        def execute(self, variant_pack, workspace, handle=None):
            events["exec"].append((self.kind, int(workspace.numel()), handle))
            if self.kind == "fwd":
                _, o_t, _, st_t = self._ports
                variant_pack[o_t].fill_(1.25)
                variant_pack[st_t].fill_(2.5)
            else:
                _, dq_t, _, dk_t, _, dv_t = self._ports
                variant_pack[dq_t].fill_(0.5)
                variant_pack[dk_t].fill_(0.25)
                variant_pack[dv_t].fill_(0.125)

    def _create_handle():
        events["handles"] += 1
        return f"handle-{events['handles']}"

    def _set_stream(*, handle, stream):
        events["streams"].append((handle, stream))

    fake = types.SimpleNamespace(
        __name__="cudnn",
        data_type=types.SimpleNamespace(BFLOAT16="BF16", FLOAT="FP32"),
        diagonal_alignment=types.SimpleNamespace(TOP_LEFT="TOP_LEFT", BOTTOM_RIGHT="BOTTOM_RIGHT"),
        heur_mode=types.SimpleNamespace(A="A", FALLBACK="FALLBACK"),
        cudnnGraphNotSupportedError=_FakeCudnnNotSupported,
        pygraph=_FakeGraph,
        create_handle=_create_handle,
        set_stream=_set_stream,
        backend_version_string=lambda: "9.20.0",
    )
    return fake, events


def test_cudnn_swa_registered_in_baselines_and_no_module_level_imports():
    assert gemma4_swa.CUDNN_TRAIN_BASELINE == "cudnn_swa"
    assert gemma4_swa.TRAIN_BASELINE == "flex_swa"
    assert gemma4_swa.TRAIN_BASELINES == ("flex_swa", "cudnn_swa")
    assert set(gemma4_swa.BASELINES) == {
        "flashinfer_swa_prefill",
        "flashinfer_swa_decode",
        "flex_swa",
        "cudnn_swa",
    }
    assert gemma4_swa.BASELINE_SLUG["cudnn_swa"] == "cudnn"
    assert gemma4_swa.BASELINE_SLUG["flex_swa"] == "flex"
    assert_no_module_level_imports([BENCH_DIR / "gemma4_swa.py"], ("torch", "cudnn"))


def test_cudnn_swa_cells_selection_and_default_preservation():
    # Default matrix keeps rollout FlashInfer, F_training -> cudnn_swa, B/F+B -> flex_swa.
    expected_train = len(contract.PREFILL_LENGTHS) * 3
    default_cells = [
        c
        for ph in ("prefill", "decode")
        for c in gemma4_swa.swa_cells(phase=ph)
    ]
    runnable = [c for c in default_cells if c["support"] != "not_applicable"]
    not_app = [c for c in default_cells if c["support"] == "not_applicable"]
    assert len(runnable) > 0 and len(not_app) > 0 and len(runnable) + len(not_app) == len(default_cells)
    train_default = [c for c in runnable if c["instance"] == "train"]
    assert len(train_default) == expected_train
    assert {c["baseline"] for c in train_default if c["mode"] == "F_training"} == {"cudnn_swa"}
    assert {c["baseline"] for c in train_default if c["mode"] in ("B", "F+B")} == {"flex_swa"}
    assert all(c["cell_id"].endswith("-cudnn") for c in train_default if c["mode"] == "F_training")
    assert all(c["cell_id"].endswith("-flex") for c in train_default if c["mode"] in ("B", "F+B"))

    # Legacy flex_swa remains selectable across all training cells (including F_training).
    flex_only = [
        c
        for c in gemma4_swa.swa_cells(phase="prefill", baselines=("flex_swa",))
        if c["support"] != "not_applicable"
    ]
    assert len(flex_only) == expected_train
    assert {c["baseline"] for c in flex_only} == {"flex_swa"}
    assert {c["mode"] for c in flex_only} == {"F_training", "B", "F+B"}

    # Selecting `cudnn_swa` explicitly emits all training cells with `-cudnn` cell IDs.
    cudnn_cells = [
        c
        for c in gemma4_swa.swa_cells(phase="prefill", baselines=("cudnn_swa",))
        if c["support"] != "not_applicable"
    ]
    assert len(cudnn_cells) == expected_train
    assert {c["baseline"] for c in cudnn_cells} == {"cudnn_swa"}
    assert {c["mode"] for c in cudnn_cells} == {"F_training", "B", "F+B"}
    assert all(c["cell_id"].endswith("-cudnn") for c in cudnn_cells)
    assert len({c["cell_id"] for c in cudnn_cells}) == expected_train

    # Selecting both training baselines keeps both intact with disjoint cell IDs.
    both_cells = [
        c
        for c in gemma4_swa.swa_cells(phase="prefill", baselines=("flex_swa", "cudnn_swa"))
        if c["support"] != "not_applicable"
    ]
    assert len(both_cells) == expected_train * 2
    assert len({c["cell_id"] for c in both_cells}) == expected_train * 2

    with pytest.raises(ValueError, match="unknown sliding_attention baseline"):
        list(gemma4_swa.swa_cells(phase="prefill", baselines=("nonexistent_swa",)))

    # baseline_of admits both flex_swa and cudnn_swa for training, rejects cudnn_swa for F_inference.
    for mode in ("F_training", "B", "F+B"):
        for prov in ("flex_swa", "cudnn_swa"):
            assert gemma4_swa.baseline_of(
                {"phase": "prefill", "mode": mode},
                {"arms": {"baseline": {"provider": prov}}},
            ) == prov
    assert gemma4_swa.baseline_of(
        {"phase": "prefill", "mode": "F_inference"},
        {"arms": {"baseline": {"provider": "cudnn_swa"}}},
    ) is None
    assert gemma4_swa.baseline_of(
        {"phase": "decode", "mode": "F_inference"},
        {"arms": {"baseline": {"provider": "cudnn_swa"}}},
    ) is None

    # provider_modules and report_info dispatch cleanly for both training baselines.
    assert gemma4_swa.provider_modules("cudnn_swa", {"mode": "F_training"}) == ("cudnn",)
    assert gemma4_swa.provider_modules("flex_swa", {"mode": "F_training"}) == ("torch.nn.attention.flex_attention",)
    info_cu = gemma4_swa.report_info(
        fam={}, instance="train", mode="F_training", phase="prefill", baseline="cudnn_swa", version="9.20.0.48"
    )
    assert "cuDNN 9.20.0.48" in info_cu["blurb"] and "diagonal_band_left_bound=1024" in info_cu["blurb"]
    info_flex = gemma4_swa.report_info(
        fam={}, instance="train", mode="F_training", phase="prefill", baseline="flex_swa", version="2.13"
    )
    assert "flex_attention" in info_flex["blurb"]


def test_cudnn_swa_bind_train_modes_and_saved_state_cpu():
    length = 16
    for mode in ("F_training", "B", "F+B"):
        fake_cudnn, events = _make_fake_cudnn(fwd_ws=64, bwd_ws=128)
        shared = {}
        cudnn_state = {}
        route = {}
        named = {"cudnn": fake_cudnn}

        runs = []
        for _ in range(2):
            d = {
                "q": torch.zeros((1, 16, length, 256), dtype=torch.bfloat16),
                "k": torch.zeros((1, 8, length, 256), dtype=torch.bfloat16),
                "v": torch.zeros((1, 8, length, 256), dtype=torch.bfloat16),
            }
            if mode in ("B", "F+B"):
                d["do"] = torch.ones((1, 16, length, 256), dtype=torch.bfloat16)
            runs.append(
                gemma4_swa._bind_train(
                    torch, "cudnn_swa", mode, named, d, shared, route, cudnn_state=cudnn_state
                )
            )

        # Graph and cuDNN handle are built once across rotated copies; only tensor workspace enters `shared`.
        assert events["handles"] == 1
        assert len(events["sdpa"]) == 1
        sdpa_kw = events["sdpa"][0]
        assert sdpa_kw["attn_scale"] == 1.0
        assert sdpa_kw["diagonal_alignment"] == "TOP_LEFT"
        assert sdpa_kw["diagonal_band_right_bound"] == 0
        assert sdpa_kw["diagonal_band_left_bound"] == 1024
        assert sdpa_kw["generate_stats"] is True
        assert list(shared.keys()) == ["cudnn_workspace"]

        if mode == "F_training":
            assert len(events["sdpa_bwd"]) == 0
            assert route["call"] == "cudnn.pygraph.sdpa"
            assert route["workspace_bytes"] == 64
            assert route["configuration"]["fwd_plan"] == "eng3_k24=7"
            assert route["configuration"]["bwd_plan"] is None
            events["exec"].clear()
            o, lse = runs[0]()
            assert tuple(o.shape) == (1, 16, length, 256) and o.dtype == torch.bfloat16
            assert tuple(lse.shape) == (1, 16, length) and lse.dtype == torch.float32
            assert [e[0] for e in events["exec"]] == ["fwd"]
        elif mode == "B":
            assert len(events["sdpa_bwd"]) == 1
            bwd_kw = events["sdpa_bwd"][0]
            assert bwd_kw["attn_scale"] == 1.0
            assert bwd_kw["diagonal_alignment"] == "TOP_LEFT"
            assert bwd_kw["diagonal_band_right_bound"] == 0
            assert bwd_kw["diagonal_band_left_bound"] == 1024
            assert route["call"] == "cudnn.pygraph.sdpa/sdpa_backward"
            assert route["workspace_bytes"] == 128
            assert hasattr(runs[0], "_saved_state") and len(runs[0]._saved_state) == 2
            # Two forward executions during bind (one per copy), then only backward inside `run()`.
            assert [e[0] for e in events["exec"]] == ["fwd", "fwd"]
            events["exec"].clear()
            dq, dk, dv = runs[0]()
            assert tuple(dq.shape) == (1, 16, length, 256) and dq.dtype == torch.bfloat16
            assert tuple(dk.shape) == (1, 8, length, 256) and dk.dtype == torch.bfloat16
            assert tuple(dv.shape) == (1, 8, length, 256) and dv.dtype == torch.bfloat16
            assert [e[0] for e in events["exec"]] == ["bwd"]
        else:
            assert len(events["sdpa_bwd"]) == 1
            assert route["call"] == "cudnn.pygraph.sdpa/sdpa_backward"
            assert route["workspace_bytes"] == 128
            events["exec"].clear()
            o, dq, dk, dv = runs[0]()
            assert tuple(o.shape) == (1, 16, length, 256) and o.dtype == torch.bfloat16
            assert tuple(dq.shape) == (1, 16, length, 256) and dq.dtype == torch.bfloat16
            assert tuple(dk.shape) == (1, 8, length, 256) and dk.dtype == torch.bfloat16
            assert tuple(dv.shape) == (1, 8, length, 256) and dv.dtype == torch.bfloat16
            assert [e[0] for e in events["exec"]] == ["fwd", "bwd"]


def test_cudnn_swa_unsupported_graph_maps_to_adapter_unsupported():
    length = 16
    d = {
        "q": torch.zeros((1, 16, length, 256), dtype=torch.bfloat16),
        "k": torch.zeros((1, 8, length, 256), dtype=torch.bfloat16),
        "v": torch.zeros((1, 8, length, 256), dtype=torch.bfloat16),
        "do": torch.ones((1, 16, length, 256), dtype=torch.bfloat16),
    }

    fake_bwd_fail, _ = _make_fake_cudnn(fail_bwd=True)
    for mode in ("B", "F+B"):
        with pytest.raises(Unsupported, match=r"cudnn_swa backward unsupported.*backend=9\.20\.0.*D=256"):
            gemma4_swa._bind_train(
                torch, "cudnn_swa", mode, {"cudnn": fake_bwd_fail}, d, {}, {}, cudnn_state={}
            )

    fake_fwd_fail, _ = _make_fake_cudnn(fail_fwd=True)
    with pytest.raises(Unsupported, match=r"cudnn_swa forward unsupported.*backend=9\.20\.0"):
        gemma4_swa._bind_train(
            torch, "cudnn_swa", "F_training", {"cudnn": fake_fwd_fail}, d, {}, {}, cudnn_state={}
        )


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
def test_cudnn_swa_gpu_forward_fidelity_graph_and_memory_footprint():
    import cudnn
    from invariant_kernel.kernels.gemma4.swa.fused import gemma4_swa_contiguous_fused_forward

    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 0)
    length = 2048  # > SLIDING_WINDOW=1024 so the left window boundary is active
    manifest = gemma4_swa.template(mode="F_training", instance="train", baseline="cudnn_swa")
    manifest["case"]["length"] = length

    prepared = gemma4_swa.prepare(
        manifest,
        "baseline",
        provider="cudnn_swa",
        repeat=1,
        modules=[cudnn],
        source=cudnn.__file__,
        copies=2,
        rotation_bytes=1 << 30,
        Prepared=adapters.Prepared,
    )
    assert prepared.route["call"] == "cudnn.pygraph.sdpa"
    assert prepared.route["configuration"]["diagonal_band_left_bound"] == 1024
    assert prepared.route["configuration"]["fwd_plan"] is not None

    foot = adapters.prepared_memory_footprint(prepared)
    assert foot["single_input_bytes"] > 0
    assert foot["saved_state_bytes"] == 0

    o_cu, lse_cu = prepared.run()
    torch.cuda.synchronize()
    o_cand, lse_cand, _ = gemma4_swa_contiguous_fused_forward(
        prepared.inputs["q"], prepared.inputs["k"], prepared.inputs["v"], scale=1.0
    )
    torch.cuda.synchronize()

    o_mae = (o_cu.float() - o_cand.float()).abs().mean().item()
    o_cos = torch.nn.functional.cosine_similarity(
        o_cu.float().reshape(1, -1), o_cand.float().reshape(1, -1)
    ).item()
    lse_mae = (lse_cu.float() - lse_cand.float()).abs().mean().item()
    lse_cos = torch.nn.functional.cosine_similarity(
        lse_cu.float().reshape(1, -1), lse_cand.float().reshape(1, -1)
    ).item()
    assert o_mae <= 2e-3 and o_cos >= 0.9999, f"o fidelity failed: mae={o_mae}, cos={o_cos}"
    assert lse_mae <= 1e-4 and lse_cos >= 0.9999, f"lse fidelity failed: mae={lse_mae}, cos={lse_cos}"

    # CUDA Graph capture + changed-input replay on non-default stream (mirroring measurement.py).
    stream = torch.cuda.Stream()
    stream.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(stream), torch.inference_mode():
        for _ in range(3):
            prepared.run()
    torch.cuda.current_stream().wait_stream(stream)
    torch.cuda.synchronize()

    graph = torch.cuda.CUDAGraph()
    with torch.inference_mode(), torch.cuda.graph(graph, stream=stream):
        g_o, g_lse = prepared.run()
    torch.cuda.synchronize()

    saved = prepared.mutable_input.reshape(-1)[0].clone()
    prepared.mutable_input.reshape(-1)[0].add_(1)
    graph.replay()
    torch.cuda.synchronize()
    g_o_copy, g_lse_copy = g_o.clone(), g_lse.clone()
    with torch.inference_mode():
        e_o, e_lse = prepared.run()
    torch.cuda.synchronize()
    prepared.mutable_input.reshape(-1)[0].copy_(saved)
    assert torch.equal(g_o_copy, e_o)
    assert torch.equal(g_lse_copy, e_lse)


@pytest.mark.full
@pytest.mark.gpu
@pytest.mark.sm100
def test_cudnn_swa_gpu_backward_reports_unsupported_or_matches_candidate():
    import cudnn
    from invariant_kernel.kernels.gemma4.swa.backward_cute import gemma4_swa_backward_cute
    from invariant_kernel.kernels.gemma4.swa.fused import gemma4_swa_contiguous_fused_forward

    assert torch.cuda.is_available() and torch.cuda.get_device_capability() == (10, 0)
    length = 2048
    manifest = gemma4_swa.template(mode="B", instance="train", baseline="cudnn_swa")
    manifest["case"]["length"] = length

    try:
        prepared = gemma4_swa.prepare(
            manifest,
            "baseline",
            provider="cudnn_swa",
            repeat=1,
            modules=[cudnn],
            source=cudnn.__file__,
            copies=1,
            rotation_bytes=1 << 30,
            Prepared=adapters.Prepared,
        )
    except Unsupported as exc:
        # Expected on cuDNN 9.20.0.48 C++ backend (D=256 bprop requires cuDNN >= 9.26 or FROST + cutlass-dsl >= 4.7.0).
        assert "cudnn_swa backward unsupported" in str(exc)
        return

    dq_cu, dk_cu, dv_cu = prepared.run()
    torch.cuda.synchronize()
    d = prepared.inputs
    o_cand, lse_cand, _ = gemma4_swa_contiguous_fused_forward(d["q"], d["k"], d["v"], scale=1.0)
    dq_cand, dk_cand, dv_cand = gemma4_swa_backward_cute(d["q"], d["k"], d["v"], o_cand, lse_cand, d["do"])
    torch.cuda.synchronize()
    for name, a, b in (("dq", dq_cu, dq_cand), ("dk", dk_cu, dk_cand), ("dv", dv_cu, dv_cand)):
        mae = (a.float() - b.float()).abs().mean().item()
        cos = torch.nn.functional.cosine_similarity(
            a.float().reshape(1, -1), b.float().reshape(1, -1)
        ).item()
        assert mae <= 5e-3 and cos >= 0.999, f"{name} fidelity failed: mae={mae}, cos={cos}"
