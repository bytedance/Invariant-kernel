# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

from __future__ import annotations

import importlib
import inspect
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.kernels.qwen38.linear import (
    QWEN38_ATTENTION_BF16_LINEAR_SHAPES,
    QWEN38_ATTN_LOCAL_WIDTH,
    QWEN38_DEEP_GEMM_VERSION,
    QWEN38_FSDP_O_PROJECTION_ABI,
    QWEN38_GDN_OFFICIAL_PROJECTION_SHAPES,
    QWEN38_HIDDEN_SIZE,
    QWEN38_QSA_OFFICIAL_PROJECTION_SHAPES,
    QWEN38_ROLLOUT_TP,
    qwen38_attention_output_projection,
    qwen38_bf16_linear_forward,
    qwen38_fsdp_attention_output_projection,
    qwen38_fsdp_attention_output_projection_oracle,
)
from invariant_kernel.kernels.qwen38.o_projection_cute import (
    QWEN38_CUTE_DSL_VERSION,
    QWEN38_O_PROJECTION_MMA_TILES,
)
from invariant_kernel.integrations.transformers.qwen3_8.attention import (
    _AttentionOProjection,
    _AttentionProjection,
    _QsaAttention,
    _linear_vjp,
    _qsa_dense_metadata,
    install_qwen38_attention_hf_forward,
    install_qwen38_attention_o_projection_hf_forward,
)


def test_qwen38_qsa_dense_metadata_preserves_hf_right_padded_queries():
    lengths = (5, 3)
    sequence = 5
    positions = torch.arange(sequence)
    allowed = torch.stack(
        [
            (positions[None, :] <= positions[:, None])
            & (positions[None, :] < length)
            for length in lengths
        ]
    )
    mask = torch.where(
        allowed[:, None],
        torch.tensor(0.0),
        torch.tensor(torch.finfo(torch.float32).min),
    )

    sequence_lengths, query_positions, token_to_req, starts = (
        _qsa_dense_metadata(mask, 2, sequence, torch.device("cpu"))
    )

    assert sequence_lengths.tolist() == list(lengths)
    assert query_positions.tolist() == [0, 1, 2, 3, 4] * 2
    assert token_to_req.tolist() == [0] * 5 + [1] * 5
    assert starts.tolist() == [0, 5]


def test_qwen38_attention_projection_shapes_are_physical_tp4_shapes():
    assert QWEN38_DEEP_GEMM_VERSION == "2.6.1"
    assert QWEN38_FSDP_O_PROJECTION_ABI == "cute_sm100_tp4_bf16_tree"
    assert QWEN38_ROLLOUT_TP == 4
    assert QWEN38_HIDDEN_SIZE == 2560
    assert QWEN38_ATTN_LOCAL_WIDTH == 1536
    assert QWEN38_ATTENTION_BF16_LINEAR_SHAPES == {
        (3584, 2560): "qsa_rank_local_qkv_gate",
        (640, 2560): "qsa_replicated_index_qk",
        (4096, 2560): "gdn_rank_local_qkvz",
        (24, 2560): "gdn_rank_local_ba",
        (2560, 1536): "qsa_or_gdn_rank_local_output",
        (12288, 2560): "qsa_official_q_gate",
        (512, 2560): "qsa_official_k_or_v",
        (10240, 2560): "gdn_official_qkv",
        (6144, 2560): "gdn_official_z",
        (48, 2560): "gdn_official_b_or_a",
    }
    assert QWEN38_QSA_OFFICIAL_PROJECTION_SHAPES == {
        "index": (640, 2560),
        "q": (12288, 2560),
        "k": (512, 2560),
        "v": (512, 2560),
        "out": (2560, 6144),
    }
    assert QWEN38_GDN_OFFICIAL_PROJECTION_SHAPES == {
        "in_qkv": (10240, 2560),
        "in_z": (6144, 2560),
        "in_b": (48, 2560),
        "in_a": (48, 2560),
        "out": (2560, 6144),
    }


def test_qwen38_attention_projection_rejects_nonphysical_shape_before_cuda():
    hidden = torch.zeros((1, 2560), dtype=torch.bfloat16)
    weight = torch.zeros((49, 2560), dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match="unsupported.*shape"):
        qwen38_bf16_linear_forward(hidden, weight)


def test_qwen38_attention_output_projection_rejects_wrong_rank():
    inputs = torch.zeros((4, 1536), dtype=torch.bfloat16)
    weights = torch.zeros((4, 2560, 1536), dtype=torch.bfloat16)

    with pytest.raises(RuntimeError, match=r"\[4, M, 1536\]"):
        qwen38_attention_output_projection(inputs, weights)


def test_qwen38_candidate_source_has_no_torch_linear_fallback():
    root = Path(__file__).resolve().parents[2]
    kernel = (root / "src/invariant_kernel/kernels/qwen38/linear.py").read_text()

    assert "bf16_gemm_nt" in kernel
    assert 'compiled_dims="nk"' in kernel
    assert "torch.nn.functional.linear" not in kernel
    assert "torch.nn.Parameter" not in kernel


def test_qwen38_attention_projection_uses_vllm_vendored_deep_gemm_fallback(
    monkeypatch,
):
    from invariant_kernel.kernels.qwen38 import linear as qwen38_linear

    fake = SimpleNamespace(
        __name__="vllm.third_party.deep_gemm",
        __file__="/candidate/vllm/third_party/deep_gemm/__init__.py",
        __version__="2.6.1",
        _C=SimpleNamespace(__file__="/candidate/vllm/third_party/deep_gemm/_C.so"),
        bf16_gemm_nt=lambda *args, **kwargs: None,
    )
    imports = []

    def import_module(name):
        imports.append(name)
        if name == "deep_gemm":
            raise ModuleNotFoundError(name)
        if name == "vllm.third_party.deep_gemm":
            return fake
        raise AssertionError(name)

    qwen38_linear._load_deep_gemm.cache_clear()
    monkeypatch.setattr(qwen38_linear, "is_sm103", lambda _d=None: False)
    monkeypatch.setattr(importlib, "import_module", import_module)
    try:
        assert qwen38_linear._load_deep_gemm() is fake
        assert qwen38_linear.qwen38_deep_gemm_runtime_info() == {
            "module": "vllm.third_party.deep_gemm",
            "module_path": "/candidate/vllm/third_party/deep_gemm/__init__.py",
            "version": "2.6.1",
            "extension_path": "/candidate/vllm/third_party/deep_gemm/_C.so",
        }
        assert imports == ["deep_gemm", "vllm.third_party.deep_gemm"]
    finally:
        qwen38_linear._load_deep_gemm.cache_clear()


def test_shared_deep_gemm_loader_validates_version_and_sys_modules_tracking(
    monkeypatch,
):
    from invariant_kernel.kernels.common.linear.deep_gemm_loader import (
        make_deep_gemm_loader,
    )

    loader = make_deep_gemm_loader(
        required_version="2.6.1",
        consumer_label="UnitTest linear",
        allow_vllm_vendored=False,
        require_bf16_gemm_nt=True,
        track_sys_modules=True,
    )
    good_a = SimpleNamespace(__name__="deep_gemm", __version__="2.6.1", bf16_gemm_nt=lambda: None)
    good_b = SimpleNamespace(__name__="deep_gemm", __version__="2.6.1", bf16_gemm_nt=lambda: None)
    bad_ver = SimpleNamespace(__name__="deep_gemm", __version__="2.5.0", bf16_gemm_nt=lambda: None)
    bad_api = SimpleNamespace(__name__="deep_gemm", __version__="2.6.1")

    monkeypatch.setitem(sys.modules, "deep_gemm", good_a)
    assert loader() is good_a
    # Swapping sys.modules invalidates tracked loader automatically.
    monkeypatch.setitem(sys.modules, "deep_gemm", good_b)
    assert loader() is good_b
    monkeypatch.setitem(sys.modules, "deep_gemm", bad_ver)
    with pytest.raises(RuntimeError, match="DeepGEMM 2.6.1"):
        loader()
    monkeypatch.setitem(sys.modules, "deep_gemm", bad_api)
    with pytest.raises(RuntimeError, match="bf16_gemm_nt"):
        loader()


def test_qwen38_fsdp_projection_is_one_kernel_and_oracle_is_explicit():
    production = inspect.getsource(qwen38_fsdp_attention_output_projection)
    oracle = inspect.getsource(qwen38_fsdp_attention_output_projection_oracle)

    assert "qwen38_o_projection_cute_forward" in production
    assert "qwen38_attention_tp4_tree" not in production
    assert "range(QWEN38_ROLLOUT_TP)" not in production
    assert "range(QWEN38_ROLLOUT_TP)" in oracle
    assert "qwen38_attention_tp4_tree" in oracle
    assert "never the FSDP default" in oracle


def test_qwen38_attention_o_projection_is_repository_owned_cute():
    root = Path(__file__).resolve().parents[2]
    wrapper = (
        root / "src/invariant_kernel/kernels/qwen38/o_projection_cute.py"
    ).read_text(encoding="utf-8")
    kernel = (
        root / "src/invariant_kernel/kernels/qwen38/_o_projection_kernel.py"
    ).read_text(encoding="utf-8")
    assert QWEN38_CUTE_DSL_VERSION == "4.7.1"
    assert QWEN38_O_PROJECTION_MMA_TILES == (
        (128, 32),
        (128, 80),
        (256, 160),
        (256, 192),
        (256, 256),
    )
    assert "QWEN38_O_PROJECTION_LEAF_K = 1536" in kernel
    assert "QWEN38_O_PROJECTION_LEAVES = 4" in kernel
    assert "tmem_ptr + 3 * self.num_tmem_leaf_cols" in kernel
    assert "pair01.to(self.acc_dtype) + pair23.to(self.acc_dtype)" in kernel
    assert "tcgen05" in kernel
    assert "TMA" in wrapper
    assert "inline_asm" not in kernel
    assert not (
        root
        / "patches/deep_gemm/0003-Add-Qwen3.8-one-kernel-TP4-O-projection.patch"
    ).exists()


@pytest.mark.parametrize("selective_checkpoint", [False, True])
def test_qwen38_attention_hf_adapter_preserves_parameter_topology(
    monkeypatch, selective_checkpoint
):
    assert (
        install_qwen38_attention_o_projection_hf_forward
        is not install_qwen38_attention_hf_forward
    )
    o_only_source = inspect.getsource(
        install_qwen38_attention_o_projection_hf_forward
    )
    assert "_attention_o_projection_forward" in o_only_source
    assert "_qsa_attention_forward" not in o_only_source
    adapter_source = inspect.getsource(
        install_qwen38_attention_hf_forward
    )
    assert "module.o_proj" in adapter_source
    assert "module.out_proj" in adapter_source
    assert "linear.forward = MethodType" in adapter_source
    assert "module.forward = MethodType(_qsa_attention_forward, module)" in adapter_source
    assert "module.forward = MethodType(_gdn_attention_forward, module)" in adapter_source

    class Qwen4ExpTextAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.indexer = torch.nn.Module()
            self.indexer.index_qk_proj = torch.nn.Linear(
                2560, 640, bias=False, device="meta", dtype=torch.bfloat16
            )
            self.q_proj = torch.nn.Linear(
                2560, 12288, bias=False, device="meta", dtype=torch.bfloat16
            )
            self.k_proj = torch.nn.Linear(
                2560, 512, bias=False, device="meta", dtype=torch.bfloat16
            )
            self.v_proj = torch.nn.Linear(
                2560, 512, bias=False, device="meta", dtype=torch.bfloat16
            )
            self.o_proj = torch.nn.Linear(
                6144, 2560, bias=False, device="meta", dtype=torch.bfloat16
            )

    class Qwen4ExpTextGatedDeltaNet(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_proj_qkv = torch.nn.Linear(
                2560, 10240, bias=False, device="meta", dtype=torch.bfloat16
            )
            self.in_proj_z = torch.nn.Linear(
                2560, 6144, bias=False, device="meta", dtype=torch.bfloat16
            )
            self.in_proj_b = torch.nn.Linear(
                2560, 48, bias=False, device="meta", dtype=torch.bfloat16
            )
            self.in_proj_a = torch.nn.Linear(
                2560, 48, bias=False, device="meta", dtype=torch.bfloat16
            )
            self.out_proj = torch.nn.Linear(
                6144, 2560, bias=False, device="meta", dtype=torch.bfloat16
            )
            self.norm = torch.nn.Module()
            self.norm.weight = torch.nn.Parameter(
                torch.ones(128, device="meta", dtype=torch.bfloat16)
            )
            self.norm.activation = "sigmoid"
            self.norm.variance_epsilon = 1e-6

    class Model(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qsa = Qwen4ExpTextAttention()
            self.gdn = Qwen4ExpTextGatedDeltaNet()

    fake = SimpleNamespace(
        __version__="2.6.1",
        bf16_gemm_nt=lambda *args, **kwargs: None,
    )
    monkeypatch.setitem(sys.modules, "deep_gemm", fake)
    from invariant_kernel.kernels.qwen38 import linear as qwen38_linear
    from invariant_kernel.kernels.qwen38 import o_projection_cute as qwen38_o_projection_cute

    qwen38_linear._load_deep_gemm.cache_clear()
    monkeypatch.setattr(
        qwen38_o_projection_cute,
        "qwen38_o_projection_cute_status",
        lambda: {"available": True, "error": None},
    )
    model = Model()
    before = {name: id(value) for name, value in model.named_parameters()}
    try:
        result = install_qwen38_attention_hf_forward(
            model, strict=False, selective_checkpoint=selective_checkpoint
        )
        second = install_qwen38_attention_hf_forward(
            model, strict=False, selective_checkpoint=selective_checkpoint
        )
    finally:
        qwen38_linear._load_deep_gemm.cache_clear()
    after = {name: id(value) for name, value in model.named_parameters()}

    assert before == after
    for linear in (
        model.qsa.q_proj,
        model.qsa.k_proj,
        model.qsa.v_proj,
        model.qsa.o_proj,
        model.gdn.in_proj_qkv,
        model.gdn.in_proj_z,
        model.gdn.in_proj_b,
        model.gdn.in_proj_a,
        model.gdn.out_proj,
    ):
        assert linear._qwen38_direct_backward is True
    assert hasattr(model.qsa, "_qwen38_original_qsa_forward")
    assert model.qsa._qwen38_qsa_forward_provider == (
        "vllm_qsa_arithmetic_contiguous_kv_full_head"
    )
    assert not hasattr(model.gdn, "_qwen38_original_qsa_forward")
    assert hasattr(model.gdn, "_qwen38_original_gdn_forward")
    assert model.gdn._qwen38_gdn_forward_provider == (
        "shared_native_conv_chunk_synced_cute_full_head"
    )
    assert hasattr(model.gdn.norm, "_qwen38_original_gdn_norm_forward")
    assert model.gdn.norm._qwen38_gdn_norm_provider == (
        "vllm_pinned_rows1_sigmoid_rmsnorm"
    )
    assert set(after) == {
        "qsa.indexer.index_qk_proj.weight",
        "qsa.q_proj.weight",
        "qsa.k_proj.weight",
        "qsa.v_proj.weight",
        "qsa.o_proj.weight",
        "gdn.in_proj_qkv.weight",
        "gdn.in_proj_z.weight",
        "gdn.in_proj_b.weight",
        "gdn.in_proj_a.weight",
        "gdn.out_proj.weight",
        "gdn.norm.weight",
    }
    assert result == second == {
        "qsa_o_projections": 1,
        "gdn_o_projections": 1,
        "qsa_input_projections": 4,
        "gdn_input_projections": 4,
        "input_projection_provider": "deepgemm_bf16_nt_split_parameters",
        "qsa_forward_provider": "vllm_qsa_arithmetic_contiguous_kv_full_head",
        "qsa_backward_provider": "cute",
        "qsa_selective_checkpoint": selective_checkpoint,
        "qsa_checkpoint_min_sequence": 2048,
        "gdn_forward_provider": "shared_native_conv_chunk_synced_cute_full_head",
        "gdn_norm_provider": "vllm_pinned_rows1_sigmoid_rmsnorm",
        "o_projection_provider": "cute_sm100_qwen38_four_leaf_o_projection",
        "admission": "naked_hf_only",
    }
    backward = "\n".join(
        (
            inspect.getsource(_AttentionProjection.backward),
            inspect.getsource(_AttentionOProjection.backward),
            inspect.getsource(_QsaAttention.backward),
            inspect.getsource(_linear_vjp),
        )
    )
    assert "_reparametrize_module" in backward
    assert "ctx.original_forward(hidden_leaf)" in backward


def test_qwen38_attention_fp32_master_weight_forward_and_o_proj_direct_bwd(
    monkeypatch,
):
    from invariant_kernel.kernels.qwen38 import (
        linear as qwen38_linear,
        o_projection_cute as qwen38_o_projection_cute,
    )

    seen_dtypes: list[torch.dtype] = []

    def fake_bf16_linear(x, w):
        seen_dtypes.append(w.dtype)
        return x @ w.T

    def fake_o_proj(x, w):
        seen_dtypes.append(w.dtype)
        return x @ w.T

    monkeypatch.setattr(qwen38_linear, "qwen38_bf16_linear_forward", fake_bf16_linear)
    monkeypatch.setattr(qwen38_linear, "qwen38_fsdp_attention_output_projection", fake_o_proj)
    monkeypatch.setattr(
        qwen38_o_projection_cute,
        "qwen38_o_projection_cute_status",
        lambda: {"available": True, "error": None},
    )

    class Qwen4ExpTextAttention(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.o_proj = torch.nn.Linear(6144, 2560, bias=False, dtype=torch.float32)

    class Holder(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.qsa = Qwen4ExpTextAttention()

    holder = Holder()
    install_qwen38_attention_o_projection_hf_forward(holder, strict=False)
    assert holder.qsa.o_proj._qwen38_direct_backward is True

    x = torch.randn(2, 3, 6144, dtype=torch.bfloat16, requires_grad=True)
    y = holder.qsa.o_proj(x)
    assert seen_dtypes == [torch.bfloat16]
    assert y.dtype == torch.bfloat16
    y.float().sum().backward()
    assert holder.qsa.o_proj.weight.grad is not None
    assert holder.qsa.o_proj.weight.grad.dtype == torch.float32


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.full
@pytest.mark.skipif(
    not (torch.cuda.is_available() and torch.cuda.get_device_capability() in ((10, 0), (10, 3))),
    reason="SM100/B200 CUDA required",
)
@pytest.mark.parametrize("m", [1, 8, 128, 1025])
def test_qwen38_o_projection_decode_and_plus1_cuda_graph_capture_0ulp(m: int):
    """Eager warmup of decode_pdl and swapped-AB prefill must permit CUDA Graph capture with 0-ULP parity."""
    from invariant_kernel.kernels.qwen38.linear import (
        qwen38_fsdp_attention_output_projection,
        qwen38_fsdp_attention_output_projection_leaf,
        qwen38_fsdp_attention_output_projection_oracle,
    )

    device = torch.device("cuda")
    gen = torch.Generator(device="cpu").manual_seed(3800 + m)
    x = (torch.randn((m, 6144), generator=gen, dtype=torch.float32) * 0.25).bfloat16().to(device)
    w = (torch.randn((2560, 6144), generator=gen, dtype=torch.float32) * 0.02).bfloat16().to(device)
    out = torch.empty((m, 2560), dtype=torch.bfloat16, device=device)

    # Eager warmup without calling qwen38_o_projection_cute_prepare() explicitly.
    qwen38_fsdp_attention_output_projection(x, w, output=out)
    torch.cuda.synchronize()
    oracle_out, oracle_leaves = qwen38_fsdp_attention_output_projection_oracle(x, w)
    assert torch.equal(out.view(torch.uint16), oracle_out.view(torch.uint16))

    # Changed-input CUDA Graph capture & replay must succeed and stay 0-ULP exact.
    stream = torch.cuda.Stream()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.stream(stream):
        qwen38_fsdp_attention_output_projection(x, w, output=out)
    torch.cuda.synchronize()
    with torch.cuda.graph(g, stream=stream):
        qwen38_fsdp_attention_output_projection(x, w, output=out)
    x[0, 0] = x[0, 0] + 1.0
    with torch.cuda.stream(stream):
        g.replay()
    stream.synchronize()
    oracle_changed, _ = qwen38_fsdp_attention_output_projection_oracle(x, w)
    assert torch.equal(out.view(torch.uint16), oracle_changed.view(torch.uint16))

    if m in (8, 1025):
        for leaf in range(4):
            leaf_out = qwen38_fsdp_attention_output_projection_leaf(x, w, leaf)
            oracle_ch_out, oracle_ch_leaves = qwen38_fsdp_attention_output_projection_oracle(x, w)
            assert torch.equal(leaf_out.view(torch.uint16), oracle_ch_leaves[leaf].view(torch.uint16))
            assert torch.equal(out.view(torch.uint16), oracle_ch_out.view(torch.uint16))
