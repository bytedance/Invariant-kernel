# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU contract tests for the shared SM100 dense linear core and model scaffolds."""

from __future__ import annotations

import ast
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from invariant_kernel.kernels.gemma4 import linear_sm100 as gemma4_sm100
from invariant_kernel.kernels.qwen35 import linear_sm100 as qwen35_sm100
from invariant_kernel.kernels.qwen38 import linear_sm100 as qwen38_sm100
from invariant_kernel.kernels.common.linear import sm100_core
from invariant_kernel.kernels.gemma4.linear import GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES
from invariant_kernel.kernels.qwen35.linear import QWEN35_BF16_LINEAR_SHAPES
from invariant_kernel.kernels.qwen38.linear import QWEN38_ATTENTION_BF16_LINEAR_SHAPES

REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_DIR = REPO_ROOT / "src" / "invariant_kernel" / "kernels"

_SAMPLE_MS = (
    1,
    2,
    7,
    8,
    9,
    16,
    17,
    24,
    25,
    32,
    33,
    48,
    49,
    64,
    80,
    81,
    112,
    113,
    128,
    256,
    257,
    1024,
    1536,
    1537,
    4096,
    4097,
    12288,
    12289,
    24576,
    24577,
    49152,
    49153,
    98304,
    98305,
    147456,
    147457,
    180224,
    180225,
    229376,
    229377,
    262144,
)


def test_gemma4_reexports_shared_core_and_has_no_duplicated_kernels() -> None:
    for attr in (
        "_COMPILED_RUNNERS",
        "_COMPILED_SOFTCAP30_RUNNERS",
        "_EVICT_POLICY_HINTS",
        "_INF",
        "_LEAN_SPECS",
        "_LeanSpec",
        "_QUACK_COMPILE_LOCK",
        "_QUACK_SPECS",
        "_QuackSpec",
        "_build_lean_kernel_class",
        "_compile_lean_runner",
        "_compile_quack_module",
        "_compile_quack_runner",
        "_get_runner",
    ):
        assert getattr(gemma4_sm100, attr) is getattr(sm100_core, attr), attr

    assert len(sm100_core._LEAN_SPECS) > 0
    assert len(sm100_core._QUACK_SPECS) > 0
    assert set(sm100_core._LEAN_SPECS).isdisjoint(sm100_core._QUACK_SPECS)
    assert len(sm100_core.CANDIDATE_SPEC_KEYS) == (
        1 + len(sm100_core._LEAN_SPECS) + len(sm100_core._QUACK_SPECS)
    )
    assert sm100_core.DEFAULT_SOFTCAP30_SPEC in sm100_core._QUACK_SPECS
    assert sm100_core._EVICT_POLICY_HINTS == {
        "first": 0x12F0000000000000,
        "last": 0x14F0000000000000,
    }

    tree = ast.parse((KERNELS_DIR / "gemma4" / "linear_sm100.py").read_text())
    defined_classes = {n.name for n in ast.walk(tree) if isinstance(n, ast.ClassDef)}
    defined_funcs = {n.name for n in tree.body if isinstance(n, ast.FunctionDef)}
    assigned_names: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.Assign):
            for target in node.targets:
                if isinstance(target, ast.Name):
                    assigned_names.add(target.id)
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            assigned_names.add(node.target.id)

    assert defined_classes == set()
    assert defined_funcs == {
        "select_kernel_key",
        "run_sm100_linear_into",
        "run_sm100_linear_softcap30_into",
    }
    assert "_LEAN_SPECS" not in assigned_names
    assert "_QUACK_SPECS" not in assigned_names
    assert "_EVICT_POLICY_HINTS" not in assigned_names


def test_gemma4_dispatch_choices_preserved_across_all_shapes_and_buckets() -> None:
    expected_shapes = {(n, k) for k, n in GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES}
    assert len(expected_shapes) == 10
    assert set(gemma4_sm100._DISPATCH_BY_NK) == expected_shapes

    expected_samples = {
        (1024, 2816): {
            1: "L_64x8_s12_t2",
            8: "L_64x8_s12_t2",
            9: "L_64x16_s11_t1",
            24: "L_sw_128x32_c21",
            32: "L_64x8_s12_t2",
            80: "L_64x16_s11_t1",
            112: "L_sw_128x32_c21",
            256: "L_128x32_c21",
            1536: "L_128x128_c21_s8_t1_wLast",
            2048: "Q_256x128_k64_c21_np_s8e2_xFirst_wLast",
            4096: "Q_256x256_c21_clc_z8N",
            12288: "Q_sw_256x160_c21_clc_wLast",
            24576: "dg_nk",
            49152: "Q_256x256_c21_clc_z8H_s7e1_wLast",
            98304: "Q_256x256_c21_clc_z16N_s6e2_wLast",
            147456: "Q_256x256_c21_clc_z8N_s6e2",
            180224: "Q_256x256_c21_clc_z1M_s6e2_wLast",
            229376: "Q_256x256_c21_clc_z16M_s6e1_wLast",
            229377: "Q_256x256_c21_clc_z8H_s6e2",
        },
        (2048, 2816): {
            1: "L_64x8_s12_t2",
            16: "L_64x16_s11_t1",
            32: "L_64x16_s11_t1",
            48: "L_sw_64x32_c11_t4",
            112: "L_64x32_c11",
            128: "L_128x32_c21",
            256: "LT_128x64_k128_c21_e64_es2_t4_xLwF",
            1024: "LT_256x128_k64_c21_e64_es2_t8_xFwL",
            1536: "Q_256x128_k64_c21_np_s8e2_xFirst_wLast",
            2048: "Q_256x256_c21_np",
            4096: "Q_sw_256x160_c21_clc_wLast",
            12288: "Q_sw_256x128_c21_clc_wLast",
            24576: "Q_256x256_c21_clc_z1M_s6e2_wLast",
            229377: "Q_256x256_c21_clc_z1M_s6e2",
        },
        (2112, 2816): {
            1: "L_64x8_s12_t2",
            16: "L_64x8_s12_t2",
            32: "L_64x16_s11_t1",
            48: "L_sw_64x32_c11_t4",
            112: "L_64x32_c11",
            128: "L_128x32_c21",
            256: "LT_128x64_k128_c21_e64_es2_t4_xLwF",
            1536: "Q_256x128_k64_c21_np_s8e2_wLast",
            2048: "Q_256x256_c21_clc_z4M_s6e2_wLast",
            4096: "Q_256x256_c21_clc_z1M_s6e2_wLast",
            24576: "Q_256x192_k64_c21_clc_z8N",
            229377: "Q_256x192_c21_clc_z4M",
        },
        (2816, 2112): {
            1: "L_64x16_s11_t1",
            8: "L_64x8_s12_t2",
            16: "L_64x16_s11_t1",
            32: "L_sw_128x32_c21",
            48: "L_sw_64x16_c11_k64_t4",
            80: "L_64x32_c11",
            112: "L_sw_64x32_c11_k64_t4",
            128: "LT_128x96_k64_c21_e32_es3_t8",
            192: "LT_128x96_k64_c21_e32_es3_t8",
            256: "LT_128x96_k64_c21_e32_es3_t8",
            1536: "Q_256x160_k64_c21_np_wLast",
            229377: "Q_256x256_c21_clc_z4M_s6e2_wLast",
        },
        (2816, 4096): {
            8: "L_64x8_s12_t2",
            16: "L_64x16_s11_t1",
            32: "L_sw_128x32_c21",
            48: "L_64x16_s11_t1",
            112: "L_sw_128x32_c21",
            128: "L_128x64_c21_s9_t8",
            192: "L_sw_128x64_c21_wFirst_xLast",
            256: "LT_128x96_k64_c21_e32_es3_t8",
            1536: "Q_256x160_k64_c21_np_xFirst_wLast",
            229377: "Q_256x256_c21_clc_z1M_s6e2_wLast",
        },
        (2816, 8192): {
            8: "L_64x8_s12_t2_wFirst",
            16: "L_sw_64x16_c11_k64_t4",
            24: "L_sw_128x32_c21",
            32: "L_sw_128x32_c21_wFirst_xLast",
            48: "L_64x16_s11_t2_wFirst_xLast",
            80: "L_64x32_c11_xLast_wFirst",
            128: "L_128x64_c21_s9_t8",
            192: "L_sw_128x64_c21_wFirst_xLast",
            256: "L_128x96_k64_c41_t8_xLast_wFirst",
            229377: "Q_256x256_c21_clc_s6_e2",
        },
        (4096, 2816): {
            8: "L_64x8_s12_t2",
            16: "L_64x16_s11_t1",
            48: "L_sw_64x48_c11_wFirst_xLast",
            112: "L_sw_128x96_c21_wFirst_xLast",
            128: "LT_128x64_k128_c21_e64_es2_t4_xLwF",
            256: "LT_128x128_k64_c21_e64_es2_t8_xLwF",
            512: "Q_256x128_k64_c21_np",
            1024: "LT_256x256_k64_c21_e64_es2_t8_xFwL",
            1025: "Q_sw_256x128_c21_clc_wLast",
            1536: "Q_sw_256x128_c21_clc_wLast",
            229377: "Q_256x256_k64_c21_clc_z16N_s5e2",
        },
        (4224, 2816): {
            8: "L_64x8_s12_t2",
            48: "L_sw_64x48_c11_k64_t8_wFirst_xLast",
            112: "L_sw_64x48_c11",
            128: "LT_128x64_k128_c21_e64_es2_t4_xLwF",
            256: "LT_128x128_k64_c21_e64_es2_t8_xLwF",
            512: "Q_256x128_k64_c21_np",
            1024: "LT_256x256_k64_c21_e64_es2_t8_xFwL",
            1025: "Q_sw_256x160_c21_clc_wLast",
            1536: "Q_sw_256x160_c21_clc_wLast",
            229377: "Q_256x256_c21_clc_z16M_s6e1",
        },
        (8192, 2816): {
            8: "L_64x8_s8_t2_wFirst_xLast",
            32: "L_sw_64x32_c11_wFirst_xLast",
            48: "L_sw_128x64_c21_t8",
            80: "L_64x64_k128_c11_t4",
            128: "L_128x128_c21_s8_t1_xLast_wFirst",
            256: "L_256x128_k64_c21_t4_xLast_wFirst",
            1536: "Q_256x224_c21_clc_wLast",
            4096: "Q_sw_256x256_c21_clc_z16H_s6e2",
            229377: "Q_256x256_c21_clc_z16H_s6e2",
        },
        (262144, 2816): {
            8: "L_64x8_s12_t2",
            16: "L_64x16_s11_t1",
            32: "L_sw_128x32_c21",
            48: "dg_nk",
            256: "dg_nk",
            4096: "Q_sw_256x256_c21_clc_z16H_s6e2",
            12288: "Q_256x256_c21_clc_z16H_s6e2",
            229377: "Q_256x256_c21_clc_z16M_s6e1",
        },
    }

    for (n, k), bucket_map in expected_samples.items():
        for m, want in bucket_map.items():
            assert gemma4_sm100.select_kernel_key(m, n, k) == want
        for m in _SAMPLE_MS:
            key = gemma4_sm100.select_kernel_key(m, n, k)
            assert sm100_core.is_valid_spec_key(key)

    assert gemma4_sm100.select_kernel_key(128, 999, 2816) == "dg_nk"


def test_qwen35_dispatch_covers_all_non_scalar_shapes_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_shapes = {s for s in QWEN35_BF16_LINEAR_SHAPES if s[0] != 1}
    assert len(expected_shapes) == 9
    assert (1, 2048) not in expected_shapes
    assert set(qwen35_sm100.QWEN35_SM100_DISPATCH) == expected_shapes
    assert set(qwen35_sm100.QWEN35_SM100_SUPPORTED_SHAPES) == expected_shapes

    valid_specs = set(sm100_core.CANDIDATE_SPEC_KEYS)
    for n, k in expected_shapes:
        buckets = qwen35_sm100.QWEN35_SM100_DISPATCH[(n, k)]
        assert buckets[-1][0] == sm100_core._INF
        for m in (0, *_SAMPLE_MS):
            spec = qwen35_sm100.select_qwen35_spec(n, k, m)
            assert spec in valid_specs

    assert qwen35_sm100.select_qwen35_spec(8192, 2048, 32, spec_override="L_64x16_s11_t1") == "L_64x16_s11_t1"
    monkeypatch.setenv("BATCH_INVARIANT_QWEN35_SM100_SPEC", "8192x2048=Q_256x256_c21_clc_z8N_s6e2")
    assert qwen35_sm100.select_qwen35_spec(8192, 2048, 512) == "LT_256x256_k64_c21_e64_es2_t8_xFwL"
    assert qwen35_sm100.select_qwen35_spec(4096, 2048, 512) == "LT_256x128_k64_c21_e64_es2_t8_xFwL"

    with pytest.raises(ValueError, match="unsupported Qwen3.5"):
        qwen35_sm100.select_qwen35_spec(1, 2048, 16)
    with pytest.raises(ValueError, match="M >= 0"):
        qwen35_sm100.select_qwen35_spec(8192, 2048, -1)
    with pytest.raises(ValueError, match="Unknown Qwen3.5"):
        qwen35_sm100.select_qwen35_spec(8192, 2048, 16, spec_override="not_a_spec")

    x = torch.zeros((4, 2048), dtype=torch.bfloat16)
    w_scalar = torch.zeros((1, 2048), dtype=torch.bfloat16)
    out_scalar = torch.zeros((4, 1), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="unsupported Qwen3.5 SM100 linear shape"):
        qwen35_sm100.validate_qwen35_sm100_inputs(x, w_scalar, out_scalar)

    w_ok = torch.zeros((256, 2048), dtype=torch.bfloat16)
    out_ok = torch.zeros((4, 256), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="one CUDA device"):
        qwen35_sm100.run_qwen35_sm100_linear_into(x, w_ok, out_ok)
    with pytest.raises(RuntimeError, match="output must have shape"):
        qwen35_sm100.validate_qwen35_sm100_inputs(
            x, w_ok, torch.zeros((4, 512), dtype=torch.bfloat16)
        )


def test_qwen38_dispatch_covers_all_attention_shapes_and_overrides(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    expected_shapes = set(QWEN38_ATTENTION_BF16_LINEAR_SHAPES)
    assert len(expected_shapes) == 10
    assert set(qwen38_sm100.QWEN38_SM100_DISPATCH) == expected_shapes
    assert set(qwen38_sm100.QWEN38_SM100_SUPPORTED_SHAPES) == expected_shapes

    valid_specs = set(sm100_core.CANDIDATE_SPEC_KEYS)
    for n, k in expected_shapes:
        buckets = qwen38_sm100.QWEN38_SM100_DISPATCH[(n, k)]
        assert buckets[-1][0] == sm100_core._INF
        for m in (0, *_SAMPLE_MS):
            spec = qwen38_sm100.select_qwen38_spec(n, k, m)
            assert spec in valid_specs

    assert qwen38_sm100.select_qwen38_spec(3584, 2560, 16, spec_override="L_64x8_s12_t2") == "L_64x8_s12_t2"
    monkeypatch.setenv("BATCH_INVARIANT_QWEN38_SM100_SPEC", "L_64x8_s12_t2")
    assert qwen38_sm100.select_qwen38_spec(640, 2560, 32) == "L_sw_64x32_c11"

    with pytest.raises(ValueError, match="unsupported Qwen3.8"):
        qwen38_sm100.select_qwen38_spec(49, 2560, 16)
    with pytest.raises(ValueError, match="Unknown Qwen3.8"):
        qwen38_sm100.select_qwen38_spec(640, 2560, 16, spec_override="missing_spec")

    # Aligned (2560, 1536) rank-local K-views pass layout validation before CUDA check.
    full_x = torch.zeros((4, 6144), dtype=torch.bfloat16)
    full_w = torch.zeros((2560, 6144), dtype=torch.bfloat16)
    out = torch.zeros((4, 2560), dtype=torch.bfloat16)
    x_kview = full_x[:, 1536:3072]
    w_kview = full_w[:, 1536:3072]
    assert not x_kview.is_contiguous() and not w_kview.is_contiguous()
    with pytest.raises(RuntimeError, match="one CUDA device"):
        qwen38_sm100.run_qwen38_sm100_linear_into(x_kview, w_kview, out)

    # Unaligned K-view or strided non-O-projection shape is rejected before CUDA check.
    with pytest.raises(RuntimeError, match="layout"):
        qwen38_sm100.validate_qwen38_sm100_inputs(full_x[:, 1:1537], w_kview, out)
    with pytest.raises(RuntimeError, match="unsupported Qwen3.8"):
        qwen38_sm100.run_qwen38_sm100_linear_into(
            torch.zeros((4, 2560), dtype=torch.bfloat16),
            torch.zeros((49, 2560), dtype=torch.bfloat16),
            torch.zeros((4, 49), dtype=torch.bfloat16),
        )


def test_core_deepgemm_dispatch_and_wired_models() -> None:
    calls: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor, str]] = []
    fake_dg = SimpleNamespace(
        bf16_gemm_nt=lambda x, w, out, compiled_dims="nk": calls.append((x, w, out, compiled_dims))
    )

    x0 = torch.zeros((0, 2816), dtype=torch.bfloat16)
    w = torch.zeros((1024, 2816), dtype=torch.bfloat16)
    o0 = torch.zeros((0, 1024), dtype=torch.bfloat16)
    sm100_core.run_sm100_spec_into(x0, w, o0, spec="deep_gemm", load_deep_gemm_fn=lambda: fake_dg)
    gemma4_sm100.run_sm100_linear_into(x0, w, o0, load_deep_gemm_fn=lambda: fake_dg)
    assert calls == []

    x = torch.zeros((8, 2816), dtype=torch.bfloat16)
    o = torch.zeros((8, 1024), dtype=torch.bfloat16)
    sm100_core.run_sm100_spec_into(x, w, o, spec="deep_gemm", load_deep_gemm_fn=lambda: fake_dg)
    sm100_core.run_sm100_spec_into(x, w, o, spec="dg_nk", load_deep_gemm_fn=lambda: fake_dg)
    sm100_core.run_sm100_spec_into(x, w, o, spec="dg_mnk", load_deep_gemm_fn=lambda: fake_dg)
    sm100_core.run_deepgemm_nt_into(x, w, o, load_deep_gemm_fn=lambda: fake_dg)
    assert [c[3] for c in calls] == ["nk", "nk", "mnk", "nk"]

    with pytest.raises(KeyError, match="Unknown SM100"):
        sm100_core._get_runner("does_not_exist", lambda: fake_dg)

    q35_src = (KERNELS_DIR / "qwen35" / "linear.py").read_text()
    q38_src = (KERNELS_DIR / "qwen38" / "linear.py").read_text()
    assert "sm100_core" not in q35_src
    assert "sm100_core" not in q38_src
    assert "linear_sm100" in q35_src
    assert "linear_sm100" in q38_src


def test_arch_helper_cpu_and_sm_capability_dispatch(monkeypatch: pytest.MonkeyPatch) -> None:
    from invariant_kernel.kernels.common import arch as _arch

    cpu_t = torch.zeros((2, 4))
    assert _arch.sm_capability(cpu_t) == (0, 0)
    assert _arch.sm_capability("cpu") == (0, 0)
    assert _arch.sm_capability(torch.device("cpu")) == (0, 0)
    assert not _arch.is_sm100(cpu_t)
    assert not _arch.is_sm90(cpu_t)

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (10, 0))
    assert _arch.sm_capability(None) == (10, 0)
    assert _arch.is_sm100(None) is True
    assert _arch.is_sm103(None) is False
    assert _arch.is_sm90(None) is False
    assert _arch.cute_arch_tag(None) == "sm_100a"
    assert _arch.cute_compile_options("--opt-level 3", None) == "--opt-level 3 --gpu-arch sm_100a"

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (10, 3))
    assert _arch.sm_capability("cuda:0") == (10, 3)
    assert _arch.is_sm100("cuda:0") is True
    assert _arch.is_sm103("cuda:0") is True
    assert _arch.is_sm90("cuda:0") is False
    assert _arch.cute_arch_tag("cuda:0") == "sm_103a"
    assert (
        _arch.cute_compile_options("--opt-level 3 --enable-tvm-ffi", "cuda:0")
        == "--opt-level 3 --enable-tvm-ffi --gpu-arch sm_103a"
    )

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda dev=None: (9, 0))
    assert _arch.sm_capability("cuda:0") == (9, 0)
    assert _arch.is_sm90("cuda:0") is True
    assert _arch.is_sm100("cuda:0") is False
    assert _arch.is_sm103("cuda:0") is False


def test_lean_tma_store_spec_2cta_validation_and_defaults() -> None:
    # Default tma_store=False retains strict 2-CTA tile_n % 32 == 0 check.
    with pytest.raises(ValueError, match="2-CTA"):
        sm100_core._LeanSpec((256, 144, 64), (2, 1))

    # tma_store=True uses cute.select and permits 2-CTA tile_n % 16 == 0 (e.g. 80, 144).
    spec_odd = sm100_core._LeanSpec(
        (256, 144, 64), (2, 1), tma_store=True, epi_stage=3, epi_tile_n=48, static_k_tiles=5
    )
    assert spec_odd.tma_store is True
    assert spec_odd.epi_stage == 3
    assert spec_odd.epi_tile_n == 48
    assert spec_odd.static_k_tiles == 5

    with pytest.raises(ValueError, match="2-CTA"):
        sm100_core._LeanSpec((256, 72, 64), (2, 1), tma_store=True)

    # All committed LT_* specs in _LEAN_SPECS have tma_store=True and valid 2-CTA tile_n.
    lt_keys = [k for k in sm100_core._LEAN_SPECS if k.startswith("LT_")]
    assert len(lt_keys) >= 5
    for key in lt_keys:
        assert sm100_core._LEAN_SPECS[key].tma_store is True
