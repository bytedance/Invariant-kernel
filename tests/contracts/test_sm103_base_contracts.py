# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU AST and unit contract guardrails preventing SM103 (GB300) regressions in base kernels."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
BASE_SCOPE_PATHS = (
    SRC_ROOT / "device.py",
    SRC_ROOT / "ops" / "_validation.py",
    SRC_ROOT / "kernels" / "common",
    SRC_ROOT / "kernels" / "gdn",
)


def _iter_base_py_files() -> list[Path]:
    files: list[Path] = []
    for p in BASE_SCOPE_PATHS:
        if p.is_file():
            files.append(p)
        elif p.is_dir():
            files.extend(sorted(p.rglob("*.py")))
    return files


def _find_hardcoded_sm100_only_capability_checks(source: str, rel_path: str) -> list[str]:
    tree = ast.parse(source, filename=rel_path)
    hits: list[str] = []

    def _is_cap_call(node: ast.AST) -> bool:
        if not isinstance(node, ast.Call):
            return False
        fn = node.func
        name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
        return name in {"get_device_capability", "sm_capability"}

    def _is_sm100_tuple(node: ast.AST) -> bool:
        if not isinstance(node, ast.Tuple) or len(node.elts) != 2:
            return False
        a, b = node.elts
        return (
            isinstance(a, ast.Constant)
            and a.value == 10
            and isinstance(b, ast.Constant)
            and b.value == 0
        )

    for node in ast.walk(tree):
        if not isinstance(node, ast.Compare) or len(node.ops) != 1 or len(node.comparators) != 1:
            continue
        if not isinstance(node.ops[0], (ast.Eq, ast.NotEq)):
            continue
        left, right = node.left, node.comparators[0]
        if (_is_cap_call(left) and _is_sm100_tuple(right)) or (
            _is_sm100_tuple(left) and _is_cap_call(right)
        ):
            hits.append(
                f"{rel_path}:{node.lineno}: hardcoded (10, 0)-only capability check; "
                "use is_sm100() or BLACKWELL_SM100_FAMILY"
            )
    return hits


def _find_hardcoded_sm100a_in_cute_aot_or_opts(source: str, rel_path: str) -> list[str]:
    tree = ast.parse(source, filename=rel_path)
    hits: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            fn_name = fn.attr if isinstance(fn, ast.Attribute) else (fn.id if isinstance(fn, ast.Name) else "")
            if fn_name == "load_or_compile_cute_aot":
                for kw in node.keywords:
                    if (
                        kw.arg == "cuda_arch"
                        and isinstance(kw.value, ast.Constant)
                        and kw.value.value == "sm_100a"
                    ):
                        hits.append(
                            f"{rel_path}:{kw.value.lineno}: hardcoded cuda_arch='sm_100a' in "
                            "load_or_compile_cute_aot; omit to default to cute_arch_tag()"
                        )
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            val = node.value
            if "--gpu-arch sm_100a" in val or "--gpu-arch=sm_100a" in val:
                hits.append(
                    f"{rel_path}:{node.lineno}: hardcoded '--gpu-arch sm_100a' literal; "
                    "use cute_compile_options()"
                )
    return hits


class TestSm103BaseAstGuardrails:
    def test_synthetic_negative_controls_catch_sm103_regressions(self) -> None:
        bad_cap = "ok = torch.cuda.get_device_capability(dev) == (10, 0)\n"
        assert _find_hardcoded_sm100_only_capability_checks(bad_cap, "synthetic.py")

        bad_aot = 'load_or_compile_cute_aot(key_parts=("k",), cuda_arch="sm_100a", build_fn=fn)\n'
        assert _find_hardcoded_sm100a_in_cute_aot_or_opts(bad_aot, "synthetic.py")

        bad_opt = 'OPTS = "--opt-level 3 --gpu-arch sm_100a --enable-tvm-ffi"\n'
        assert _find_hardcoded_sm100a_in_cute_aot_or_opts(bad_opt, "synthetic.py")

    def test_no_hardcoded_sm100_only_capability_equality_in_base_kernels(self) -> None:
        violations: list[str] = []
        for py_path in _iter_base_py_files():
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            violations.extend(
                _find_hardcoded_sm100_only_capability_checks(py_path.read_text(encoding="utf-8"), rel)
            )
        assert not violations, (
            "SM103/GB300 regression: hardcoded (10, 0)-only capability comparison in base kernels:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )

    def test_no_hardcoded_sm100a_in_base_aot_or_compile_options(self) -> None:
        violations: list[str] = []
        for py_path in _iter_base_py_files():
            rel = py_path.relative_to(REPO_ROOT).as_posix()
            violations.extend(
                _find_hardcoded_sm100a_in_cute_aot_or_opts(py_path.read_text(encoding="utf-8"), rel)
            )
        assert not violations, (
            "SM103/GB300 regression: hardcoded sm_100a in base CuTe AOT or compile options:\n"
            + "\n".join(f"  - {v}" for v in violations)
        )


class TestSm103BaseCpuContracts:
    def test_arch_sm103_family_and_compile_options(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from invariant_kernel.kernels.common import arch

        arch._SM100_FAST_CACHE.clear()
        monkeypatch.setattr(arch, "sm_capability", lambda device=None: (10, 3))
        assert arch.is_sm100() is True
        assert arch.is_sm103() is True
        assert arch.cute_arch_tag() == "sm_103a"
        assert arch.cute_compile_options() == "--opt-level 3 --gpu-arch sm_103a --enable-tvm-ffi"

        monkeypatch.setattr(arch, "sm_capability", lambda device=None: (10, 0))
        assert arch.is_sm100() is True
        assert arch.is_sm103() is False
        assert arch.cute_arch_tag() == "sm_100a"
        assert arch.cute_compile_options() == "--opt-level 3 --gpu-arch sm_100a --enable-tvm-ffi"

    def test_device_require_supported_cuda_device_accepts_sm103(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel import device as dev_mod

        assert {100, 103} <= set(dev_mod.SUPPORTED_CUDA_SMS)
        monkeypatch.setattr(dev_mod, "_device_index", lambda device=None: 0)
        monkeypatch.setattr(dev_mod, "effective_cuda_sm", lambda index=0: 103)
        monkeypatch.setattr(dev_mod.torch.cuda, "get_device_name", lambda index=0: "NVIDIA GB300")
        info = dev_mod.require_supported_cuda_device()
        assert info["sm"] == 103

    def test_aot_cache_isolates_sm100_and_sm103(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from invariant_kernel.kernels.common import cute_aot_cache as aot

        monkeypatch.setattr(aot, "cute_arch_tag", lambda device=None: "sm_103a")
        d100 = aot._compute_key_digest(
            key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_100a", enable_tvm_ffi=False
        )
        d103 = aot._compute_key_digest(
            key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_103a", enable_tvm_ffi=False
        )
        assert d100 != d103

        seen: list[str] = []
        orig_digest = aot._compute_key_digest

        def _spy_digest(**kwargs: Any) -> str:
            seen.append(str(kwargs["cuda_arch"]))
            return orig_digest(**kwargs)

        monkeypatch.setattr(aot, "_compute_key_digest", _spy_digest)
        aot.load_or_compile_cute_aot(
            key_parts=("explicit_test",),
            cuda_arch="sm_100a",
            cache_dir=tmp_path,
            build_fn=lambda: object(),
        )
        aot.load_or_compile_cute_aot(
            key_parts=("default_test",),
            cache_dir=tmp_path,
            build_fn=lambda: object(),
        )
        assert seen == ["sm_100a", "sm_103a"]

    def test_fa4_producer_sm103_tuning_keys_present(self) -> None:
        fa4_path = SRC_ROOT / "kernels" / "common" / "fa4" / "producer.py"
        tree = ast.parse(fa4_path.read_text(encoding="utf-8"), filename=str(fa4_path))
        tuning_dict: ast.Dict | None = None
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name) and tgt.id == "_TUNING_CONFIG" and isinstance(node.value, ast.Dict):
                        tuning_dict = node.value
            elif isinstance(node, ast.AnnAssign):
                if isinstance(node.target, ast.Name) and node.target.id == "_TUNING_CONFIG" and isinstance(node.value, ast.Dict):
                    tuning_dict = node.value
        assert tuning_dict is not None, "Could not locate _TUNING_CONFIG dict in fa4/producer.py"
        keys = {ast.literal_eval(k) for k in tuning_dict.keys if k is not None}
        for expected in (
            (True, False, 256, True),
            (True, True, 256, True),
            (True, False, 512, True),
            (True, True, 512, True),
        ):
            assert expected in keys, f"Missing SM103 FA4 _TUNING_CONFIG key {expected!r}"

    def test_triton_4elem_sum_ptx_classifier_and_fail_closed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch

        assert arch._classify_triton_4elem_sum_ptx("add.f32x2 %rd1, %rd2, %rd3; shfl.sync.bfly.b32") == "f32x2"
        assert arch._classify_triton_4elem_sum_ptx("add.rn.f32x2 %rd1, %rd2, %rd3; shfl.sync.bfly.b32") == "f32x2"
        assert arch._classify_triton_4elem_sum_ptx("add.f32 %r1, %r2, %r3; shfl.sync.bfly.b32") == "scalar"
        assert arch._classify_triton_4elem_sum_ptx("unknown.op") == "triton"
        monkeypatch.setattr(arch, "is_sm103", lambda device=None: False)
        assert arch.resolve_sm103_triton_4elem_sum_mode() == "scalar"

    def test_pin_local_rank_ib_hca_gb300_2to1(self, tmp_path: Path) -> None:
        from tools._common import pin_local_rank_ib_hca

        ib_root = tmp_path / "infiniband"
        for i in range(8):
            p = ib_root / f"mlx5_{i}" / "ports" / "1"
            p.mkdir(parents=True)
            (p / "state").write_text("4: ACTIVE\n")
            (p / "link_layer").write_text("InfiniBand\n")

        env_gb300: dict[str, str] = {}
        chosen = pin_local_rank_ib_hca(
            env_gb300,
            local_rank=2,
            local_world_size=4,
            nnodes=4,
            ep_size=2,
            ib_root=ib_root,
            total_physical_gpus=4,
        )
        assert chosen == "mlx5_4,mlx5_5"

        # Full 4-GPU/node GB300 cross-node (2x4 / 4x4) symmetry: all 4 local ranks get disjoint 2-HCA pairs.
        for nnodes, ep_size in ((2, 8), (4, 8), (4, 4)):
            assigned: list[set[str]] = []
            for local_rank in range(4):
                env_r: dict[str, str] = {}
                hca = pin_local_rank_ib_hca(
                    env_r,
                    local_rank=local_rank,
                    local_world_size=4,
                    nnodes=nnodes,
                    ep_size=ep_size,
                    ib_root=ib_root,
                    total_physical_gpus=4,
                )
                assert hca is not None
                pair = set(hca.split(","))
                assert len(pair) == 2
                assigned.append(pair)
            assert len(set().union(*assigned)) == 8, f"Overlapping IB HCAs across 4 GB300 ranks: {assigned}"

    def test_gpu_profile_joint_identification_and_mig_safety(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch

        cases = [
            ((10, 3), "NVIDIA GB300", 152, "gb300"),
            ((10, 0), "NVIDIA B200", 148, "b200"),
            ((9, 0), "NVIDIA H20", 78, "h20"),
            ((9, 0), "NVIDIA H100 80GB HBM3", 132, "h100"),
            ((9, 0), "NVIDIA H200", 132, "h100"),
            ((9, 0), "NVIDIA H800", 132, "h800"),
            # MIG-sliced H100 (<= 96 SMs) must never be misclassified as H20.
            ((9, 0), "NVIDIA H100 80GB HBM3 MIG 3g.40gb", 42, "sm90"),
            ((8, 0), "NVIDIA A100", 108, "unknown"),
        ]
        for cap, name, sms, expected in cases:
            monkeypatch.setattr(arch, "sm_capability", lambda _d=None, c=cap: c)
            monkeypatch.setattr(arch, "_device_name_lower", lambda _d=None, n=name.lower(): n)
            monkeypatch.setattr(arch, "sm_count", lambda _d=None, s=sms: s)
            assert arch.gpu_profile() == expected, f"Failed for {(cap, name, sms)}"

    def test_fp8_moe_alignment_b200_128_vs_gb300_256(self) -> None:
        moe_path = SRC_ROOT / "kernels" / "common" / "fp8" / "moe.py"
        tree = ast.parse(moe_path.read_text(encoding="utf-8"), filename=str(moe_path))
        fn_node = next(
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name == "_select_fp8_moe_alignment"
        )
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        ns: dict[str, Any] = {"FP8_BLOCK_SIZE": 128, "torch": Any, "is_sm103": lambda _d=None: False}
        exec(compile(mod, str(moe_path), "exec"), ns)
        fn = ns["_select_fp8_moe_alignment"]

        assert fn(num_route_slots=32768, num_local_experts=64) == 128
        ns["is_sm103"] = lambda _d=None: True
        assert fn(num_route_slots=32768, num_local_experts=64) == 256
        assert fn(num_route_slots=4096, num_local_experts=64) == 64

    def test_bf16_deep_gemm_fallback_specs_valid_and_sm_aware(self) -> None:
        from invariant_kernel.kernels.common.linear import sm100_core

        for n in (64, 128, 1024, 2560, 8192, 12288):
            for m in sm100_core._sm103_deep_gemm_fallback_probe_ms(n):
                for sms in (148, 152):
                    spec = sm100_core._select_deep_gemm_fallback_spec(m, n, sm_count=sms)
                    assert sm100_core.is_valid_spec_key(spec), (
                        f"Invalid fallback spec {spec!r} for m={m}, n={n}, sms={sms}"
                    )

    def test_selected_cute_eligibility_guard_mock(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from invariant_kernel.kernels.common.logprob import sm100_selected_cute as sc

        class _FakeTensor:
            def __init__(self, *, is_cuda: bool, dtype: Any, shape: tuple[int, ...]) -> None:
                self.is_cuda = is_cuda
                self.dtype = dtype
                self.shape = shape

        monkeypatch.setattr(sc, "_CUTE_AVAILABLE", False)
        t = _FakeTensor(is_cuda=True, dtype=sc.torch.bfloat16, shape=(512, sc._VOCAB))
        assert (
            sc.try_launch_sm100_selected_logprobs_0ulp_cute(
                t, t, t, num_token_ids=1, max_contiguous_4=False,
                split_max_rows=4096, precomputed_row_max=None, softcap_val=0.0,
            )
            is False
        )

        monkeypatch.setattr(sc, "_CUTE_AVAILABLE", True)
        bad_vocab = _FakeTensor(is_cuda=True, dtype=sc.torch.bfloat16, shape=(512, 1024))
        assert (
            sc.try_launch_sm100_selected_logprobs_0ulp_cute(
                bad_vocab, bad_vocab, bad_vocab, num_token_ids=1, max_contiguous_4=False,
                split_max_rows=4096, precomputed_row_max=None, softcap_val=0.0,
            )
            is False
        )
        small_rows = _FakeTensor(is_cuda=True, dtype=sc.torch.bfloat16, shape=(64, sc._VOCAB))
        assert (
            sc.try_launch_sm100_selected_logprobs_0ulp_cute(
                small_rows, small_rows, small_rows, num_token_ids=1, max_contiguous_4=False,
                split_max_rows=4096, precomputed_row_max=None, softcap_val=0.0,
            )
            is False
        )
