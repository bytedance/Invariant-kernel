# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU AST and unit guardrails preventing SM103 (B300/GB300) regressions in base kernels."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from _shared.arch_reachability import find_sm100_hardcodes_in_paths, find_sm100_hardcodes_in_source

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
BASE_SCOPE_PATHS = (
    SRC_ROOT / "device.py",
    SRC_ROOT / "ops" / "_validation.py",
    SRC_ROOT / "kernels" / "common",
    SRC_ROOT / "kernels" / "gdn",
)
# Files that legitimately define the SM100 profile / tag string itself.
_SM100_TAG_ALLOWLIST = frozenset({
    "src/invariant_kernel/kernels/common/arch.py",
    "src/invariant_kernel/kernels/common/arch_profiles/sm100.py",
    "src/invariant_kernel/kernels/common/cute_aot_cache.py",
})


@pytest.mark.contract
class TestSm103BaseContracts:
    def test_no_sm100_only_hardcodes_in_base_kernels(self) -> None:
        # Negative controls prove AST scan catches all 3 regression patterns.
        assert find_sm100_hardcodes_in_source("ok = torch.cuda.get_device_capability(d) == (10, 0)\n", "neg.py")
        assert find_sm100_hardcodes_in_source('load_or_compile_cute_aot(cuda_arch="sm_100a")\n', "neg.py")
        assert find_sm100_hardcodes_in_source('OPTS = "--opt-level 3 --gpu-arch sm_100a"\n', "neg.py")

        hits = [
            h for h in find_sm100_hardcodes_in_paths(BASE_SCOPE_PATHS, rel_base=REPO_ROOT)
            if h.split(":", 1)[0] not in _SM100_TAG_ALLOWLIST
        ]
        assert not hits, "SM103 regression: SM100-only hardcodes in base kernels:\n" + "\n".join(hits)

    def test_arch_device_and_aot_cache_isolate_sm100_vs_sm103(
        self, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
    ) -> None:
        from invariant_kernel import device as dev_mod
        from invariant_kernel.kernels.common import arch, cute_aot_cache as aot

        arch._SM100_FAST_CACHE.clear()
        monkeypatch.setattr(arch, "sm_capability", lambda device=None: (10, 3))
        assert arch.is_sm100() and arch.is_sm103() and arch.cute_arch_tag() == "sm_103a"
        assert arch.cute_compile_options() == "--opt-level 3 --gpu-arch sm_103a --enable-tvm-ffi"

        monkeypatch.setattr(arch, "sm_capability", lambda device=None: (10, 0))
        assert arch.is_sm100() and not arch.is_sm103() and arch.cute_arch_tag() == "sm_100a"

        assert {100, 103} <= set(dev_mod.SUPPORTED_CUDA_SMS)
        monkeypatch.setattr(dev_mod, "_device_index", lambda device=None: 0)
        monkeypatch.setattr(dev_mod, "effective_cuda_sm", lambda index=0: 103)
        monkeypatch.setattr(dev_mod.torch.cuda, "get_device_name", lambda index=0: "NVIDIA GB300")
        assert dev_mod.require_supported_cuda_device()["sm"] == 103

        monkeypatch.setattr(aot, "cute_arch_tag", lambda device=None: "sm_103a")
        d100 = aot._compute_key_digest(key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_100a", enable_tvm_ffi=False)
        d103 = aot._compute_key_digest(key_parts=("k",), source_files=(), compile_options="", cuda_arch="sm_103a", enable_tvm_ffi=False)
        assert d100 != d103

        seen: list[str] = []
        orig = aot._compute_key_digest
        monkeypatch.setattr(aot, "_compute_key_digest", lambda **kw: (seen.append(str(kw["cuda_arch"])), orig(**kw))[1])
        aot.load_or_compile_cute_aot(key_parts=("a",), cuda_arch="sm_100a", cache_dir=tmp_path, build_fn=object)
        aot.load_or_compile_cute_aot(key_parts=("b",), cache_dir=tmp_path, build_fn=object)
        assert seen == ["sm_100a", "sm_103a"]

    def test_fa4_producer_sm103_tuning_keys_present(self) -> None:
        fa4_path = SRC_ROOT / "kernels" / "common" / "fa4" / "producer.py"
        tree = ast.parse(fa4_path.read_text(encoding="utf-8"), filename=str(fa4_path))
        tuning_dict = next(
            (
                n.value
                for n in ast.walk(tree)
                if (isinstance(n, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "_TUNING_CONFIG" for t in n.targets) and isinstance(n.value, ast.Dict))
                or (isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "_TUNING_CONFIG" and isinstance(n.value, ast.Dict))
            ),
            None,
        )
        assert tuning_dict is not None
        keys = {ast.literal_eval(k) for k in tuning_dict.keys if k is not None}
        for exp in ((True, False, 256, True), (True, True, 256, True), (True, False, 512, True), (True, True, 512, True)):
            assert exp in keys

    def test_triton_4elem_sum_ptx_classifier_and_gpu_profile_mig_safety(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch

        assert arch._classify_triton_4elem_sum_ptx("add.f32x2 %rd1, %rd2, %rd3; shfl.sync.bfly.b32") == "f32x2"
        assert arch._classify_triton_4elem_sum_ptx("add.rn.f32x2 %rd1, %rd2, %rd3; shfl.sync.bfly.b32") == "f32x2"
        assert arch._classify_triton_4elem_sum_ptx("add.f32 %r1, %r2, %r3; shfl.sync.bfly.b32") == "scalar"
        assert arch._classify_triton_4elem_sum_ptx("unknown.op") == "triton"
        monkeypatch.setattr(arch, "is_sm103", lambda device=None: False)
        assert arch.resolve_sm103_triton_4elem_sum_mode() == "scalar"

        for cap, name, sms, exp in (
            ((10, 3), "NVIDIA GB300", 152, "gb300"),
            ((10, 0), "NVIDIA B200", 148, "b200"),
            ((9, 0), "NVIDIA H20", 78, "h20"),
            ((9, 0), "NVIDIA H100 80GB HBM3", 132, "h100"),
            ((9, 0), "NVIDIA H200", 132, "h100"),
            ((9, 0), "NVIDIA H800", 132, "h800"),
            ((9, 0), "NVIDIA H100 80GB HBM3 MIG 3g.40gb", 42, "sm90"),
            ((8, 0), "NVIDIA A100", 108, "unknown"),
        ):
            monkeypatch.setattr(arch, "sm_capability", lambda _d=None, c=cap: c)
            monkeypatch.setattr(arch, "_device_name_lower", lambda _d=None, n=name.lower(): n)
            monkeypatch.setattr(arch, "sm_count", lambda _d=None, s=sms: s)
            assert arch.gpu_profile() == exp

    def test_pin_local_rank_ib_hca_gb300_4gpu_2to1_symmetry(self, tmp_path: Path) -> None:
        from tools._common import pin_local_rank_ib_hca

        ib_root = tmp_path / "infiniband"
        for i in range(8):
            p = ib_root / f"mlx5_{i}" / "ports" / "1"
            p.mkdir(parents=True)
            (p / "state").write_text("4: ACTIVE\n")
            (p / "link_layer").write_text("InfiniBand\n")

        for nnodes, ep_size in ((2, 8), (4, 8), (4, 4), (4, 2)):
            assigned: list[set[str]] = []
            for local_rank in range(4):
                hca = pin_local_rank_ib_hca(
                    {}, local_rank=local_rank, local_world_size=4,
                    nnodes=nnodes, ep_size=ep_size, ib_root=ib_root, total_physical_gpus=4,
                )
                assert hca is not None
                pair = set(hca.split(","))
                assert len(pair) == 2
                assigned.append(pair)
            assert len(set().union(*assigned)) == 8

    def test_fp8_moe_alignment_and_bf16_deep_gemm_fallback_specs(self) -> None:
        moe_path = SRC_ROOT / "kernels" / "common" / "fp8" / "moe.py"
        tree = ast.parse(moe_path.read_text(encoding="utf-8"), filename=str(moe_path))
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_select_fp8_moe_alignment")
        mod = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod)
        ns: dict[str, Any] = {"FP8_BLOCK_SIZE": 128, "is_sm103": lambda _d=None: False}
        exec(compile(mod, str(moe_path), "exec"), ns)
        fn = ns["_select_fp8_moe_alignment"]

        assert fn(num_route_slots=65536, num_local_experts=64) == 128
        ns["is_sm103"] = lambda _d=None: True
        assert fn(num_route_slots=65536, num_local_experts=64) == 256
        assert fn(num_route_slots=4096, num_local_experts=64) == 64

        from invariant_kernel.kernels.common.linear import sm100_core

        for n in (64, 128, 1024, 2560, 8192, 12288):
            for m in sm100_core._sm103_deep_gemm_fallback_probe_ms(n):
                assert sm100_core.is_valid_spec_key(sm100_core._select_deep_gemm_fallback_spec(m, n))
