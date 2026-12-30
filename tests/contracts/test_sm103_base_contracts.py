# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU AST and unit guardrails preventing SM103 (B300/GB300) regressions in base kernels."""

from __future__ import annotations

import ast
from pathlib import Path
from typing import Any

import pytest

from _shared.arch_reachability import (
    find_sm100_hardcodes_in_paths,
    find_sm100_hardcodes_in_source,
    find_unguarded_bf16_gemm_nt_in_paths,
    find_unguarded_bf16_gemm_nt_in_source,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"
# Files that legitimately define the SM100 profile / tag string itself.
_SM100_TAG_ALLOWLIST = frozenset({
    "src/invariant_kernel/kernels/common/arch.py",
    "src/invariant_kernel/kernels/common/arch_profiles/sm100.py",
})


@pytest.mark.contract
class TestSm103BaseContracts:
    def test_no_sm100_only_hardcodes_across_src(self) -> None:
        # Negative controls prove AST scan catches all 3 regression patterns.
        assert find_sm100_hardcodes_in_source("ok = torch.cuda.get_device_capability(d) == (10, 0)\n", "neg.py")
        assert find_sm100_hardcodes_in_source('load_or_compile_cute_aot(cuda_arch="sm_100a")\n', "neg.py")
        assert find_sm100_hardcodes_in_source('OPTS = "--opt-level 3 --gpu-arch sm_100a"\n', "neg.py")

        hits = [
            h for h in find_sm100_hardcodes_in_paths((SRC_ROOT,), rel_base=REPO_ROOT)
            if h.split(":", 1)[0] not in _SM100_TAG_ALLOWLIST
        ]
        assert not hits, "SM103 regression: SM100-only hardcodes in src/:\n" + "\n".join(hits)

    def test_no_unguarded_bf16_gemm_nt_calls_across_src(self) -> None:
        # Negative controls: direct dg.bf16_gemm_nt and cached getter without is_sm103 must fail.
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    dg.bf16_gemm_nt(x, w, o, compiled_dims='nk')\n",
            "neg_direct.py",
        )
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    _get_bf16_gemm_nt()(x, w, o, compiled_dims='nk')\n",
            "neg_getter.py",
        )
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    fn = _get_bf16_gemm_nt()\n    fn(x, w, o)\n",
            "neg_alias.py",
        )
        assert find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    if True:\n        fn = _get_bf16_gemm_nt()\n    fn(x, w, o)\n",
            "neg_cross_block.py",
        )
        # Positive controls: explicit is_sm103 early-return (incl. conjunction) and if/else guards pass.
        assert not find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    if x.is_cuda and is_sm103(x.device):\n        return run_deepgemm_nt_into(x, w, o)\n    dg.bf16_gemm_nt(x, w, o)\n",
            "pos_early.py",
        )
        assert not find_unguarded_bf16_gemm_nt_in_source(
            "def f(x, w, o):\n    if is_sm103(x.device):\n        run_deepgemm_nt_into(x, w, o)\n    else:\n        _get_bf16_gemm_nt()(x, w, o)\n",
            "pos_else.py",
        )

        hits = find_unguarded_bf16_gemm_nt_in_paths(
            (
                SRC_ROOT,
                REPO_ROOT / "tools" / "precompile_kernels.py",
                REPO_ROOT / "tools" / "kernel_benchmark",
                REPO_ROOT / "tests" / "_shared" / "refs.py",
                REPO_ROOT / "tests" / "contracts" / "test_plus1_eligibility_contracts.py",
            ),
            rel_base=REPO_ROOT,
        )
        assert not hits, (
            "SM103 regression: direct DeepGEMM bf16_gemm_nt calls missing is_sm103 guard:\n"
            + "\n".join(hits)
        )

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

    def test_cute_aot_cache_exports_and_fp8_bwd_vendored_cache(self, monkeypatch: pytest.MonkeyPatch) -> None:
        import sys
        from types import SimpleNamespace

        from invariant_kernel.kernels.common import cute_aot_cache as aot

        for sym in aot.__all__:
            assert hasattr(aot, sym), f"cute_aot_cache.__all__ lists undefined symbol {sym!r}"

        # Verify fp8/backward.py validates vendored DeepGEMM by module __name__ rather than hardcoded "deep_gemm".
        bwd_path = SRC_ROOT / "kernels" / "common" / "fp8" / "backward.py"
        tree = ast.parse(bwd_path.read_text(encoding="utf-8"), filename=str(bwd_path))
        fn_node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "_get_fp8_bwd_deepgemm_ops")
        mod_ast = ast.Module(body=[fn_node], type_ignores=[])
        ast.fix_missing_locations(mod_ast)

        vendored = SimpleNamespace(
            __name__="vllm.third_party.deep_gemm",
            fp8_gemm_nt="nt",
            fp8_gemm_nn="nn",
            fp8_gemm_tn="tn",
        )
        loads = 0

        def _fake_load() -> Any:
            nonlocal loads
            loads += 1
            return vendored

        ns: dict[str, Any] = {
            "sys": sys,
            "_CACHED_DG_MOD": None,
            "_CACHED_DG_BWD_OPS": None,
            "_load_fp8_deep_gemm": _fake_load,
        }
        exec(compile(mod_ast, str(bwd_path), "exec"), ns)
        monkeypatch.setitem(sys.modules, "vllm.third_party.deep_gemm", vendored)
        assert ns["_get_fp8_bwd_deepgemm_ops"]()[:3] == ("nt", "nn", "tn")
        assert ns["_get_fp8_bwd_deepgemm_ops"]()[:3] == ("nt", "nn", "tn")
        assert loads == 1, "vendored DeepGEMM cache missed on second call"

    def test_sm103_fp8_loader_lean_threshold_pdl_and_ptx_classifiers(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import importlib
        from types import SimpleNamespace

        from invariant_kernel.kernels.common.linear import deep_gemm_loader as dgl

        # 1. FP8 DeepGEMM loader policy: SM100 strictly pins 2.6.1 standalone; SM103 allows 2.8.1 + vendored.
        v281 = SimpleNamespace(__name__="vllm.third_party.deep_gemm", __version__="2.8.1")
        orig_imp = importlib.import_module

        def _fake_imp(name: str):
            if name == "deep_gemm":
                raise ImportError("no standalone deep_gemm")
            if name == "vllm.third_party.deep_gemm":
                return v281
            return orig_imp(name)

        monkeypatch.setattr(dgl.importlib, "import_module", _fake_imp)
        with pytest.raises(RuntimeError, match="2.6.1"):
            dgl.load_deep_gemm(required_version="2.6.1", allow_vllm_vendored=False)
        assert dgl.load_deep_gemm(required_version=("2.6.1", "2.8.1"), allow_vllm_vendored=True) is v281

        # 2. fp8/linear.py: SM103 raises Lean FP8 max M to 1024 and disables DeepGEMM PDL toggling.
        lin_src = (SRC_ROOT / "kernels" / "common" / "fp8" / "linear.py").read_text(encoding="utf-8")
        lin_tree = ast.parse(lin_src, filename="fp8/linear.py")
        consts = {
            n.target.id: ast.literal_eval(n.value)
            for n in lin_tree.body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.value is not None
            and n.target.id in ("_LEAN_FP8_GEMM_MAX_M", "_SM103_LEAN_FP8_GEMM_MAX_M", "_FP8_LINEAR_PDL_MAX_MACS")
        }
        assert consts["_LEAN_FP8_GEMM_MAX_M"] == 256
        assert consts["_SM103_LEAN_FP8_GEMM_MAX_M"] == 1024
        disp_node = next(n for n in lin_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_dispatch_fp8_gemm")
        disp_ast = ast.Module(body=[disp_node], type_ignores=[])
        ast.fix_missing_locations(disp_ast)
        pdl_seen: list[bool] = []
        lean_seen: list[int] = []
        fake_t = SimpleNamespace(device="cuda:0")
        ns_lin: dict[str, Any] = {
            "_LEAN_FP8_GEMM_MAX_M": 256,
            "_SM103_LEAN_FP8_GEMM_MAX_M": 1024,
            "_LEAN_FP8_GEMM_MAX_N": 16384,
            "_FP8_LINEAR_PDL_MAX_MACS": consts["_FP8_LINEAR_PDL_MAX_MACS"],
            "_is_sm103_cached": lambda _d: True,
            "_can_use_lean_fp8_gemm": lambda *a, **kw: True,
            "_run_lean_fp8_gemm": lambda _x, _xs, _w, _ws, _o, m, _n, _k: lean_seen.append(m),
            "_get_fp8_deepgemm_ops": lambda: ("dg", None, None),
            "_call_fp8_gemm_nt": lambda _fn, _g, _s, _x, _xs, _w, _ws, _o, pdl: pdl_seen.append(bool(pdl)),
        }
        exec(compile(disp_ast, "fp8/linear.py", "exec"), ns_lin)
        ns_lin["_dispatch_fp8_gemm"](fake_t, fake_t, fake_t, fake_t, fake_t, 512, 1024, 1024, x_aligned=False)
        ns_lin["_dispatch_fp8_gemm"](fake_t, fake_t, fake_t, fake_t, fake_t, 2048, 1024, 1024, x_aligned=False)
        assert lean_seen == [512] and pdl_seen == [False]
        ns_lin["_is_sm103_cached"] = lambda _d: False
        ns_lin["_dispatch_fp8_gemm"](fake_t, fake_t, fake_t, fake_t, fake_t, 512, 1024, 1024, x_aligned=False)
        assert pdl_seen == [False, True]

        # 3. qwen38/qsa/qk_gate_sm100.py: inv_rms PTX classifier handles f32x2 / scalar / triton fallback.
        qk_path = SRC_ROOT / "kernels" / "qwen38" / "qsa" / "qk_gate_sm100.py"
        qk_tree = ast.parse(qk_path.read_text(encoding="utf-8"), filename=str(qk_path))
        cls_node = next(n for n in qk_tree.body if isinstance(n, ast.FunctionDef) and n.name == "_classify_triton_inv_rms_ptx")
        qk_ns: dict[str, Any] = {}
        exec(compile(ast.Module(body=[cls_node], type_ignores=[]), str(qk_path), "exec"), qk_ns)
        clf = qk_ns["_classify_triton_inv_rms_ptx"]
        assert clf("rsqrt.approx.ftz.f32; div.full.f32; mul.f32x2; fma.rn.f32x2; add.f32x2") == "f32x2"
        assert clf("rsqrt.approx.ftz.f32; div.full.f32; fma.rn.f32") == "scalar"
        assert clf("rsqrt.approx.ftz.f32; mul.f32") == "triton"
        assert clf("unknown.op") == "triton"

        # 4. AOT tag isolation for SM103 pairwise_f32x2 variants across routing and GR backward.
        for rel, tag_sm103, tag_sm100 in (
            ("kernels/common/moe/sm100_routing.py", "sm100_moe_route_gemma4_128_k8_sm103_f32x2_v1", "sm100_moe_route_gemma4_128_k8_v1"),
            ("kernels/qwen38/gr/fused_ops.py", "qwen38_gr_rms_bwd_4cta_sm103_f32x2_v1", "qwen38_gr_rms_bwd_4cta_sm100_v2"),
            ("kernels/qwen38/gr/fused_ops.py", "qwen38_gr_inj_bwd_pdl_sm103_f32x2_v1", "qwen38_gr_inj_bwd_pdl_sm100_v2"),
            ("kernels/qwen38/qsa/qk_gate_sm100.py", "qwen38_qsa_qk_gate_sm103_f32x2_v1", "qwen38_qsa_qk_gate_sm100_v2"),
        ):
            txt = (SRC_ROOT / rel).read_text(encoding="utf-8")
            assert tag_sm103 in txt and tag_sm100 in txt, f"Missing SM103/SM100 AOT tag pair in {rel}"
