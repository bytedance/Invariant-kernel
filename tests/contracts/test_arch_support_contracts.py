# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU contracts for arch_profiles plugins, resolve_backend(), check_support(), and CI matrix."""

from __future__ import annotations

import ast
import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
from typing import Any
import warnings

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]
KERNELS_ROOT = REPO_ROOT / "src" / "invariant_kernel" / "kernels"

_PROFILE_KERNEL_DIRS: dict[str, tuple[str, ...]] = {
    "qwen35": ("qwen35",),
    "gemma4": ("gemma4",),
    "qwen38": ("qwen38",),
    "qwen4_35b": ("qwen35", "qwen38"),
    "glm5": ("glm5",),
    "inkling2": ("inkling2",),
    "deepseek_v41": ("deepseek_v41",),
}


def _find_sm100_hardcodes_in_dir(root: Path, *, rel_base: Path = REPO_ROOT) -> list[str]:
    """Scan ``root`` for hardcoded ``sm_100a`` or ``(10, 0)`` capability comparisons."""
    hits: list[str] = []
    if not root.is_dir():
        return hits
    for py in sorted(root.rglob("*.py")):
        src = py.read_text(encoding="utf-8")
        tree = ast.parse(src, filename=str(py))
        rel = py.relative_to(rel_base).as_posix()
        for node in ast.walk(tree):
            if isinstance(node, ast.Constant) and node.value == "sm_100a":
                hits.append(f"{rel}:{node.lineno}: hardcoded 'sm_100a'")
            elif isinstance(node, ast.Compare):
                for side in (node.left, *node.comparators):
                    if (
                        isinstance(side, ast.Tuple)
                        and len(side.elts) == 2
                        and all(isinstance(e, ast.Constant) for e in side.elts)
                        and (side.elts[0].value, side.elts[1].value) == (10, 0)
                    ):
                        hits.append(f"{rel}:{node.lineno}: hardcoded (10, 0) capability compare")
    return hits


def _find_model_sm100_hardcodes(profile: str) -> list[str]:
    """Scan model-specific kernel dirs for hardcoded ``sm_100a`` or ``(10, 0)`` capability checks."""
    hits: list[str] = []
    for subdir in _PROFILE_KERNEL_DIRS.get(profile, ()):
        hits.extend(_find_sm100_hardcodes_in_dir(KERNELS_ROOT / subdir))
    return hits


@pytest.mark.contract
class TestArchProfilesAndConventionRouting:
    def test_arch_profiles_auto_discovers_sm100_and_sm103(self) -> None:
        from invariant_kernel.kernels.common import arch

        profiles = arch.discover_arch_profiles(refresh=True)
        assert {100, 103} <= set(profiles.keys())
        assert profiles[100].arch_tag == "sm_100a"
        assert profiles[100].fallback_sm is None
        assert profiles[103].arch_tag == "sm_103a"
        assert profiles[103].fallback_sm == 100
        assert arch.fallback_chain(103) == (103, 100)
        assert arch.fallback_chain(100) == (100,)
        assert arch.fallback_chain(80) == ()

    def test_probe_backend_sms_and_resolve_backend_fallback_chain(self) -> None:
        from invariant_kernel.kernels.common import arch

        avail = arch.probe_backend_sms("invariant_kernel.kernels.common.moe", "ep_ce")
        assert {100, 103} <= set(avail)

        # Registering a new arch plugin (e.g. SM90) requires zero edits to arch.py / device.py.
        sm90_prof = arch.ArchProfile(
            sm=90,
            capability=(9, 0),
            arch_tag="sm_90a",
            fallback_sm=None,
            label="Hopper/SM90",
            sku_resolver=lambda name, sms: "h20" if ("h20" in name and "h200" not in name and 0 < sms <= 96) else "h100",
        )
        arch.register_arch_profile(sm90_prof)
        try:
            assert 90 in arch.registered_sms()
            assert 90 not in arch.probe_backend_sms("invariant_kernel.kernels.common.moe", "ep_ce")
            with pytest.raises(arch.UnsupportedArchitectureError) as exc_info:
                arch.resolve_backend("invariant_kernel.kernels.common.moe", "ep_ce", sm=90)
            assert exc_info.value.current_sm == 90
            assert 100 in exc_info.value.supported_sms
            assert 103 in exc_info.value.supported_sms
        finally:
            arch.unregister_arch_profile(90)
            arch._BACKEND_CACHE.pop(("invariant_kernel.kernels.common.moe", "ep_ce", 90), None)

    def test_resolve_backend_resolves_pure_python_convention_module(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from invariant_kernel.kernels.common import arch

        imported: list[str] = []
        sentinel = SimpleNamespace(tag="sm100_ep_ce_sentinel")

        def _fake_import(name: str) -> Any:
            imported.append(name)
            return sentinel

        arch._BACKEND_CACHE.pop(("invariant_kernel.kernels.common.moe", "ep_ce", 103), None)
        monkeypatch.setattr(arch.importlib, "import_module", _fake_import)
        try:
            mod = arch.resolve_backend("invariant_kernel.kernels.common.moe", "ep_ce", sm=103)
            assert mod is sentinel
            assert imported == ["invariant_kernel.kernels.common.moe.sm100_ep_ce"]
        finally:
            arch._BACKEND_CACHE.pop(("invariant_kernel.kernels.common.moe", "ep_ce", 103), None)


@pytest.mark.contract
class TestModelSupportPreflightAndPolicies:
    def test_model_support_matrix_matches_profiles_and_ops_anti_drift(self, tmp_path: Path) -> None:
        from invariant_kernel import support
        from invariant_kernel.kernels.common.arch import probe_backend_sms
        from invariant_kernel.vllm import VALID_MODEL_PROFILES

        assert set(support.MODEL_SUPPORT_MATRIX.keys()) == set(VALID_MODEL_PROFILES)
        for profile, spec in support.MODEL_SUPPORT_MATRIX.items():
            assert spec.profile == profile
            for pkg, op in spec.required_ops:
                actual_sms = probe_backend_sms(pkg, op)
                assert spec.supported_sms <= actual_sms, (
                    f"Drift: {profile} declares supported_sms={spec.supported_sms} "
                    f"but {pkg}.{op} only provides {actual_sms}"
                )
            if 103 in spec.supported_sms:
                hardcodes = _find_model_sm100_hardcodes(profile)
                assert not hardcodes, (
                    f"Anti-drift violation: {profile} claims SM103 support in MODEL_SUPPORT_MATRIX "
                    f"but still has SM100-only hardcodes:\n" + "\n".join(f"  - {h}" for h in hardcodes[:10])
                )
        # Negative control: prove the AST scanner catches hardcoded sm_100a and (10, 0) checks.
        bad = tmp_path / "bad_kernel.py"
        bad.write_text("ARCH = 'sm_100a'\nif cap != (10, 0):\n    raise RuntimeError()\n", encoding="utf-8")
        hits = _find_sm100_hardcodes_in_dir(tmp_path, rel_base=tmp_path)
        assert len(hits) == 2

    def test_support_module_zero_torch_fresh_subprocess(self) -> None:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT / "src")
        code = (
            "import json, sys; "
            "from invariant_kernel.support import check_support; "
            "r100 = check_support('qwen35', sm=100); "
            "r103 = check_support('qwen35', sm=103); "
            "r90 = check_support('qwen35', sm=90); "
            "print(json.dumps({'torch_loaded': 'torch' in sys.modules, "
            "'r100': r100.supported, 'r103': r103.supported, 'r90': r90.supported}))"
        )
        proc = subprocess.run(
            [sys.executable, "-S", "-c", code],
            env=env,
            capture_output=True,
            text=True,
            check=True,
        )
        payload = json.loads(proc.stdout.strip())
        assert payload["torch_loaded"] is False
        assert payload["r100"] is True
        assert payload["r103"] is True
        assert payload["r90"] is False

    def test_check_support_offline_and_multi_arch_registration(self) -> None:
        import invariant_kernel as ik
        from invariant_kernel import support

        ok_b200 = ik.check_support("qwen35", sm=100)
        assert ok_b200.supported is True
        assert ok_b200.missing_ops == ()

        ok_b300 = ik.check_support("Qwen/Qwen3.5-35B-A3B", sm=103)
        assert ok_b300.supported is True
        assert ok_b300.missing_ops == ()

        no_hopper = ik.check_support("qwen35", sm=90)
        assert no_hopper.supported is False
        assert no_hopper.current_sm == 90
        assert no_hopper.supported_sms == (100, 103)
        assert len(no_hopper.missing_ops) > 0

        # Simulate a community-contributed model supporting only B200 (SM100).
        b200_only = support.ModelSupportSpec(
            profile="community_b200_only",
            supported_sms=frozenset({100}),
            required_ops=(("invariant_kernel.kernels.common.linear", "core"),),
        )
        ik.register_model_support("community_b200_only", b200_only)
        try:
            assert ik.check_support("community_b200_only", sm=100).supported is True
            r103 = ik.check_support("community_b200_only", sm=103)
            assert r103.supported is False
            assert r103.supported_sms == (100,)
            assert "supported_sms=(100,)" in r103.reason
        finally:
            support.unregister_model_support("community_b200_only")

    def test_enforce_model_support_strict_vs_fallback_and_env_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel import support

        monkeypatch.delenv(support.ON_UNSUPPORTED_ENV_VAR, raising=False)
        with pytest.raises(support.UnsupportedArchitectureError) as exc_info:
            support.enforce_model_support("qwen35", sm=90)
        assert isinstance(exc_info.value, RuntimeError)
        assert exc_info.value.profile == "qwen35"
        assert exc_info.value.current_sm == 90
        assert "on_unsupported='fallback'" in str(exc_info.value)

        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rep = support.enforce_model_support("qwen35", sm=90, on_unsupported="fallback")
        assert rep is not None and rep.supported is False
        assert any("non-0-ULP" in str(w.message) for w in caught)

        monkeypatch.setenv(support.ON_UNSUPPORTED_ENV_VAR, "fallback")
        with warnings.catch_warnings(record=True) as caught_env:
            warnings.simplefilter("always")
            rep2 = support.enforce_model_support("qwen35", sm=90)
        assert rep2 is not None and rep2.supported is False
        assert len(caught_env) == 1

        with pytest.raises(support.UnsupportedArchitectureError):
            support.enforce_model_support("qwen35", sm=90, on_unsupported="strict")

    def test_facades_wire_on_unsupported_strict_and_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel import support, transformers as ik_tf, veomni as ik_veomni, vllm as ik_vllm

        monkeypatch.setattr(support, "detect_current_sm", lambda device=None: 90)
        monkeypatch.delenv(support.ON_UNSUPPORTED_ENV_VAR, raising=False)

        # 1. vllm_engine_kwargs & vllm_serve_args
        with pytest.raises(support.UnsupportedArchitectureError):
            ik_vllm.vllm_engine_kwargs("Qwen/Qwen3.5-35B-A3B", configure_env=False)
        with warnings.catch_warnings(record=True) as w_vllm:
            warnings.simplefilter("always")
            kw = ik_vllm.vllm_engine_kwargs(
                "Qwen/Qwen3.5-35B-A3B", configure_env=False, on_unsupported="fallback"
            )
        assert kw["model"] == "Qwen/Qwen3.5-35B-A3B"
        assert "compilation_config" not in kw
        assert any("non-0-ULP" in str(w.message) for w in w_vllm)

        with pytest.raises(support.UnsupportedArchitectureError):
            ik_vllm.vllm_serve_args("Qwen/Qwen3.5-35B-A3B")
        with warnings.catch_warnings(record=True) as w_serve:
            warnings.simplefilter("always")
            env_fb, cmd_fb = ik_vllm.vllm_serve_args(
                "Qwen/Qwen3.5-35B-A3B", on_unsupported="fallback"
            )
        assert env_fb == {}
        assert "--compilation-config" not in cmd_fb
        assert cmd_fb[:3] == ["vllm", "serve", "Qwen/Qwen3.5-35B-A3B"]
        assert any("non-0-ULP" in str(w.message) for w in w_serve)

        # 2. transformers generic & per-model facades
        fake_hf = SimpleNamespace(
            config=SimpleNamespace(model_type="qwen3_5_moe", architectures=["Qwen3_5MoeForCausalLM"]),
            modules=lambda: (),
        )
        with pytest.raises(support.UnsupportedArchitectureError):
            ik_tf.apply_invariant_kernel(fake_hf, backend="transformers")
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res_tf = ik_tf.apply_invariant_kernel(
                fake_hf, backend="transformers", on_unsupported="fallback"
            )
        assert res_tf["applied"] is False and res_tf["fallback"] is True and res_tf["current_sm"] == 90

        with pytest.raises(support.UnsupportedArchitectureError):
            ik_tf.apply_invariant_kernel_to_qwen35(fake_hf)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res_direct = ik_tf.apply_invariant_kernel_to_qwen35(fake_hf, on_unsupported="fallback")
        assert res_direct["applied"] is False and res_direct["fallback"] is True

        # 3. veomni facade
        with pytest.raises(support.UnsupportedArchitectureError):
            ik_veomni.apply_invariant_kernel_to_veomni(fake_hf)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res_ve = ik_veomni.apply_invariant_kernel_to_veomni(fake_hf, on_unsupported="fallback")
        assert res_ve["applied"] is False and res_ve["fallback"] is True


@pytest.mark.contract
class TestDeviceGuardAndDynamicReachability:
    def test_require_supported_cuda_device_blocks_sm90_unless_explicitly_allowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel import device as dev_mod
        from invariant_kernel.kernels.common import arch

        sm90_prof = arch.ArchProfile(
            sm=90,
            capability=(9, 0),
            arch_tag="sm_90a",
            fallback_sm=None,
            label="Hopper/SM90",
            sku_resolver=lambda name, sms: "h100",
        )
        arch.register_arch_profile(sm90_prof)
        monkeypatch.setattr(dev_mod, "_device_index", lambda device=None: 0)
        monkeypatch.setattr(dev_mod, "effective_cuda_sm", lambda index=0: 90)
        monkeypatch.setattr(dev_mod.torch.cuda, "get_device_name", lambda index=0: "NVIDIA H100")
        try:
            with pytest.raises(arch.UnsupportedArchitectureError):
                dev_mod.require_supported_cuda_device()
            ok_multi = dev_mod.require_supported_cuda_device(allowed_sms=arch.registered_sms())
            assert ok_multi["sm"] == 90
        finally:
            arch.unregister_arch_profile(90)

    def test_shared_dynamic_reachability_handles_suffix_prefix_and_rejects_orphans(self) -> None:
        from _shared.arch_reachability import ARCH_PROFILES_PKG, iter_dynamic_arch_edges

        sources = {
            ARCH_PROFILES_PKG: "",
            f"{ARCH_PROFILES_PKG}.sm100": "",
            f"{ARCH_PROFILES_PKG}.sm103": "",
            "invariant_kernel.kernels.common.demo.ep": "resolve_backend(__package__, 'ep')",
            "invariant_kernel.kernels.common.demo.ep_sm90": "",
            "invariant_kernel.kernels.common.demo.sm100_ep": "",
            "invariant_kernel.kernels.common.demo.static_only": "def f(): pass",
            "invariant_kernel.kernels.common.demo.static_only_sm90": "",
            "invariant_kernel.kernels.common.demo.orphan": "",
        }
        edges = set(
            iter_dynamic_arch_edges(
                sources.keys(),
                get_source=sources.__getitem__,
                require_resolve_backend=True,
            )
        )
        assert (ARCH_PROFILES_PKG, f"{ARCH_PROFILES_PKG}.sm100") in edges
        assert (ARCH_PROFILES_PKG, f"{ARCH_PROFILES_PKG}.sm103") in edges
        assert (
            "invariant_kernel.kernels.common.demo.ep",
            "invariant_kernel.kernels.common.demo.ep_sm90",
        ) in edges
        assert (
            "invariant_kernel.kernels.common.demo.ep",
            "invariant_kernel.kernels.common.demo.sm100_ep",
        ) in edges
        # Without resolve_backend in parent, dead sibling backend must NOT become reachable.
        assert all("static_only_sm90" not in child for _, child in edges)
        assert all("orphan" not in child for _, child in edges)

    def test_conftest_arch_markers_imply_gpu_and_classify_kernel_boundary(self) -> None:
        import conftest as tests_conftest

        class _FakeItem:
            def __init__(self, path: Path, markers: tuple[str, ...]) -> None:
                self.path = path
                self.fspath = str(path)
                self._marks = [getattr(pytest.mark, m) for m in markers]

            def iter_markers(self):
                return iter(self._marks)

            def add_marker(self, mark) -> None:
                self._marks.append(mark)

            @property
            def names(self) -> set[str]:
                return {m.name for m in self._marks}

        for arch_m in ("sm90", "sm100", "sm103"):
            item = _FakeItem(REPO_ROOT / "tests" / "kernels" / f"test_{arch_m}_demo.py", (arch_m,))
            tests_conftest.pytest_collection_modifyitems(None, [item])
            assert "gpu" in item.names
            assert "kernel" in item.names

    def test_conftest_arch_cli_filter_uses_fallback_chain_and_deselects_disjoint(self) -> None:
        import conftest as tests_conftest

        class _FakeItem:
            def __init__(self, name: str, markers: tuple[str, ...]) -> None:
                self.name = name
                self.path = REPO_ROOT / "tests" / "kernels" / f"{name}.py"
                self.fspath = str(self.path)
                self._marks = [getattr(pytest.mark, m) for m in markers]

            def iter_markers(self):
                return iter(self._marks)

            def add_marker(self, mark) -> None:
                self._marks.append(mark)

        class _FakeConfig:
            def __init__(self, arch_opt: str) -> None:
                self._arch = arch_opt
                self.deselected: list[str] = []
                self.hook = SimpleNamespace(
                    pytest_deselected=lambda items: self.deselected.extend(i.name for i in items)
                )

            def getoption(self, name: str, default: Any = None) -> Any:
                return self._arch if name == "--arch" else default

        def _run(arch_opt: str) -> tuple[list[str], list[str]]:
            items = [
                _FakeItem("test_generic_op", ("gpu",)),
                _FakeItem("test_b200_op", ("sm100",)),
                _FakeItem("test_b300_op", ("sm103",)),
                _FakeItem("test_hopper_op", ("sm90",)),
            ]
            cfg = _FakeConfig(arch_opt)
            tests_conftest.pytest_collection_modifyitems(cfg, items)
            return [i.name for i in items], cfg.deselected

        # SM103 keeps generic + shared SM100 (fallback_chain) + SM103, deselects SM90.
        kept_103, des_103 = _run("sm103")
        assert kept_103 == ["test_generic_op", "test_b200_op", "test_b300_op"]
        assert des_103 == ["test_hopper_op"]

        # SM100 keeps generic + SM100, deselects SM103 + SM90.
        kept_100, des_100 = _run("sm100")
        assert kept_100 == ["test_generic_op", "test_b200_op"]
        assert des_100 == ["test_b300_op", "test_hopper_op"]

        # SM90 keeps generic + SM90, deselects SM100 + SM103.
        kept_90, des_90 = _run("sm90")
        assert kept_90 == ["test_generic_op", "test_hopper_op"]
        assert des_90 == ["test_b200_op", "test_b300_op"]

        # Default 'all' keeps everything unchanged.
        kept_all, des_all = _run("all")
        assert len(kept_all) == 4 and des_all == []


@pytest.mark.contract
def test_impact_selector_arch_profiles_support_hub_and_model_backend_matrix() -> None:
    from tools import impact_test_selector as its

    assert its.infer_target_backends(
        ["src/invariant_kernel/kernels/common/arch_profiles/sm90.py"],
        requires_gpu_regression=True,
    ) == ("sm90",)
    assert its.infer_target_backends(
        ["src/invariant_kernel/kernels/common/arch_profiles/sm103.py"],
        requires_gpu_regression=True,
    ) == ("sm103",)
    assert its.infer_target_backends(
        ["src/invariant_kernel/kernels/common/arch_profiles/sm100.py"],
        requires_gpu_regression=True,
    ) == ("sm100", "sm103")

    supported = its._load_model_supported_backends(REPO_ROOT)
    assert set(supported.keys()) == set(its.MODEL_FAMILIES)
    assert supported["qwen35"] == ("sm100", "sm103")

    matrix = its.compute_model_backend_matrix(
        ("qwen35", "community_b200_only"),
        its.BACKEND_QUEUES,
        {"qwen35": ("sm100", "sm103"), "community_b200_only": ("sm100",)},
    )
    assert matrix == {"qwen35": ("sm100", "sm103"), "community_b200_only": ("sm100",)}

    rep_sm103 = its.analyze_impact(
        REPO_ROOT, ["src/invariant_kernel/kernels/common/arch_profiles/sm103.py"]
    )
    assert len(rep_sm103.affected_models) == len(its.MODEL_FAMILIES)
    assert rep_sm103.target_backends == ("sm103",)
    assert len(rep_sm103.layer1_gpu_tests) > 0

    rep_sup = its.analyze_impact(REPO_ROOT, ["src/invariant_kernel/support.py"])
    assert set(rep_sup.affected_models) == set(its.MODEL_FAMILIES)
    assert rep_sup.touched_vllm is True
    assert rep_sup.touched_trainer_integrations is True
    assert "vllm" in rep_sup.layer1_gpu_tests and "trainer" in rep_sup.layer1_gpu_tests
    assert "layer3_standalone" in rep_sup.commands
    assert "Model-backend matrix:" in its.format_text_report(rep_sup)


@pytest.mark.contract
def test_impact_selector_convention_backend_propagates_without_static_import(tmp_path: Path) -> None:
    from tools import impact_test_selector as its

    (tmp_path / "src/invariant_kernel/kernels/common/demo").mkdir(parents=True)
    (tmp_path / "src/invariant_kernel/kernels/qwen35").mkdir(parents=True)
    (tmp_path / "tests/kernels").mkdir(parents=True)

    (tmp_path / "src/invariant_kernel/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/common/demo/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/common/demo/ep.py").write_text(
        "from invariant_kernel.kernels.common.arch import resolve_backend\n"
        "def run():\n    return resolve_backend(__package__, 'ep')\n",
        encoding="utf-8",
    )
    (tmp_path / "src/invariant_kernel/kernels/common/demo/ep_sm90.py").write_text(
        "def run():\n    return 90\n",
        encoding="utf-8",
    )
    (tmp_path / "src/invariant_kernel/kernels/qwen35/moe_block.py").write_text(
        "from invariant_kernel.kernels.common.demo import ep\n",
        encoding="utf-8",
    )
    (tmp_path / "tests/kernels/test_qwen35_demo_ep.py").write_text(
        "import pytest\nfrom invariant_kernel.kernels.qwen35 import moe_block\n"
        "@pytest.mark.sm90\ndef test_ep():\n    assert moe_block\n",
        encoding="utf-8",
    )

    rep = its.analyze_impact(
        tmp_path,
        ["src/invariant_kernel/kernels/common/demo/ep_sm90.py"],
    )
    assert "invariant_kernel.kernels.common.demo.ep" in rep.reachable_src_modules
    assert "invariant_kernel.kernels.qwen35.moe_block" in rep.reachable_src_modules
    assert "qwen35" in rep.affected_models
    assert "tests/kernels/test_qwen35_demo_ep.py" in rep.layer1_marked_gpu_files
    assert rep.target_backends == ("sm90",)
