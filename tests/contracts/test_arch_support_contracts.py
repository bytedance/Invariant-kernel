# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU contracts for arch_profiles plugins, resolve_backend(), check_support(), and CI matrix."""

from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace
import warnings

import pytest

from _shared.arch_reachability import find_sm100_hardcodes_in_paths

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


@pytest.mark.contract
class TestArchProfilesAndConventionRouting:
    def test_arch_profiles_auto_discovers_sm100_and_sm103(self) -> None:
        from invariant_kernel.kernels.common import arch

        profiles = arch.discover_arch_profiles(refresh=True)
        assert {100, 103} <= set(profiles)
        assert profiles[100].arch_tag == "sm_100a" and profiles[100].fallback_sm is None
        assert profiles[103].arch_tag == "sm_103a" and profiles[103].fallback_sm == 100
        assert arch.fallback_chain(103) == (103, 100)
        assert arch.fallback_chain(100) == (100,)
        assert arch.fallback_chain(80) == ()

    def test_probe_and_resolve_backend_plugin_registration_and_fallback(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel.kernels.common import arch

        pkg, op = "invariant_kernel.kernels.common.linear", "core"
        assert {100, 103} <= set(arch.probe_backend_sms(pkg, op))

        # New arch plugin registers dynamically without touching arch.py / device.py.
        sm90 = arch.ArchProfile(
            sm=90,
            capability=(9, 0),
            arch_tag="sm_90a",
            fallback_sm=None,
            label="Hopper/SM90",
            sku_resolver=lambda name, sms: "h20" if ("h20" in name and "h200" not in name and 0 < sms <= 96) else "h100",
        )
        arch.register_arch_profile(sm90)
        try:
            assert 90 in arch.registered_sms() and 90 not in arch.probe_backend_sms(pkg, op)
            with pytest.raises(arch.UnsupportedArchitectureError) as exc:
                arch.resolve_backend(pkg, op, sm=90)
            assert exc.value.current_sm == 90 and {100, 103} <= set(exc.value.supported_sms)
        finally:
            arch.unregister_arch_profile(90)
            arch._BACKEND_CACHE.pop((pkg, op, 90), None)

        # SM103 falls back cleanly to sm100_core via convention routing.
        imported: list[str] = []
        sentinel = SimpleNamespace(tag="sm100_core_sentinel")
        arch._BACKEND_CACHE.pop((pkg, op, 103), None)
        monkeypatch.setattr(arch.importlib, "import_module", lambda name: (imported.append(name), sentinel)[1])
        try:
            assert arch.resolve_backend(pkg, op, sm=103) is sentinel
            assert imported == [f"{pkg}.sm100_{op}"]
        finally:
            arch._BACKEND_CACHE.pop((pkg, op, 103), None)


@pytest.mark.contract
class TestModelSupportPreflightAndPolicies:
    def test_model_support_matrix_and_source_anti_drift(self, tmp_path: Path) -> None:
        from invariant_kernel import support
        from invariant_kernel.kernels.common.arch import probe_backend_sms
        from invariant_kernel.vllm import VALID_MODEL_PROFILES

        assert set(support.MODEL_SUPPORT_MATRIX) == set(VALID_MODEL_PROFILES)
        for profile, spec in support.MODEL_SUPPORT_MATRIX.items():
            assert spec.profile == profile
            for pkg, op in spec.required_ops:
                assert spec.supported_sms <= probe_backend_sms(pkg, op), f"Drift in {profile}: {pkg}.{op}"
            if 103 in spec.supported_sms:
                dirs = tuple(KERNELS_ROOT / d for d in _PROFILE_KERNEL_DIRS.get(profile, ()))
                hits = find_sm100_hardcodes_in_paths(dirs, rel_base=REPO_ROOT)
                assert not hits, f"SM100 hardcode drift in {profile}:\n" + "\n".join(hits[:10])

        # Negative control: AST scanner catches both sm_100a and (10, 0).
        bad = tmp_path / "bad.py"
        bad.write_text("ARCH = 'sm_100a'\nif cap != (10, 0):\n    raise RuntimeError()\n", encoding="utf-8")
        assert len(find_sm100_hardcodes_in_paths((tmp_path,), rel_base=tmp_path)) == 2

    def test_support_module_zero_torch_fresh_subprocess(self) -> None:
        env = {**os.environ, "PYTHONPATH": str(REPO_ROOT / "src")}
        code = (
            "import json, sys; from invariant_kernel.support import check_support; "
            "print(json.dumps({'torch': 'torch' in sys.modules, "
            "'s100': check_support('qwen35', sm=100).supported, "
            "'s103': check_support('qwen35', sm=103).supported, "
            "'s90': check_support('qwen35', sm=90).supported}))"
        )
        out = subprocess.run([sys.executable, "-S", "-c", code], env=env, capture_output=True, text=True, check=True)
        payload = json.loads(out.stdout.strip())
        assert payload == {"torch": False, "s100": True, "s103": True, "s90": False}

    def test_check_support_and_custom_single_arch_model(self) -> None:
        import invariant_kernel as ik
        from invariant_kernel import support

        assert ik.check_support("qwen35", sm=100).supported is True
        assert ik.check_support("Qwen/Qwen3.5-35B-A3B", sm=103).supported is True
        no_hopper = ik.check_support("qwen35", sm=90)
        assert not no_hopper.supported and no_hopper.supported_sms == (100, 103) and no_hopper.missing_ops

        b200_only = support.ModelSupportSpec(
            "community_b200_only", frozenset({100}), (("invariant_kernel.kernels.common.linear", "core"),)
        )
        ik.register_model_support("community_b200_only", b200_only)
        try:
            assert ik.check_support("community_b200_only", sm=100).supported is True
            r103 = ik.check_support("community_b200_only", sm=103)
            assert not r103.supported and r103.supported_sms == (100,) and "supported_sms=(100,)" in r103.reason
        finally:
            support.unregister_model_support("community_b200_only")

    def test_enforce_policy_and_all_three_facades(self, monkeypatch: pytest.MonkeyPatch) -> None:
        from invariant_kernel import support, transformers as ik_tf, veomni as ik_veomni, vllm as ik_vllm

        monkeypatch.setattr(support, "detect_current_sm", lambda device=None: 90)
        monkeypatch.delenv(support.ON_UNSUPPORTED_ENV_VAR, raising=False)

        with pytest.raises(support.UnsupportedArchitectureError) as exc:
            support.enforce_model_support("qwen35", sm=90)
        assert isinstance(exc.value, RuntimeError) and "on_unsupported='fallback'" in str(exc.value)

        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            rep = support.enforce_model_support("qwen35", sm=90, on_unsupported="fallback")
        assert rep is not None and not rep.supported and any("non-0-ULP" in str(x.message) for x in w)

        monkeypatch.setenv(support.ON_UNSUPPORTED_ENV_VAR, "fallback")
        with warnings.catch_warnings(record=True) as w_env:
            warnings.simplefilter("always")
            assert support.enforce_model_support("qwen35", sm=90) is not None and len(w_env) == 1
        with pytest.raises(support.UnsupportedArchitectureError):
            support.enforce_model_support("qwen35", sm=90, on_unsupported="strict")

        monkeypatch.delenv(support.ON_UNSUPPORTED_ENV_VAR, raising=False)
        fake_hf = SimpleNamespace(
            config=SimpleNamespace(model_type="qwen3_5_moe", architectures=["Qwen3_5MoeForCausalLM"]),
            modules=lambda: (),
        )
        # vLLM, VeRL, Transformers, and VeOmni facades all enforce strict by default and warn+bypass on fallback.
        for fn in (
            lambda **kw: ik_vllm.vllm_engine_kwargs("Qwen/Qwen3.5-35B-A3B", configure_env=False, **kw),
            lambda **kw: ik_vllm.vllm_serve_args("Qwen/Qwen3.5-35B-A3B", **kw),
            lambda **kw: ik_vllm.verl_hydra_overrides("qwen35", **kw),
            lambda **kw: ik_tf.apply_invariant_kernel(fake_hf, backend="transformers", **kw),
            lambda **kw: ik_tf.apply_invariant_kernel_to_qwen35(fake_hf, **kw),
            lambda **kw: ik_veomni.apply_invariant_kernel_to_veomni(fake_hf, **kw),
        ):
            with pytest.raises(support.UnsupportedArchitectureError):
                fn()
            with warnings.catch_warnings(record=True) as wf:
                warnings.simplefilter("always")
                res = fn(on_unsupported="fallback")
            assert any("non-0-ULP" in str(x.message) for x in wf)
            if isinstance(res, dict):
                assert res.get("applied") is False or "compilation_config" not in res
            elif isinstance(res, list):
                assert res == []
            else:
                env_fb, cmd_fb = res
                assert env_fb == {} and "--compilation-config" not in cmd_fb

        # Fallback preserves native caller flags (including --enforce-eager & --kernel-config) verbatim.
        with warnings.catch_warnings(record=True) as w_fb_flags:
            warnings.simplefilter("always")
            env_fb, cmd_fb = ik_vllm.vllm_serve_args(
                "Qwen/Qwen3.5-35B-A3B",
                extra_argv=("--enforce-eager", "--kernel-config", '{"foo":1}'),
                on_unsupported="fallback",
            )
        assert env_fb == {} and "--enforce-eager" in cmd_fb and "--kernel-config" in cmd_fb
        assert '{"foo":1}' in cmd_fb and any("non-0-ULP" in str(x.message) for x in w_fb_flags)

        # CLI forwards --on-unsupported for both serve and verl-args.
        with pytest.raises(support.UnsupportedArchitectureError):
            ik_vllm.cli_main(["verl-args", "qwen35"])
        with warnings.catch_warnings(record=True) as w_cli:
            warnings.simplefilter("always")
            assert ik_vllm.cli_main(["verl-args", "qwen35", "--on-unsupported", "fallback"]) == 0
            assert ik_vllm.cli_main(["serve", "Qwen/Qwen3.5-35B-A3B", "--print-cmd", "--on-unsupported", "fallback"]) == 0
        assert len(w_cli) >= 2


@pytest.mark.contract
class TestDeviceGuardReachabilityAndPytestArch:
    def test_require_supported_cuda_device_blocks_sm90_unless_allowed(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel import device as dev_mod
        from invariant_kernel.kernels.common import arch

        arch.register_arch_profile(
            arch.ArchProfile(90, (9, 0), "sm_90a", None, "Hopper/SM90", lambda _n, _s: "h100")
        )
        monkeypatch.setattr(dev_mod, "_device_index", lambda device=None: 0)
        monkeypatch.setattr(dev_mod, "effective_cuda_sm", lambda index=0: 90)
        monkeypatch.setattr(dev_mod.torch.cuda, "get_device_name", lambda index=0: "NVIDIA H100")
        try:
            with pytest.raises(arch.UnsupportedArchitectureError):
                dev_mod.require_supported_cuda_device()
            assert dev_mod.require_supported_cuda_device(allowed_sms=arch.registered_sms())["sm"] == 90
        finally:
            arch.unregister_arch_profile(90)

    def test_dynamic_reachability_handles_suffix_prefix_and_rejects_orphans(self) -> None:
        from _shared.arch_reachability import ARCH_PROFILES_PKG, iter_dynamic_arch_edges

        sources = {
            ARCH_PROFILES_PKG: "",
            f"{ARCH_PROFILES_PKG}.sm100": "",
            f"{ARCH_PROFILES_PKG}.sm103": "",
            "invariant_kernel.kernels.common.demo.ep": "resolve_backend(__package__, 'ep')",
            "invariant_kernel.kernels.common.demo.ep_sm90": "",
            "invariant_kernel.kernels.common.demo._sm90_ep": "",
            "invariant_kernel.kernels.common.demo.sm100_ep": "",
            "invariant_kernel.kernels.common.demo.static_only": "def f(): pass",
            "invariant_kernel.kernels.common.demo.static_only_sm90": "",
            "invariant_kernel.kernels.common.demo.orphan": "",
        }
        edges = set(iter_dynamic_arch_edges(sources, get_source=sources.__getitem__, require_resolve_backend=True))
        assert (ARCH_PROFILES_PKG, f"{ARCH_PROFILES_PKG}.sm100") in edges
        assert (ARCH_PROFILES_PKG, f"{ARCH_PROFILES_PKG}.sm103") in edges
        assert ("invariant_kernel.kernels.common.demo.ep", "invariant_kernel.kernels.common.demo.ep_sm90") in edges
        assert ("invariant_kernel.kernels.common.demo.ep", "invariant_kernel.kernels.common.demo._sm90_ep") in edges
        assert ("invariant_kernel.kernels.common.demo.ep", "invariant_kernel.kernels.common.demo.sm100_ep") in edges
        assert all("static_only_sm90" not in c and "orphan" not in c for _, c in edges)

    def test_conftest_arch_markers_and_cli_filter(self) -> None:
        import conftest as tests_conftest

        class _Item:
            def __init__(self, name: str, marks: tuple[str, ...]) -> None:
                self.name = name
                self.path = REPO_ROOT / "tests" / "kernels" / f"{name}.py"
                self.fspath = str(self.path)
                self._marks = [getattr(pytest.mark, m) for m in marks]

            def iter_markers(self):
                return iter(self._marks)

            def add_marker(self, mark) -> None:
                self._marks.append(mark)

            @property
            def names(self) -> set[str]:
                return {m.name for m in self._marks}

        for m in ("blackwell", "hopper", "sm90", "sm100", "sm100_only", "sm103"):
            it = _Item(f"test_{m}_demo", (m,))
            tests_conftest.pytest_collection_modifyitems(None, [it])
            assert {"gpu", "kernel"} <= it.names

        def _filter(arch_opt: str) -> tuple[list[str], list[str]]:
            items = [
                _Item("generic", ("gpu",)),
                _Item("bw", ("blackwell",)),
                _Item("b200", ("sm100",)),
                _Item("b200_strict", ("sm100_only",)),
                _Item("b300", ("sm103",)),
                _Item("hp", ("hopper",)),
                _Item("sm90", ("sm90",)),
            ]
            des: list[str] = []
            cfg = SimpleNamespace(
                getoption=lambda k, default=None: arch_opt if k == "--arch" else default,
                hook=SimpleNamespace(pytest_deselected=lambda items: des.extend(i.name for i in items)),
            )
            tests_conftest.pytest_collection_modifyitems(cfg, items)
            return [i.name for i in items], des

        assert _filter("sm103") == (["generic", "bw", "b200", "b300"], ["b200_strict", "hp", "sm90"])
        assert _filter("sm100") == (["generic", "bw", "b200", "b200_strict"], ["b300", "hp", "sm90"])
        assert _filter("sm90") == (["generic", "hp", "sm90"], ["bw", "b200", "b200_strict", "b300"])
        assert _filter("all")[1] == []

    def test_require_model_supported_and_multi_gpu_guards(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from _shared import cuda as shared_cuda
        from invariant_kernel import support

        monkeypatch.setattr(shared_cuda.torch.cuda, "is_available", lambda: True)
        monkeypatch.setattr(support, "detect_current_sm", lambda device=None: 103)
        assert shared_cuda.has_model_support("qwen35") is True
        shared_cuda.require_model_supported("qwen35")

        monkeypatch.setattr(support, "detect_current_sm", lambda device=None: 90)
        assert shared_cuda.has_model_support("qwen35") is False
        with pytest.raises(pytest.skip.Exception, match="sm_90"):
            shared_cuda.require_model_supported("qwen35")


@pytest.mark.contract
def test_impact_selector_arch_profiles_support_hub_and_dynamic_propagation(tmp_path: Path) -> None:
    from tools import impact_test_selector as its

    assert its.infer_target_backends(["src/invariant_kernel/kernels/common/arch_profiles/sm90.py"], requires_gpu_regression=True) == ("sm90",)
    assert its.infer_target_backends(["src/invariant_kernel/kernels/common/arch_profiles/sm103.py"], requires_gpu_regression=True) == ("sm103",)
    assert its.infer_target_backends(["src/invariant_kernel/kernels/common/arch_profiles/sm100.py"], requires_gpu_regression=True) == ("sm100", "sm103")

    supported = its._load_model_supported_backends(REPO_ROOT)
    assert set(supported) == set(its.MODEL_FAMILIES) and supported["qwen35"] == ("sm100", "sm103")
    assert its.compute_model_backend_matrix(
        ("qwen35", "b200_only"), its.BACKEND_QUEUES, {"qwen35": ("sm100", "sm103"), "b200_only": ("sm100",)}
    ) == {"qwen35": ("sm100", "sm103"), "b200_only": ("sm100",)}

    rep_sm103 = its.analyze_impact(REPO_ROOT, ["src/invariant_kernel/kernels/common/arch_profiles/sm103.py"])
    assert len(rep_sm103.affected_models) == len(its.MODEL_FAMILIES) and rep_sm103.target_backends == ("sm103",)

    rep_sup = its.analyze_impact(REPO_ROOT, ["src/invariant_kernel/support.py"])
    assert set(rep_sup.affected_models) == set(its.MODEL_FAMILIES)
    assert rep_sup.touched_vllm and rep_sup.touched_trainer_integrations
    assert {"vllm", "trainer"} <= set(rep_sup.layer1_gpu_tests) and "layer3_standalone" in rep_sup.commands
    assert "Model-backend matrix:" in its.format_text_report(rep_sup)

    # Dynamic convention backend propagates to dependent models without static import.
    for sub in ("src/invariant_kernel/kernels/common/demo", "src/invariant_kernel/kernels/qwen35", "tests/kernels"):
        (tmp_path / sub).mkdir(parents=True)
    (tmp_path / "src/invariant_kernel/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/common/demo/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/common/demo/ep.py").write_text(
        "from invariant_kernel.kernels.common.arch import resolve_backend\ndef run(): return resolve_backend(__package__, 'ep')\n",
        encoding="utf-8",
    )
    (tmp_path / "src/invariant_kernel/kernels/common/demo/ep_sm90.py").write_text("def run(): return 90\n", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/qwen35/moe_block.py").write_text(
        "from invariant_kernel.kernels.common.demo import ep\n", encoding="utf-8"
    )
    (tmp_path / "tests/kernels/test_qwen35_demo_ep.py").write_text(
        "import pytest\nfrom invariant_kernel.kernels.qwen35 import moe_block\n@pytest.mark.sm90\ndef test_ep(): assert moe_block\n",
        encoding="utf-8",
    )
    rep = its.analyze_impact(tmp_path, ["src/invariant_kernel/kernels/common/demo/ep_sm90.py"])
    assert "invariant_kernel.kernels.common.demo.ep" in rep.reachable_src_modules
    assert "qwen35" in rep.affected_models and "tests/kernels/test_qwen35_demo_ep.py" in rep.layer1_marked_gpu_files
    assert rep.target_backends == ("sm90",)
