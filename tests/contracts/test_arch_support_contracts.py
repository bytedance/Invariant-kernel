# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pure-CPU contracts for arch_profiles plugins, resolve_backend(), check_support(), and CI matrix."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace
from typing import Any
import warnings

import pytest


REPO_ROOT = Path(__file__).resolve().parents[2]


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
            # Without sm90_ep_ce.py, SM90 is not reported as supported and resolve_backend fails closed.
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

        # Probe an actual repo convention module with mocked import_module so zero CUDA is touched.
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
    def test_model_support_matrix_matches_profiles_and_ops_anti_drift(self) -> None:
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

    def test_check_support_offline_and_b200_only_community_model(self) -> None:
        import invariant_kernel as ik
        from invariant_kernel import support

        ok_b200 = ik.check_support("qwen35", sm=100)
        assert ok_b200.supported is True
        assert ok_b200.missing_ops == ()

        ok_b300 = ik.check_support("Qwen/Qwen3.5-35B-A3B", sm=103)
        assert ok_b300.supported is True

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
            assert r103.missing_ops == ()
            assert "supported_sms=(100,)" in r103.reason
        finally:
            support.unregister_model_support("community_b200_only")

    def test_enforce_model_support_strict_vs_fallback_and_env_var(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        from invariant_kernel import support

        # Default strict fails closed with structured error.
        monkeypatch.delenv(support.ON_UNSUPPORTED_ENV_VAR, raising=False)
        with pytest.raises(support.UnsupportedArchitectureError) as exc_info:
            support.enforce_model_support("qwen35", sm=90)
        assert isinstance(exc_info.value, RuntimeError)
        assert exc_info.value.profile == "qwen35"
        assert exc_info.value.current_sm == 90
        assert "on_unsupported='fallback'" in str(exc_info.value)

        # Explicit fallback warns loudly and returns unsupported report.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            rep = support.enforce_model_support("qwen35", sm=90, on_unsupported="fallback")
        assert rep is not None and rep.supported is False
        assert any("non-0-ULP" in str(w.message) for w in caught)

        # Env var fallback applies when explicit arg is omitted, but explicit strict wins.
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

        # Simulate running on an unsupported SM90 GPU without needing real CUDA.
        monkeypatch.setattr(support, "detect_current_sm", lambda device=None: 90)
        monkeypatch.delenv(support.ON_UNSUPPORTED_ENV_VAR, raising=False)

        # 1. vllm_engine_kwargs: strict raises before setting env; fallback returns clean native kwargs.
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

        # 2. transformers.apply_invariant_kernel: strict raises; fallback skips patch cleanly.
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
        assert res_tf["applied"] is False
        assert res_tf["fallback"] is True
        assert res_tf["current_sm"] == 90

        # 3. veomni.apply_invariant_kernel_to_veomni: strict raises; fallback skips patch cleanly.
        with pytest.raises(support.UnsupportedArchitectureError):
            ik_veomni.apply_invariant_kernel_to_veomni(fake_hf)
        with warnings.catch_warnings(record=True):
            warnings.simplefilter("always")
            res_ve = ik_veomni.apply_invariant_kernel_to_veomni(fake_hf, on_unsupported="fallback")
        assert res_ve["applied"] is False
        assert res_ve["fallback"] is True


@pytest.mark.contract
def test_impact_selector_arch_profiles_and_model_backend_matrix() -> None:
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

    # Intersecting with a B200-only model keeps only sm100 even when all backends are targeted.
    matrix = its.compute_model_backend_matrix(
        ("qwen35", "community_b200_only"),
        its.BACKEND_QUEUES,
        {"qwen35": ("sm100", "sm103"), "community_b200_only": ("sm100",)},
    )
    assert matrix == {"qwen35": ("sm100", "sm103"), "community_b200_only": ("sm100",)}

    # Convention-routed backend (<pkg>.sm90_opx) propagates upward to <pkg>.opx callers
    # even when opx.py resolves it dynamically without a static `import sm90_opx`.
    rep_bw = its.analyze_impact(
        REPO_ROOT,
        ["src/invariant_kernel/kernels/common/moe/sm100_swiglu.py"],
    )
    assert len(rep_bw.affected_models) > 0
    assert rep_bw.target_backends == ("sm100", "sm103")


@pytest.mark.contract
def test_impact_selector_convention_backend_propagates_without_static_import(tmp_path: Path) -> None:
    from tools import impact_test_selector as its

    (tmp_path / "src/invariant_kernel/kernels/common/demo").mkdir(parents=True)
    (tmp_path / "src/invariant_kernel/kernels/qwen35").mkdir(parents=True)
    (tmp_path / "tests/kernels").mkdir(parents=True)

    (tmp_path / "src/invariant_kernel/__init__.py").write_text("", encoding="utf-8")
    (tmp_path / "src/invariant_kernel/kernels/common/demo/__init__.py").write_text("", encoding="utf-8")
    # Public OP entrypoint has NO static import of ep_sm90 (uses dynamic resolve_backend).
    (tmp_path / "src/invariant_kernel/kernels/common/demo/ep.py").write_text(
        "def run():\n    return None\n",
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


@pytest.mark.contract
def test_adversarial_p0_p1_fixes_regression(monkeypatch: pytest.MonkeyPatch) -> None:
    """Anti-regression for all 5 P0/P1 findings from the adversarial architecture audit."""
    from invariant_kernel import device as dev_mod, support, transformers as ik_tf, vllm as ik_vllm
    from invariant_kernel.kernels.common import arch
    from tests.contracts import test_code_hygiene_and_deadcode_contracts as hygiene
    from tools import impact_test_selector as its

    # 1. P0 (#3): arch_profiles/sm103.py & support.py propagate upward to models & GPU tests.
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
    assert "layer3_standalone" in rep_sup.commands
    txt = its.format_text_report(rep_sup)
    assert "Model-backend matrix:" in txt

    # 2. P1 (Blind Spot 1): vllm_serve_args fallback never KeyErrors and clears runtime_env.
    monkeypatch.setattr(support, "detect_current_sm", lambda device=None: 90)
    monkeypatch.delenv(support.ON_UNSUPPORTED_ENV_VAR, raising=False)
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

    # 3. P1 (#5): direct apply_invariant_kernel_to_<model> enforces preflight.
    fake_hf = SimpleNamespace(
        config=SimpleNamespace(model_type="qwen3_5_moe", architectures=["Qwen3_5MoeForCausalLM"]),
        modules=lambda: (),
    )
    with pytest.raises(support.UnsupportedArchitectureError):
        ik_tf.apply_invariant_kernel_to_qwen35(fake_hf)
    with warnings.catch_warnings(record=True):
        warnings.simplefilter("always")
        res_direct = ik_tf.apply_invariant_kernel_to_qwen35(fake_hf, on_unsupported="fallback")
    assert res_direct["applied"] is False and res_direct["fallback"] is True

    # 4. P1 (Blind Spot 2): require_supported_cuda_device still blocks SM90 by default
    # even when SM90 is dynamically registered, while explicit allowed_sms allows it.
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

    # 5. P1 (#2): Gate C2 recognizes both suffix (<op>_sm90.py) and legacy prefix (sm90_<op>.py).
    synth_files = {
        "src/invariant_kernel/__init__.py": "from .kernels.common.demo import ep\n",
        "src/invariant_kernel/kernels/common/demo/__init__.py": "",
        "src/invariant_kernel/kernels/common/demo/ep.py": (
            "def run():\n    return resolve_backend(__package__, 'ep')\n"
        ),
        "src/invariant_kernel/kernels/common/demo/ep_sm90.py": "def run():\n    return 90\n",
        "src/invariant_kernel/kernels/common/demo/sm100_ep.py": "def run():\n    return 100\n",
        "src/invariant_kernel/kernels/common/demo/orphan.py": "def unused():\n    return 0\n",
    }
    orphans = hygiene.find_runtime_unreachable_src_modules(synth_files)
    assert not any("ep_sm90" in v or "sm100_ep" in v for v in orphans), orphans
    assert any("orphan" in v for v in orphans), orphans
