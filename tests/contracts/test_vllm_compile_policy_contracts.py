# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-hardcode CPU contract tests locking vLLM invariant compilation policy.

Enforces the permanent repo-wide invariant that EVERY vLLM invariant model
integration defaults to:

1. ``VLLM_COMPILE`` (``mode == 3``, ``backend == "inductor"``) fusing pointwise /
   residual / reshape / gate glue around opaque ``0-ULP`` custom-op boundaries, and
2. ``cudagraph_mode == "FULL_AND_PIECEWISE"`` eliminating host launch overhead on
   both uniform decode steps (``FULL``) and dynamic prefill/mixed subgraphs
   (``PIECEWISE``).

Auto-discovers every target with zero hardcoded allowlist:
- All ``*_invariant_compilation_config`` functions in
  ``invariant_kernel.integrations.vllm.compilation``;
- All model YAML profiles in ``configs/rl/models/*.yaml`` (base + every
  ``_arm_overrides`` arm) plus shared ``configs/rl/{base,arms/*,recipes/*}.yaml``;
- All profiles in ``tools/bench_vllm_standalone.py``
  (``PROFILE_DEFAULT_CUDAGRAPH_MODE`` and resolved ``build_engine_config``).
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
import inspect
from pathlib import Path
import sys
from typing import Any

import pytest
import yaml

from invariant_kernel.integrations.vllm import compilation as compilation_mod

REPO_ROOT = Path(__file__).resolve().parents[2]
CONFIGS_RL_ROOT = REPO_ROOT / "configs" / "rl"
MODELS_YAML_DIR = CONFIGS_RL_ROOT / "models"

_TOOLS_DIR = str(REPO_ROOT / "tools")
if _TOOLS_DIR not in sys.path:
    sys.path.insert(0, _TOOLS_DIR)

import bench_vllm_standalone as bench_mod  # noqa: E402

_REQUIRED_MODE = 3
_REQUIRED_CUDAGRAPH_MODE = "FULL_AND_PIECEWISE"
_COMPILE_MODE_NAME_TO_INT: dict[str, int] = {
    "NONE": 0,
    "STOCK_TORCH_COMPILE": 1,
    "DYNAMO_TRACE_ONCE": 2,
    "VLLM_COMPILE": 3,
}


def _effective_compile_mode(compilation_config: Mapping[str, Any]) -> int:
    """Resolve effective vLLM CompilationMode integer value.

    In vLLM (``VllmConfig.__post_init__``), omitting ``mode`` (``None``) defaults
    to ``CompilationMode.VLLM_COMPILE`` (``3``) when ``enforce_eager`` is False
    and optimization level is above ``O0``.
    """
    raw = compilation_config.get("mode")
    if raw is None:
        return _REQUIRED_MODE
    value = getattr(raw, "value", raw)
    if isinstance(value, str):
        normalized = value.strip().upper()
        if normalized in _COMPILE_MODE_NAME_TO_INT:
            return _COMPILE_MODE_NAME_TO_INT[normalized]
        return int(normalized)
    return int(value)


def _effective_cudagraph_mode(compilation_config: Mapping[str, Any]) -> str:
    """Resolve effective vLLM ``cudagraph_mode`` string."""
    raw = compilation_config.get("cudagraph_mode")
    if raw is None:
        return _REQUIRED_CUDAGRAPH_MODE
    value = getattr(raw, "name", getattr(raw, "value", raw))
    return str(value).strip().upper()


def _discover_compilation_policy_fns() -> list[tuple[str, Callable[..., dict[str, Any]]]]:
    fns = sorted(
        (name, obj)
        for name, obj in inspect.getmembers(compilation_mod, inspect.isfunction)
        if name.endswith("_invariant_compilation_config")
        and getattr(obj, "__module__", None) == compilation_mod.__name__
    )
    assert fns, (
        "No *_invariant_compilation_config functions discovered in "
        f"{compilation_mod.__name__}"
    )
    return fns


def _discover_model_yamls() -> list[tuple[str, Path]]:
    paths = sorted(MODELS_YAML_DIR.glob("*.yaml"))
    assert paths, f"No model YAML profiles discovered under {MODELS_YAML_DIR}"
    return [(p.stem, p) for p in paths]


def _discover_bench_profiles() -> list[str]:
    profiles = sorted(
        set(bench_mod.VALID_MODEL_PROFILES) | set(bench_mod.PROFILE_DEFAULT_CUDAGRAPH_MODE)
    )
    assert profiles, "No profiles discovered in tools/bench_vllm_standalone.py"
    return profiles


def _extract_rollout_section(doc: Mapping[str, Any]) -> Mapping[str, Any]:
    actor_ref = doc.get("actor_rollout_ref")
    if not isinstance(actor_ref, Mapping):
        return {}
    rollout = actor_ref.get("rollout")
    return rollout if isinstance(rollout, Mapping) else {}


def _extract_vllm_compilation_config(rollout: Mapping[str, Any]) -> dict[str, Any]:
    engine_kwargs = rollout.get("engine_kwargs")
    if not isinstance(engine_kwargs, Mapping):
        return {}
    vllm_kwargs = engine_kwargs.get("vllm")
    if not isinstance(vllm_kwargs, Mapping):
        return {}
    cc = vllm_kwargs.get("compilation_config")
    return dict(cc) if isinstance(cc, Mapping) else {}


def _check_yaml_rollout_policy(
    scope: str,
    rollout: Mapping[str, Any],
    compilation_config: Mapping[str, Any],
) -> list[str]:
    violations: list[str] = []
    if rollout.get("enforce_eager") is True:
        violations.append(
            f"{scope}: enforce_eager=true disables VLLM_COMPILE (mode=3) and CUDA Graphs"
        )
    eff_mode = _effective_compile_mode(compilation_config)
    if eff_mode != _REQUIRED_MODE:
        violations.append(
            f"{scope}: compilation_config.mode={compilation_config.get('mode')!r} "
            f"(effective {eff_mode}) != {_REQUIRED_MODE} (VLLM_COMPILE)"
        )
    eff_cg = _effective_cudagraph_mode(compilation_config)
    if eff_cg != _REQUIRED_CUDAGRAPH_MODE:
        violations.append(
            f"{scope}: compilation_config.cudagraph_mode="
            f"{compilation_config.get('cudagraph_mode')!r} "
            f"(effective {eff_cg!r}) != {_REQUIRED_CUDAGRAPH_MODE!r}"
        )
    backend = compilation_config.get("backend")
    if backend not in (None, "inductor"):
        violations.append(
            f"{scope}: compilation_config.backend={backend!r} != 'inductor'"
        )
    return violations


_COMPILATION_POLICY_FNS = _discover_compilation_policy_fns()
_MODEL_YAMLS = _discover_model_yamls()
_BENCH_PROFILES = _discover_bench_profiles()


@pytest.mark.parametrize(
    ("fn_name", "policy_fn"),
    _COMPILATION_POLICY_FNS,
    ids=[name for name, _ in _COMPILATION_POLICY_FNS],
)
def test_compilation_policy_fn_defaults_to_mode3_and_full_and_piecewise(
    fn_name: str,
    policy_fn: Callable[..., dict[str, Any]],
) -> None:
    """Every *_invariant_compilation_config function must default to mode=3 + FULL_AND_PIECEWISE."""
    violations: list[str] = []

    sig = inspect.signature(policy_fn)
    cg_param = sig.parameters.get("cudagraph_mode")
    if cg_param is None:
        violations.append(f"{fn_name}: missing 'cudagraph_mode' parameter")
    elif cg_param.default != _REQUIRED_CUDAGRAPH_MODE:
        violations.append(
            f"{fn_name}: signature default cudagraph_mode={cg_param.default!r} "
            f"!= {_REQUIRED_CUDAGRAPH_MODE!r}"
        )

    config = policy_fn({})
    if config.get("mode") != _REQUIRED_MODE:
        violations.append(
            f"{fn_name}({{}}): explicit mode={config.get('mode')!r} "
            f"!= {_REQUIRED_MODE} (VLLM_COMPILE)"
        )
    eff_mode = _effective_compile_mode(config)
    if eff_mode != _REQUIRED_MODE:
        violations.append(
            f"{fn_name}({{}}): mode={config.get('mode')!r} "
            f"(effective {eff_mode}) != {_REQUIRED_MODE} (VLLM_COMPILE)"
        )
    for bad_mode in (0, 1, 2, False, "NONE"):
        try:
            policy_fn({"mode": bad_mode})
        except RuntimeError:
            pass
        else:
            violations.append(
                f"{fn_name}({{'mode': {bad_mode!r}}}) failed to reject non-mode-3 override"
            )

    backend = config.get("backend")
    if backend != "inductor":
        violations.append(
            f"{fn_name}({{}}): backend={backend!r} != 'inductor'"
        )

    cg_mode = config.get("cudagraph_mode")
    if cg_mode != _REQUIRED_CUDAGRAPH_MODE:
        violations.append(
            f"{fn_name}({{}}): cudagraph_mode={cg_mode!r} "
            f"!= {_REQUIRED_CUDAGRAPH_MODE!r}"
        )

    try:
        explicit_cfg = policy_fn({}, cudagraph_mode=_REQUIRED_CUDAGRAPH_MODE)
    except Exception as exc:
        violations.append(
            f"{fn_name}({{}}, cudagraph_mode={_REQUIRED_CUDAGRAPH_MODE!r}) raised {exc!r}"
        )
    else:
        if explicit_cfg.get("cudagraph_mode") != _REQUIRED_CUDAGRAPH_MODE:
            violations.append(
                f"{fn_name}({{}}, cudagraph_mode={_REQUIRED_CUDAGRAPH_MODE!r}): "
                f"returned cudagraph_mode={explicit_cfg.get('cudagraph_mode')!r}"
            )
        if _effective_compile_mode(explicit_cfg) != _REQUIRED_MODE:
            violations.append(
                f"{fn_name}({{}}, cudagraph_mode={_REQUIRED_CUDAGRAPH_MODE!r}): "
                f"returned mode={explicit_cfg.get('mode')!r} != {_REQUIRED_MODE}"
            )

    assert not violations, (
        f"vLLM invariant compilation policy violation in {fn_name}:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


@pytest.mark.parametrize(
    ("model_name", "yaml_path"),
    _MODEL_YAMLS,
    ids=[name for name, _ in _MODEL_YAMLS],
)
def test_rl_model_yaml_defaults_to_mode3_and_full_and_piecewise(
    model_name: str,
    yaml_path: Path,
) -> None:
    """Every configs/rl/models/*.yaml (base + every arm override) must default to mode=3 + FULL_AND_PIECEWISE."""
    rel = yaml_path.relative_to(REPO_ROOT).as_posix()
    doc = yaml.safe_load(yaml_path.read_text(encoding="utf-8")) or {}
    assert isinstance(doc, Mapping), f"{rel} did not parse to a YAML mapping"

    base_rollout = dict(_extract_rollout_section(doc))
    base_cc = _extract_vllm_compilation_config(base_rollout)
    violations = _check_yaml_rollout_policy(f"{rel} [base]", base_rollout, base_cc)

    arm_overrides = doc.get("_arm_overrides")
    if isinstance(arm_overrides, Mapping):
        for arm_name, arm_doc in sorted(arm_overrides.items()):
            if not isinstance(arm_doc, Mapping):
                continue
            arm_rollout = dict(base_rollout)
            arm_rollout_override = _extract_rollout_section(arm_doc)
            arm_rollout.update(arm_rollout_override)
            merged_cc = dict(base_cc)
            merged_cc.update(_extract_vllm_compilation_config(arm_rollout_override))
            violations.extend(
                _check_yaml_rollout_policy(
                    f"{rel} [_arm_overrides.{arm_name}]",
                    arm_rollout,
                    merged_cc,
                )
            )

    assert not violations, (
        f"vLLM compilation policy violation in RL model YAML {model_name} ({rel}):\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


@pytest.mark.parametrize("profile", _BENCH_PROFILES, ids=_BENCH_PROFILES)
def test_bench_vllm_standalone_profile_defaults_to_mode3_and_full_and_piecewise(
    profile: str,
) -> None:
    """Every profile in tools/bench_vllm_standalone.py must default to mode=3 + FULL_AND_PIECEWISE."""
    violations: list[str] = []

    default_cg = bench_mod.PROFILE_DEFAULT_CUDAGRAPH_MODE.get(profile)
    if default_cg != _REQUIRED_CUDAGRAPH_MODE:
        violations.append(
            f"PROFILE_DEFAULT_CUDAGRAPH_MODE[{profile!r}]={default_cg!r} "
            f"!= {_REQUIRED_CUDAGRAPH_MODE!r}"
        )

    args = bench_mod.build_parser().parse_args(
        ["--model-profile", profile, "--arm", "invariant", "--dry-run"]
    )
    plan = bench_mod.build_engine_config(args)
    engine_kwargs = plan["engine_kwargs"]
    if engine_kwargs.get("enforce_eager") is True:
        violations.append(f"build_engine_config({profile!r}): enforce_eager=True")

    cc = engine_kwargs.get("compilation_config") or {}
    eff_mode = _effective_compile_mode(cc)
    if eff_mode != _REQUIRED_MODE:
        violations.append(
            f"build_engine_config({profile!r}): compilation_config.mode="
            f"{cc.get('mode')!r} (effective {eff_mode}) != {_REQUIRED_MODE} (VLLM_COMPILE)"
        )
    cg_mode = cc.get("cudagraph_mode")
    if cg_mode != _REQUIRED_CUDAGRAPH_MODE:
        violations.append(
            f"build_engine_config({profile!r}): compilation_config.cudagraph_mode="
            f"{cg_mode!r} != {_REQUIRED_CUDAGRAPH_MODE!r}"
        )
    backend = cc.get("backend")
    if backend != "inductor":
        violations.append(
            f"build_engine_config({profile!r}): compilation_config.backend="
            f"{backend!r} != 'inductor'"
        )

    assert not violations, (
        f"vLLM compilation policy violation in tools/bench_vllm_standalone.py "
        f"for profile {profile!r}:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_rl_base_arms_and_recipes_do_not_downgrade_vllm_compile_policy() -> None:
    """Shared RL base, arm, and recipe YAMLs must never set enforce_eager=true, mode!=3, or non-FULL_AND_PIECEWISE."""
    yaml_paths = [
        CONFIGS_RL_ROOT / "base.yaml",
        *sorted((CONFIGS_RL_ROOT / "arms").glob("*.yaml")),
        *sorted((CONFIGS_RL_ROOT / "recipes").glob("*.yaml")),
    ]
    violations: list[str] = []
    for path in yaml_paths:
        if not path.is_file():
            continue
        rel = path.relative_to(REPO_ROOT).as_posix()
        doc = yaml.safe_load(path.read_text(encoding="utf-8")) or {}
        if not isinstance(doc, Mapping):
            continue
        rollout = _extract_rollout_section(doc)
        cc = _extract_vllm_compilation_config(rollout)
        violations.extend(_check_yaml_rollout_policy(rel, rollout, cc))

    assert not violations, (
        "Shared RL config downgrades vLLM compilation policy:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_all_models_registered_across_compilation_yamls_and_bench_profiles() -> None:
    """Model profiles stay 1:1 synchronized across compilation.py, configs/rl/models/, and bench_vllm_standalone.py."""
    yaml_models = {name for name, _ in _MODEL_YAMLS}
    fn_models = {
        name.removesuffix("_invariant_compilation_config")
        for name, _ in _COMPILATION_POLICY_FNS
    }
    bench_valid = set(bench_mod.VALID_MODEL_PROFILES)
    bench_cg = set(bench_mod.PROFILE_DEFAULT_CUDAGRAPH_MODE)

    assert yaml_models <= fn_models, (
        f"Model YAML(s) missing *_invariant_compilation_config in compilation.py: "
        f"{sorted(yaml_models - fn_models)}"
    )
    assert yaml_models <= bench_valid, (
        f"Model YAML(s) missing from bench_vllm_standalone.VALID_MODEL_PROFILES: "
        f"{sorted(yaml_models - bench_valid)}"
    )
    assert bench_valid == bench_cg, (
        "bench_vllm_standalone.VALID_MODEL_PROFILES and PROFILE_DEFAULT_CUDAGRAPH_MODE "
        f"diverge: {sorted(bench_valid)} vs {sorted(bench_cg)}"
    )
    assert "inkling2" in yaml_models and "inkling2" in fn_models and "inkling2" in bench_valid
    assert "deepseek_v41" in yaml_models and "deepseek_v41" in fn_models and "deepseek_v41" in bench_valid


def test_inkling2_vllm_compile_policy_preserves_splitting_ops() -> None:
    """Inkling-2 invariant vLLM compilation config enforces mode=3, FULL_AND_PIECEWISE, & splitting ops."""
    cfg = compilation_mod.inkling2_invariant_compilation_config({})
    assert _effective_compile_mode(cfg) == _REQUIRED_MODE
    assert _effective_cudagraph_mode(cfg) == _REQUIRED_CUDAGRAPH_MODE
    assert cfg.get("backend") == "inductor"
    splitting = set(cfg.get("splitting_ops") or ())
    assert "vllm::inkling2_invariant_attention" in splitting
    assert "vllm::inkling2_invariant_sconv" in splitting


def test_deepseek_v41_vllm_compile_policy_preserves_splitting_ops() -> None:
    """DeepSeek-V4.1 invariant vLLM compilation config enforces mode=3, FULL_AND_PIECEWISE, & splitting ops."""
    policy_fn = getattr(compilation_mod, "deepseek_v41_invariant_compilation_config", None)
    assert callable(policy_fn), (
        "integrations/vllm/compilation.py must export deepseek_v41_invariant_compilation_config"
    )
    cfg = policy_fn({})
    assert _effective_compile_mode(cfg) == _REQUIRED_MODE
    assert _effective_cudagraph_mode(cfg) == _REQUIRED_CUDAGRAPH_MODE
    assert cfg.get("backend") == "inductor"
    splitting = set(cfg.get("splitting_ops") or ())
    assert "vllm::deepseek_v41_invariant_attention" in splitting
    assert "vllm::deepseek_v41_invariant_engram_hash" in splitting


def test_gemma4_vllm_engine_kwargs_enforces_mode3_and_rejects_mode0() -> None:
    """Anti-regression (P1-16): Gemma 4 public vllm_engine_kwargs enforces explicit mode=3 and rejects mode=0."""
    from invariant_kernel.vllm import vllm_engine_kwargs

    default_kw = vllm_engine_kwargs("google/gemma-4-26B-A4B-it", configure_env=False)
    assert default_kw["compilation_config"]["mode"] == 3
    assert default_kw["compilation_config"]["cudagraph_mode"] == "FULL_AND_PIECEWISE"

    for bad_mode in (0, 1, 2, False, "NONE"):
        with pytest.raises(RuntimeError, match="mode=3"):
            vllm_engine_kwargs(
                "google/gemma-4-26B-A4B-it",
                configure_env=False,
                compilation_config={"mode": bad_mode},
            )

    with pytest.raises(ValueError, match="Conflicting cudagraph_mode"):
        vllm_engine_kwargs(
            "google/gemma-4-26B-A4B-it",
            configure_env=False,
            cudagraph_mode="PIECEWISE",
            compilation_config={"cudagraph_mode": "NONE"},
        )

    # R3-P1-18: vllm_serve_args rejects --enable-chunked-prefill for Gemma 4.
    from invariant_kernel.vllm import vllm_serve_args

    for bad_flag in ("--enable-chunked-prefill", "--enable-chunked-prefill=true"):
        with pytest.raises(ValueError, match="enable_chunked_prefill"):
            vllm_serve_args(
                "google/gemma-4-26B-A4B-it",
                profile="gemma4",
                extra_argv=[bad_flag],
            )
