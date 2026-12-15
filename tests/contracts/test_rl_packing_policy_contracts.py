# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Zero-hardcode CPU contract tests locking RL sequence packing and dynamic batching policy.

Enforces the permanent repo-wide invariant that VeOmni RL configurations never
silently regress to padded sequences or static microbatches:

1. ``configs/rl/base.yaml`` enables dynamic batching (``actor.use_dynamic_bsz``,
   ``ref.log_prob_use_dynamic_bsz``, ``rollout.log_prob_use_dynamic_bsz``) with
   positive integer token budgets (``ppo_max_token_len_per_gpu`` and friends)
   and ``null`` static microbatch sizes.
2. Every auto-discovered VeOmni arm in ``configs/rl/arms/*veomni*.yaml``
   (resolving ``extends`` / ``defaults`` chains) sets ``use_remove_padding=true``
   across ``actor_rollout_ref.{model,actor,actor.veomni,ref,ref.veomni}`` (and
   ``rollout`` when configured) and never downgrades dynamic-batching flags or
   token budgets.
3. Every auto-discovered recipe in ``configs/rl/recipes/*.yaml`` composed with
   every VeOmni arm (including ``invariant_veomni`` and ``native_veomni``) via
   ``entry.rl.main.compose_recipe`` strictly preserves ``use_remove_padding=true``,
   ``use_dynamic_bsz=true``, ``log_prob_use_dynamic_bsz=true``, and positive
   ``ppo_max_token_len_per_gpu``.
4. Standalone model (``configs/rl/models/*.yaml``) and dataset
   (``configs/rl/datasets/*.yaml``) layers never introduce packing or
   dynamic-batching downgrades.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from pathlib import Path
from typing import Any

import pytest
import yaml

from _shared.loaders import REPO_ROOT
from entry.rl.main import CONFIGS_RL_ROOT, compose_recipe, deep_merge

_REQUIRED_CORE_VEOMNI_ARMS: frozenset[str] = frozenset(
    {"invariant_veomni", "native_veomni"}
)
_DYNAMIC_BSZ_BOOL_KEYS: frozenset[str] = frozenset(
    {"use_dynamic_bsz", "log_prob_use_dynamic_bsz"}
)
_TOKEN_BUDGET_INT_KEYS: frozenset[str] = frozenset(
    {
        "ppo_max_token_len_per_gpu",
        "ppo_infer_max_token_len_per_gpu",
        "log_prob_max_token_len_per_gpu",
    }
)


def _is_positive_int(value: Any) -> bool:
    """Return True iff ``value`` is a strictly positive integer (excluding ``bool``)."""
    return isinstance(value, int) and not isinstance(value, bool) and value > 0


def _load_yaml_mapping(path: Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    assert isinstance(raw, dict), (
        f"{path.relative_to(REPO_ROOT).as_posix()} did not parse to a YAML mapping"
    )
    return raw


def _resolve_layer_chain_dict(
    path: Path,
    *,
    configs_root: Path = CONFIGS_RL_ROOT,
    seen: set[Path] | None = None,
) -> dict[str, Any]:
    """Resolve ``extends`` / ``defaults`` chains for a standalone layer YAML."""
    resolved_path = path.resolve()
    visited = set() if seen is None else seen
    if resolved_path in visited:
        raise ValueError(f"Cyclic YAML include detected at {resolved_path}")
    visited.add(resolved_path)

    doc = _load_yaml_mapping(resolved_path)
    merged: dict[str, Any] = {}
    for parent in doc.get("defaults") or doc.get("extends") or ():
        parent_str = str(parent)
        if parent_str == "_self_":
            continue
        rel = (
            parent_str
            if parent_str.endswith((".yaml", ".yml"))
            else f"{parent_str}.yaml"
        )
        parent_path = (configs_root / rel).resolve()
        assert parent_path.is_file(), (
            f"{resolved_path.relative_to(REPO_ROOT).as_posix()} references missing parent layer {parent_str!r}"
        )
        merged = deep_merge(
            merged,
            _resolve_layer_chain_dict(parent_path, configs_root=configs_root, seen=visited),
        )

    body = {k: v for k, v in doc.items() if k not in {"defaults", "extends"}}
    return deep_merge(merged, body)


def _walk_mapping(
    node: Mapping[str, Any],
    prefix: str = "",
) -> Iterator[tuple[str, str, Any]]:
    """Yield ``(dotted_path, key, value)`` for every key in a nested mapping."""
    for key, value in node.items():
        key_str = str(key)
        dotted = f"{prefix}.{key_str}" if prefix else key_str
        yield dotted, key_str, value
        if isinstance(value, Mapping):
            yield from _walk_mapping(value, dotted)


def _get_mapping(parent: Mapping[str, Any], key: str) -> Mapping[str, Any]:
    value = parent.get(key)
    return value if isinstance(value, Mapping) else {}


def _check_no_packing_or_dynamic_bsz_downgrades(
    scope: str,
    doc: Mapping[str, Any],
    *,
    allow_remove_padding_false: bool = False,
) -> list[str]:
    """Return violations for any key that disables packing/dynamic-bsz or invalidates token budgets."""
    violations: list[str] = []
    for dotted, key, value in _walk_mapping(doc):
        if key == "use_remove_padding" and not allow_remove_padding_false:
            if value is not True:
                violations.append(
                    f"{scope}: {dotted}={value!r} downgrades sequence packing (must be True)"
                )
        elif key in _DYNAMIC_BSZ_BOOL_KEYS:
            if value is not True:
                violations.append(
                    f"{scope}: {dotted}={value!r} downgrades dynamic batching (must be True)"
                )
        elif key in _TOKEN_BUDGET_INT_KEYS:
            if not _is_positive_int(value):
                violations.append(
                    f"{scope}: {dotted}={value!r} must be a positive int (not bool/null/<=0)"
                )
    return violations


def _check_required_dynamic_bsz_fields(
    scope: str,
    doc: Mapping[str, Any],
) -> list[str]:
    """Verify all required dynamic-bsz flags, token budgets, and null static microbatches."""
    violations: list[str] = []
    ar = _get_mapping(doc, "actor_rollout_ref")
    actor = _get_mapping(ar, "actor")
    ref = _get_mapping(ar, "ref")
    rollout = _get_mapping(ar, "rollout")

    if actor.get("use_dynamic_bsz") is not True:
        violations.append(
            f"{scope}: actor_rollout_ref.actor.use_dynamic_bsz="
            f"{actor.get('use_dynamic_bsz')!r} != True"
        )
    if not _is_positive_int(actor.get("ppo_max_token_len_per_gpu")):
        violations.append(
            f"{scope}: actor_rollout_ref.actor.ppo_max_token_len_per_gpu="
            f"{actor.get('ppo_max_token_len_per_gpu')!r} must be a positive int"
        )
    if not _is_positive_int(actor.get("ppo_infer_max_token_len_per_gpu")):
        violations.append(
            f"{scope}: actor_rollout_ref.actor.ppo_infer_max_token_len_per_gpu="
            f"{actor.get('ppo_infer_max_token_len_per_gpu')!r} must be a positive int"
        )
    if actor.get("ppo_micro_batch_size_per_gpu") is not None:
        violations.append(
            f"{scope}: actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu="
            f"{actor.get('ppo_micro_batch_size_per_gpu')!r} must be None when use_dynamic_bsz=True"
        )

    if ref.get("log_prob_use_dynamic_bsz") is not True:
        violations.append(
            f"{scope}: actor_rollout_ref.ref.log_prob_use_dynamic_bsz="
            f"{ref.get('log_prob_use_dynamic_bsz')!r} != True"
        )
    if not _is_positive_int(ref.get("log_prob_max_token_len_per_gpu")):
        violations.append(
            f"{scope}: actor_rollout_ref.ref.log_prob_max_token_len_per_gpu="
            f"{ref.get('log_prob_max_token_len_per_gpu')!r} must be a positive int"
        )
    if ref.get("log_prob_micro_batch_size_per_gpu") is not None:
        violations.append(
            f"{scope}: actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu="
            f"{ref.get('log_prob_micro_batch_size_per_gpu')!r} must be None when log_prob_use_dynamic_bsz=True"
        )

    if rollout.get("log_prob_use_dynamic_bsz") is not True:
        violations.append(
            f"{scope}: actor_rollout_ref.rollout.log_prob_use_dynamic_bsz="
            f"{rollout.get('log_prob_use_dynamic_bsz')!r} != True"
        )
    if not _is_positive_int(rollout.get("log_prob_max_token_len_per_gpu")):
        violations.append(
            f"{scope}: actor_rollout_ref.rollout.log_prob_max_token_len_per_gpu="
            f"{rollout.get('log_prob_max_token_len_per_gpu')!r} must be a positive int"
        )
    if rollout.get("log_prob_micro_batch_size_per_gpu") is not None:
        violations.append(
            f"{scope}: actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu="
            f"{rollout.get('log_prob_micro_batch_size_per_gpu')!r} must be None when log_prob_use_dynamic_bsz=True"
        )

    return violations


def _check_required_veomni_packing_fields(
    scope: str,
    doc: Mapping[str, Any],
) -> list[str]:
    """Verify VeOmni ``use_remove_padding=True`` across model/actor/ref (+ veomni subsections)."""
    violations: list[str] = []
    ar = _get_mapping(doc, "actor_rollout_ref")
    model = _get_mapping(ar, "model")
    actor = _get_mapping(ar, "actor")
    actor_veomni = _get_mapping(actor, "veomni")
    ref = _get_mapping(ar, "ref")
    ref_veomni = _get_mapping(ref, "veomni")
    rollout = _get_mapping(ar, "rollout")

    required_sections = (
        ("actor_rollout_ref.model", model),
        ("actor_rollout_ref.actor", actor),
        ("actor_rollout_ref.actor.veomni", actor_veomni),
        ("actor_rollout_ref.ref", ref),
        ("actor_rollout_ref.ref.veomni", ref_veomni),
    )
    for section_name, section in required_sections:
        if section.get("use_remove_padding") is not True:
            violations.append(
                f"{scope}: {section_name}.use_remove_padding="
                f"{section.get('use_remove_padding')!r} != True"
            )

    if "use_remove_padding" in rollout and rollout.get("use_remove_padding") is not True:
        violations.append(
            f"{scope}: actor_rollout_ref.rollout.use_remove_padding="
            f"{rollout.get('use_remove_padding')!r} != True"
        )

    return violations


def _discover_veomni_arm_yamls() -> list[tuple[str, Path]]:
    paths = sorted((CONFIGS_RL_ROOT / "arms").glob("*veomni*.yaml"))
    assert paths, f"No VeOmni arm YAMLs discovered under {CONFIGS_RL_ROOT / 'arms'}"
    discovered = [(p.stem, p) for p in paths]
    names = {name for name, _ in discovered}
    missing = sorted(_REQUIRED_CORE_VEOMNI_ARMS - names)
    assert not missing, f"Core VeOmni arm YAML(s) missing under configs/rl/arms/: {missing}"
    return discovered


def _discover_recipe_yamls() -> list[tuple[str, Path]]:
    paths = sorted((CONFIGS_RL_ROOT / "recipes").glob("*.yaml"))
    assert paths, f"No recipe YAMLs discovered under {CONFIGS_RL_ROOT / 'recipes'}"
    return [(p.stem, p) for p in paths]


def _discover_model_yamls() -> list[tuple[str, Path]]:
    paths = sorted((CONFIGS_RL_ROOT / "models").glob("*.yaml"))
    assert paths, f"No model YAMLs discovered under {CONFIGS_RL_ROOT / 'models'}"
    return [(p.stem, p) for p in paths]


def _discover_dataset_yamls() -> list[tuple[str, Path]]:
    paths = sorted((CONFIGS_RL_ROOT / "datasets").glob("*.yaml"))
    assert paths, f"No dataset YAMLs discovered under {CONFIGS_RL_ROOT / 'datasets'}"
    return [(p.stem, p) for p in paths]


_VEOMNI_ARM_YAMLS = _discover_veomni_arm_yamls()
_RECIPE_YAMLS = _discover_recipe_yamls()
_MODEL_YAMLS = _discover_model_yamls()
_DATASET_YAMLS = _discover_dataset_yamls()


def test_rl_base_yaml_locks_dynamic_bsz_and_token_budgets() -> None:
    """configs/rl/base.yaml must lock dynamic batching and positive token budgets."""
    base_path = CONFIGS_RL_ROOT / "base.yaml"
    rel = base_path.relative_to(REPO_ROOT).as_posix()
    doc = _load_yaml_mapping(base_path)

    violations = _check_required_dynamic_bsz_fields(rel, doc)
    violations.extend(_check_no_packing_or_dynamic_bsz_downgrades(rel, doc))

    assert not violations, (
        f"RL packing / dynamic-bsz policy violation in {rel}:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


@pytest.mark.parametrize(
    ("arm_name", "yaml_path"),
    _VEOMNI_ARM_YAMLS,
    ids=[name for name, _ in _VEOMNI_ARM_YAMLS],
)
def test_veomni_arm_yaml_locks_remove_padding_and_never_downgrades_dynamic_bsz(
    arm_name: str,
    yaml_path: Path,
) -> None:
    """Every configs/rl/arms/*veomni*.yaml must require use_remove_padding=true and keep dynamic bsz."""
    rel = yaml_path.relative_to(REPO_ROOT).as_posix()
    raw_doc = _load_yaml_mapping(yaml_path)
    resolved_doc = _resolve_layer_chain_dict(yaml_path)

    violations: list[str] = []
    if resolved_doc.get("model_engine") != "veomni":
        violations.append(
            f"{rel} [resolved]: model_engine={resolved_doc.get('model_engine')!r} != 'veomni'"
        )
    violations.extend(_check_no_packing_or_dynamic_bsz_downgrades(f"{rel} [raw]", raw_doc))
    violations.extend(_check_required_veomni_packing_fields(f"{rel} [resolved]", resolved_doc))
    violations.extend(
        _check_no_packing_or_dynamic_bsz_downgrades(f"{rel} [resolved]", resolved_doc)
    )

    assert not violations, (
        f"VeOmni arm packing / dynamic-bsz policy violation in {arm_name} ({rel}):\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


@pytest.mark.parametrize(
    ("recipe_name", "recipe_path"),
    _RECIPE_YAMLS,
    ids=[name for name, _ in _RECIPE_YAMLS],
)
@pytest.mark.parametrize(
    "arm_name",
    [name for name, _ in _VEOMNI_ARM_YAMLS],
    ids=[name for name, _ in _VEOMNI_ARM_YAMLS],
)
def test_composed_recipe_with_veomni_arm_locks_packing_and_dynamic_bsz(
    recipe_name: str,
    recipe_path: Path,
    arm_name: str,
) -> None:
    """Every recipe composed with any VeOmni arm must preserve packing + dynamic-bsz invariants."""
    scope = f"{recipe_name} x {arm_name}"
    composed = compose_recipe(recipe_path, arm=arm_name)
    cfg = composed.config

    violations: list[str] = []
    if cfg.get("model_engine") != "veomni":
        violations.append(f"{scope}: model_engine={cfg.get('model_engine')!r} != 'veomni'")
    violations.extend(_check_required_veomni_packing_fields(scope, cfg))
    violations.extend(_check_required_dynamic_bsz_fields(scope, cfg))
    violations.extend(_check_no_packing_or_dynamic_bsz_downgrades(scope, cfg))

    assert not violations, (
        f"Composed RL packing / dynamic-bsz policy violation for {scope}:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_model_and_dataset_layers_never_downgrade_packing_or_dynamic_bsz() -> None:
    """Standalone model and dataset YAML layers must never downgrade packing or dynamic bsz."""
    violations: list[str] = []

    for _model_name, yaml_path in _MODEL_YAMLS:
        rel = yaml_path.relative_to(REPO_ROOT).as_posix()
        doc = _load_yaml_mapping(yaml_path)
        base_body = {k: v for k, v in doc.items() if k != "_arm_overrides"}
        violations.extend(
            _check_no_packing_or_dynamic_bsz_downgrades(f"{rel} [base]", base_body)
        )
        arm_overrides = doc.get("_arm_overrides")
        if isinstance(arm_overrides, Mapping):
            for arm_name, arm_doc in sorted(arm_overrides.items()):
                if not isinstance(arm_doc, Mapping):
                    continue
                is_veomni_arm = "veomni" in str(arm_name)
                violations.extend(
                    _check_no_packing_or_dynamic_bsz_downgrades(
                        f"{rel} [_arm_overrides.{arm_name}]",
                        arm_doc,
                        allow_remove_padding_false=not is_veomni_arm,
                    )
                )

    for _dataset_name, yaml_path in _DATASET_YAMLS:
        rel = yaml_path.relative_to(REPO_ROOT).as_posix()
        doc = _load_yaml_mapping(yaml_path)
        violations.extend(_check_no_packing_or_dynamic_bsz_downgrades(rel, doc))

    assert not violations, (
        "Model/dataset RL config layer downgrades packing or dynamic-bsz policy:\n"
        + "\n".join(f"  - {v}" for v in violations)
    )


def test_packing_policy_negative_controls_catch_regressions() -> None:
    """Self-test proving the policy validators reject every targeted regression."""
    valid_doc: dict[str, Any] = {
        "model_engine": "veomni",
        "actor_rollout_ref": {
            "model": {"use_remove_padding": True},
            "actor": {
                "use_remove_padding": True,
                "use_dynamic_bsz": True,
                "ppo_max_token_len_per_gpu": 65536,
                "ppo_infer_max_token_len_per_gpu": 131072,
                "ppo_micro_batch_size_per_gpu": None,
                "veomni": {"use_remove_padding": True},
            },
            "ref": {
                "use_remove_padding": True,
                "log_prob_use_dynamic_bsz": True,
                "log_prob_max_token_len_per_gpu": 131072,
                "log_prob_micro_batch_size_per_gpu": None,
                "veomni": {"use_remove_padding": True},
            },
            "rollout": {
                "log_prob_use_dynamic_bsz": True,
                "log_prob_max_token_len_per_gpu": 131072,
                "log_prob_micro_batch_size_per_gpu": None,
            },
        },
    }
    assert not _check_required_veomni_packing_fields("valid", valid_doc)
    assert not _check_required_dynamic_bsz_fields("valid", valid_doc)
    assert not _check_no_packing_or_dynamic_bsz_downgrades("valid", valid_doc)

    # 1. Padded regression in model / actor.veomni / rollout.
    for patch in (
        {"actor_rollout_ref": {"model": {"use_remove_padding": False}}},
        {"actor_rollout_ref": {"actor": {"veomni": {"use_remove_padding": False}}}},
        {"actor_rollout_ref": {"rollout": {"use_remove_padding": False}}},
    ):
        broken = deep_merge(valid_doc, patch)
        assert _check_required_veomni_packing_fields("broken", broken)
        assert _check_no_packing_or_dynamic_bsz_downgrades("broken", broken)

    # 2. Static microbatch / disabled dynamic_bsz regressions.
    for patch in (
        {"actor_rollout_ref": {"actor": {"use_dynamic_bsz": False}}},
        {"actor_rollout_ref": {"ref": {"log_prob_use_dynamic_bsz": False}}},
        {"actor_rollout_ref": {"rollout": {"log_prob_use_dynamic_bsz": False}}},
    ):
        broken = deep_merge(valid_doc, patch)
        assert _check_required_dynamic_bsz_fields("broken", broken)
        assert _check_no_packing_or_dynamic_bsz_downgrades("broken", broken)

    # 3. Non-positive or bool token budget regressions.
    for bad_budget in (0, -1, None, True):
        broken = deep_merge(
            valid_doc,
            {"actor_rollout_ref": {"actor": {"ppo_max_token_len_per_gpu": bad_budget}}},
        )
        assert _check_required_dynamic_bsz_fields("broken", broken)
        assert _check_no_packing_or_dynamic_bsz_downgrades("broken", broken)

    # 4. Conflicting static microbatch size while dynamic_bsz=True.
    broken_micro = deep_merge(
        valid_doc,
        {"actor_rollout_ref": {"actor": {"ppo_micro_batch_size_per_gpu": 4}}},
    )
    assert _check_required_dynamic_bsz_fields("broken", broken_micro)


def _find_invalid_save_freq_entries(doc: Mapping[str, Any], scope: str) -> list[str]:
    violations: list[str] = []
    for dotted, key, value in _walk_mapping(doc):
        if key != "save_freq":
            continue
        if isinstance(value, bool) or not isinstance(value, int):
            violations.append(f"{scope}: {dotted}={value!r} must be an integer (`-1` or `0 < save_freq < 10000`)")
        elif not (value == -1 or (0 < value < 10_000)):
            violations.append(
                f"{scope}: {dotted}={value!r} must be `-1` (disabled) or `< 10000`; "
                "huge positive sentinels like `1000000` still trigger `is_last_step` full checkpoints in VeRL"
            )
    return violations


def test_rl_yaml_save_freq_never_uses_huge_positive_sentinel() -> None:
    """All ``configs/rl/**/*.yaml`` must use ``save_freq: -1`` (not sentinels like ``1000000``) when disabling saves."""
    yaml_paths = sorted(CONFIGS_RL_ROOT.rglob("*.yaml"))
    assert yaml_paths, f"No YAML configs found under {CONFIGS_RL_ROOT}"
    violations: list[str] = []
    for yaml_path in yaml_paths:
        rel = yaml_path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_find_invalid_save_freq_entries(_load_yaml_mapping(yaml_path), rel))
    assert not violations, (
        "Invalid `save_freq` in RL YAML config(s):\n"
        + "\n".join(f"  - {v}" for v in violations)
    )
    assert _find_invalid_save_freq_entries({"trainer": {"save_freq": 1000000}}, "syn.yaml")
    assert not _find_invalid_save_freq_entries({"trainer": {"save_freq": -1}}, "syn.yaml")
