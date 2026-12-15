# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Auto-discovery and fork-isolated cloudpickle verification for Ray actors & RL arms."""

from __future__ import annotations

import importlib
import importlib.util
import multiprocessing
import os
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from _abi.ast_walkers import RayRemoteSite
from _abi.context import AbiAuditContext
from _abi.signature_checks import _file_to_module_name


@dataclass(frozen=True)
class DiscoveredRlArm:
    """One unique ``(arm, external_lib, env_vars)`` launch configuration from configs/rl/."""

    label: str
    recipe: str
    arm: str
    external_lib: str | None
    env_vars: tuple[tuple[str, str], ...]


def discover_rl_arms(repo_root: Path) -> list[DiscoveredRlArm]:
    """Auto-discover all unique RL launch arms from ``configs/rl/``."""
    from entry.rl.main import CONFIGS_RL_ROOT, compose_recipe
    from entry.rl.validate import KNOWN_ARMS

    recipes_dir = CONFIGS_RL_ROOT / "recipes"
    arms: list[DiscoveredRlArm] = []
    seen_keys: set[tuple[str, str | None, tuple[tuple[str, str], ...]]] = set()

    for recipe_path in sorted(recipes_dir.glob("*.yaml")):
        recipe_name = recipe_path.stem
        for arm in KNOWN_ARMS:
            composed = compose_recipe(recipe_path, arm=arm)
            cfg = composed.config
            external_lib = (
                cfg.get("actor_rollout_ref", {})
                .get("model", {})
                .get("external_lib")
            )
            raw_env = (
                cfg.get("ray_kwargs", {})
                .get("ray_init", {})
                .get("runtime_env", {})
                .get("env_vars", {})
            )
            env_tuple = tuple(sorted((str(k), str(v)) for k, v in raw_env.items()))
            dedup_key = (arm, external_lib, env_tuple)
            if dedup_key in seen_keys:
                continue
            seen_keys.add(dedup_key)
            arms.append(
                DiscoveredRlArm(
                    label=f"{recipe_name}:{arm}",
                    recipe=recipe_name,
                    arm=arm,
                    external_lib=external_lib,
                    env_vars=env_tuple,
                )
            )
    return arms


def check_ray_remote_classes_cloudpickle(
    ctx: AbiAuditContext,
    ray_sites: list[RayRemoteSite],
) -> list[str]:
    """Verify every AST-discovered ``@ray.remote`` class in ``src/`` cloudpickles cleanly."""
    import cloudpickle

    failures: list[str] = []
    checked_mods: set[tuple[str, str]] = set()
    for site in ray_sites:
        mod_name = _file_to_module_name(site.file, ctx.repo_root)
        if not mod_name or (mod_name, site.class_name) in checked_mods:
            continue
        checked_mods.add((mod_name, site.class_name))
        mod = ctx.import_module(mod_name)
        if isinstance(mod, Exception):
            rel = site.file.relative_to(ctx.repo_root).as_posix()
            failures.append(
                f"{rel}:{site.lineno} ({site.class_name}): module import failed: "
                f"{type(mod).__name__}: {mod}"
            )
            continue
        actor_cls = getattr(mod, site.class_name, None)
        if actor_cls is None:
            rel = site.file.relative_to(ctx.repo_root).as_posix()
            failures.append(
                f"{rel}:{site.lineno}: @ray.remote class {site.class_name} missing on {mod_name}"
            )
            continue
        try:
            payload = cloudpickle.dumps(actor_cls)
            if not payload:
                failures.append(f"{mod_name}.{site.class_name}: empty cloudpickle payload")
        except Exception as exc:  # noqa: BLE001
            failures.append(
                f"{mod_name}.{site.class_name}: cloudpickle failed: {type(exc).__name__}: {exc}"
            )
    return failures


def _arm_child_worker(
    arm_dict: dict[str, Any],
    result_queue: Any,
) -> None:
    """Child process entrypoint (forked after base VeRL/Ray pre-import)."""
    import cloudpickle
    import ray

    label = arm_dict["label"]
    external_lib = arm_dict["external_lib"]
    env_vars = dict(arm_dict["env_vars"])

    try:
        with tempfile.TemporaryDirectory(prefix="abi_arm_") as tmp_dir:
            for nccl_key in ("NCCL_IB_DISABLE", "NCCL_NET"):
                os.environ.pop(nccl_key, None)
            os.environ.update(env_vars)

            # Populate pure-I/O env vars with dummy paths only when unset so contract
            # modules that check pure-I/O manifest paths can import in CPU audit.
            try:
                from entry.rl.validate import ALLOWED_PURE_IO_ENV_VARS

                dummy_file = Path(tmp_dir) / "dummy.json"
                dummy_file.write_text("{}", encoding="utf-8")
                for var in ALLOWED_PURE_IO_ENV_VARS:
                    if not os.environ.get(var):
                        if var.endswith("_DIR"):
                            os.environ[var] = tmp_dir
                        elif var.endswith("_SHA256"):
                            os.environ[var] = "0" * 64
                        else:
                            os.environ[var] = str(dummy_file)
            except Exception:
                pass

            # Apply sibling rl_contract REQUIRED_ENV if the external_lib's package
            # exposes one and the YAML env_vars omitted launcher-injected vars.
            if external_lib and "." in external_lib:
                contract_mod_name = f"{external_lib.rsplit('.', 1)[0]}.rl_contract"
                if importlib.util.find_spec(contract_mod_name) is not None:
                    try:
                        contract_mod = importlib.import_module(contract_mod_name)
                        req_env = getattr(contract_mod, "REQUIRED_ENV", None)
                        if isinstance(req_env, dict):
                            for k, v in req_env.items():
                                os.environ.setdefault(str(k), str(v))
                    except Exception:
                        pass

            if external_lib:
                importlib.import_module(external_lib)
            for mod_name in env_vars.get("VERL_USE_EXTERNAL_MODULES", "").split(","):
                mod_name = mod_name.strip()
                if mod_name and mod_name != external_lib:
                    importlib.import_module(mod_name)

            from verl.single_controller.ray import (
                RayClassWithInitArgs,
                create_colocated_worker_cls,
            )
            from verl.workers.engine_workers import ActorRolloutRefWorker

            colocated = create_colocated_worker_cls(
                {
                    "actor_rollout_ref": RayClassWithInitArgs(
                        ray.remote(ActorRolloutRefWorker)
                    )
                }
            )
            payload = cloudpickle.dumps(colocated.cls.__ray_actor_class__)
            if not payload:
                result_queue.put((label, "empty cloudpickle payload"))
                return
        result_queue.put((label, None))
    except Exception as exc:  # noqa: BLE001
        result_queue.put((label, f"{type(exc).__name__}: {exc}"))


def check_all_rl_arms_colocated_cloudpickle(repo_root: Path) -> list[str]:
    """Fork-isolate every RL arm in ``configs/rl/`` and verify WorkerDict cloudpickle."""
    arms = discover_rl_arms(repo_root)
    if not arms:
        return ["No RL arms discovered under configs/rl/"]

    # Pre-import heavy shared frameworks once in parent so COW fork stays fast (~0.2s/arm).
    import cloudpickle  # noqa: F401
    import ray  # noqa: F401
    from verl.single_controller.ray import (  # noqa: F401
        RayClassWithInitArgs,
        create_colocated_worker_cls,
    )
    from verl.workers.engine_workers import ActorRolloutRefWorker  # noqa: F401

    methods = multiprocessing.get_all_start_methods()
    ctx = multiprocessing.get_context("fork" if "fork" in methods else "spawn")

    failures: list[str] = []
    for arm in arms:
        q = ctx.Queue()
        payload = {
            "label": arm.label,
            "external_lib": arm.external_lib,
            "env_vars": list(arm.env_vars),
        }
        proc = ctx.Process(target=_arm_child_worker, args=(payload, q))
        proc.start()
        proc.join(timeout=60)
        if proc.is_alive():
            proc.kill()
            proc.join()
            failures.append(f"{arm.label} ({arm.external_lib}): timed out after 60s")
            continue
        if q.empty():
            failures.append(
                f"{arm.label} ({arm.external_lib}): child exited with code {proc.exitcode} and no result"
            )
            continue
        _, err = q.get_nowait()
        if err is not None:
            failures.append(f"{arm.label} ({arm.external_lib}): {err}")
    return failures
