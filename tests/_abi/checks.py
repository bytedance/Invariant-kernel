# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared Layer 1 upstream ABI check evaluators used by contracts and self-tests."""

from __future__ import annotations

import inspect
from pathlib import Path
from typing import Any

import pytest

from _abi.ast_walkers import ImportRef, ModuleWalkResult
from _abi.context import AbiAuditContext, has_submodule, is_static_module, safe_hasattr
from _abi.signature_checks import check_call_against_target


def resolve_static_upstream_target(
    ctx: AbiAuditContext,
    ref: ImportRef,
) -> tuple[bool, Any]:
    """Resolve ``ImportRef`` only when every intermediate container is static (module/class)."""
    root = ref.module.split(".", 1)[0]
    if root not in ctx.installed_roots:
        return False, None

    mod = ctx.import_module(ref.module)
    if isinstance(mod, Exception):
        return False, None

    cur: Any = mod
    for attr in ref.attrs:
        # Exclude dynamic op-registry namespaces (e.g. torch.ops) and live instances
        if not is_static_module(cur) and not isinstance(cur, type):
            return False, None
        if safe_hasattr(cur, attr):
            try:
                cur = getattr(cur, attr)
            except (AttributeError, RuntimeError):
                return False, None
            continue
        if has_submodule(cur, attr):
            sub = ctx.import_module(f"{cur.__name__}.{attr}")
            if isinstance(sub, Exception):
                return False, None
            cur = sub
            continue
        return False, None
    return True, cur


def check1_unconditional_imports(
    ctx: AbiAuditContext,
    walked: dict[Path, ModuleWalkResult],
) -> list[str]:
    """Verify every unguarded upstream import resolves in the installed stack."""
    broken: list[str] = []
    for py_file, walk in walked.items():
        rel = py_file.relative_to(ctx.repo_root).as_posix()
        for site in walk.imports:
            if site.guarded:
                continue
            root = site.module.split(".", 1)[0]
            if root not in ctx.installed_roots:
                continue
            mod = ctx.import_module(site.module)
            if isinstance(mod, Exception):
                broken.append(
                    f"{rel}:{site.lineno} -> import {site.module} failed: "
                    f"{type(mod).__name__}: {mod}"
                )
                continue
            if site.symbol is not None:
                if not safe_hasattr(mod, site.symbol) and not has_submodule(
                    mod, site.symbol
                ):
                    broken.append(
                        f"{rel}:{site.lineno} -> from {site.module} import {site.symbol} "
                        "missing in installed package"
                    )
    return broken


def check3a_call_sites(
    ctx: AbiAuditContext,
    walked: dict[Path, ModuleWalkResult],
) -> list[str]:
    """Verify upstream call sites bind cleanly against live signatures."""
    violations: list[str] = []
    for py_file, walk in walked.items():
        rel = py_file.relative_to(ctx.repo_root).as_posix()
        for site in walk.calls:
            if site.in_guarded_try:
                continue
            ok, target = resolve_static_upstream_target(ctx, site.ref)
            if not ok or target is None or not callable(target):
                continue
            # Ensure target actually originates from an installed upstream root
            owner_mod = getattr(target, "__module__", "") or ""
            if isinstance(target, type):
                owner_root = owner_mod.split(".", 1)[0]
            elif is_static_module(target):
                owner_root = getattr(target, "__name__", "").split(".", 1)[0]
            else:
                owner_root = owner_mod.split(".", 1)[0]
            if owner_root and owner_root not in ctx.installed_roots:
                continue

            err = check_call_against_target(
                target,
                args_count=site.args_count,
                has_star_args=site.has_star_args,
                kwarg_names=site.kwarg_names,
                has_double_star=site.has_double_star,
            )
            if err is not None:
                callee_str = ".".join((site.ref.module, *site.ref.attrs))
                violations.append(f"{rel}:{site.lineno} {callee_str}(...): {err}")
    return violations


def check3b_monkey_patches(
    ctx: AbiAuditContext,
    walked: dict[Path, ModuleWalkResult],
) -> list[str]:
    """Verify monkey-patch targets exist unless guarded by negative/positive hasattr."""
    violations: list[str] = []
    for py_file, walk in walked.items():
        rel = py_file.relative_to(ctx.repo_root).as_posix()
        for site in walk.patches:
            if site.in_guarded_try or site.rhs_is_private_literal:
                continue
            guard = (site.target_key, site.attr)
            if guard in site.pos_guards or guard in site.neg_guards:
                continue
            ok, target = resolve_static_upstream_target(ctx, site.ref)
            if not ok or not ctx.is_upstream_object(target):
                continue
            if not safe_hasattr(target, site.attr) and not has_submodule(
                target, site.attr
            ):
                target_name = getattr(target, "__name__", str(target))
                violations.append(
                    f"{rel}:{site.lineno} patches missing target "
                    f"{target_name}.{site.attr}"
                )
    return violations


def check3c_upstream_attr_reads(
    ctx: AbiAuditContext,
    walked: dict[Path, ModuleWalkResult],
) -> list[str]:
    """Verify unguarded attribute loads on static upstream modules/classes exist."""
    violations: list[str] = []
    for py_file, walk in walked.items():
        rel = py_file.relative_to(ctx.repo_root).as_posix()
        for site in walk.attr_reads:
            if site.in_guarded_try:
                continue
            if (site.target_key, site.attr) in site.pos_guards:
                continue
            ok, target = resolve_static_upstream_target(ctx, site.ref)
            if not ok or not ctx.is_upstream_object(target):
                continue
            if not safe_hasattr(target, site.attr) and not has_submodule(
                target, site.attr
            ):
                target_name = getattr(target, "__name__", str(target))
                violations.append(
                    f"{rel}:{site.lineno} reads missing attribute "
                    f"{target_name}.{site.attr}"
                )
    return violations


def check3d_annotated_param_attrs(
    ctx: AbiAuditContext,
    walked: dict[Path, ModuleWalkResult],
) -> list[str]:
    """Verify attribute accesses on closed upstream dataclass/Pydantic parameters."""
    from _abi.signature_checks import audit_param_attr_site

    violations: list[str] = []
    for walk in walked.values():
        for site in walk.param_attrs:
            err = audit_param_attr_site(site, ctx)
            if err is not None:
                violations.append(err)
    return violations


def check3e_compilation_config_builders(ctx: AbiAuditContext) -> list[str]:
    """Auto-discover and validate every ``*_compilation_config`` builder."""
    comp_vllm = ctx.import_module("vllm.config.compilation")
    if isinstance(comp_vllm, Exception):
        pytest.skip("no upstream RL/rollout packages installed")
    comp_local = ctx.import_module("invariant_kernel.integrations.vllm.compilation")
    if isinstance(comp_local, Exception):
        return [f"Failed to import compilation module: {comp_local}"]

    CompilationConfig = comp_vllm.CompilationConfig
    builders = [
        (name, fn)
        for name, fn in inspect.getmembers(comp_local, inspect.isfunction)
        if name.endswith("_compilation_config")
        and getattr(fn, "__module__", "") == comp_local.__name__
    ]
    if not builders:
        return ["No *_compilation_config builders discovered"]

    violations: list[str] = []
    for name, fn in builders:
        try:
            raw = fn({})
            cfg = CompilationConfig(**raw)
            mode_val = getattr(cfg.mode, "value", cfg.mode)
            if mode_val == 3 and not cfg.is_attention_compiled_piecewise():
                missing = set(getattr(cfg, "_attention_ops", ())) - set(
                    getattr(cfg, "splitting_ops", ()) or ()
                )
                violations.append(
                    f"{name} failed is_attention_compiled_piecewise(); missing ops={sorted(missing)}"
                )
        except Exception as exc:  # noqa: BLE001
            violations.append(f"{name}: {type(exc).__name__}: {exc}")
    return violations
