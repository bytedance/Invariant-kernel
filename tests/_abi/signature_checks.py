# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Signature, LSP subclass override, super()-call, and closed-schema checks."""

from __future__ import annotations

import ast
import dataclasses
import functools
import inspect
import textwrap
import typing
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from _abi.ast_walkers import ParamAttrSite, SuperCallSite
from _abi.context import AbiAuditContext, safe_hasattr

_SENTINEL = object()

_POS_KINDS = (
    inspect.Parameter.POSITIONAL_ONLY,
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
)
_KW_KINDS = (
    inspect.Parameter.POSITIONAL_OR_KEYWORD,
    inspect.Parameter.KEYWORD_ONLY,
)


@dataclass(frozen=True)
class SubclassOverrideViolation:
    module_name: str
    class_name: str
    method_name: str
    base_class: str
    reason: str


@dataclass(frozen=True)
class CallBindFailure:
    reason: str


def _is_hydra_main_wrapper(target: Any) -> bool:
    wrapped = getattr(target, "__wrapped__", None)
    code = getattr(target, "__code__", None)
    if wrapped is None or code is None:
        return False
    return "hydra" in Path(code.co_filename).parts


def _is_dsl_ast_macro(target: Any) -> bool:
    mod_name = getattr(target, "__module__", "") or ""
    return mod_name.endswith(".ast_helpers")


def candidate_signatures(target: Any) -> list[inspect.Signature]:
    """Collect valid inspect signatures across wrappers, __init__, and overloads."""
    sigs: list[inspect.Signature] = []
    seen: set[str] = set()

    def _add(obj: Any, *, follow_wrapped: bool) -> None:
        if obj is None:
            return
        try:
            sig = inspect.signature(obj, follow_wrapped=follow_wrapped)
        except (ValueError, TypeError):
            return
        key = str(sig)
        if key not in seen:
            seen.add(key)
            sigs.append(sig)

    _add(target, follow_wrapped=False)
    _add(target, follow_wrapped=True)

    if inspect.isclass(target):
        init_fn = getattr(target, "__init__", None)
        if init_fn is not None and init_fn is not object.__init__:
            wrapped_init = getattr(init_fn, "__wrapped__", None)
            if wrapped_init is not None:
                try:
                    sig = _drop_receiver_param(
                        inspect.signature(wrapped_init, follow_wrapped=False),
                        drop_first=True,
                    )
                    key = str(sig)
                    if key not in seen:
                        seen.add(key)
                        sigs.append(sig)
                except (ValueError, TypeError):
                    pass
            if inspect.isfunction(init_fn):
                for ov in typing.get_overloads(init_fn):
                    try:
                        sig = _drop_receiver_param(
                            inspect.signature(ov, follow_wrapped=False),
                            drop_first=True,
                        )
                        key = str(sig)
                        if key not in seen:
                            seen.add(key)
                            sigs.append(sig)
                    except (ValueError, TypeError):
                        pass
    else:
        if inspect.isfunction(target):
            for ov in typing.get_overloads(target):
                _add(ov, follow_wrapped=False)
        wrapped = getattr(target, "__wrapped__", None)
        if inspect.isfunction(wrapped):
            for ov in typing.get_overloads(wrapped):
                _add(ov, follow_wrapped=False)

    return sigs


def _drop_receiver_param(
    sig: inspect.Signature, *, drop_first: bool
) -> inspect.Signature:
    params = list(sig.parameters.values())
    if drop_first and params and params[0].kind in _POS_KINDS:
        return sig.replace(parameters=params[1:])
    return sig


def check_call_against_target(
    target: Any,
    *,
    args_count: int,
    has_star_args: bool,
    kwarg_names: tuple[str, ...],
    has_double_star: bool,
    drop_first_param: bool = False,
) -> str | None:
    """Validate call arguments against ``target``; return error string or None if valid."""
    if _is_hydra_main_wrapper(target) or _is_dsl_ast_macro(target):
        return None

    raw_sigs = candidate_signatures(target)
    if not raw_sigs:
        return None
    sigs = [_drop_receiver_param(s, drop_first=drop_first_param) for s in raw_sigs]

    last_error = "no matching signature"
    for sig in sigs:
        params = sig.parameters
        has_varargs = any(
            p.kind == inspect.Parameter.VAR_POSITIONAL for p in params.values()
        )
        has_varkw = any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in params.values()
        )
        allowed_kw = {
            name for name, p in params.items() if p.kind in _KW_KINDS
        }

        if not has_star_args and not has_double_star:
            dummies = [_SENTINEL] * args_count
            dummy_kw = {k: _SENTINEL for k in kwarg_names}
            try:
                sig.bind(*dummies, **dummy_kw)
                return None
            except TypeError as exc:
                last_error = str(exc)
                continue

        # Dynamic *args / **kwargs at call site: still enforce explicit kwarg names
        # and explicit positional overflow when target lacks *args/**kwargs.
        if not has_varkw:
            bad_kw = [k for k in kwarg_names if k not in allowed_kw]
            if bad_kw:
                last_error = f"unexpected keyword argument(s): {', '.join(bad_kw)}"
                continue

        if not has_star_args and not has_varargs:
            max_pos = sum(1 for p in params.values() if p.kind in _POS_KINDS)
            if args_count > max_pos:
                last_error = (
                    f"takes at most {max_pos} positional arguments but {args_count} given"
                )
                continue

        return None

    return last_error


def _unwrap_class_member(raw: Any) -> tuple[Any | None, bool]:
    """Return ``(callable_obj, drop_first_param)`` for a class dict entry."""
    if isinstance(raw, staticmethod):
        return raw.__func__, False
    if isinstance(raw, classmethod):
        return raw.__func__, True
    if inspect.isfunction(raw) or callable(raw):
        return raw, True
    return None, True


def _check_lsp_override(
    base_fn: Any,
    base_drop: bool,
    sub_fn: Any,
    sub_drop: bool,
) -> str | None:
    """Verify ``sub_fn`` obeys Liskov substitutability for ``base_fn`` parameters."""
    try:
        base_sig = _drop_receiver_param(
            inspect.signature(base_fn, follow_wrapped=False), drop_first=base_drop
        )
        sub_sig = _drop_receiver_param(
            inspect.signature(sub_fn, follow_wrapped=False), drop_first=sub_drop
        )
    except (ValueError, TypeError):
        return None

    base_params = list(base_sig.parameters.values())
    sub_params = list(sub_sig.parameters.values())

    base_has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in base_params
    )
    base_has_varkw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in base_params
    )
    sub_has_varargs = any(
        p.kind == inspect.Parameter.VAR_POSITIONAL for p in sub_params
    )
    sub_has_varkw = any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sub_params
    )

    base_pos = [p for p in base_params if p.kind in _POS_KINDS]
    sub_pos = [p for p in sub_params if p.kind in _POS_KINDS]

    # 1. Positional capacity
    if not sub_has_varargs and len(sub_pos) < len(base_pos):
        return (
            f"accepts {len(sub_pos)} positional arg(s) but base defines {len(base_pos)} "
            f"(base={base_sig}, sub={sub_sig})"
        )

    # 2. Keyword acceptance
    if not sub_has_varkw:
        sub_kw_names = {p.name for p in sub_params if p.kind in _KW_KINDS}
        missing_kw = [
            p.name
            for p in base_params
            if p.kind in _KW_KINDS and p.name not in sub_kw_names
        ]
        if missing_kw:
            return (
                f"missing base keyword parameter(s) {missing_kw} "
                f"(base={base_sig}, sub={sub_sig})"
            )

    # 3. No stricter requirements
    if not base_has_varargs:
        sub_required_pos = sum(
            1 for p in sub_pos if p.default is inspect.Parameter.empty
        )
        if sub_required_pos > len(base_pos):
            return (
                f"requires {sub_required_pos} positional arg(s) > base max {len(base_pos)} "
                f"(base={base_sig}, sub={sub_sig})"
            )

    if not base_has_varkw:
        base_names = {p.name for p in base_params}
        new_req_kwonly = [
            p.name
            for p in sub_params
            if p.kind == inspect.Parameter.KEYWORD_ONLY
            and p.default is inspect.Parameter.empty
            and p.name not in base_names
        ]
        if new_req_kwonly:
            return (
                f"introduces required keyword-only arg(s) {new_req_kwonly} not in base "
                f"(base={base_sig}, sub={sub_sig})"
            )

    return None


def _file_to_module_name(py_file: Path, repo_root: Path) -> str | None:
    src_root = repo_root / "src"
    try:
        rel = py_file.resolve().relative_to(src_root.resolve())
    except ValueError:
        return None
    parts = list(rel.parts)
    if not parts:
        return None
    if parts[-1] == "__init__.py":
        parts = parts[:-1]
    elif parts[-1].endswith(".py"):
        parts[-1] = parts[-1][:-3]
    else:
        return None
    return ".".join(parts)


def audit_subclass_overrides_and_super_calls(
    ctx: AbiAuditContext,
    super_calls_by_file: dict[Path, list[SuperCallSite]],
) -> tuple[list[SubclassOverrideViolation], list[str]]:
    """Discover all non-torch upstream subclasses in ``src/`` and verify overrides + super()."""
    non_torch_roots = ctx.installed_roots - {"torch"}
    if not non_torch_roots:
        return [], []

    override_violations: list[SubclassOverrideViolation] = []
    super_violations: list[str] = []

    for py_file in ctx.py_files:
        tree = ctx.ast_cache[py_file]
        has_class_with_bases = any(
            isinstance(node, ast.ClassDef) and bool(node.bases)
            for node in tree.body
        )
        if not has_class_with_bases:
            continue

        mod_name = _file_to_module_name(py_file, ctx.repo_root)
        if not mod_name:
            continue
        mod = ctx.import_module(mod_name)
        if isinstance(mod, Exception):
            # If top-level import fails due to an uninstalled optional root, skip;
            # otherwise Check 1 already flags broken imports on installed roots.
            continue

        classes_by_name: dict[str, type] = {}
        for obj in vars(mod).values():
            if not isinstance(obj, type) or obj.__module__ != mod.__name__:
                continue
            has_upstream_base = any(
                base is not obj
                and (getattr(base, "__module__", "") or "").split(".", 1)[0]
                in non_torch_roots
                for base in obj.__mro__[1:]
            )
            if not has_upstream_base:
                continue
            classes_by_name[obj.__name__] = obj

            for member_name, raw_sub in obj.__dict__.items():
                if member_name != "__call__" and (
                    member_name.startswith("__") and member_name.endswith("__")
                ):
                    continue
                sub_fn, sub_drop = _unwrap_class_member(raw_sub)
                if sub_fn is None:
                    continue

                # Find nearest upstream base defining this member
                nearest_base: type | None = None
                raw_base: Any = None
                for base in obj.__mro__[1:]:
                    if member_name in base.__dict__:
                        base_root = (getattr(base, "__module__", "") or "").split(
                            ".", 1
                        )[0]
                        if base_root in non_torch_roots:
                            nearest_base = base
                            raw_base = base.__dict__[member_name]
                        break
                if nearest_base is None:
                    continue
                base_fn, base_drop = _unwrap_class_member(raw_base)
                if base_fn is None:
                    continue
                reason = _check_lsp_override(base_fn, base_drop, sub_fn, sub_drop)
                if reason is not None:
                    override_violations.append(
                        SubclassOverrideViolation(
                            module_name=mod_name,
                            class_name=obj.__name__,
                            method_name=member_name,
                            base_class=f"{nearest_base.__module__}.{nearest_base.__qualname__}",
                            reason=reason,
                        )
                    )

        for site in super_calls_by_file.get(py_file, ()):
            if site.in_guarded_try:
                continue
            cls = classes_by_name.get(site.class_name)
            if cls is None:
                continue
            nearest_base = None
            raw_base = None
            for base in cls.__mro__[1:]:
                if site.method_name in base.__dict__:
                    base_root = (getattr(base, "__module__", "") or "").split(".", 1)[
                        0
                    ]
                    if base_root in non_torch_roots:
                        nearest_base = base
                        raw_base = base.__dict__[site.method_name]
                    break
            if nearest_base is None:
                continue
            base_fn, base_drop = _unwrap_class_member(raw_base)
            if base_fn is None:
                continue
            err = check_call_against_target(
                base_fn,
                args_count=site.args_count,
                has_star_args=site.has_star_args,
                kwarg_names=site.kwarg_names,
                has_double_star=site.has_double_star,
                drop_first_param=base_drop,
            )
            if err is not None:
                rel = py_file.relative_to(ctx.repo_root).as_posix()
                super_violations.append(
                    f"{rel}:{site.lineno} super().{site.method_name}(...) incompatible with "
                    f"{nearest_base.__module__}.{nearest_base.__qualname__}.{site.method_name}: {err}"
                )

    return override_violations, super_violations


@functools.lru_cache(maxsize=512)
def _self_assigned_attrs_from_init(cls: type) -> frozenset[str]:
    attrs: set[str] = set()
    for method_name in ("__init__", "__post_init__"):
        fn = cls.__dict__.get(method_name)
        if not inspect.isfunction(fn):
            continue
        try:
            src = textwrap.dedent(inspect.getsource(fn))
            tree = ast.parse(src)
        except (OSError, TypeError, SyntaxError):
            continue
        for node in ast.walk(tree):
            if isinstance(node, ast.Assign):
                for target in node.targets:
                    if (
                        isinstance(target, ast.Attribute)
                        and isinstance(target.value, ast.Name)
                        and target.value.id == "self"
                    ):
                        attrs.add(target.attr)
            elif isinstance(node, ast.AnnAssign):
                if (
                    isinstance(node.target, ast.Attribute)
                    and isinstance(node.target.value, ast.Name)
                    and node.target.value.id == "self"
                ):
                    attrs.add(node.target.attr)
    return frozenset(attrs)


@functools.lru_cache(maxsize=512)
def valid_closed_schema_attrs(cls: type) -> frozenset[str] | None:
    """Compute valid attribute set for a closed dataclass/Pydantic schema, or None if open."""
    if not isinstance(cls, type):
        return None
    # Classes with dynamic __getattr__ accept open attributes
    for base in cls.__mro__:
        if base is object:
            continue
        if "__getattr__" in base.__dict__:
            return None

    is_dc = dataclasses.is_dataclass(cls)
    has_pydantic_v2 = safe_hasattr(cls, "model_fields")
    has_pydantic_v1 = safe_hasattr(cls, "__fields__")
    if not (is_dc or has_pydantic_v2 or has_pydantic_v1):
        return None

    valid: set[str] = set(dir(cls))
    if is_dc:
        valid.update(f.name for f in dataclasses.fields(cls))
    if has_pydantic_v2:
        mf = getattr(cls, "model_fields", None)
        if isinstance(mf, dict):
            valid.update(mf.keys())
    if has_pydantic_v1:
        pf = getattr(cls, "__fields__", None)
        if isinstance(pf, dict):
            valid.update(pf.keys())
    for base in cls.__mro__:
        if base is object:
            continue
        ann = base.__dict__.get("__annotations__")
        if isinstance(ann, dict):
            valid.update(ann.keys())
        valid.update(_self_assigned_attrs_from_init(base))
    # Include drop-in same-named upstream subclasses (e.g. flash_attn/quack extensions
    # of cutlass.pipeline.{PipelineAsync, NamedBarrier} passed where base is annotated).
    seen_subs: set[type] = set()
    stack = list(cls.__subclasses__())
    while stack:
        sub = stack.pop()
        if sub in seen_subs:
            continue
        seen_subs.add(sub)
        if sub.__name__ == cls.__name__:
            valid.update(dir(sub))
        stack.extend(sub.__subclasses__())
    return frozenset(valid)


def _extract_annotation_exprs(ann: ast.expr) -> list[ast.expr] | None:
    """Expand ``T | None``, ``Optional[T]``, ``Union[...]``, ``Annotated[T, ...]``.

    Returns None if the annotation contains an un-resolvable/non-closed escape hatch.
    """
    if isinstance(ann, ast.Constant):
        if ann.value is None:
            return []
        if isinstance(ann.value, str):
            try:
                parsed = ast.parse(ann.value, mode="eval").body
            except SyntaxError:
                return None
            return _extract_annotation_exprs(parsed)
        return None

    if isinstance(ann, ast.BinOp) and isinstance(ann.op, ast.BitOr):
        left = _extract_annotation_exprs(ann.left)
        right = _extract_annotation_exprs(ann.right)
        if left is None or right is None:
            return None
        return [*left, *right]

    if isinstance(ann, ast.Subscript):
        base_name = ""
        if isinstance(ann.value, ast.Name):
            base_name = ann.value.id
        elif isinstance(ann.value, ast.Attribute):
            base_name = ann.value.attr
        if base_name in {"Optional", "Union"}:
            elts = (
                list(ann.slice.elts)
                if isinstance(ann.slice, ast.Tuple)
                else [ann.slice]
            )
            out: list[ast.expr] = []
            for elt in elts:
                sub = _extract_annotation_exprs(elt)
                if sub is None:
                    return None
                out.extend(sub)
            return out
        if base_name == "Annotated":
            first = (
                ann.slice.elts[0]
                if isinstance(ann.slice, ast.Tuple) and ann.slice.elts
                else ann.slice
            )
            return _extract_annotation_exprs(first)
        return None

    if isinstance(ann, (ast.Name, ast.Attribute)):
        if isinstance(ann, ast.Name) and ann.id in {"Any", "object", "None"}:
            return [] if ann.id == "None" else None
        return [ann]

    return None


def audit_param_attr_site(
    site: ParamAttrSite,
    ctx: AbiAuditContext,
) -> str | None:
    """Validate ``param.<attr>`` when ``param`` has a closed upstream schema annotation."""
    if site.in_guarded_try:
        return None
    if (site.param_name, site.attr) in site.pos_guards:
        return None

    type_exprs = _extract_annotation_exprs(site.annotation)
    if not type_exprs:
        return None

    local_mod_name = _file_to_module_name(site.file, ctx.repo_root)
    local_mod = ctx.import_module(local_mod_name) if local_mod_name else None

    resolved_types: list[type] = []
    for expr in type_exprs:
        if isinstance(expr, ast.Name) and expr.id in site.type_bindings:
            ref = site.type_bindings[expr.id]
            ok, obj = ctx.resolve_import_ref(ref.module, ref.attrs)
            if not ok or not isinstance(obj, type):
                return None
            resolved_types.append(obj)
        elif isinstance(expr, ast.Attribute):
            # Walk dotted attribute chain against type_bindings
            attrs: list[str] = []
            cur: ast.AST = expr
            while isinstance(cur, ast.Attribute):
                attrs.append(cur.attr)
                cur = cur.value
            if not isinstance(cur, ast.Name) or cur.id not in site.type_bindings:
                return None
            attrs.reverse()
            ref = site.type_bindings[cur.id]
            ok, obj = ctx.resolve_import_ref(ref.module, (*ref.attrs, *attrs))
            if not ok or not isinstance(obj, type):
                return None
            resolved_types.append(obj)
        elif (
            isinstance(expr, ast.Name)
            and local_mod is not None
            and not isinstance(local_mod, Exception)
            and safe_hasattr(local_mod, expr.id)
        ):
            obj = getattr(local_mod, expr.id, None)
            if not isinstance(obj, type):
                return None
            resolved_types.append(obj)
        else:
            return None

    if not resolved_types:
        return None

    combined_valid: set[str] = set()
    has_upstream_schema = False
    for typ in resolved_types:
        # Only check schemas that inherit from an installed upstream package
        if any(
            (getattr(base, "__module__", "") or "").split(".", 1)[0]
            in ctx.installed_roots
            for base in typ.__mro__
        ):
            has_upstream_schema = True
        attrs = valid_closed_schema_attrs(typ)
        if attrs is None:
            return None
        combined_valid |= attrs

    if not has_upstream_schema:
        return None

    if site.attr not in combined_valid:
        rel = site.file.relative_to(ctx.repo_root).as_posix()
        type_names = " | ".join(t.__name__ for t in resolved_types)
        return (
            f"{rel}:{site.lineno} accesses {site.param_name}.{site.attr} "
            f"on closed schema {type_names}, which has no attribute {site.attr!r}"
        )
    return None
