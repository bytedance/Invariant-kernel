# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Scope-aware AST visitors for zero-hardcode ABI auditing."""

from __future__ import annotations

import ast
from dataclasses import dataclass, field
from pathlib import Path

GuardPair = tuple[str, str]  # (canonical_target_expr, attr_name)


@dataclass(frozen=True)
class ImportRef:
    """Reference to an imported module or symbol from an upstream package."""

    module: str
    attrs: tuple[str, ...] = ()
    guarded: bool = False


@dataclass(frozen=True)
class ShadowedRef:
    """Marker indicating a name was shadowed by a parameter or local assignment."""


@dataclass(frozen=True)
class ParamRef:
    """Marker for a function parameter with an optional annotation AST."""

    name: str
    annotation: ast.expr | None


BindingValue = ImportRef | ShadowedRef | ParamRef


@dataclass(frozen=True)
class ImportSite:
    """An import statement site in a scanned Python module."""

    file: Path
    lineno: int
    module: str
    symbol: str | None
    guarded: bool


@dataclass(frozen=True)
class CallSite:
    """A call expression where the callee resolves via scope bindings."""

    file: Path
    lineno: int
    ref: ImportRef
    args_count: int
    has_star_args: bool
    kwarg_names: tuple[str, ...]
    has_double_star: bool
    pos_guards: frozenset[GuardPair]
    in_guarded_try: bool


@dataclass(frozen=True)
class PatchSite:
    """An attribute mutation (``target.attr = rhs`` or ``setattr(target, 'attr', rhs)``)."""

    file: Path
    lineno: int
    ref: ImportRef
    attr: str
    is_setattr: bool
    rhs_is_private_literal: bool
    pos_guards: frozenset[GuardPair]
    neg_guards: frozenset[GuardPair]
    in_guarded_try: bool
    target_key: str


@dataclass(frozen=True)
class AttrReadSite:
    """An attribute load ``target.attr`` on a static imported module/class chain."""

    file: Path
    lineno: int
    ref: ImportRef
    attr: str
    pos_guards: frozenset[GuardPair]
    in_guarded_try: bool
    target_key: str


@dataclass(frozen=True)
class ParamAttrSite:
    """An attribute read ``param.attr`` on a type-annotated function/method parameter."""

    file: Path
    lineno: int
    param_name: str
    annotation: ast.expr
    attr: str
    type_bindings: dict[str, ImportRef]
    pos_guards: frozenset[GuardPair]
    in_guarded_try: bool


@dataclass(frozen=True)
class SuperCallSite:
    """A ``super().method(...)`` call site inside a class method."""

    file: Path
    lineno: int
    class_name: str
    method_name: str
    args_count: int
    has_star_args: bool
    kwarg_names: tuple[str, ...]
    has_double_star: bool
    in_guarded_try: bool


@dataclass(frozen=True)
class RayRemoteSite:
    """A class decorated with ``@ray.remote`` or ``@ray.remote(...)``."""

    file: Path
    lineno: int
    class_name: str


@dataclass
class ModuleWalkResult:
    """All ABI-relevant AST facts extracted in a single pass over one file."""

    imports: list[ImportSite] = field(default_factory=list)
    calls: list[CallSite] = field(default_factory=list)
    patches: list[PatchSite] = field(default_factory=list)
    attr_reads: list[AttrReadSite] = field(default_factory=list)
    param_attrs: list[ParamAttrSite] = field(default_factory=list)
    super_calls: list[SuperCallSite] = field(default_factory=list)
    ray_remotes: list[RayRemoteSite] = field(default_factory=list)


_IMPORT_EXCEPTIONS = frozenset(
    {"ImportError", "ModuleNotFoundError", "Exception", "BaseException"}
)
_ABI_GUARD_EXCEPTIONS = frozenset(
    {
        "ImportError",
        "ModuleNotFoundError",
        "AttributeError",
        "TypeError",
        "RuntimeError",
        "Exception",
        "BaseException",
    }
)


def _catches_any(node: ast.Try, exc_names: frozenset[str]) -> bool:
    for handler in node.handlers:
        if handler.type is None:
            return True
        if isinstance(handler.type, ast.Name) and handler.type.id in exc_names:
            return True
        if isinstance(handler.type, ast.Tuple):
            for elt in handler.type.elts:
                if isinstance(elt, ast.Name) and elt.id in exc_names:
                    return True
    return False


def _is_type_checking_guard(test: ast.expr) -> bool:
    if isinstance(test, ast.Name) and test.id == "TYPE_CHECKING":
        return True
    if (
        isinstance(test, ast.Attribute)
        and isinstance(test.value, ast.Name)
        and test.value.id == "typing"
        and test.attr == "TYPE_CHECKING"
    ):
        return True
    return False


def _dotted_chain(node: ast.AST) -> tuple[str, tuple[str, ...]] | None:
    """Extract ``(base_name, (attr1, attr2, ...))`` from Name/Attribute chains."""
    attrs: list[str] = []
    cur = node
    while isinstance(cur, ast.Attribute):
        attrs.append(cur.attr)
        cur = cur.value
    if isinstance(cur, ast.Name):
        attrs.reverse()
        return cur.id, tuple(attrs)
    return None


def _target_key(node: ast.AST) -> str:
    chain = _dotted_chain(node)
    if chain is not None:
        base, attrs = chain
        return ".".join((base, *attrs)) if attrs else base
    return ast.unparse(node)


def _extract_hasattr_call(node: ast.AST) -> GuardPair | None:
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "hasattr"
        and len(node.args) == 2
        and isinstance(node.args[1], ast.Constant)
        and isinstance(node.args[1].value, str)
    ):
        return (_target_key(node.args[0]), node.args[1].value)
    return None


def _guards_on_truthiness(
    test: ast.expr, *, want_true: bool
) -> tuple[set[GuardPair], set[GuardPair]]:
    """Return ``(pos_guards, neg_guards)`` implied when ``test`` is truthy/falsy."""
    pair = _extract_hasattr_call(test)
    if pair is not None:
        return ({pair}, set()) if want_true else (set(), {pair})

    if isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not):
        return _guards_on_truthiness(test.operand, want_true=not want_true)

    if isinstance(test, ast.BoolOp):
        is_and = isinstance(test.op, ast.And)
        if (want_true and is_and) or (not want_true and not is_and):
            pos: set[GuardPair] = set()
            neg: set[GuardPair] = set()
            for val in test.values:
                p, n = _guards_on_truthiness(val, want_true=want_true)
                pos |= p
                neg |= n
            return pos, neg

    return set(), set()


def _always_exits(stmts: list[ast.stmt]) -> bool:
    if not stmts:
        return False
    last = stmts[-1]
    if isinstance(last, (ast.Return, ast.Raise, ast.Continue, ast.Break)):
        return True
    if isinstance(last, ast.If) and last.orelse:
        return _always_exits(last.body) and _always_exits(last.orelse)
    return False


def _is_ray_remote_decorator(dec: ast.expr) -> bool:
    target = dec.func if isinstance(dec, ast.Call) else dec
    return (
        isinstance(target, ast.Attribute)
        and isinstance(target.value, ast.Name)
        and target.value.id == "ray"
        and target.attr == "remote"
    )


def _is_private_literal_rhs(
    attr: str, rhs: ast.expr, literal_names: frozenset[str] = frozenset()
) -> bool:
    if not attr.startswith("_"):
        return False
    if isinstance(rhs, ast.Constant):
        return isinstance(rhs.value, (bool, str, int, float, type(None)))
    if isinstance(rhs, ast.Name) and rhs.id in literal_names:
        return True
    return False


def _is_super_call_attr(node: ast.AST) -> str | None:
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "super"
    ):
        return node.attr
    return None


def _collect_assigned_names(target: ast.AST, out: set[str]) -> None:
    if isinstance(target, ast.Name):
        out.add(target.id)
    elif isinstance(target, (ast.Tuple, ast.List)):
        for elt in target.elts:
            _collect_assigned_names(elt, out)
    elif isinstance(target, ast.Starred):
        _collect_assigned_names(target.value, out)


class _AbiAstWalker:
    """Single-pass scope-aware AST visitor."""

    def __init__(self, file: Path, tree: ast.Module) -> None:
        self.file = file
        self.tree = tree
        self.result = ModuleWalkResult()
        self.literal_names: set[str] = set()

    def run(self) -> ModuleWalkResult:
        scope: dict[str, BindingValue] = {}
        type_scope: dict[str, ImportRef] = {}
        for stmt in self.tree.body:
            if isinstance(stmt, ast.Assign):
                if isinstance(stmt.value, ast.Constant) and isinstance(
                    stmt.value.value, (bool, str, int, float, type(None))
                ):
                    for t in stmt.targets:
                        if isinstance(t, ast.Name):
                            self.literal_names.add(t.id)
        self._visit_block(
            self.tree.body,
            scope=scope,
            type_scope=type_scope,
            pos_guards=frozenset(),
            neg_guards=frozenset(),
            in_import_try=False,
            in_abi_try=False,
            class_stack=(),
            in_type_checking=False,
        )
        return self.result

    @staticmethod
    def _resolve_chain(
        node: ast.AST,
        scope: dict[str, BindingValue],
    ) -> ImportRef | None:
        chain = _dotted_chain(node)
        if chain is None:
            return None
        base, attrs = chain
        bound = scope.get(base)
        if not isinstance(bound, ImportRef):
            return None
        return ImportRef(
            module=bound.module,
            attrs=(*bound.attrs, *attrs),
            guarded=bound.guarded,
        )

    @staticmethod
    def _resolve_param(
        node: ast.AST,
        scope: dict[str, BindingValue],
    ) -> tuple[str, ast.expr] | None:
        if isinstance(node, ast.Name):
            bound = scope.get(node.id)
            if isinstance(bound, ParamRef) and bound.annotation is not None:
                return bound.name, bound.annotation
        return None

    def _visit_block(
        self,
        stmts: list[ast.stmt],
        *,
        scope: dict[str, BindingValue],
        type_scope: dict[str, ImportRef],
        pos_guards: frozenset[GuardPair],
        neg_guards: frozenset[GuardPair],
        in_import_try: bool,
        in_abi_try: bool,
        class_stack: tuple[str, ...],
        in_type_checking: bool,
    ) -> None:
        cur_pos = set(pos_guards)
        cur_neg = set(neg_guards)
        for stmt in stmts:
            exit_pos, exit_neg = self._visit_stmt(
                stmt,
                scope=scope,
                type_scope=type_scope,
                pos_guards=frozenset(cur_pos),
                neg_guards=frozenset(cur_neg),
                in_import_try=in_import_try,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            cur_pos |= exit_pos
            cur_neg |= exit_neg

    def _visit_stmt(
        self,
        stmt: ast.stmt,
        *,
        scope: dict[str, BindingValue],
        type_scope: dict[str, ImportRef],
        pos_guards: frozenset[GuardPair],
        neg_guards: frozenset[GuardPair],
        in_import_try: bool,
        in_abi_try: bool,
        class_stack: tuple[str, ...],
        in_type_checking: bool,
    ) -> tuple[set[GuardPair], set[GuardPair]]:
        if isinstance(stmt, ast.Import):
            for alias in stmt.names:
                local_name = alias.asname or alias.name.split(".", 1)[0]
                mod_name = alias.name if alias.asname else alias.name.split(".", 1)[0]
                ref = ImportRef(module=mod_name, guarded=in_import_try)
                if in_type_checking:
                    type_scope[local_name] = ref
                else:
                    scope[local_name] = ref
                    type_scope[local_name] = ref
                    self.result.imports.append(
                        ImportSite(
                            file=self.file,
                            lineno=stmt.lineno,
                            module=alias.name,
                            symbol=None,
                            guarded=in_import_try,
                        )
                    )
            return set(), set()

        if isinstance(stmt, ast.ImportFrom):
            if stmt.level == 0 and stmt.module:
                for alias in stmt.names:
                    if alias.name == "*":
                        continue
                    local_name = alias.asname or alias.name
                    ref = ImportRef(
                        module=stmt.module,
                        attrs=(alias.name,),
                        guarded=in_import_try,
                    )
                    if in_type_checking:
                        type_scope[local_name] = ref
                    else:
                        scope[local_name] = ref
                        type_scope[local_name] = ref
                        self.result.imports.append(
                            ImportSite(
                                file=self.file,
                                lineno=stmt.lineno,
                                module=stmt.module,
                                symbol=alias.name,
                                guarded=in_import_try,
                            )
                        )
            return set(), set()

        if isinstance(stmt, ast.Try):
            next_import_try = in_import_try or _catches_any(stmt, _IMPORT_EXCEPTIONS)
            next_abi_try = in_abi_try or _catches_any(stmt, _ABI_GUARD_EXCEPTIONS)
            self._visit_block(
                stmt.body,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_import_try=next_import_try,
                in_abi_try=next_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            for handler in stmt.handlers:
                handler_scope = dict(scope)
                if handler.name:
                    handler_scope[handler.name] = ShadowedRef()
                self._visit_block(
                    handler.body,
                    scope=handler_scope,
                    type_scope=dict(type_scope),
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_import_try=in_import_try,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
            for branch in (stmt.orelse, stmt.finalbody):
                self._visit_block(
                    branch,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_import_try=in_import_try,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
            return set(), set()

        if isinstance(stmt, ast.If):
            if _is_type_checking_guard(stmt.test):
                self._visit_block(
                    stmt.body,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_import_try=True,
                    in_abi_try=True,
                    class_stack=class_stack,
                    in_type_checking=True,
                )
                self._visit_block(
                    stmt.orelse,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_import_try=in_import_try,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
                return set(), set()

            self._visit_expr(
                stmt.test,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            t_pos, t_neg = _guards_on_truthiness(stmt.test, want_true=True)
            f_pos, f_neg = _guards_on_truthiness(stmt.test, want_true=False)
            self._visit_block(
                stmt.body,
                scope=dict(scope),
                type_scope=dict(type_scope),
                pos_guards=pos_guards | t_pos,
                neg_guards=neg_guards | t_neg,
                in_import_try=in_import_try,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            self._visit_block(
                stmt.orelse,
                scope=dict(scope),
                type_scope=dict(type_scope),
                pos_guards=pos_guards | f_pos,
                neg_guards=neg_guards | f_neg,
                in_import_try=in_import_try,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            if not stmt.orelse and _always_exits(stmt.body):
                return f_pos, f_neg
            if stmt.orelse and _always_exits(stmt.orelse) and not _always_exits(stmt.body):
                return t_pos, t_neg
            return set(), set()

        if isinstance(stmt, ast.ClassDef):
            for dec in stmt.decorator_list:
                if _is_ray_remote_decorator(dec):
                    self.result.ray_remotes.append(
                        RayRemoteSite(
                            file=self.file,
                            lineno=stmt.lineno,
                            class_name=stmt.name,
                        )
                    )
                self._visit_expr(
                    dec,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
            for base in stmt.bases:
                self._visit_expr(
                    base,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
            for kw in stmt.keywords:
                self._visit_expr(
                    kw.value,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
            cls_scope = dict(scope)
            cls_scope[stmt.name] = ShadowedRef()
            self._visit_block(
                stmt.body,
                scope=cls_scope,
                type_scope=dict(type_scope),
                pos_guards=frozenset(),
                neg_guards=frozenset(),
                in_import_try=in_import_try,
                in_abi_try=in_abi_try,
                class_stack=(*class_stack, stmt.name),
                in_type_checking=in_type_checking,
            )
            scope[stmt.name] = ShadowedRef()
            return set(), set()

        if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)):
            for dec in stmt.decorator_list:
                self._visit_expr(
                    dec,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
            for default in (*stmt.args.defaults, *stmt.args.kw_defaults):
                if default is not None:
                    self._visit_expr(
                        default,
                        scope=scope,
                        type_scope=type_scope,
                        pos_guards=pos_guards,
                        neg_guards=neg_guards,
                        in_abi_try=in_abi_try,
                        class_stack=class_stack,
                        in_type_checking=in_type_checking,
                    )

            fn_scope = dict(scope)
            fn_type_scope = dict(type_scope)
            all_args = [
                *stmt.args.posonlyargs,
                *stmt.args.args,
                *stmt.args.kwonlyargs,
            ]
            if stmt.args.vararg is not None:
                all_args.append(stmt.args.vararg)
            if stmt.args.kwarg is not None:
                all_args.append(stmt.args.kwarg)
            for arg in all_args:
                if arg.annotation is not None:
                    fn_scope[arg.arg] = ParamRef(name=arg.arg, annotation=arg.annotation)
                else:
                    fn_scope[arg.arg] = ShadowedRef()

            self._visit_block(
                stmt.body,
                scope=fn_scope,
                type_scope=fn_type_scope,
                pos_guards=frozenset(),
                neg_guards=frozenset(),
                in_import_try=in_import_try,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            if not class_stack:
                scope[stmt.name] = ShadowedRef()
            return set(), set()

        if isinstance(stmt, ast.Assign):
            self._visit_expr(
                stmt.value,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            rhs_ref = self._resolve_chain(stmt.value, scope)
            for target in stmt.targets:
                if isinstance(target, ast.Attribute):
                    self._record_attr_patch(
                        target,
                        rhs=stmt.value,
                        scope=scope,
                        pos_guards=pos_guards,
                        neg_guards=neg_guards,
                        in_abi_try=in_abi_try,
                        in_type_checking=in_type_checking,
                        class_stack=class_stack,
                        type_scope=type_scope,
                    )
                elif isinstance(target, ast.Name):
                    scope[target.id] = rhs_ref if rhs_ref is not None else ShadowedRef()
                else:
                    names: set[str] = set()
                    _collect_assigned_names(target, names)
                    for name in names:
                        scope[name] = ShadowedRef()
                    self._visit_expr(
                        target,
                        scope=scope,
                        type_scope=type_scope,
                        pos_guards=pos_guards,
                        neg_guards=neg_guards,
                        in_abi_try=in_abi_try,
                        class_stack=class_stack,
                        in_type_checking=in_type_checking,
                    )
            return set(), set()

        if isinstance(stmt, ast.AnnAssign):
            if stmt.value is not None:
                self._visit_expr(
                    stmt.value,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
            if isinstance(stmt.target, ast.Attribute) and stmt.value is not None:
                self._record_attr_patch(
                    stmt.target,
                    rhs=stmt.value,
                    scope=scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    in_type_checking=in_type_checking,
                    class_stack=class_stack,
                    type_scope=type_scope,
                )
            elif isinstance(stmt.target, ast.Name):
                rhs_ref = (
                    self._resolve_chain(stmt.value, scope)
                    if stmt.value is not None
                    else None
                )
                scope[stmt.target.id] = rhs_ref if rhs_ref is not None else ShadowedRef()
            return set(), set()

        if isinstance(stmt, (ast.For, ast.AsyncFor)):
            self._visit_expr(
                stmt.iter,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            loop_scope = dict(scope)
            names = set()
            _collect_assigned_names(stmt.target, names)
            for name in names:
                loop_scope[name] = ShadowedRef()
            self._visit_block(
                stmt.body,
                scope=loop_scope,
                type_scope=dict(type_scope),
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_import_try=in_import_try,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            self._visit_block(
                stmt.orelse,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_import_try=in_import_try,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            return set(), set()

        if isinstance(stmt, (ast.With, ast.AsyncWith)):
            with_scope = dict(scope)
            for item in stmt.items:
                self._visit_expr(
                    item.context_expr,
                    scope=with_scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
                if item.optional_vars is not None:
                    names = set()
                    _collect_assigned_names(item.optional_vars, names)
                    for name in names:
                        with_scope[name] = ShadowedRef()
            self._visit_block(
                stmt.body,
                scope=with_scope,
                type_scope=dict(type_scope),
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_import_try=in_import_try,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            return set(), set()

        if isinstance(stmt, ast.While):
            self._visit_expr(
                stmt.test,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            t_pos, t_neg = _guards_on_truthiness(stmt.test, want_true=True)
            self._visit_block(
                stmt.body,
                scope=dict(scope),
                type_scope=dict(type_scope),
                pos_guards=pos_guards | t_pos,
                neg_guards=neg_guards | t_neg,
                in_import_try=in_import_try,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            self._visit_block(
                stmt.orelse,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_import_try=in_import_try,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            return set(), set()

        # Generic expression-bearing statements (Return, Expr, Raise, Assert, AugAssign, etc.)
        for child in ast.iter_child_nodes(stmt):
            if isinstance(child, ast.expr):
                self._visit_expr(
                    child,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
        return set(), set()

    def _record_attr_patch(
        self,
        target: ast.Attribute,
        *,
        rhs: ast.expr,
        scope: dict[str, BindingValue],
        pos_guards: frozenset[GuardPair],
        neg_guards: frozenset[GuardPair],
        in_abi_try: bool,
        in_type_checking: bool,
        class_stack: tuple[str, ...],
        type_scope: dict[str, ImportRef],
    ) -> None:
        if in_type_checking:
            return
        ref = self._resolve_chain(target.value, scope)
        if ref is not None:
            self.result.patches.append(
                PatchSite(
                    file=self.file,
                    lineno=target.lineno,
                    ref=ref,
                    attr=target.attr,
                    is_setattr=False,
                    rhs_is_private_literal=_is_private_literal_rhs(
                        target.attr, rhs, frozenset(self.literal_names)
                    ),
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_guarded_try=in_abi_try or ref.guarded,
                    target_key=_target_key(target.value),
                )
            )
        else:
            self._visit_expr(
                target.value,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )

    def _visit_expr(
        self,
        expr: ast.expr,
        *,
        scope: dict[str, BindingValue],
        type_scope: dict[str, ImportRef],
        pos_guards: frozenset[GuardPair],
        neg_guards: frozenset[GuardPair],
        in_abi_try: bool,
        class_stack: tuple[str, ...],
        in_type_checking: bool,
    ) -> None:
        if isinstance(expr, ast.IfExp):
            self._visit_expr(
                expr.test,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            t_pos, t_neg = _guards_on_truthiness(expr.test, want_true=True)
            f_pos, f_neg = _guards_on_truthiness(expr.test, want_true=False)
            self._visit_expr(
                expr.body,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards | t_pos,
                neg_guards=neg_guards | t_neg,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            self._visit_expr(
                expr.orelse,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards | f_pos,
                neg_guards=neg_guards | f_neg,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            return

        if isinstance(expr, ast.BoolOp):
            is_and = isinstance(expr.op, ast.And)
            cur_pos = set(pos_guards)
            cur_neg = set(neg_guards)
            for val in expr.values:
                self._visit_expr(
                    val,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=frozenset(cur_pos),
                    neg_guards=frozenset(cur_neg),
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
                g_pos, g_neg = _guards_on_truthiness(val, want_true=is_and)
                cur_pos |= g_pos
                cur_neg |= g_neg
            return

        if isinstance(expr, ast.Call):
            if not in_type_checking:
                # Static setattr(target, "attr", rhs)
                if (
                    isinstance(expr.func, ast.Name)
                    and expr.func.id == "setattr"
                    and len(expr.args) == 3
                    and isinstance(expr.args[1], ast.Constant)
                    and isinstance(expr.args[1].value, str)
                ):
                    ref = self._resolve_chain(expr.args[0], scope)
                    if ref is not None:
                        self.result.patches.append(
                            PatchSite(
                                file=self.file,
                                lineno=expr.lineno,
                                ref=ref,
                                attr=expr.args[1].value,
                                is_setattr=True,
                                rhs_is_private_literal=_is_private_literal_rhs(
                                    expr.args[1].value,
                                    expr.args[2],
                                    frozenset(self.literal_names),
                                ),
                                pos_guards=pos_guards,
                                neg_guards=neg_guards,
                                in_guarded_try=in_abi_try or ref.guarded,
                                target_key=_target_key(expr.args[0]),
                            )
                        )

                has_star = any(isinstance(a, ast.Starred) for a in expr.args)
                pos_count = sum(1 for a in expr.args if not isinstance(a, ast.Starred))
                kw_names = tuple(kw.arg for kw in expr.keywords if kw.arg is not None)
                has_dstar = any(kw.arg is None for kw in expr.keywords)

                super_method = _is_super_call_attr(expr.func)
                if super_method is not None and class_stack:
                    self.result.super_calls.append(
                        SuperCallSite(
                            file=self.file,
                            lineno=expr.lineno,
                            class_name=class_stack[-1],
                            method_name=super_method,
                            args_count=pos_count,
                            has_star_args=has_star,
                            kwarg_names=kw_names,
                            has_double_star=has_dstar,
                            in_guarded_try=in_abi_try,
                        )
                    )
                else:
                    callee_ref = self._resolve_chain(expr.func, scope)
                    if callee_ref is not None:
                        self.result.calls.append(
                            CallSite(
                                file=self.file,
                                lineno=expr.lineno,
                                ref=callee_ref,
                                args_count=pos_count,
                                has_star_args=has_star,
                                kwarg_names=kw_names,
                                has_double_star=has_dstar,
                                pos_guards=pos_guards,
                                in_guarded_try=in_abi_try or callee_ref.guarded,
                            )
                        )

            self._visit_expr(
                expr.func,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            for arg in expr.args:
                self._visit_expr(
                    arg,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
            for kw in expr.keywords:
                self._visit_expr(
                    kw.value,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )
            return

        if isinstance(expr, ast.Attribute) and isinstance(expr.ctx, ast.Load):
            if not in_type_checking:
                ref = self._resolve_chain(expr.value, scope)
                if ref is not None:
                    self.result.attr_reads.append(
                        AttrReadSite(
                            file=self.file,
                            lineno=expr.lineno,
                            ref=ref,
                            attr=expr.attr,
                            pos_guards=pos_guards,
                            in_guarded_try=in_abi_try or ref.guarded,
                            target_key=_target_key(expr.value),
                        )
                    )
                else:
                    param_info = self._resolve_param(expr.value, scope)
                    if param_info is not None:
                        param_name, ann = param_info
                        self.result.param_attrs.append(
                            ParamAttrSite(
                                file=self.file,
                                lineno=expr.lineno,
                                param_name=param_name,
                                annotation=ann,
                                attr=expr.attr,
                                type_bindings=dict(type_scope),
                                pos_guards=pos_guards,
                                in_guarded_try=in_abi_try,
                            )
                        )
            self._visit_expr(
                expr.value,
                scope=scope,
                type_scope=type_scope,
                pos_guards=pos_guards,
                neg_guards=neg_guards,
                in_abi_try=in_abi_try,
                class_stack=class_stack,
                in_type_checking=in_type_checking,
            )
            return

        for child in ast.iter_child_nodes(expr):
            if isinstance(child, ast.expr):
                self._visit_expr(
                    child,
                    scope=scope,
                    type_scope=type_scope,
                    pos_guards=pos_guards,
                    neg_guards=neg_guards,
                    in_abi_try=in_abi_try,
                    class_stack=class_stack,
                    in_type_checking=in_type_checking,
                )


def walk_module_abi_sites(file: Path, tree: ast.Module) -> ModuleWalkResult:
    """Extract all ABI-relevant AST sites from a parsed module."""
    return _AbiAstWalker(file, tree).run()


try:
    from _shared.repo_ast_cache import parse_ast_cached as _parse_ast_cached
except ModuleNotFoundError:  # pragma: no cover - direct import without tests/ on sys.path
    from tests._shared.repo_ast_cache import parse_ast_cached as _parse_ast_cached


def parse_ast(path: Path) -> ast.Module:
    """Parse and cache a Python source file's AST via the shared repo AST cache."""
    return _parse_ast_cached(path)
