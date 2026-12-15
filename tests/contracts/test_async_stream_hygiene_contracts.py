# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Async CUDA stream and autograd hygiene contract suite (Defense #2).

Zero-hardcode Layer 1 AST guards across ``src/invariant_kernel/``:
  1. Every ``torch.cuda.Stream(...)`` constructor must pass an explicit non-None
     ``device=`` keyword argument.
  2. Every ``with torch.cuda.stream(...)`` context must be enclosed inside a
     ``try / finally`` whose ``finally`` block executes a stream or event join
     (``wait_stream``, ``wait_event``, or ``synchronize``).
  3. No ``torch.autograd.Function`` may save ``.detach()`` of a forward input /
     weight parameter in ``ctx.save_for_backward(...)``, nor may any caller pass
     ``.detach()`` of a tensor/weight into ``<AutogradFunction>.apply(...)``.
  4. No ``torch.autograd.Function`` may perform cross-node async stream handoffs
     (launching ``with torch.cuda.stream(...)`` or recording an event in
     ``backward`` without joining in ``finally`` in the same ``backward``, or
     waiting on a stream/event in ``backward`` that was not launched in that
     same ``backward``).

Backed by synthetic negative-control self-tests proving each rule catches real
bugs.
"""

from __future__ import annotations

import ast
from dataclasses import dataclass
from pathlib import Path

import pytest

from _shared.repo_ast_cache import (
    REPO_ROOT,
    iter_repo_python_files,
    parse_ast_cached,
    read_text_cached,
)

SRC_ROOT = REPO_ROOT / "src" / "invariant_kernel"

_JOIN_ATTRS: frozenset[str] = frozenset({"wait_stream", "wait_event", "synchronize"})
_WEIGHT_ATTR_NAMES: frozenset[str] = frozenset(
    {"weight", "bias", "gate_up_proj", "down_proj"}
)
_WEIGHT_PARAM_EXACT: frozenset[str] = frozenset(
    {
        "w",
        "w1",
        "w2",
        "w3",
        "w13",
        "weight",
        "weights",
        "bias",
        "param",
        "params",
        "gate",
        "up",
        "down",
        "scalar",
        "router",
        "gate_up_weight",
        "down_weight",
        "gate_up_proj",
        "down_proj",
    }
)
_WEIGHT_PARAM_SUFFIXES: tuple[str, ...] = (
    "_weight",
    "_weights",
    "_bias",
    "_param",
    "_params",
    "_proj",
)


def _is_weight_param_name(name: str) -> bool:
    low = name.lower()
    return low in _WEIGHT_PARAM_EXACT or low.endswith(_WEIGHT_PARAM_SUFFIXES)


@dataclass(frozen=True)
class StreamHygieneViolation:
    """Single AST violation emitted by an async-stream or autograd hygiene rule."""

    file: str
    lineno: int
    rule: str
    detail: str


def _collect_cuda_aliases(
    tree: ast.Module,
) -> tuple[set[str], set[str], set[str], set[str], set[str]]:
    """Collect local aliases for ``torch``, ``torch.cuda``, ``Stream``, ``stream``, ``Function``."""
    torch_names: set[str] = {"torch"}
    cuda_names: set[str] = set()
    stream_ctor_names: set[str] = set()
    stream_ctx_names: set[str] = set()
    autograd_fn_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                local = alias.asname or alias.name.split(".")[0]
                if alias.name == "torch":
                    torch_names.add(local)
                elif alias.name == "torch.cuda":
                    cuda_names.add(alias.asname or "torch.cuda")
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            for alias in node.names:
                local = alias.asname or alias.name
                if mod == "torch" and alias.name == "cuda":
                    cuda_names.add(local)
                elif mod == "torch.cuda":
                    if alias.name == "Stream":
                        stream_ctor_names.add(local)
                    elif alias.name == "stream":
                        stream_ctx_names.add(local)
                elif mod == "torch.autograd" and alias.name == "Function":
                    autograd_fn_names.add(local)
    return torch_names, cuda_names, stream_ctor_names, stream_ctx_names, autograd_fn_names


def _is_cuda_attr_call(
    node: ast.AST,
    attr: str,
    torch_names: set[str],
    cuda_names: set[str],
    direct_names: set[str],
) -> bool:
    if not isinstance(node, ast.Call):
        return False
    fn = node.func
    if isinstance(fn, ast.Name):
        return fn.id in direct_names
    if isinstance(fn, ast.Attribute) and fn.attr == attr:
        val = fn.value
        if isinstance(val, ast.Name) and val.id in cuda_names:
            return True
        if (
            isinstance(val, ast.Attribute)
            and val.attr == "cuda"
            and isinstance(val.value, ast.Name)
            and val.value.id in torch_names
        ):
            return True
    return False


def _is_autograd_function_class(
    cls: ast.ClassDef,
    torch_names: set[str],
    autograd_fn_names: set[str],
) -> bool:
    for base in cls.bases:
        if isinstance(base, ast.Name) and base.id in autograd_fn_names:
            return True
        if isinstance(base, ast.Attribute) and base.attr == "Function":
            val = base.value
            if isinstance(val, ast.Name) and val.id == "autograd":
                return True
            if (
                isinstance(val, ast.Attribute)
                and val.attr == "autograd"
                and isinstance(val.value, ast.Name)
                and val.value.id in torch_names
            ):
                return True
    return False


def _stmts_contain_join(stmts: list[ast.stmt]) -> bool:
    for stmt in stmts:
        for node in ast.walk(stmt):
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in _JOIN_ATTRS
            ):
                return True
    return False


def _expr_contains_detach(node: ast.AST) -> ast.AST | None:
    """If ``node`` is or chains from ``<base>.detach()``, return ``<base>``; else None."""
    cur = node
    while isinstance(cur, ast.Call) and isinstance(cur.func, ast.Attribute):
        if cur.func.attr == "detach":
            return cur.func.value
        cur = cur.func.value
    return None


def _is_weight_expr(node: ast.AST, weight_vars: set[str]) -> bool:
    if isinstance(node, ast.Name) and node.id in weight_vars:
        return True
    if isinstance(node, ast.Attribute) and node.attr in _WEIGHT_ATTR_NAMES:
        return True
    return False


# ---------------------------------------------------------------------------
# Rule 1: Explicit device= on torch.cuda.Stream(...)
# ---------------------------------------------------------------------------


def find_missing_device_stream_ctors_in_source(
    source: str,
    rel_path: str,
    *,
    tree: ast.Module | None = None,
) -> list[StreamHygieneViolation]:
    if tree is None:
        tree = ast.parse(source, filename=rel_path)
    torch_names, cuda_names, stream_ctor_names, _, _ = _collect_cuda_aliases(tree)
    violations: list[StreamHygieneViolation] = []
    for node in ast.walk(tree):
        if not _is_cuda_attr_call(node, "Stream", torch_names, cuda_names, stream_ctor_names):
            continue
        assert isinstance(node, ast.Call)
        device_kw = next((kw for kw in node.keywords if kw.arg == "device"), None)
        has_explicit_device = device_kw is not None and not (
            isinstance(device_kw.value, ast.Constant) and device_kw.value.value is None
        )
        if not has_explicit_device:
            violations.append(
                StreamHygieneViolation(
                    file=rel_path,
                    lineno=node.lineno,
                    rule="stream-explicit-device",
                    detail=f"Missing explicit non-None device= on {ast.unparse(node)}",
                )
            )
    return violations


# ---------------------------------------------------------------------------
# Rule 2: with torch.cuda.stream(...) guarded by try/finally with join
# ---------------------------------------------------------------------------


class _StreamTryFinallyVisitor(ast.NodeVisitor):
    def __init__(self, tree: ast.Module, rel_path: str) -> None:
        self.rel_path = rel_path
        (
            self.torch_names,
            self.cuda_names,
            _,
            self.stream_ctx_names,
            _,
        ) = _collect_cuda_aliases(tree)
        self.try_stack: list[ast.Try] = []
        self.violations: list[StreamHygieneViolation] = []

    def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
        saved = self.try_stack
        self.try_stack = []
        self.generic_visit(node)
        self.try_stack = saved

    visit_AsyncFunctionDef = visit_FunctionDef

    def visit_Try(self, node: ast.Try) -> None:
        self.try_stack.append(node)
        for stmt in node.body:
            self.visit(stmt)
        self.try_stack.pop()
        for handler in node.handlers:
            self.visit(handler)
        for stmt in node.orelse:
            self.visit(stmt)
        for stmt in node.finalbody:
            self.visit(stmt)

    def visit_With(self, node: ast.With) -> None:
        for item in node.items:
            if _is_cuda_attr_call(
                item.context_expr,
                "stream",
                self.torch_names,
                self.cuda_names,
                self.stream_ctx_names,
            ):
                guarded = any(
                    bool(t.finalbody) and _stmts_contain_join(t.finalbody)
                    for t in self.try_stack
                )
                if not guarded:
                    self.violations.append(
                        StreamHygieneViolation(
                            file=self.rel_path,
                            lineno=node.lineno,
                            rule="stream-try-finally-join",
                            detail=(
                                f"`with {ast.unparse(item.context_expr)}:` is not enclosed in a "
                                "try/finally whose finally block joins the stream/event"
                            ),
                        )
                    )
        self.generic_visit(node)


def find_unguarded_cuda_stream_blocks_in_source(
    source: str,
    rel_path: str,
    *,
    tree: ast.Module | None = None,
) -> list[StreamHygieneViolation]:
    if tree is None:
        tree = ast.parse(source, filename=rel_path)
    visitor = _StreamTryFinallyVisitor(tree, rel_path)
    visitor.visit(tree)
    return visitor.violations


# ---------------------------------------------------------------------------
# Rule 3: Ban .detach() of inputs/weights in save_for_backward and .apply()
# ---------------------------------------------------------------------------


def find_detached_weight_saved_for_backward_in_source(
    source: str,
    rel_path: str,
    *,
    tree: ast.Module | None = None,
) -> list[StreamHygieneViolation]:
    if tree is None:
        tree = ast.parse(source, filename=rel_path)
    torch_names, _, _, _, autograd_fn_names = _collect_cuda_aliases(tree)
    violations: list[StreamHygieneViolation] = []

    autograd_cls_names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and _is_autograd_function_class(
            node, torch_names, autograd_fn_names
        ):
            autograd_cls_names.add(node.name)
            for item in node.body:
                if not isinstance(item, ast.FunctionDef) or item.name != "forward":
                    continue
                # All non-ctx formal parameters of forward() are inputs / weights.
                all_params = (
                    [a.arg for a in item.args.posonlyargs]
                    + [a.arg for a in item.args.args]
                    + [a.arg for a in item.args.kwonlyargs]
                )
                if item.args.vararg is not None:
                    all_params.append(item.args.vararg.arg)
                weight_input_params = {p for p in all_params[1:] if _is_weight_param_name(p)}
                detached_aliases: set[str] = set()
                for sub in ast.walk(item):
                    if isinstance(sub, ast.Assign):
                        base = _expr_contains_detach(sub.value)
                        if base is not None and _is_weight_expr(base, weight_input_params):
                            for tgt in sub.targets:
                                if isinstance(tgt, ast.Name):
                                    detached_aliases.add(tgt.id)
                    if (
                        isinstance(sub, ast.Call)
                        and isinstance(sub.func, ast.Attribute)
                        and sub.func.attr == "save_for_backward"
                    ):
                        for arg in sub.args:
                            inner = arg.value if isinstance(arg, ast.Starred) else arg
                            base = _expr_contains_detach(inner)
                            if base is not None and _is_weight_expr(base, weight_input_params):
                                violations.append(
                                    StreamHygieneViolation(
                                        file=rel_path,
                                        lineno=sub.lineno,
                                        rule="no-detach-save-for-backward",
                                        detail=(
                                            f"{node.name}.forward saves detached weight "
                                            f"`{ast.unparse(inner)}` in save_for_backward"
                                        ),
                                    )
                                )
                            elif isinstance(inner, ast.Name) and inner.id in detached_aliases:
                                violations.append(
                                    StreamHygieneViolation(
                                        file=rel_path,
                                        lineno=sub.lineno,
                                        rule="no-detach-save-for-backward",
                                        detail=(
                                            f"{node.name}.forward saves detached weight alias "
                                            f"`{inner.id}` in save_for_backward"
                                        ),
                                    )
                                )

    # Also ban passing `.detach()` of weights/tensors directly (or via alias) into `<Fn>.apply(...)`.
    for fn_node in ast.walk(tree):
        if not isinstance(fn_node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        weight_vars: set[str] = set()
        detached_weight_vars: set[str] = set()
        for sub in ast.walk(fn_node):
            if isinstance(sub, ast.Assign):
                if _is_weight_expr(sub.value, weight_vars):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            weight_vars.add(tgt.id)
                base = _expr_contains_detach(sub.value)
                if base is not None and _is_weight_expr(base, weight_vars):
                    for tgt in sub.targets:
                        if isinstance(tgt, ast.Name):
                            detached_weight_vars.add(tgt.id)
        for sub in ast.walk(fn_node):
            if not (
                isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "apply"
            ):
                continue
            recv = sub.func.value
            is_autograd_apply = (
                (isinstance(recv, ast.Name) and recv.id in autograd_cls_names)
                or any(_expr_contains_detach(a.value if isinstance(a, ast.Starred) else a) is not None for a in sub.args)
            )
            if not is_autograd_apply:
                continue
            for arg in sub.args:
                inner = arg.value if isinstance(arg, ast.Starred) else arg
                base = _expr_contains_detach(inner)
                if base is not None:
                    violations.append(
                        StreamHygieneViolation(
                            file=rel_path,
                            lineno=sub.lineno,
                            rule="no-detach-autograd-apply",
                            detail=(
                                f"Passing detached tensor `{ast.unparse(inner)}` into "
                                f"`{ast.unparse(sub.func)}(...)` strips nn.Parameter subclass"
                            ),
                        )
                    )
                elif isinstance(inner, ast.Name) and inner.id in detached_weight_vars:
                    violations.append(
                        StreamHygieneViolation(
                            file=rel_path,
                            lineno=sub.lineno,
                            rule="no-detach-autograd-apply",
                            detail=(
                                f"Passing detached weight alias `{inner.id}` into "
                                f"`{ast.unparse(sub.func)}(...)` strips nn.Parameter subclass"
                            ),
                        )
                    )
    return violations


# ---------------------------------------------------------------------------
# Rule 4: Ban cross-node async stream handoffs in torch.autograd.Function
# ---------------------------------------------------------------------------


def find_cross_node_autograd_stream_handoffs_in_source(
    source: str,
    rel_path: str,
    *,
    tree: ast.Module | None = None,
) -> list[StreamHygieneViolation]:
    if tree is None:
        tree = ast.parse(source, filename=rel_path)
    torch_names, cuda_names, _, stream_ctx_names, autograd_fn_names = _collect_cuda_aliases(tree)
    violations: list[StreamHygieneViolation] = []

    for node in ast.walk(tree):
        if not (
            isinstance(node, ast.ClassDef)
            and _is_autograd_function_class(node, torch_names, autograd_fn_names)
        ):
            continue
        for item in node.body:
            if not isinstance(item, ast.FunctionDef) or item.name != "backward":
                continue
            has_stream_launch = False
            has_event_record = False
            has_wait_call = False
            has_finally_join = False
            for sub in ast.walk(item):
                if isinstance(sub, ast.With):
                    for wi in sub.items:
                        if _is_cuda_attr_call(
                            wi.context_expr,
                            "stream",
                            torch_names,
                            cuda_names,
                            stream_ctx_names,
                        ):
                            has_stream_launch = True
                elif isinstance(sub, ast.Call) and isinstance(sub.func, ast.Attribute):
                    if sub.func.attr == "record":
                        has_event_record = True
                    elif sub.func.attr in ("wait_event", "wait_stream"):
                        has_wait_call = True
                elif isinstance(sub, ast.Try) and sub.finalbody:
                    if _stmts_contain_join(sub.finalbody):
                        has_finally_join = True

            if (has_stream_launch or has_event_record) and not has_finally_join:
                violations.append(
                    StreamHygieneViolation(
                        file=rel_path,
                        lineno=item.lineno,
                        rule="no-cross-node-autograd-stream-handoff",
                        detail=(
                            f"{node.name}.backward launches/records async stream work "
                            "without joining in a try/finally within the same backward node"
                        ),
                    )
                )
            if has_wait_call and not (has_stream_launch or has_event_record):
                violations.append(
                    StreamHygieneViolation(
                        file=rel_path,
                        lineno=item.lineno,
                        rule="no-cross-node-autograd-stream-handoff",
                        detail=(
                            f"{node.name}.backward waits on an async stream/event not launched "
                            "within the same backward node (cross-node stream handoff)"
                        ),
                    )
                )
    return violations


def _iter_src_files(root: Path = SRC_ROOT) -> list[tuple[Path, str]]:
    out: list[tuple[Path, str]] = []
    for path in iter_repo_python_files(root):
        rel = str(path.relative_to(REPO_ROOT))
        out.append((path, rel))
    return out


# ---------------------------------------------------------------------------
# Repo-Wide Contract Tests (Layer 1 CPU)
# ---------------------------------------------------------------------------


def test_all_cuda_stream_ctors_specify_explicit_device() -> None:
    violations: list[StreamHygieneViolation] = []
    for path, rel in _iter_src_files():
        src = read_text_cached(path)
        if "cuda" not in src or "Stream" not in src:
            continue
        violations.extend(
            find_missing_device_stream_ctors_in_source(src, rel, tree=parse_ast_cached(path))
        )
    assert not violations, "\n".join(
        f"  {v.file}:{v.lineno} [{v.rule}] {v.detail}" for v in violations
    )


def test_all_cuda_stream_context_blocks_guarded_by_try_finally_join() -> None:
    violations: list[StreamHygieneViolation] = []
    for path, rel in _iter_src_files():
        src = read_text_cached(path)
        if "with" not in src or "cuda" not in src or "stream" not in src:
            continue
        if ".stream" not in src and not ("torch.cuda" in src and "import" in src):
            continue
        violations.extend(
            find_unguarded_cuda_stream_blocks_in_source(src, rel, tree=parse_ast_cached(path))
        )
    assert not violations, "\n".join(
        f"  {v.file}:{v.lineno} [{v.rule}] {v.detail}" for v in violations
    )


def test_no_detached_weights_in_save_for_backward_or_autograd_apply() -> None:
    violations: list[StreamHygieneViolation] = []
    for path, rel in _iter_src_files():
        src = read_text_cached(path)
        if "detach" not in src:
            continue
        violations.extend(
            find_detached_weight_saved_for_backward_in_source(
                src, rel, tree=parse_ast_cached(path)
            )
        )
    assert not violations, "\n".join(
        f"  {v.file}:{v.lineno} [{v.rule}] {v.detail}" for v in violations
    )


def test_no_cross_node_async_stream_handoffs_in_autograd_functions() -> None:
    violations: list[StreamHygieneViolation] = []
    for path, rel in _iter_src_files():
        src = read_text_cached(path)
        if "Function" not in src or "backward" not in src:
            continue
        violations.extend(
            find_cross_node_autograd_stream_handoffs_in_source(
                src, rel, tree=parse_ast_cached(path)
            )
        )
    assert not violations, "\n".join(
        f"  {v.file}:{v.lineno} [{v.rule}] {v.detail}" for v in violations
    )


# ---------------------------------------------------------------------------
# Synthetic Negative-Control Self-Tests
# ---------------------------------------------------------------------------


def test_async_stream_hygiene_negative_controls() -> None:
    # 1. Missing device= on torch.cuda.Stream()
    bad_ctor = "import torch\ndef f():\n    s = torch.cuda.Stream()\n"
    good_ctor = "import torch\ndef f(dev):\n    s = torch.cuda.Stream(device=dev)\n"
    assert len(find_missing_device_stream_ctors_in_source(bad_ctor, "bad.py")) == 1
    assert find_missing_device_stream_ctors_in_source(good_ctor, "good.py") == []

    # 2. Unguarded with torch.cuda.stream(...) vs try/finally with wait_stream/wait_event
    bad_with = (
        "import torch\n"
        "def f(s, cur):\n"
        "    with torch.cuda.stream(s):\n"
        "        pass\n"
        "    cur.wait_stream(s)\n"
    )
    good_with = (
        "import torch\n"
        "def f(s, cur):\n"
        "    try:\n"
        "        with torch.cuda.stream(s):\n"
        "            pass\n"
        "    finally:\n"
        "        cur.wait_stream(s)\n"
    )
    assert len(find_unguarded_cuda_stream_blocks_in_source(bad_with, "bad.py")) == 1
    assert find_unguarded_cuda_stream_blocks_in_source(good_with, "good.py") == []

    # 3. Detached weight in save_for_backward or apply()
    bad_save = (
        "import torch\n"
        "class Op(torch.autograd.Function):\n"
        "    @staticmethod\n"
        "    def forward(ctx, x, w):\n"
        "        ctx.save_for_backward(x, w.detach())\n"
        "        return x\n"
    )
    bad_apply = (
        "import torch\n"
        "class Op(torch.autograd.Function):\n"
        "    @staticmethod\n"
        "    def forward(ctx, x, w):\n"
        "        ctx.save_for_backward(x, w)\n"
        "        return x\n"
        "def run(mod, x):\n"
        "    w = mod.weight\n"
        "    return Op.apply(x, w.detach())\n"
    )
    good_local_out_detach = (
        "import torch\n"
        "class Op(torch.autograd.Function):\n"
        "    @staticmethod\n"
        "    def forward(ctx, q, k, v):\n"
        "        out = q + k\n"
        "        ctx.save_for_backward(q, k, v, out.detach())\n"
        "        return out\n"
    )
    assert len(find_detached_weight_saved_for_backward_in_source(bad_save, "bad.py")) == 1
    assert len(find_detached_weight_saved_for_backward_in_source(bad_apply, "bad.py")) == 1
    assert find_detached_weight_saved_for_backward_in_source(good_local_out_detach, "good.py") == []

    # 4. Cross-node async stream handoff across two autograd.Function classes
    bad_handoff = (
        "import torch\n"
        "class Producer(torch.autograd.Function):\n"
        "    @staticmethod\n"
        "    def backward(ctx, g):\n"
        "        with torch.cuda.stream(ctx.s):\n"
        "            ctx.ev.record(ctx.s)\n"
        "        return g\n"
        "class Consumer(torch.autograd.Function):\n"
        "    @staticmethod\n"
        "    def backward(ctx, g):\n"
        "        torch.cuda.current_stream().wait_event(ctx.ev)\n"
        "        return g\n"
    )
    good_single_node = (
        "import torch\n"
        "class SingleNode(torch.autograd.Function):\n"
        "    @staticmethod\n"
        "    def backward(ctx, g):\n"
        "        cur = torch.cuda.current_stream(g.device)\n"
        "        try:\n"
        "            with torch.cuda.stream(ctx.s):\n"
        "                ctx.ev.record(ctx.s)\n"
        "        finally:\n"
        "            cur.wait_event(ctx.ev)\n"
        "        return g\n"
    )
    handoff_v = find_cross_node_autograd_stream_handoffs_in_source(bad_handoff, "bad.py")
    assert len(handoff_v) == 2
    assert find_cross_node_autograd_stream_handoffs_in_source(good_single_node, "good.py") == []
