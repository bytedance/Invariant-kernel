# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Session-scoped upstream ABI audit context and safe introspection helpers."""

from __future__ import annotations

import ast
import importlib
import importlib.util
import inspect
import sys
import types
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
for _entry in (str(REPO_ROOT), str(REPO_ROOT / "src")):
    if _entry not in sys.path:
        sys.path.insert(0, _entry)
DEFAULT_SCAN_DIRS: tuple[Path, ...] = (
    REPO_ROOT / "src" / "invariant_kernel",
    REPO_ROOT / "entry",
)
LOCAL_PACKAGE_ROOTS: frozenset[str] = frozenset({"invariant_kernel", "entry"})


def is_static_module(obj: Any) -> bool:
    """Return True only for genuine static Python module objects.

    Excludes dynamic runtime op-registry namespaces (e.g. ``_Ops`` /
    ``_OpNamespace``) whose attributes resolve dynamically at runtime.
    """
    return type(obj) is types.ModuleType


def safe_hasattr(obj: Any, attr: str) -> bool:
    """Check attribute existence without triggering context-dependent descriptors.

    Uses ``inspect.getattr_static`` first so MLIR/CUDA descriptors or
    properties do not execute side effects. Falls back to ``getattr`` only
    when static lookup misses (e.g. module-level PEP-562 ``__getattr__``),
    treating ``RuntimeError`` from context-dependent ``__getattr__`` hooks
    as present and ``AttributeError`` as absent.
    """
    try:
        inspect.getattr_static(obj, attr)
        return True
    except AttributeError:
        pass
    try:
        getattr(obj, attr)
        return True
    except AttributeError:
        return False
    except RuntimeError:
        return True


def has_submodule(mod: Any, name: str) -> bool:
    """Return True if ``mod.<name>`` is an importable submodule on a package."""
    if not is_static_module(mod) or not safe_hasattr(mod, "__path__"):
        return False
    mod_name = getattr(mod, "__name__", None)
    if not isinstance(mod_name, str) or not mod_name:
        return False
    try:
        return importlib.util.find_spec(f"{mod_name}.{name}") is not None
    except (ModuleNotFoundError, ValueError, AttributeError):
        return False


def _discover_installed_upstream_roots(
    asts: dict[Path, ast.Module],
) -> frozenset[str]:
    """Auto-discover all installed third-party top-level package roots imported in code."""
    candidate_roots: set[str] = set()
    stdlib = sys.stdlib_module_names
    for tree in asts.values():
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    if top and top not in LOCAL_PACKAGE_ROOTS and top not in stdlib:
                        candidate_roots.add(top)
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                top = node.module.split(".", 1)[0]
                if top and top not in LOCAL_PACKAGE_ROOTS and top not in stdlib:
                    candidate_roots.add(top)

    installed: set[str] = set()
    for root in sorted(candidate_roots):
        try:
            if importlib.util.find_spec(root) is not None:
                installed.add(root)
        except (ModuleNotFoundError, ValueError, AttributeError):
            continue
    return frozenset(installed)


@dataclass
class AbiAuditContext:
    """Shared session-scoped AST, module, and installed-root cache for Layer 1 checks."""

    repo_root: Path = REPO_ROOT
    scan_dirs: tuple[Path, ...] = DEFAULT_SCAN_DIRS
    py_files: tuple[Path, ...] = field(init=False)
    ast_cache: dict[Path, ast.Module] = field(default_factory=dict)
    module_cache: dict[str, Any] = field(default_factory=dict)
    installed_roots: frozenset[str] = field(init=False)
    _compat_initialized: bool = False

    def __post_init__(self) -> None:
        files: list[Path] = []
        for base in self.scan_dirs:
            if not base.is_dir():
                continue
            for py_file in sorted(base.rglob("*.py")):
                if "__pycache__" in py_file.parts:
                    continue
                files.append(py_file)
        self.py_files = tuple(files)
        for py_file in self.py_files:
            source = py_file.read_text(encoding="utf-8")
            self.ast_cache[py_file] = ast.parse(source, filename=str(py_file))
        self.installed_roots = _discover_installed_upstream_roots(self.ast_cache)

    def ensure_runtime_compat(self) -> None:
        """Install runtime compat bridges (e.g. veomni<->verl) once when both are installed."""
        if self._compat_initialized:
            return
        self._compat_initialized = True
        if "veomni" in self.installed_roots and "verl" in self.installed_roots:
            try:
                from invariant_kernel.integrations.veomni.compat import (
                    install_veomni_verl_compat,
                )

                install_veomni_verl_compat()
            except Exception:
                pass

    def import_module(self, mod_name: str) -> Any:
        """Import and cache ``mod_name``, returning the module or cached Exception."""
        self.ensure_runtime_compat()
        if mod_name not in self.module_cache:
            try:
                self.module_cache[mod_name] = importlib.import_module(mod_name)
            except Exception as exc:  # noqa: BLE001
                self.module_cache[mod_name] = exc
        return self.module_cache[mod_name]

    def is_upstream_root(self, root: str) -> bool:
        return root in self.installed_roots

    def is_upstream_object(self, obj: Any) -> bool:
        """Return True if ``obj`` is a static upstream module or upstream-defined class."""
        if is_static_module(obj):
            root = getattr(obj, "__name__", "").split(".", 1)[0]
            return root in self.installed_roots
        if isinstance(obj, type):
            root = getattr(obj, "__module__", "").split(".", 1)[0]
            return root in self.installed_roots
        return False

    def resolve_import_ref(
        self,
        mod_path: str,
        attr_chain: tuple[str, ...] = (),
        *,
        allow_submodule_import: bool = True,
    ) -> tuple[bool, Any]:
        """Resolve ``(mod_path, attr_chain)`` to a live object without false imports.

        Returns ``(found, obj)``. When ``found`` is False, ``obj`` is None or the
        ImportError/Exception encountered.
        """
        mod = self.import_module(mod_path)
        if isinstance(mod, Exception):
            return False, mod

        cur: Any = mod
        for idx, attr in enumerate(attr_chain):
            if safe_hasattr(cur, attr):
                try:
                    cur = getattr(cur, attr)
                except RuntimeError:
                    # Context-dependent descriptor (e.g. MLIR/CUDA context) exists.
                    return True, None
                except AttributeError:
                    return False, None
                continue
            if allow_submodule_import and has_submodule(cur, attr):
                sub_name = f"{cur.__name__}.{attr}"
                sub = self.import_module(sub_name)
                if isinstance(sub, Exception):
                    return False, sub
                cur = sub
                continue
            return False, None
        return True, cur


_DEFAULT_CONTEXT: AbiAuditContext | None = None


def get_default_context() -> AbiAuditContext:
    """Return a cached session-level ``AbiAuditContext`` for the repository."""
    global _DEFAULT_CONTEXT
    if _DEFAULT_CONTEXT is None:
        _DEFAULT_CONTEXT = AbiAuditContext()
    return _DEFAULT_CONTEXT
