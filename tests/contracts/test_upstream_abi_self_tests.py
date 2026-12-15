# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Fast (<0.2s) CPU self-tests proving Checks 1-4 catch all 6 synthetic ABI mutations
with zero false positives across Python/framework idioms.
"""

from __future__ import annotations

import ast
import sys
import types
from dataclasses import dataclass
from pathlib import Path

from _abi.ast_walkers import walk_module_abi_sites
from _abi.checks import (
    check1_unconditional_imports,
    check3a_call_sites,
    check3b_monkey_patches,
    check3c_upstream_attr_reads,
    check3d_annotated_param_attrs,
)
from _abi.context import AbiAuditContext, has_submodule, safe_hasattr
from _abi.signature_checks import audit_subclass_overrides_and_super_calls


def _make_synthetic_ctx(
    tmp_path: Path,
    monkeypatch,
    *,
    pkg_name: str = "_syn_upstream",
    code: str,
) -> tuple[AbiAuditContext, Path]:
    local_pkg = f"_syn_local_{abs(hash(str(tmp_path)))}"
    src_pkg = tmp_path / "src" / local_pkg
    src_pkg.mkdir(parents=True)
    (src_pkg / "__init__.py").write_text("", encoding="utf-8")
    target_file = src_pkg / "sample.py"
    target_file.write_text(code, encoding="utf-8")
    monkeypatch.delitem(sys.modules, local_pkg, raising=False)
    monkeypatch.delitem(sys.modules, f"{local_pkg}.sample", raising=False)

    # Synthetic upstream package + classes in sys.modules
    up_pkg = types.ModuleType(pkg_name)
    up_pkg.__path__ = []  # package marker

    class FakeLoader:
        def __init__(self, model, *, ignore_patterns=None):
            self.model = model
            self.ignore_patterns = ignore_patterns

    class FakeVision:
        def rot_pos_ids(self, height: int, width: int, merge: int):
            return (height, width, merge)

    class FakeRunner:
        def existing_hook(self):
            return None

    class FakeSampler:
        def existing_sample(self):
            return None

    @dataclass
    class FakeAttnMeta:
        num_tokens: int
        slot_mapping: object = None

    class FakeBaseBackend:
        @staticmethod
        def get_supported_kernel_block_sizes(kv_cache_spec):
            return [16]

        def forward(self, query, key, value, *, scale=1.0):
            return query

    class FakeMluModule(types.ModuleType):
        def __getattr__(self, name: str):
            if name == "context_only_type":
                raise RuntimeError("An MLIR function requires a Context")
            raise AttributeError(name)

    class FakeDynamicOpsNamespace:
        """Simulates dynamic op registry (e.g. torch._ops._Ops): NOT ModuleType."""

        def __getattr__(self, name: str):
            return lambda *a, **kw: None

    up_sampler = types.ModuleType(f"{pkg_name}.sampler")
    up_sampler.existing_sample = lambda: None

    up_sub = types.ModuleType(f"{pkg_name}.sub")
    up_sub.FakeLoader = FakeLoader
    up_sub.FakeVision = FakeVision
    up_sub.FakeRunner = FakeRunner
    up_sub.FakeAttnMeta = FakeAttnMeta
    up_sub.FakeBaseBackend = FakeBaseBackend
    up_sub.ops = FakeDynamicOpsNamespace()
    FakeLoader.__module__ = up_sub.__name__
    FakeVision.__module__ = up_sub.__name__
    FakeVision.rot_pos_ids.__module__ = up_sub.__name__
    FakeRunner.__module__ = up_sub.__name__
    FakeAttnMeta.__module__ = up_sub.__name__
    FakeBaseBackend.__module__ = up_sub.__name__

    up_mlir = FakeMluModule(f"{pkg_name}.mlir_leaf")

    up_pkg.sub = up_sub
    up_pkg.sampler = up_sampler
    up_pkg.mlir_leaf = up_mlir
    monkeypatch.setitem(sys.modules, pkg_name, up_pkg)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.sub", up_sub)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.sampler", up_sampler)
    monkeypatch.setitem(sys.modules, f"{pkg_name}.mlir_leaf", up_mlir)
    monkeypatch.syspath_prepend(str(tmp_path / "src"))

    ctx = AbiAuditContext(repo_root=tmp_path, scan_dirs=(src_pkg,))
    ctx.installed_roots = frozenset({pkg_name})
    return ctx, target_file


def test_self_check1_catches_broken_import_and_skips_guarded(tmp_path, monkeypatch) -> None:
    code = """
from typing import TYPE_CHECKING
if TYPE_CHECKING:
    from _syn_upstream.sub import OnlyForTypes

try:
    from _syn_upstream.sub import OptionalRemovedSymbol
except ImportError:
    OptionalRemovedSymbol = None

from _syn_upstream.sub import RemovedUpstreamSymbol
"""
    ctx, _ = _make_synthetic_ctx(tmp_path, monkeypatch, code=code)
    walked = {f: walk_module_abi_sites(f, ctx.ast_cache[f]) for f in ctx.py_files}
    broken = check1_unconditional_imports(ctx, walked)
    assert len(broken) == 1
    assert "RemovedUpstreamSymbol" in broken[0]


def test_self_check2_catches_lsp_override_break(tmp_path, monkeypatch) -> None:
    code = """
from _syn_upstream.sub import FakeBaseBackend

class GoodBackend(FakeBaseBackend):
    @staticmethod
    def get_supported_kernel_block_sizes(kv_cache_spec):
        return [128]

    def forward(self, query, key, value, *, scale=1.0, extra=None):
        return query

class BadBackend(FakeBaseBackend):
    @staticmethod
    def get_supported_kernel_block_sizes():
        return [128]

    def forward(self, query, key, value):
        return query
"""
    ctx, _ = _make_synthetic_ctx(tmp_path, monkeypatch, code=code)
    walked = {f: walk_module_abi_sites(f, ctx.ast_cache[f]) for f in ctx.py_files}
    super_calls = {f: w.super_calls for f, w in walked.items() if w.super_calls}
    violations, super_v = audit_subclass_overrides_and_super_calls(ctx, super_calls)
    assert not super_v
    bad_methods = {(v.class_name, v.method_name) for v in violations}
    assert bad_methods == {
        ("BadBackend", "get_supported_kernel_block_sizes"),
        ("BadBackend", "forward"),
    }


def test_self_check3a_catches_bad_kwarg_and_missing_self_mutation(tmp_path, monkeypatch) -> None:
    code = """
from _syn_upstream.sub import FakeLoader, FakeVision

def run(model):
    _ = FakeLoader(model, ignore_patterns=["*.bin"])
    _ = FakeLoader(model, skip_prefixes=["mtp."])
    FakeVision.rot_pos_ids(object(), 4, 4, 2)
    FakeVision.rot_pos_ids(4, 4, 2)
"""
    ctx, _ = _make_synthetic_ctx(tmp_path, monkeypatch, code=code)
    walked = {f: walk_module_abi_sites(f, ctx.ast_cache[f]) for f in ctx.py_files}
    violations = check3a_call_sites(ctx, walked)
    assert len(violations) == 2
    assert any("FakeLoader" in v and "skip_prefixes" in v for v in violations)
    assert any("rot_pos_ids" in v for v in violations)


def test_self_check3b_catches_missing_patch_targets_and_allows_polyfills(
    tmp_path, monkeypatch
) -> None:
    code = """
from _syn_upstream.sub import FakeRunner
from _syn_upstream import sampler as FakeSampler
import _syn_upstream.sub as sub_mod

def patch_valid():
    FakeRunner.existing_hook = lambda self: None
    FakeRunner._private_flag = True

    if not hasattr(FakeRunner, "poly_hook"):
        FakeRunner.poly_hook = lambda self: None

    if hasattr(FakeRunner, "opt_hook"):
        FakeRunner.opt_hook = lambda self: None

    if hasattr(sub_mod, "poly_fn"):
        return
    sub_mod.poly_fn = lambda: None

def patch_broken():
    FakeRunner.post_kv_cache_wake_up = lambda self: None
    FakeSampler._compute_processed_logprobs = lambda self: None
"""
    ctx, _ = _make_synthetic_ctx(tmp_path, monkeypatch, code=code)
    walked = {f: walk_module_abi_sites(f, ctx.ast_cache[f]) for f in ctx.py_files}
    violations = check3b_monkey_patches(ctx, walked)
    assert len(violations) == 2
    assert any("post_kv_cache_wake_up" in v for v in violations)
    assert any("_compute_processed_logprobs" in v for v in violations)


def test_self_check3d_catches_closed_schema_missing_attrs_and_respects_guards(
    tmp_path, monkeypatch
) -> None:
    code = """
from typing import Optional
from _syn_upstream.sub import FakeAttnMeta

def inspect_meta(meta: Optional[FakeAttnMeta], raw_meta: FakeAttnMeta):
    _ = meta.num_tokens
    if hasattr(meta, "_seq_lens_cpu"):
        _ = meta._seq_lens_cpu
    _ = meta._seq_lens_cpu if hasattr(meta, "_seq_lens_cpu") else None
    _ = raw_meta._seq_lens_cpu
    _ = meta.use_cascade
"""
    ctx, _ = _make_synthetic_ctx(tmp_path, monkeypatch, code=code)
    walked = {f: walk_module_abi_sites(f, ctx.ast_cache[f]) for f in ctx.py_files}
    violations = check3d_annotated_param_attrs(ctx, walked)
    assert len(violations) == 2
    assert any("_seq_lens_cpu" in v for v in violations)
    assert any("use_cascade" in v for v in violations)


def test_self_zero_fp_structural_rules(tmp_path, monkeypatch) -> None:
    code = """
from _syn_upstream import mlir_leaf
from _syn_upstream import sub

def use_idioms():
    # Dynamic non-ModuleType op registry (should produce 0 FPs)
    _ = sub.ops.custom_dynamic_op(1, 2, 3)
    # PEP-562 __getattr__ raising RuntimeError (should produce 0 FPs)
    _ = mlir_leaf.context_only_type
    # Positive hasattr early-return guard
    if not hasattr(sub, "optional_attr"):
        return None
    return sub.optional_attr
"""
    ctx, _ = _make_synthetic_ctx(tmp_path, monkeypatch, code=code)
    walked = {f: walk_module_abi_sites(f, ctx.ast_cache[f]) for f in ctx.py_files}
    assert check3a_call_sites(ctx, walked) == []
    assert check3c_upstream_attr_reads(ctx, walked) == []
    # Leaf module without __path__ must never crash has_submodule
    assert has_submodule(sys.modules["_syn_upstream.mlir_leaf"], "anything") is False
    assert safe_hasattr(sys.modules["_syn_upstream.mlir_leaf"], "context_only_type") is True
    assert safe_hasattr(sys.modules["_syn_upstream.mlir_leaf"], "truly_missing") is False
