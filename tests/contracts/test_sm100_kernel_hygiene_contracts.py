# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Zero-hardcode CPU contracts guarding SM100 CuTe/TVM-FFI kernel hygiene (Defense #1).

Runs strictly on CPU (<2s under ``pytest --contract``) and guards:
1. 2-CTA ``tile_n`` legality across all SM100 spec tables + static ``ValueError`` validators.
2. Pooled/cached scratch tensors are never non-leading-dim sliced into compiled kernels
   without ``.contiguous()``, flat ``.view(-1)``, or explicit stride arguments.
3. Zero-arg ``torch.cuda.current_stream()`` and hardcoded ``torch.device("cuda")`` are
   forbidden across ``src/invariant_kernel/kernels/``.
4. Multi-GPU ``torch.cuda.set_device`` / ``torch.cuda.device`` guards cover all
   ``get_max_active_clusters`` callers, ``prepare*`` helpers taking ``device``, and
   public TVM-FFI/AOT entry launchers (including cache-hit paths).
5. Every ``FixedRegionForwardSm100Base`` subclass leaves ``< 32 KiB`` unused SMEM below
   ``224 KiB`` and supports ``dual_correction=True, sm_stats_ping_pong=True,
   virtual_g_tmem_cols=0`` within 512 TMEM columns; Gemma 4 FA4 runtime enables those
   settings and guards aux-stream launches with capture check, ``record_stream``, and
   ``try/finally`` event join.
6. ``common/fa4/merge.py``, ``common/fa4/decode_sm100_base.py``, and
   ``gemma4/attention/fa4/decode_sm100.py`` widen row/region and
   ``row_base``/split global-tensor indexing to ``Int64``.
7. SM100 2-SM TPC cluster-pair packing & concurrent comm-stream hygiene: multi-CTA
   concurrent P2P/comm CuTe kernels launch with even ``cluster=(2, 1, 1)`` (never
   omitted or ``(1, 1, 1)``) and even CTA grids, ``deep_gemm.set_num_sms`` is strictly
   scoped in ``try/finally``, ``droute`` never overlaps ``epi -> dw2``, and ``C->M``
   GPU CTA-admission waits are statically bounded (with synthetic negative controls).
"""

from __future__ import annotations

import ast
import functools
import importlib
from pathlib import Path
from types import SimpleNamespace

import pytest

from _abi.ast_walkers import parse_ast as _parse_ast
from _shared.loaders import REPO_ROOT, read_text_cached as _read_text

KERNELS_ROOT = REPO_ROOT / "src" / "invariant_kernel" / "kernels"

_SCRATCH_CONTAINER_TOKENS = ("scratch", "workspace", "pool", "cache", "buf", "buffer")
_TVM_FFI_MARKERS = ("enable_tvm_ffi", "use_tvm_ffi_env_stream", "load_or_compile_cute_aot")
_TVM_FFI_SKIP_FILES = frozenset({"cute_aot_cache.py", "phase_host.py"})


@functools.lru_cache(maxsize=None)
def _iter_kernel_py() -> tuple[Path, ...]:
    return tuple(sorted(KERNELS_ROOT.rglob("*.py")))


def _rel(path: Path) -> str:
    return str(path.relative_to(REPO_ROOT))


# ============================================================================
# (a) 2-CTA tile_n Spec-Table Reflection & Negative ValueError Guard
# ============================================================================


def _assert_2cta_tile_n_legal(label: str, cluster_m: int, tile_m: int, tile_n: int) -> None:
    if cluster_m % 2 == 0 and tile_m in (128, 256):
        assert tile_n == 16 or (tile_n > 0 and tile_n % 32 == 0), (
            f"{label}: illegal 2-CTA tile_n={tile_n} for cluster_m={cluster_m}, tile_m={tile_m} "
            "(triggers CUTLASS TMA-B MLIR SIGABRT)"
        )


class TestTwoCtaTileNContract:
    def test_all_committed_2cta_spec_tables_have_legal_tile_n(self):
        from invariant_kernel.kernels.common.linear import sm100_core
        from invariant_kernel.kernels.qwen38 import linear_sm100 as q38_lin
        from invariant_kernel.kernels.qwen38 import o_projection_cute as q38_oproj
        from invariant_kernel.kernels.qwen38.gr import virtual as q38_gr_virt

        checked = 0
        for name, spec in sm100_core._LEAN_SPECS.items():
            _assert_2cta_tile_n_legal(
                f"sm100_core._LEAN_SPECS[{name}]",
                spec.cluster_shape_mn[0],
                spec.mma_tiler_mnk[0],
                spec.mma_tiler_mnk[1],
            )
            checked += 1
        for name, spec in sm100_core._QUACK_SPECS.items():
            _assert_2cta_tile_n_legal(
                f"sm100_core._QUACK_SPECS[{name}]",
                spec.cluster_m,
                spec.tile_m,
                spec.tile_n,
            )
            checked += 1
        for table_name, table in (
            ("_QWEN38_CUSTOM_LEAN_SPECS", q38_lin._QWEN38_CUSTOM_LEAN_SPECS),
            ("_QWEN38_N1_LEAN_SPECS", q38_lin._QWEN38_N1_LEAN_SPECS),
        ):
            for name, spec in table.items():
                _assert_2cta_tile_n_legal(
                    f"qwen38.linear_sm100.{table_name}[{name}]",
                    spec.cluster_shape_mn[0],
                    spec.mma_tiler_mnk[0],
                    spec.mma_tiler_mnk[1],
                )
                checked += 1
        for name, spec in q38_lin._QWEN38_CUSTOM_QUACK_SPECS.items():
            _assert_2cta_tile_n_legal(
                f"qwen38.linear_sm100._QWEN38_CUSTOM_QUACK_SPECS[{name}]",
                spec.cluster_m,
                spec.tile_m,
                spec.tile_n,
            )
            checked += 1
        for spec in q38_oproj._PRODUCTION_SPECS:
            tile_m, tile_n, raster_tag = spec[0], spec[1], spec[2]
            if raster_tag != "decode_pdl":
                _assert_2cta_tile_n_legal(
                    f"qwen38.o_projection_cute._PRODUCTION_SPECS[{spec}]",
                    2,
                    tile_m,
                    tile_n,
                )
                checked += 1
        for n in (4, 320, 336):
            for m in (1, 128, 384, 512, 768, 1024, 2048, 4096, 6144, 16384, 32768):
                cfg = q38_gr_virt._selected_virtual_config(m, n)
                if cfg is not None:
                    _assert_2cta_tile_n_legal(
                        f"qwen38.gr.virtual._selected_virtual_config(m={m}, n={n})",
                        cfg["cluster_m"],
                        cfg["tile_m"],
                        cfg["tile_n"],
                    )
                    checked += 1
        assert checked > 20

    @pytest.mark.parametrize("bad_tile_n", (48, 80, 112, 176))
    def test_2cta_validators_reject_illegal_tile_n_with_value_error(self, bad_tile_n: int):
        from invariant_kernel.kernels.common.linear import sm100_core
        from invariant_kernel.kernels.qwen38.gr.virtual import virtual_gemm
        from invariant_kernel.kernels.qwen38.gr.virtual.explicit_pdl import _build_lean_s10_class
        from invariant_kernel.kernels.qwen38.gr.virtual.sm100 import VirtualGemmSm100

        with pytest.raises(ValueError, match="2-CTA"):
            sm100_core._LeanSpec((128, bad_tile_n, 64), (2, 1))
        with pytest.raises(ValueError, match="2-CTA"):
            sm100_core._QuackSpec(128, bad_tile_n, 2, 1)
        with pytest.raises(ValueError, match="2-CTA"):
            virtual_gemm(None, None, None, tile_m=128, tile_n=bad_tile_n, cluster_m=2)
        with pytest.raises(ValueError, match="2-CTA"):
            VirtualGemmSm100(tile_m=128, tile_n=bad_tile_n, cluster_m=2)

        lean_cls = sm100_core._build_lean_kernel_class()
        raw_spec = SimpleNamespace(
            mma_tiler_mnk=(128, bad_tile_n, 64),
            cluster_shape_mn=(2, 1),
            swap_ab=False,
            ab_stage=None,
            early_pdl_tail=1,
            occupancy=1,
            num_warps=4,
            use_pdl=True,
            evict_a=None,
            evict_b=None,
        )
        with pytest.raises(ValueError, match="2-CTA"):
            lean_cls(raw_spec)

        splitk_cls = _build_lean_s10_class()
        with pytest.raises(ValueError, match="2-CTA"):
            splitk_cls(128, bad_tile_n, 64, None, 2, cluster_m=2, cluster_n=1)

    @pytest.mark.parametrize("good_tile_n", (16, 32, 64, 96, 128, 160, 192))
    def test_2cta_validators_accept_legal_tile_n(self, good_tile_n: int):
        from invariant_kernel.kernels.common.linear import sm100_core

        assert sm100_core._LeanSpec((128, good_tile_n, 64), (2, 1)).mma_tiler_mnk[1] == good_tile_n
        assert sm100_core._QuackSpec(128, good_tile_n, 2, 1).tile_n == good_tile_n


# ============================================================================
# (b) Pooled Scratch Non-Leading-Dim Slice AST Guard
# ============================================================================


def _is_scratch_lookup(expr: ast.AST) -> bool:
    """True when ``expr`` fetches a tensor from a pooled scratch/workspace/cache container."""
    if isinstance(expr, ast.Call):
        fn_name = ""
        if isinstance(expr.func, ast.Name):
            fn_name = expr.func.id.lower()
        elif isinstance(expr.func, ast.Attribute):
            fn_name = expr.func.attr.lower()
        if any(tok in fn_name for tok in ("scratch", "workspace", "pool")) and (
            fn_name.startswith("_get_") or fn_name.startswith("get_")
        ):
            return True
        if isinstance(expr.func, ast.Attribute) and expr.func.attr == "get":
            target = ast.unparse(expr.func.value).lower()
            if any(tok in target for tok in _SCRATCH_CONTAINER_TOKENS):
                return True
    if isinstance(expr, ast.Subscript) and isinstance(expr.value, ast.Name):
        name = expr.value.id
        if name.isupper() and any(tok in name.lower() for tok in _SCRATCH_CONTAINER_TOKENS):
            return True
    return False


def _has_non_leading_slice(sub: ast.Subscript) -> bool:
    if not isinstance(sub.slice, ast.Tuple) or len(sub.slice.elts) < 2:
        return False
    # Leading dim must be a full slice `:` (so slicing dim >= 1 makes the tensor non-contiguous
    # across dim 0 when dim 0 > 1).
    first = sub.slice.elts[0]
    if not (isinstance(first, ast.Slice) and first.lower is None and first.upper is None and first.step is None):
        return False
    return any(
        isinstance(e, ast.Slice) and (e.lower is not None or e.upper is not None)
        for e in sub.slice.elts[1:]
    )


def _find_unsafe_pooled_scratch_slices(tree: ast.AST, source_label: str) -> list[str]:
    """Flag non-leading-dim slices of pooled scratch tensors lacking contiguous/stride handling."""
    violations: list[str] = []
    for fn in ast.walk(tree):
        if not isinstance(fn, (ast.FunctionDef, ast.AsyncFunctionDef)):
            continue
        scratch_vars: set[str] = set()
        for node in ast.walk(fn):
            if isinstance(node, ast.Assign) and _is_scratch_lookup(node.value):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        scratch_vars.add(tgt.id)
                    elif isinstance(tgt, ast.Tuple):
                        for elt in tgt.elts:
                            if isinstance(elt, ast.Name):
                                scratch_vars.add(elt.id)
            elif isinstance(node, ast.AnnAssign) and node.value is not None and _is_scratch_lookup(node.value):
                if isinstance(node.target, ast.Name):
                    scratch_vars.add(node.target.id)
        if not scratch_vars:
            continue
        # Only serialize AST for functions that actually reference pooled scratch tensors.
        fn_src = ast.unparse(fn)
        if any(tok in fn_src for tok in ("stride_leaf", "STRIDE_", ".stride(")):
            continue

        # Map parent pointers to check if `.contiguous()` is chained directly on the subscript.
        parents: dict[ast.AST, ast.AST] = {}
        for parent in ast.walk(fn):
            for child in ast.iter_child_nodes(parent):
                parents[child] = parent

        for node in ast.walk(fn):
            if not (isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name)):
                continue
            if node.value.id not in scratch_vars:
                continue
            if not _has_non_leading_slice(node):
                continue
            parent = parents.get(node)
            if isinstance(parent, ast.Attribute) and parent.attr == "contiguous":
                continue
            violations.append(
                f"{source_label}:{node.lineno} in {fn.name}: non-leading-dim slice "
                f"`{ast.unparse(node)}` on pooled scratch `{node.value.id}` without "
                "`.contiguous()`, flat `.view(-1)` carve, or explicit stride handling"
            )
    return violations


class TestPooledScratchSliceContract:
    def test_no_unsafe_non_leading_dim_pooled_scratch_slices_in_kernels(self):
        violations: list[str] = []
        for path in _iter_kernel_py():
            violations.extend(_find_unsafe_pooled_scratch_slices(_parse_ast(path), _rel(path)))
        assert not violations, "Unsafe pooled scratch non-leading-dim slices:\n" + "\n".join(violations)

    def test_pooled_scratch_slice_detector_negative_control(self):
        bad_code = """
def bad_launcher(x, w, m, n, dev):
    ws = _get_lean_s10_workspace(m, n, dev)
    runner(x, w, ws[:, :m, :])
"""
        hits = _find_unsafe_pooled_scratch_slices(ast.parse(bad_code), "<synthetic>")
        assert len(hits) == 1 and "ws[:, :m, :]" in hits[0]

        safe_code = """
def safe_launcher(x, w, m, n, dev):
    ws = _get_lean_s10_workspace(m, n, dev)
    runner(x, w, ws.view(-1)[: 10 * m * n].view(10, m, n))
"""
        assert not _find_unsafe_pooled_scratch_slices(ast.parse(safe_code), "<synthetic>")


# ============================================================================
# (c) Zero-Arg current_stream() & Hardcoded torch.device("cuda") Guard
# ============================================================================


def _find_bare_current_stream(tree: ast.AST, source_label: str) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "current_stream"
            and not node.args
            and not node.keywords
        ):
            hits.append(f"{source_label}:{node.lineno}: bare `{ast.unparse(node)}` (must pass explicit device)")
    return hits


def _find_hardcoded_cuda_device(tree: ast.AST, source_label: str) -> list[str]:
    hits: list[str] = []
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "device"
            and len(node.args) == 1
            and not node.keywords
            and isinstance(node.args[0], ast.Constant)
            and node.args[0].value == "cuda"
        ):
            hits.append(
                f"{source_label}:{node.lineno}: hardcoded `torch.device(\"cuda\")` "
                "(must pass explicit device or `torch.cuda.current_device()`)"
            )
    return hits


class TestMultiGpuStreamAndDeviceLiteralContract:
    def test_no_zero_arg_current_stream_in_kernels(self):
        violations: list[str] = []
        for path in _iter_kernel_py():
            violations.extend(_find_bare_current_stream(_parse_ast(path), _rel(path)))
        assert not violations, "Zero-arg current_stream() calls in kernels/:\n" + "\n".join(violations)

    def test_no_hardcoded_torch_device_cuda_in_kernels(self):
        violations: list[str] = []
        for path in _iter_kernel_py():
            violations.extend(_find_hardcoded_cuda_device(_parse_ast(path), _rel(path)))
        assert not violations, 'Hardcoded torch.device("cuda") calls in kernels/:\n' + "\n".join(violations)

    def test_stream_and_device_detectors_negative_control(self):
        bad_stream = ast.parse("def f():\n    return torch.cuda.current_stream().cuda_stream\n")
        assert len(_find_bare_current_stream(bad_stream, "<synthetic>")) == 1
        good_stream = ast.parse("def f(q):\n    return torch.cuda.current_stream(q.device).cuda_stream\n")
        assert not _find_bare_current_stream(good_stream, "<synthetic>")

        bad_dev = ast.parse('def f():\n    return torch.device("cuda")\n')
        assert len(_find_hardcoded_cuda_device(bad_dev, "<synthetic>")) == 1
        good_dev = ast.parse('def f():\n    return torch.device("cuda", torch.cuda.current_device())\n')
        assert not _find_hardcoded_cuda_device(good_dev, "<synthetic>")


# ============================================================================
# (d) Multi-GPU set_device / torch.cuda.device Guards
# ============================================================================


def _has_device_guard(node: ast.AST) -> bool:
    return any(
        isinstance(c, ast.Call)
        and isinstance(c.func, ast.Attribute)
        and c.func.attr in ("set_device", "device")
        for c in ast.walk(node)
    )


def _has_top_level_device_guard(fn: ast.FunctionDef) -> bool:
    """True if ``fn`` executes ``set_device`` or ``with torch.cuda.device`` outside cache-miss branches."""
    for stmt in fn.body:
        stack: list[ast.AST] = [stmt]
        while stack:
            node = stack.pop()
            if isinstance(node, ast.If):
                test_src = ast.unparse(node.test)
                if " is None" in test_src or " not in " in test_src:
                    stack.extend(node.orelse)
                    continue
            if (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr in ("set_device", "device")
            ):
                return True
            for child in ast.iter_child_nodes(node):
                if not isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    stack.append(child)
    return False


def _direct_callees(fn: ast.FunctionDef) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(fn):
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                out.add(node.func.id)
            elif isinstance(node.func, ast.Attribute):
                out.add(node.func.attr)
    return out


def _is_tvm_compile_fn(fn: ast.FunctionDef) -> bool:
    src = ast.unparse(fn)
    return any(tok in src for tok in (*_TVM_FFI_MARKERS, "cute.compile"))


def _find_unguarded_tvm_public_launchers(tree: ast.Module, source_label: str) -> list[str]:
    funcs: dict[str, ast.FunctionDef] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            funcs[node.name] = node
        elif isinstance(node, ast.ClassDef):
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    funcs[f"{node.name}.{item.name}"] = item
                    funcs.setdefault(item.name, item)

    compile_fns = {name for name, f in funcs.items() if _is_tvm_compile_fn(f)}

    def _reaches_compile_without_guard(name: str, seen: set[str]) -> bool:
        if name in seen:
            return False
        seen.add(name)
        fn = funcs.get(name)
        if fn is None:
            return False
        decs = [ast.unparse(d) for d in fn.decorator_list]
        if any(any(k in d for k in ("cute.jit", "cute.kernel", "triton.jit")) for d in decs):
            return False
        if _has_top_level_device_guard(fn):
            return False
        if name in compile_fns:
            return True
        for callee in _direct_callees(fn):
            if callee in funcs and _reaches_compile_without_guard(callee, seen):
                return True
        return False

    violations: list[str] = []
    for node in tree.body:
        if isinstance(node, ast.FunctionDef) and not node.name.startswith("_"):
            if _reaches_compile_without_guard(node.name, set()):
                violations.append(
                    f"{source_label}:{node.lineno} {node.name}: reaches TVM-FFI/AOT compile or launch "
                    "without a top-level (cache-hit-safe) torch.cuda.set_device / torch.cuda.device guard"
                )
    return violations


class TestSetDeviceGuardsContract:
    def test_get_max_active_clusters_callers_guard_device(self):
        violations: list[str] = []
        for path in _iter_kernel_py():
            tree = _parse_ast(path)
            for node in ast.walk(tree):
                if not isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    continue
                cluster_calls = [
                    c
                    for c in ast.walk(node)
                    if isinstance(c, ast.Call)
                    and (
                        (isinstance(c.func, ast.Name) and c.func.id == "get_max_active_clusters")
                        or (isinstance(c.func, ast.Attribute) and c.func.attr == "get_max_active_clusters")
                    )
                ]
                if not cluster_calls:
                    continue
                if not _has_device_guard(node):
                    violations.append(
                        f"{_rel(path)}:{node.lineno} {node.name}: calls get_max_active_clusters without device guard"
                    )
        assert not violations, "Unguarded get_max_active_clusters callers:\n" + "\n".join(violations)

    def test_prepare_helpers_taking_device_call_set_device(self):
        checked = 0
        violations: list[str] = []
        for path in _iter_kernel_py():
            tree = _parse_ast(path)
            for node in ast.walk(tree):
                if not isinstance(node, ast.FunctionDef) or "prepare" not in node.name.lower():
                    continue
                param_names = [a.arg for a in node.args.args + node.args.kwonlyargs]
                if "device" not in param_names:
                    continue
                checked += 1
                if not _has_device_guard(node):
                    violations.append(
                        f"{_rel(path)}:{node.lineno} {node.name}: accepts `device` without set_device/cuda.device"
                    )
        assert checked >= 3
        assert not violations, "prepare* helpers ignoring device:\n" + "\n".join(violations)

    def test_tvm_ffi_public_launchers_have_cache_hit_safe_set_device_guard(self):
        violations: list[str] = []
        for path in _iter_kernel_py():
            if path.name.startswith("_") or path.name in _TVM_FFI_SKIP_FILES:
                continue
            src = _read_text(path)
            if not any(m in src for m in _TVM_FFI_MARKERS):
                continue
            violations.extend(_find_unguarded_tvm_public_launchers(_parse_ast(path), _rel(path)))
        assert not violations, "TVM-FFI/AOT public launchers missing cache-hit-safe set_device:\n" + "\n".join(
            violations
        )

    def test_cache_miss_only_set_device_negative_control(self):
        bad_code = """
def _compile_kernel():
    return load_or_compile_cute_aot(enable_tvm_ffi=True)

def launch(x):
    fn = _CACHE.get("k")
    if fn is None:
        torch.cuda.set_device(x.device)
        fn = _compile_kernel()
        _CACHE["k"] = fn
    fn(x)
"""
        hits = _find_unguarded_tvm_public_launchers(ast.parse(bad_code), "<synthetic>")
        assert len(hits) == 1 and "launch" in hits[0]

        good_code = """
def _compile_kernel():
    return load_or_compile_cute_aot(enable_tvm_ffi=True)

def launch(x):
    torch.cuda.set_device(x.device)
    fn = _CACHE.get("k")
    if fn is None:
        fn = _compile_kernel()
        _CACHE["k"] = fn
    fn(x)
"""
        assert not _find_unguarded_tvm_public_launchers(ast.parse(good_code), "<synthetic>")


# ============================================================================
# (e) FixedRegionForwardSm100Base Subclass SMEM Waste & dual_correction Check
# ============================================================================


class TestFa4ProducerSmemAndDualCorrectionContract:
    def test_all_fa4_producer_subclasses_smem_waste_and_dual_correction(self):
        import cutlass
        from invariant_kernel.kernels.common.fa4.producer import FixedRegionForwardSm100Base

        producer_files = sorted(KERNELS_ROOT.glob("**/fa4/producer.py"))
        subclasses: list[tuple[str, type[FixedRegionForwardSm100Base]]] = []
        for path in producer_files:
            if path.parent.parent.name == "common":
                continue
            rel_mod = ".".join(path.relative_to(REPO_ROOT / "src").with_suffix("").parts)
            mod = importlib.import_module(rel_mod)
            for attr_name in dir(mod):
                obj = getattr(mod, attr_name)
                if (
                    isinstance(obj, type)
                    and issubclass(obj, FixedRegionForwardSm100Base)
                    and obj is not FixedRegionForwardSm100Base
                ):
                    subclasses.append((f"{rel_mod}.{attr_name}", obj))

        assert len(subclasses) >= 2, f"Expected >=2 FA4 producer subclasses, found {subclasses}"

        # Probe representative model geometry for each discovered subclass.
        geometry_candidates = (
            (256, 256, 64),  # D=256, KV64 (e.g., Qwen3.5)
            (512, 256, 32),  # QK512/PV256, KV32 (e.g., Gemma 4)
        )
        for fqname, cls in subclasses:
            matched_geom = None
            for hd, hdv, n_blk in geometry_candidates:
                try:
                    probe = cls(
                        hd,
                        hdv,
                        qhead_per_kvhead=8,
                        is_causal=True,
                        is_split_kv=True,
                        pack_gqa=True,
                        m_block_size=128,
                        n_block_size=n_blk,
                        q_stage=1,
                        is_persistent=False,
                        paged_kv_non_tma=False,
                        is_varlen_q=False,
                        use_2cta_instrs=True,
                        region_size=512,
                        clip_causal=True,
                        stream_store=True,
                        s_double_buffer=True,
                        qk_n_factor=2,
                        separate_kv_smem=True,
                        virtual_g_tmem_cols=0,
                        virtual_g_smem_cols=0,
                        virtual_softmax_regs=120,
                        virtual_correction_regs=184,
                        virtual_other_regs=24,
                        dual_correction=True,
                        sm_stats_ping_pong=True,
                    )
                    matched_geom = (hd, hdv, n_blk)
                    break
                except AssertionError:
                    continue
            assert matched_geom is not None, f"Could not match geometry for {fqname}"
            hd, hdv, n_blk = matched_geom
            for qkn in (1, 2):
                p = cls(
                    hd,
                    hdv,
                    qhead_per_kvhead=8,
                    is_causal=True,
                    is_split_kv=True,
                    pack_gqa=True,
                    m_block_size=128,
                    n_block_size=n_blk,
                    q_stage=1,
                    is_persistent=False,
                    paged_kv_non_tma=False,
                    is_varlen_q=False,
                    use_2cta_instrs=True,
                    region_size=512,
                    clip_causal=True,
                    stream_store=True,
                    s_double_buffer=True,
                    qk_n_factor=qkn,
                    separate_kv_smem=True,
                    virtual_g_tmem_cols=0,
                    virtual_g_smem_cols=0,
                    virtual_softmax_regs=120,
                    virtual_correction_regs=184,
                    virtual_other_regs=24,
                    dual_correction=True,
                    sm_stats_ping_pong=True,
                )
                p.q_dtype = p.k_dtype = p.v_dtype = p.o_dtype = cutlass.BFloat16
                p._setup_attributes()
                elem_bytes = 2
                smem_q_o = p.m_block_size * p.head_dim_padded * elem_bytes * p.q_stage
                smem_k_cta = (p.n_block_size * p.qk_n_factor // p.cta_group_size) * p.head_dim_padded * elem_bytes
                smem_v_cta = (p.n_block_size // p.cta_group_size) * p.head_dim_v_padded * elem_bytes
                used_smem = smem_q_o + p.k_stage * smem_k_cta + p.v_stage * smem_v_cta
                waste = 224 * 1024 - used_smem
                assert used_smem <= 224 * 1024, f"{fqname} qkn={qkn} exceeds 224 KiB SMEM ({used_smem})"
                assert waste < 32 * 1024, (
                    f"{fqname} qkn={qkn} wastes {waste // 1024} KiB SMEM "
                    f"(k_stage={p.k_stage}, v_stage={p.v_stage}); must leave < 32 KiB unused"
                )
                assert p.tmem_alloc_cols <= 512, f"{fqname} qkn={qkn} tmem_alloc_cols={p.tmem_alloc_cols} > 512"
                assert p.dual_correction is True
                assert p.sm_stats_ping_pong is True

    def test_gemma4_fa4_runtime_enables_dual_correction_and_stream_safety(self):
        rt_path = KERNELS_ROOT / "gemma4" / "attention" / "fa4" / "runtime.py"
        src = _read_text(rt_path)
        tree = _parse_ast(rt_path)

        # Verify FixedRegionForwardSm100 instantiations wire dual_correction + sm_stats_ping_pong.
        producer_calls = [
            c
            for c in ast.walk(tree)
            if isinstance(c, ast.Call)
            and isinstance(c.func, ast.Name)
            and c.func.id == "FixedRegionForwardSm100"
        ]
        assert len(producer_calls) >= 2
        for call in producer_calls:
            kw = {k.arg for k in call.keywords if k.arg is not None}
            assert "dual_correction" in kw, f"runtime.py:{call.lineno} missing dual_correction kwarg"
            assert "sm_stats_ping_pong" in kw, f"runtime.py:{call.lineno} missing sm_stats_ping_pong kwarg"
            assert "is_persistent" in kw, f"runtime.py:{call.lineno} missing is_persistent kwarg"

        # Verify every `with torch.cuda.stream(...)` in runtime.py is inside a `try/finally`
        # that records the join event and waits on cur_stream, preceded by `record_stream` and
        # an `is_current_stream_capturing` guard.
        stream_with_count = 0
        for fn in ast.walk(tree):
            if not isinstance(fn, ast.FunctionDef):
                continue
            fn_src = ast.unparse(fn)
            if "torch.cuda.stream(" not in fn_src:
                continue
            assert "is_current_stream_capturing" in fn_src, (
                f"gemma4/attention/fa4/runtime.py:{fn.lineno} {fn.name} missing capture guard"
            )
            assert "record_stream" in fn_src, (
                f"gemma4/attention/fa4/runtime.py:{fn.lineno} {fn.name} missing record_stream"
            )
            for node in ast.walk(fn):
                if isinstance(node, ast.Try):
                    body_src = "\n".join(ast.unparse(s) for s in node.body)
                    final_src = "\n".join(ast.unparse(s) for s in node.finalbody)
                    if "torch.cuda.stream(" in body_src:
                        stream_with_count += 1
                        assert "wait_event" in final_src and "record(" in final_src, (
                            f"gemma4/attention/fa4/runtime.py:{node.lineno} try/finally missing join_event sync"
                        )
        assert stream_with_count == 2, f"Expected 2 try/finally-guarded aux stream blocks, found {stream_with_count}"
        assert "is_persistent=False" in src or "is_persistent = False" in src or "is_persistent=" in src


# ============================================================================
# (f) common/fa4/merge.py & decode_sm100.py Int64 Row Addressing Contract
# ============================================================================


class TestFa4MergeAndDecodeInt64Contract:
    def test_common_fa4_merge_casts_row_and_region_to_int64(self):
        merge_path = KERNELS_ROOT / "common" / "fa4" / "merge.py"
        tree = _parse_ast(merge_path)
        kernels = [
            n
            for n in tree.body
            if isinstance(n, ast.FunctionDef)
            and any("cute.kernel" in ast.unparse(d) for d in n.decorator_list)
        ]
        assert len(kernels) >= 3
        for fn in kernels:
            assigns = {
                t.id: ast.unparse(stmt.value)
                for stmt in ast.walk(fn)
                if isinstance(stmt, ast.Assign)
                for t in stmt.targets
                if isinstance(t, ast.Name)
            }
            assert "row" in assigns and "Int64(" in assigns["row"], (
                f"common/fa4/merge.py:{fn.lineno} {fn.name}: `row` must be cast to Int64, got {assigns.get('row')!r}"
            )
            assert "region" in assigns and "Int64(" in assigns["region"], (
                f"common/fa4/merge.py:{fn.lineno} {fn.name}: `region` must be cast to Int64, "
                f"got {assigns.get('region')!r}"
            )

    @pytest.mark.parametrize(
        ("rel_path", "min_subscripts"),
        (
            ("common/fa4/decode_sm100_base.py", 4),
            ("gemma4/attention/fa4/decode_sm100.py", 3),
        ),
    )
    def test_decode_sm100_widens_row_base_and_partial_indices_to_int64(
        self, rel_path: str, min_subscripts: int
    ):
        path = KERNELS_ROOT / rel_path
        tree = _parse_ast(path)
        row_base_assigns = [
            (stmt.lineno, ast.unparse(stmt.value))
            for stmt in ast.walk(tree)
            if isinstance(stmt, ast.Assign)
            for t in stmt.targets
            if isinstance(t, ast.Name) and t.id == "row_base"
        ]
        assert row_base_assigns, f"{rel_path}: expected row_base assignments"
        for lineno, rhs in row_base_assigns:
            assert "Int64(" in rhs, f"{rel_path}:{lineno}: row_base must use Int64, got `{rhs}`"

        # Every mP0[...] / mL0[...] subscript referencing row_base must use Int64 for the split/col dims too.
        checked_subscripts = 0
        for node in ast.walk(tree):
            if (
                isinstance(node, ast.Subscript)
                and isinstance(node.value, ast.Name)
                and node.value.id in ("mP0", "mL0")
                and isinstance(node.slice, ast.Tuple)
            ):
                slice_src = ast.unparse(node.slice)
                if "row_base" in slice_src:
                    checked_subscripts += 1
                    assert "Int64" in slice_src or "sp64" in slice_src, (
                        f"{rel_path}:{node.lineno}: `{ast.unparse(node)}` must widen offsets to Int64"
                    )
        assert checked_subscripts >= min_subscripts, (
            f"{rel_path}: expected >={min_subscripts} Int64 mP0/mL0 subscripts, got {checked_subscripts}"
        )


def test_inline_ptx_memory_loads_and_shfl_require_has_side_effects_true() -> None:
    """Reject llvm.inline_asm(..., has_side_effects=False) on ld.global/ld.shared/shfl.sync ops.

    LLVM treats `has_side_effects=False` on integer-address inline_asm as `readnone`, allowing
    loads/shuffles to be hoisted across `griddepcontrol_wait()`, `st.shared`, or barriers.
    """
    sensitive_tokens = ("ld.global", "ld.shared", "shfl.sync")
    violations: list[str] = []
    for path in sorted(KERNELS_ROOT.rglob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.Call):
                continue
            func = node.func
            if not (isinstance(func, ast.Attribute) and func.attr == "inline_asm"):
                continue
            side_fx = next((kw.value for kw in node.keywords if kw.arg == "has_side_effects"), None)
            if not (isinstance(side_fx, ast.Constant) and side_fx.value is False):
                continue
            asm_arg = node.args[2] if len(node.args) >= 3 else None
            if isinstance(asm_arg, ast.Constant) and isinstance(asm_arg.value, str):
                asm_str = asm_arg.value
                hit = [tok for tok in sensitive_tokens if tok in asm_str]
                if hit:
                    rel = path.relative_to(REPO_ROOT).as_posix()
                    violations.append(f"{rel}:{node.lineno}: has_side_effects=False on {hit}")
    assert not violations, (
        "Inline-PTX memory loads / warp shuffles must set has_side_effects=True:\n"
        + "\n".join(violations)
    )


def test_cute_aot_source_files_include_imported_ptx_helpers() -> None:
    """Every FP8 load_or_compile_cute_aot caller importing cute_ptx_{math,mem} lists them in source_files."""
    violations: list[str] = []
    for path in _iter_kernel_py():
        if path.name in _TVM_FFI_SKIP_FILES or "fp8" not in _rel(path):
            continue
        src = _read_text(path)
        if "load_or_compile_cute_aot" not in src:
            continue
        tree = _parse_ast(path)
        imported_ptx: set[str] = set()
        for node in ast.walk(tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                for ptx_name in ("cute_ptx_math", "cute_ptx_mem"):
                    if ptx_name in node.module or any(
                        alias.name == ptx_name for alias in node.names
                    ):
                        imported_ptx.add(f"{ptx_name}.py")
        if not imported_ptx:
            continue
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Name)
                and node.func.id == "load_or_compile_cute_aot"
            ):
                continue
            sf_kw = next((kw.value for kw in node.keywords if kw.arg == "source_files"), None)
            if sf_kw is None:
                continue
            sf_text = ast.unparse(sf_kw)
            # Allow local helper variables/functions (e.g. `_cute_source_files()`) resolved within src.
            if any(ptx_file not in sf_text and ptx_file not in src for ptx_file in imported_ptx):
                missing = sorted(
                    p for p in imported_ptx if p not in sf_text and p not in src
                )
                violations.append(f"{_rel(path)}:{node.lineno}: missing {missing} in source_files")
                continue
            if (
                isinstance(sf_kw, (ast.Tuple, ast.List))
                and not any(isinstance(elt, ast.Starred) for elt in sf_kw.elts)
            ):
                missing_inline = sorted(p for p in imported_ptx if p not in sf_text)
                if missing_inline:
                    violations.append(
                        f"{_rel(path)}:{node.lineno}: missing {missing_inline} in source_files={sf_text}"
                    )
    assert not violations, (
        "CuTe AOT cache keys must hash imported cute_ptx_{math,mem}.py helpers:\n"
        + "\n".join(violations)
    )


def test_pipeline_async_umma_requires_syncwarp_before_commit_when_elect_one() -> None:
    """Reject PipelineAsyncUmma.create(..., elect_one_commit=True, syncwarp_before_commit=False)."""
    violations: list[str] = []
    for path in _iter_kernel_py():
        src = _read_text(path)
        if "PipelineAsyncUmma" not in src:
            continue
        lines = src.splitlines()
        tree = _parse_ast(path)
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and isinstance(node.func.value, ast.Name)
                and node.func.value.id == "PipelineAsyncUmma"
                and node.func.attr == "create"
            ):
                continue
            kw = {k.arg: k.value for k in node.keywords if k.arg is not None}
            eoc = kw.get("elect_one_commit")
            sbc = kw.get("syncwarp_before_commit")
            if (
                isinstance(eoc, ast.Constant)
                and eoc.value is True
                and isinstance(sbc, ast.Constant)
                and sbc.value is False
            ):
                end_ln = getattr(node, "end_lineno", node.lineno)
                snippet = "\n".join(lines[max(0, node.lineno - 1) : end_ln])
                if "# single-lane-producer-ok" not in snippet:
                    violations.append(
                        f"{_rel(path)}:{node.lineno}: PipelineAsyncUmma.create(..., elect_one_commit=True, syncwarp_before_commit=False) requires # single-lane-producer-ok"
                    )
    assert not violations, "\n".join(violations)


def test_persistent_generic_to_tma_requires_async_global_proxy_fence() -> None:
    """Flag CuTe modules combining atom.global.release.gpu + tma_get_block_copy_fn without async.global fence."""
    violations: list[str] = []
    for path in _iter_kernel_py():
        src = _read_text(path)
        if "atom.global.release.gpu" in src and "tma_get_block_copy_fn" in src:
            if (
                'fence_proxy("async.global")' not in src
                and "fence_proxy('async.global')" not in src
                and "fence.proxy.async.global" not in src
            ):
                violations.append(
                    f"{_rel(path)}: combines atom.global.release.gpu with tma_get_block_copy_fn without fence_proxy('async.global')"
                )
    assert not violations, "\n".join(violations)


def test_fp8_cute_no_duplicate_inline_asm_bodies() -> None:
    """Forbid duplicated normalized llvm.inline_asm PTX strings across FP8 kernel modules."""
    import re
    from collections import defaultdict

    asm_locs: dict[str, dict[str, int]] = defaultdict(dict)
    for path in _iter_kernel_py():
        rel = _rel(path)
        if "fp8" not in rel and path.name not in {"cute_ptx_mem.py", "cute_ptx_math.py"}:
            continue
        tree = _parse_ast(path)
        for node in ast.walk(tree):
            if not (
                isinstance(node, ast.Call)
                and isinstance(node.func, ast.Attribute)
                and node.func.attr == "inline_asm"
                and len(node.args) >= 3
                and isinstance(node.args[2], ast.Constant)
                and isinstance(node.args[2].value, str)
            ):
                continue
            norm = re.sub(r"\s+", " ", node.args[2].value).strip()
            asm_locs[norm].setdefault(rel, node.lineno)

    violations: list[str] = []
    for norm, files in sorted(asm_locs.items()):
        if len(files) < 2:
            continue
        # Flag multi-file FP8 PTX duplicates or >=40-char bodies shared across FP8 + common helpers.
        fp8_files = [f for f in files if "fp8" in f]
        if len(fp8_files) >= 2 or (fp8_files and len(norm) >= 40):
            locs = ", ".join(f"{f}:{ln}" for f, ln in sorted(files.items()))
            violations.append(f"duplicate inline_asm PTX `{norm[:60]}...`: [{locs}]")
    assert not violations, "\n".join(violations)


_LANE_DIVERGENT_TOKENS = frozenset(
    {"lane_id", "lane", "tid", "tidx", "tid_x", "thread_idx", "col", "col_idx", "col_valid"}
)
_WARP_UNIFORM_CALLEES = frozenset({"make_warp_uniform", "warp_reduction"})


def _is_cute_jit_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> bool:
    for dec in fn.decorator_list:
        if isinstance(dec, ast.Attribute) and dec.attr == "jit":
            return True
        if isinstance(dec, ast.Name) and dec.id == "jit":
            return True
        if isinstance(dec, ast.Call):
            target = dec.func
            if (isinstance(target, ast.Attribute) and target.attr == "jit") or (
                isinstance(target, ast.Name) and target.id == "jit"
            ):
                return True
    return False


def _expr_uses_divergent_token(expr: ast.AST, divergent_names: set[str] | frozenset[str]) -> bool:
    return any(isinstance(n, ast.Name) and n.id in divergent_names for n in ast.walk(expr))


def _is_warp_uniform_rhs(expr: ast.AST) -> bool:
    """Return True for warp-uniform reductions/shifts like ``tidx >> 5`` or ``make_warp_uniform(...)``."""
    for node in ast.walk(expr):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr in _WARP_UNIFORM_CALLEES:
                return True
            if isinstance(fn, ast.Name) and fn.id in _WARP_UNIFORM_CALLEES:
                return True
    if isinstance(expr, ast.BinOp) and isinstance(expr.op, (ast.RShift, ast.FloorDiv)):
        rhs = expr.right
        if isinstance(rhs, ast.Call) and len(rhs.args) == 1 and isinstance(rhs.args[0], ast.Constant):
            rhs = rhs.args[0]
        if isinstance(rhs, ast.Constant) and (
            (isinstance(expr.op, ast.RShift) and rhs.value == 5)
            or (isinstance(expr.op, ast.FloorDiv) and rhs.value == 32)
        ):
            return True
    return False


def _collect_local_divergent_aliases(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> set[str]:
    """Track single-function aliases derived from lane-divergent expressions (e.g. ``col_valid = col < hidden``)."""
    divergent = set(_LANE_DIVERGENT_TOKENS)
    assigns: list[tuple[list[str], ast.AST]] = []

    def _gather(node: ast.AST) -> None:
        for child in ast.iter_child_nodes(node):
            if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(child, ast.Assign):
                names = [t.id for t in child.targets if isinstance(t, ast.Name)]
                if names:
                    assigns.append((names, child.value))
            elif isinstance(child, ast.AnnAssign) and isinstance(child.target, ast.Name) and child.value is not None:
                assigns.append(([child.target.id], child.value))
            _gather(child)

    _gather(fn)
    changed = True
    while changed:
        changed = False
        for names, value in assigns:
            if _is_warp_uniform_rhs(value):
                continue
            if _expr_uses_divergent_token(value, divergent):
                for name in names:
                    if not name.startswith("warp") and name not in divergent:
                        divergent.add(name)
                        changed = True
    return divergent


def _find_lane_divergent_make_warp_uniform(tree: ast.AST, rel: str) -> list[str]:
    """Find direct or nested ``@cute.jit`` ``make_warp_uniform`` calls under lane-divergent control flow.

    Flags ``make_warp_uniform`` (or any ``@cute.jit`` helper that transitively invokes it) when
    executed inside either:
      1. a loop whose header references a lane-divergent index/predicate, or
      2. a lane-divergent ``if`` / ``else`` branch (including inside a warp-uniform loop).
    """
    violations: list[str] = []
    # Memoize transitive make_warp_uniform reachability per @cute.jit FunctionDef id.
    jit_uses_mwu_cache: dict[int, str | None] = {}

    def _call_target_name(call: ast.Call) -> tuple[str | None, bool]:
        fn = call.func
        if isinstance(fn, ast.Name):
            return fn.id, False
        if isinstance(fn, ast.Attribute) and isinstance(fn.value, ast.Name) and fn.value.id == "self":
            return fn.attr, True
        return None, False

    def _resolve_jit_helper(
        call: ast.Call,
        lexical_jits: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        class_jits: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
    ) -> tuple[str, ast.FunctionDef | ast.AsyncFunctionDef] | None:
        name, is_self_attr = _call_target_name(call)
        if name is None:
            return None
        target = class_jits.get(name) if is_self_attr else lexical_jits.get(name)
        if target is None:
            return None
        return name, target

    def _jit_reaches_make_warp_uniform(
        fn_node: ast.FunctionDef | ast.AsyncFunctionDef,
        lexical_jits: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        class_jits: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        active: set[int],
    ) -> str | None:
        fid = id(fn_node)
        if fid in jit_uses_mwu_cache:
            return jit_uses_mwu_cache[fid]
        if fid in active:
            return None
        active.add(fid)
        inner_jits = dict(lexical_jits)
        for stmt in fn_node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_cute_jit_fn(stmt):
                inner_jits[stmt.name] = stmt

        found: str | None = None

        def _scan(node: ast.AST) -> None:
            nonlocal found
            if found is not None:
                return
            if isinstance(node, ast.Call):
                if isinstance(node.func, ast.Attribute) and node.func.attr == "make_warp_uniform":
                    found = fn_node.name
                    return
                resolved = _resolve_jit_helper(node, inner_jits, class_jits)
                if resolved is not None:
                    _, callee = resolved
                    sub = _jit_reaches_make_warp_uniform(callee, inner_jits, class_jits, active)
                    if sub is not None:
                        found = f"{fn_node.name}->{sub}"
                        return
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                _scan(child)

        for stmt in fn_node.body:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            _scan(stmt)
        active.remove(fid)
        jit_uses_mwu_cache[fid] = found
        return found

    def _visit_scope(
        stmts: list[ast.stmt],
        lexical_jits: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        class_jits: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        divergent_names: set[str] | frozenset[str],
        in_div_ctx: str | None,
    ) -> None:
        scope_jits = dict(lexical_jits)
        for stmt in stmts:
            if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_cute_jit_fn(stmt):
                scope_jits[stmt.name] = stmt
        for stmt in stmts:
            _visit_node(stmt, scope_jits, class_jits, divergent_names, in_div_ctx)

    def _visit_node(
        node: ast.AST,
        lexical_jits: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        class_jits: dict[str, ast.FunctionDef | ast.AsyncFunctionDef],
        divergent_names: set[str] | frozenset[str],
        in_div_ctx: str | None,
    ) -> None:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            fn_div_names = _collect_local_divergent_aliases(node)
            _visit_scope(node.body, lexical_jits, class_jits, fn_div_names, None)
            return
        if isinstance(node, ast.ClassDef):
            nested_class_jits = {
                stmt.name: stmt
                for stmt in node.body
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef)) and _is_cute_jit_fn(stmt)
            }
            for stmt in node.body:
                _visit_node(stmt, lexical_jits, nested_class_jits, _LANE_DIVERGENT_TOKENS, None)
            return
        if isinstance(node, (ast.While, ast.For)):
            hdr = node.test if isinstance(node, ast.While) else node.iter
            _visit_node(hdr, lexical_jits, class_jits, divergent_names, in_div_ctx)
            next_ctx = in_div_ctx
            if next_ctx is None and _expr_uses_divergent_token(hdr, divergent_names):
                next_ctx = "lane-divergent loop"
            _visit_scope(node.body, lexical_jits, class_jits, divergent_names, next_ctx)
            _visit_scope(node.orelse, lexical_jits, class_jits, divergent_names, next_ctx)
            return
        if isinstance(node, ast.If):
            _visit_node(node.test, lexical_jits, class_jits, divergent_names, in_div_ctx)
            next_ctx = in_div_ctx
            if next_ctx is None and _expr_uses_divergent_token(node.test, divergent_names):
                next_ctx = "lane-divergent if"
            _visit_scope(node.body, lexical_jits, class_jits, divergent_names, next_ctx)
            _visit_scope(node.orelse, lexical_jits, class_jits, divergent_names, next_ctx)
            return
        if isinstance(node, ast.Call) and in_div_ctx is not None:
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "make_warp_uniform":
                violations.append(f"{rel}:{node.lineno} ({in_div_ctx})")
            else:
                resolved = _resolve_jit_helper(node, lexical_jits, class_jits)
                if resolved is not None:
                    _, callee = resolved
                    chain = _jit_reaches_make_warp_uniform(callee, lexical_jits, class_jits, set())
                    if chain is not None:
                        violations.append(f"{rel}:{node.lineno} ({in_div_ctx} via @cute.jit {chain})")
        for child in ast.iter_child_nodes(node):
            _visit_node(child, lexical_jits, class_jits, divergent_names, in_div_ctx)

    if isinstance(tree, ast.Module):
        _visit_scope(tree.body, {}, {}, _LANE_DIVERGENT_TOKENS, None)
    else:
        _visit_node(tree, {}, {}, _LANE_DIVERGENT_TOKENS, None)
    return violations


def test_make_warp_uniform_not_inside_lane_divergent_loop() -> None:
    """Forbid direct or @cute.jit-nested make_warp_uniform under lane-divergent loops or if branches."""
    violations: list[str] = []
    for path in _iter_kernel_py():
        violations.extend(_find_lane_divergent_make_warp_uniform(_parse_ast(path), _rel(path)))
    assert not violations, (
        "make_warp_uniform under lane-divergent control flow risks WARPSYNC.COLLECTIVE deadlock: "
        + ", ".join(violations)
    )


def test_make_warp_uniform_guard_negative_controls() -> None:
    """Verify AST guard catches nested @cute.jit helpers and lane-divergent if branches without false positives."""
    nested_jit_loop = """
def _build():
    @cute.jit
    def _inner():
        return cute.arch.make_warp_uniform(0)

    @cute.jit
    def _outer():
        return _inner()

    class _K:
        @cute.kernel
        def kernel(self, hidden):
            col = lane_id * 8
            while col < hidden:
                _outer()
                col = col + 256
"""
    hits = _find_lane_divergent_make_warp_uniform(ast.parse(nested_jit_loop), "<nested_jit>")
    assert len(hits) == 1 and "_outer->_inner" in hits[0]

    div_if_in_uniform_loop = """
def _build():
    @cute.jit
    def _quad():
        return cute.arch.make_warp_uniform(0)

    class _K:
        @cute.kernel
        def kernel(self, hidden):
            col_base = 0
            while col_base < hidden:
                col = col_base + lane_id * 8
                col_valid = col < hidden
                if tid < 16:
                    x = cute.arch.make_warp_uniform(1)
                if col_valid:
                    y = _quad()
                col_base = col_base + 256
"""
    hits_if = _find_lane_divergent_make_warp_uniform(ast.parse(div_if_in_uniform_loop), "<div_if>")
    assert len(hits_if) == 2
    assert any("lane-divergent if" in h and "via @cute.jit" not in h for h in hits_if)
    assert any("lane-divergent if via @cute.jit _quad" in h for h in hits_if)

    clean_uniform = """
def _build():
    @cute.jit
    def _quad(col_valid):
        r0 = cute.arch.make_warp_uniform(0)
        if col_valid:
            return r0
        return 0

    class _K:
        @cute.kernel
        def kernel(self, hidden, act_mask):
            warp_id = tidx >> Int32(5)
            lane_id = tidx & Int32(31)
            if warp_id == 0:
                v = cute.arch.make_warp_uniform(1)
            col_base = 0
            while col_base < hidden:
                col = col_base + lane_id * 8
                col_valid = col < hidden
                if act_mask != 0:
                    _quad(col_valid)
                if col_valid:
                    _st(col)
                col_base = col_base + 256
"""
    assert not _find_lane_divergent_make_warp_uniform(ast.parse(clean_uniform), "<clean>")


def _find_unguarded_mbarrier_acquire_cluster(tree: ast.AST, rel: str) -> list[str]:
    """Flag standalone ``mbarrier_acquire_cluster(bar, ...)`` without a preceding wait in the same block."""
    violations: list[str] = []

    def _call_name(call: ast.Call) -> str | None:
        if isinstance(call.func, ast.Name):
            return call.func.id
        if isinstance(call.func, ast.Attribute):
            return call.func.attr
        return None

    def _check_block(stmts: list[ast.stmt]) -> None:
        waited_bars: set[str] = set()
        for stmt in stmts:
            for field_name in ("body", "orelse", "finalbody"):
                branch = getattr(stmt, field_name, None)
                if isinstance(branch, list):
                    _check_block(branch)
            if isinstance(stmt, ast.Try):
                for h in stmt.handlers:
                    _check_block(h.body)
            if isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
                cname = _call_name(stmt.value)
                args = stmt.value.args
                if cname in ("mbarrier_wait", "consumer_wait") and args:
                    waited_bars.add(ast.unparse(args[0]))
                elif cname == "mbarrier_acquire_cluster" and args:
                    bar = ast.unparse(args[0])
                    if bar not in waited_bars:
                        violations.append(f"{rel}:{stmt.lineno}: mbarrier_acquire_cluster({bar})")

    _check_block(getattr(tree, "body", []))
    return violations


def test_mbarrier_acquire_cluster_preceded_by_wait() -> None:
    """Every mbarrier_acquire_cluster(bar, phase) call must follow a blocking wait on ``bar``."""
    violations: list[str] = []
    for path in sorted(KERNELS_ROOT.rglob("*.py")):
        rel = path.relative_to(REPO_ROOT).as_posix()
        violations.extend(_find_unguarded_mbarrier_acquire_cluster(ast.parse(path.read_text()), rel))
    assert not violations, "\n".join(violations)
    bad = "def f():\n    mbarrier_acquire_cluster(p, ph)\n"
    assert _find_unguarded_mbarrier_acquire_cluster(ast.parse(bad), "<bad>")
    good = "def f():\n    cute.arch.mbarrier_wait(p, ph)\n    mbarrier_acquire_cluster(p, ph)\n"
    assert not _find_unguarded_mbarrier_acquire_cluster(ast.parse(good), "<good>")


# ============================================================================
# (g) SM100 2-SM TPC Cluster-Pair Packing & Concurrent Comm-Stream Hygiene
# ============================================================================

_CONCURRENT_COMM_STREAM_TOKENS: tuple[str, ...] = (
    "comm",
    "p2p",
    "all2all",
    "ep_stream",
    "nccl",
)
_CONCURRENT_P2P_KERNEL_TOKENS: tuple[str, ...] = (
    "p2p",
    "all2all",
    "comm",
    "epstream",
    "nvlink",
    "symmmem",
)


def _eval_static_int(node: ast.AST | None) -> int | None:
    """Safely constant-fold simple integer expressions from AST."""
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return int(node.value)
    if isinstance(node, ast.UnaryOp):
        v = _eval_static_int(node.operand)
        if v is None:
            return None
        if isinstance(node.op, ast.UAdd):
            return +v
        if isinstance(node.op, ast.USub):
            return -v
        return None
    if isinstance(node, ast.BinOp):
        lhs = _eval_static_int(node.left)
        rhs = _eval_static_int(node.right)
        if lhs is None or rhs is None:
            return None
        if isinstance(node.op, ast.Add):
            return lhs + rhs
        if isinstance(node.op, ast.Sub):
            return lhs - rhs
        if isinstance(node.op, ast.Mult):
            return lhs * rhs
        if isinstance(node.op, ast.FloorDiv) and rhs != 0:
            return lhs // rhs
        return None
    return None


def _eval_static_dim_product(node: ast.AST | None) -> int | None:
    """Return static product of a grid/cluster int or tuple expression, or ``None`` if dynamic."""
    if node is None:
        return None
    if isinstance(node, (ast.Tuple, ast.List)):
        if not node.elts:
            return None
        prod = 1
        for elt in node.elts:
            v = _eval_static_int(elt)
            if v is None:
                return None
            prod *= v
        return prod
    return _eval_static_int(node)


def _module_uses_concurrent_comm_stream(tree: ast.AST) -> bool:
    """Return True if ``tree`` creates a high-priority stream or launches work on a comm/P2P stream."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Call):
            fn = node.func
            if isinstance(fn, ast.Attribute) and fn.attr == "Stream":
                for kw in node.keywords:
                    if kw.arg == "priority":
                        prio = _eval_static_int(kw.value)
                        if prio is not None and prio < 0:
                            return True
        elif isinstance(node, ast.With):
            for item in node.items:
                ctx = item.context_expr
                if (
                    isinstance(ctx, ast.Call)
                    and isinstance(ctx.func, ast.Attribute)
                    and ctx.func.attr == "stream"
                    and ctx.args
                ):
                    stream_arg = ast.unparse(ctx.args[0]).lower()
                    if any(tok in stream_arg for tok in _CONCURRENT_COMM_STREAM_TOKENS):
                        return True
    return False


def _cluster_packs_2sm_tpc(cluster_node: ast.AST | None) -> tuple[bool, str]:
    """Check whether a CuTe ``.launch(..., cluster=...)`` packs CTAs into even 2-SM TPC pairs."""
    if cluster_node is None:
        return False, "omits `cluster=` (defaults to `cluster=(1, 1, 1)`)"
    prod = _eval_static_dim_product(cluster_node)
    if prod is not None:
        if prod >= 2 and prod % 2 == 0:
            return True, f"cluster={ast.unparse(cluster_node)} (product={prod})"
        return (
            False,
            f"uses `cluster={ast.unparse(cluster_node)}` (product={prod}; must be even >= 2 such as `(2, 1, 1)`)",
        )
    if isinstance(cluster_node, (ast.Tuple, ast.List)):
        vals = [_eval_static_int(e) for e in cluster_node.elts]
        if all(v != 0 for v in vals if v is not None) and any(
            v is not None and v >= 2 and v % 2 == 0 for v in vals
        ):
            return True, f"cluster={ast.unparse(cluster_node)} (contains even static factor)"
    return (
        False,
        f"uses dynamic `cluster={ast.unparse(cluster_node)}` without a statically even >= 2 cluster dimension",
    )


def _find_unclustered_sm100_concurrent_comm_launches(
    tree: ast.AST,
    rel_path: str,
) -> tuple[int, list[str]]:
    """Find multi-CTA concurrent SM100 P2P/comm CuTe ``.launch()`` calls lacking even 2-SM cluster packing.

    On SM100 (B200: 148 SMs = 74 2-SM TPC pairs), launching standalone ``cluster=(1, 1, 1)`` CTAs
    on a high-priority concurrent ``comm_stream`` scatters 1-SM CTAs across separate TPC pairs and
    starves concurrent 2-CTA Tensor Core GEMMs (DeepGEMM / QuACK ``CtaGroup.TWO``).
    """
    if not _module_uses_concurrent_comm_stream(tree):
        return 0, []

    checked = 0
    violations: list[str] = []

    class _Visitor(ast.NodeVisitor):
        def __init__(self) -> None:
            self._scope: list[str] = []

        def visit_ClassDef(self, node: ast.ClassDef) -> None:
            self._scope.append(node.name)
            self.generic_visit(node)
            self._scope.pop()

        def visit_FunctionDef(self, node: ast.FunctionDef) -> None:
            self._scope.append(node.name)
            self.generic_visit(node)
            self._scope.pop()

        def visit_AsyncFunctionDef(self, node: ast.AsyncFunctionDef) -> None:
            self._scope.append(node.name)
            self.generic_visit(node)
            self._scope.pop()

        def visit_Call(self, node: ast.Call) -> None:
            nonlocal checked
            if isinstance(node.func, ast.Attribute) and node.func.attr == "launch":
                kw_map = {k.arg: k.value for k in node.keywords if k.arg is not None}
                if "grid" in kw_map or "block" in kw_map:
                    norm_scope = "".join(self._scope).lower().replace("_", "")
                    if any(tok in norm_scope for tok in _CONCURRENT_P2P_KERNEL_TOKENS):
                        grid_prod = _eval_static_dim_product(kw_map.get("grid"))
                        if grid_prod != 1:
                            checked += 1
                            ok, reason = _cluster_packs_2sm_tpc(kw_map.get("cluster"))
                            if not ok:
                                scope_label = ".".join(self._scope) if self._scope else "<module>"
                                violations.append(
                                    f"{rel_path}:{node.lineno} ({scope_label}): concurrent SM100 P2P/comm "
                                    f"CuTe launch {reason}; pack into `cluster=(2, 1, 1)` with an even grid "
                                    "so N CTAs occupy N/2 SM100 TPC pairs instead of poisoning N pairs"
                                )
            self.generic_visit(node)

    _Visitor().visit(tree)
    return checked, violations


def _find_unscoped_deep_gemm_set_num_sms(
    tree: ast.AST,
    rel_path: str,
) -> tuple[int, list[str]]:
    """Verify every ``set_num_sms`` mutation in kernels/ is restored inside a ``try ... finally``."""
    checked = 0
    violations: list[str] = []

    def _collect_local_aliases(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> tuple[set[str], set[str]]:
        tuple_vars: set[str] = set()
        fn_vars: set[str] = set()

        def _walk_flat(node: ast.AST) -> None:
            for child in ast.iter_child_nodes(node):
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(child, ast.Assign) and len(child.targets) == 1:
                    tgt = child.targets[0]
                    val_src = ast.unparse(child.value)
                    if isinstance(tgt, ast.Name):
                        if "num_sms_ops" in val_src:
                            tuple_vars.add(tgt.id)
                        elif "set_num_sms" in val_src:
                            fn_vars.add(tgt.id)
                    elif isinstance(tgt, ast.Tuple) and len(tgt.elts) == 2 and "num_sms_ops" in val_src:
                        if isinstance(tgt.elts[1], ast.Name):
                            fn_vars.add(tgt.elts[1].id)
                _walk_flat(child)

        _walk_flat(fn)
        return tuple_vars, fn_vars

    def _is_set_sms_call(call: ast.Call, tuple_vars: set[str], fn_vars: set[str]) -> bool:
        func = call.func
        if isinstance(func, ast.Attribute) and func.attr == "set_num_sms":
            return True
        if isinstance(func, ast.Name) and (func.id == "set_num_sms" or func.id in fn_vars):
            return True
        if (
            isinstance(func, ast.Subscript)
            and isinstance(func.value, ast.Name)
            and func.value.id in tuple_vars
            and _eval_static_int(func.slice) == 1
        ):
            return True
        return False

    def _block_has_set_sms(stmts: list[ast.stmt], tuple_vars: set[str], fn_vars: set[str]) -> bool:
        stack: list[ast.AST] = list(stmts)
        while stack:
            cur = stack.pop()
            if isinstance(cur, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                continue
            if isinstance(cur, ast.Call) and _is_set_sms_call(cur, tuple_vars, fn_vars):
                return True
            stack.extend(ast.iter_child_nodes(cur))
        return False

    def _check_fn(fn: ast.FunctionDef | ast.AsyncFunctionDef) -> None:
        nonlocal checked
        tuple_vars, fn_vars = _collect_local_aliases(fn)
        if not _block_has_set_sms(fn.body, tuple_vars, fn_vars):
            return
        checked += 1

        def _visit_stmts(stmts: list[ast.stmt], in_protected_try: bool, in_finally: bool) -> None:
            for stmt in stmts:
                if isinstance(stmt, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(stmt, ast.Try):
                    has_restore = _block_has_set_sms(stmt.finalbody, tuple_vars, fn_vars)
                    _visit_stmts(stmt.body, in_protected_try or has_restore, in_finally)
                    for h in stmt.handlers:
                        _visit_stmts(h.body, in_protected_try, in_finally)
                    _visit_stmts(stmt.orelse, in_protected_try or has_restore, in_finally)
                    _visit_stmts(stmt.finalbody, in_protected_try, True)
                    continue
                if isinstance(stmt, ast.If):
                    _scan_expr(stmt.test, in_protected_try, in_finally)
                    _visit_stmts(stmt.body, in_protected_try, in_finally)
                    _visit_stmts(stmt.orelse, in_protected_try, in_finally)
                    continue
                if isinstance(stmt, (ast.For, ast.AsyncFor, ast.While)):
                    _scan_expr(stmt.iter if isinstance(stmt, (ast.For, ast.AsyncFor)) else stmt.test, in_protected_try, in_finally)
                    _visit_stmts(stmt.body, in_protected_try, in_finally)
                    _visit_stmts(stmt.orelse, in_protected_try, in_finally)
                    continue
                if isinstance(stmt, (ast.With, ast.AsyncWith)):
                    for item in stmt.items:
                        _scan_expr(item.context_expr, in_protected_try, in_finally)
                    _visit_stmts(stmt.body, in_protected_try, in_finally)
                    continue
                _scan_expr(stmt, in_protected_try, in_finally)

        def _scan_expr(node: ast.AST, in_protected_try: bool, in_finally: bool) -> None:
            for sub in ast.walk(node):
                if isinstance(sub, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    continue
                if isinstance(sub, ast.Call) and _is_set_sms_call(sub, tuple_vars, fn_vars):
                    if not in_protected_try and not in_finally:
                        violations.append(
                            f"{rel_path}:{sub.lineno} ({fn.name}): `{ast.unparse(sub)}` mutates DeepGEMM "
                            "SM budget without a matching `try ... finally` restore (leaks reduced SM count "
                            "into subsequent solo GEMMs)"
                        )

        _visit_stmts(fn.body, in_protected_try=False, in_finally=False)

    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            _check_fn(node)

    return checked, violations


def _while_has_bounded_counter(while_node: ast.While) -> bool:
    """Return True if ``while_node`` guards an upper-bounded loop counter incremented in its body."""
    bounded_vars: set[str] = set()
    for sub in ast.walk(while_node.test):
        if isinstance(sub, ast.Compare) and len(sub.ops) == 1:
            op = sub.ops[0]
            lhs, rhs = sub.left, sub.comparators[0]
            if isinstance(op, (ast.Lt, ast.LtE)) and isinstance(lhs, ast.Name):
                bounded_vars.add(lhs.id)
            elif isinstance(op, (ast.Gt, ast.GtE)) and isinstance(rhs, ast.Name):
                bounded_vars.add(rhs.id)
    if not bounded_vars:
        return False
    for sub in ast.walk(ast.Module(body=while_node.body, type_ignores=[])):
        if isinstance(sub, ast.Assign):
            if any(isinstance(t, ast.Name) and t.id in bounded_vars for t in sub.targets):
                if any(isinstance(n, ast.Name) and n.id in bounded_vars for n in ast.walk(sub.value)):
                    return True
        elif isinstance(sub, ast.AugAssign) and isinstance(sub.target, ast.Name):
            if sub.target.id in bounded_vars:
                return True
    return False


def _find_comm_stream_droute_lockout_or_unbounded_admit(
    tree: ast.AST,
    rel_path: str,
) -> list[str]:
    """Flag concurrent droute-during-dw2 lockout helpers and unbounded WaitAdmit GPU spin-waits."""
    violations: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            if node.name == "_launch_comm_stream_droute":
                violations.append(
                    f"{rel_path}:{node.lineno}: `_launch_comm_stream_droute` overlaps tiny droute P2P "
                    "against 148-CTA QuACK dw2 (causes multi-ms cross-rank lockout; defer droute to "
                    "lockstep post-dx/solo flush)"
                )
            elif node.name == "droute_cb":
                cb_src = ast.unparse(node)
                if any(
                    bad in cb_src
                    for bad in ("_launch_comm_stream_droute", "_launch_p2p_stream_transfer", "torch.cuda.stream(")
                ):
                    violations.append(
                        f"{rel_path}:{node.lineno}: `droute_cb` launches P2P directly during `epi -> dw2` "
                        "window instead of deferring droute to lockstep post-dx/solo flush"
                    )
        elif isinstance(node, ast.ClassDef) and "waitadmit" in node.name.lower():
            for item in node.body:
                if isinstance(item, ast.FunctionDef):
                    for sub in ast.walk(item):
                        if isinstance(sub, ast.While) and not _while_has_bounded_counter(sub):
                            violations.append(
                                f"{rel_path}:{sub.lineno} ({node.name}.{item.name}): unbounded GPU spin-wait "
                                "`while` loop in WaitAdmit kernel risks deadlock if comm_stream is delayed"
                            )
    return violations


class TestSm100TpcClusterPackingContract:
    def test_concurrent_sm100_p2p_comm_kernels_pack_even_tpc_clusters(self) -> None:
        """All multi-CTA concurrent SM100 P2P/comm CuTe kernels must pack into even 2-SM TPC clusters."""
        total_checked = 0
        violations: list[str] = []
        for path in _iter_kernel_py():
            checked, hits = _find_unclustered_sm100_concurrent_comm_launches(_parse_ast(path), _rel(path))
            total_checked += checked
            violations.extend(hits)
        assert total_checked >= 1, (
            "Expected >= 1 concurrent SM100 P2P/comm CuTe kernel launch (e.g. `_Sm100EpStreamP2pKernel`)"
        )
        assert not violations, (
            "SM100 2-SM TPC cluster-pair poisoning violation(s):\n" + "\n".join(violations)
        )

    def test_deep_gemm_set_num_sms_always_restored_in_try_finally(self) -> None:
        """Every scoped ``deep_gemm.set_num_sms`` override in kernels/ must restore inside ``try ... finally``."""
        total_checked = 0
        violations: list[str] = []
        for path in _iter_kernel_py():
            checked, hits = _find_unscoped_deep_gemm_set_num_sms(_parse_ast(path), _rel(path))
            total_checked += checked
            violations.extend(hits)
        assert total_checked >= 1, (
            "Expected >= 1 scoped `deep_gemm.set_num_sms` overlap site in kernels/ (e.g. `ep_all2all.py`)"
        )
        assert not violations, (
            "Unscoped DeepGEMM `set_num_sms` mutation(s):\n" + "\n".join(violations)
        )

    def test_ep_all2all_tpc_cluster_even_grid_and_overlap_scheduling_contracts(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        """Guard ``ep_all2all.py`` even 2-CTA grids, complementary DeepGEMM SMs, deferred droute, and bounded C->M admit."""
        import torch
        from invariant_kernel.kernels.common.moe import ep_all2all

        ep_path = KERNELS_ROOT / "common" / "moe" / "ep_all2all.py"
        ep_tree = _parse_ast(ep_path)
        ep_rel = _rel(ep_path)

        # 1. No concurrent droute-during-dw2 lockout & bounded WaitAdmit kernel.
        sched_violations = _find_comm_stream_droute_lockout_or_unbounded_admit(ep_tree, ep_rel)
        assert not sched_violations, "\n".join(sched_violations)

        admit_classes = [
            n
            for n in ast.walk(ep_tree)
            if isinstance(n, ast.ClassDef) and n.name == "_Sm100EpWaitAdmitKernel"
        ]
        assert len(admit_classes) == 1, "Expected `_Sm100EpWaitAdmitKernel` in ep_all2all.py"
        assert any(isinstance(sub, ast.While) for sub in ast.walk(admit_classes[0])), (
            "_Sm100EpWaitAdmitKernel must contain a bounded acquire-poll loop"
        )

        bwd_waves_fn = next(
            (
                n
                for n in ep_tree.body
                if isinstance(n, ast.FunctionDef) and n.name == "_p2p_stream_backward_waves"
            ),
            None,
        )
        assert bwd_waves_fn is not None
        bwd_src = ast.unparse(bwd_waves_fn)
        assert "wait_admit_fn" in bwd_src and "record_admit=" in bwd_src, (
            "_p2p_stream_backward_waves must wire bounded C->M admission guard (`wait_admit_fn` + `record_admit=`)"
        )

        # 2. Even CTA grids across all SM counts / EP sizes / row widths (required for cluster=(2, 1, 1))
        #    and compact small-metadata layout (preventing 60-CTA lockout).
        cpu_dev = torch.device("cpu")
        for n_sms in (152, 148, 132, 108):
            monkeypatch.setattr(ep_all2all, "_STREAM_CTA_LAYOUT_CACHE", {})
            monkeypatch.setattr(ep_all2all, "sm_count", lambda _d, _n=n_sms: _n)
            for ep_size in (2, 4, 8):
                for overlap in (False, True):
                    for rb in (4, 16, 4096, 6144, 12288):
                        k_act, l_act, *_ = ep_all2all._compute_stream_cta_layout(
                            ep_size, cpu_dev, rb, overlap_mode=overlap
                        )
                        grid_ctas = 2 * (ep_size - 1) * k_act + l_act
                        assert l_act >= 2 and l_act % 2 == 0, (
                            f"Odd local_ctas={l_act} breaks cluster=(2, 1, 1) "
                            f"(n_sms={n_sms}, ep={ep_size}, rb={rb}, ovl={overlap})"
                        )
                        assert grid_ctas >= 2 and grid_ctas % 2 == 0, (
                            f"Odd grid_ctas={grid_ctas} breaks cluster=(2, 1, 1) "
                            f"(n_sms={n_sms}, ep={ep_size}, rb={rb}, ovl={overlap})"
                        )
                        if rb <= 16:
                            assert k_act == 1 and l_act == 2, (
                                f"Small metadata (rb={rb}) must stay compact (k=1, local=2), got ({k_act}, {l_act})"
                            )

        # 3. Complementary even DeepGEMM SM budget on 148-SM B200 and 152-SM GB300.
        monkeypatch.setattr(ep_all2all, "is_sm100", lambda _d: True)
        for hw_sms in (148, 152):
            monkeypatch.setattr(ep_all2all, "_STREAM_CTA_LAYOUT_CACHE", {})
            monkeypatch.setattr(ep_all2all, "sm_count", lambda _d, _n=hw_sms: _n)
            if hw_sms == 148:
                assert ep_all2all._compute_overlap_dg_sms(8, cpu_dev, 12288) == 102
            for ep_size in (2, 4, 8):
                k_ovl, l_ovl, *_ = ep_all2all._compute_stream_cta_layout(
                    ep_size, cpu_dev, 12288, overlap_mode=True
                )
                grid_comm = 2 * (ep_size - 1) * k_ovl + l_ovl
                dg_sms = ep_all2all._compute_overlap_dg_sms(ep_size, cpu_dev, 12288)
                assert dg_sms > 0 and dg_sms % 2 == 0 and (grid_comm + dg_sms) <= hw_sms

    def test_sm100_tpc_cluster_and_comm_guards_negative_controls(self) -> None:
        """Synthetic negative-control self-tests proving every SM100 TPC/comm AST guard catches real bugs."""
        bad_missing_cluster = """
def _compile_p2p():
    class _Sm100EpStreamP2pKernel:
        @cute.jit
        def __call__(self, grid_ctas, stream):
            self.kernel().launch(grid=(grid_ctas, 1, 1), block=(1024, 1, 1), stream=stream)

def launch(comm_stream):
    with torch.cuda.stream(comm_stream):
        run()
"""
        bad_cluster_one = """
def _compile_comm():
    comm_stream = torch.cuda.Stream(device=dev, priority=-1)
    class _Sm100NvlinkCommKernel:
        @cute.jit
        def __call__(self, grid_ctas, stream):
            self.kernel().launch(grid=(grid_ctas, 1, 1), block=(512, 1, 1), cluster=(1, 1, 1), stream=stream)
"""
        bad_odd_cluster = """
def _compile_all2all():
    comm_stream = torch.cuda.Stream(device=dev, priority=-1)
    class _Sm100All2AllKernel:
        @cute.jit
        def __call__(self, grid_ctas, stream):
            self.kernel().launch(grid=(grid_ctas, 1, 1), block=(512, 1, 1), cluster=(3, 1, 1), stream=stream)
"""
        good_clustered_and_single_cta = """
def _compile_p2p():
    comm_stream = torch.cuda.Stream(device=dev, priority=-1)
    class _Sm100EpStreamP2pKernel:
        @cute.jit
        def __call__(self, grid_ctas, stream):
            self.kernel().launch(grid=(grid_ctas, 1, 1), block=(1024, 1, 1), cluster=(2, 1, 1), stream=stream)

    class _Sm100EpWaitAdmitKernel:
        @cute.jit
        def __call__(self, stream):
            self.kernel().launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream)

def launch(comm_stream):
    with torch.cuda.stream(comm_stream):
        run()
"""
        good_sync_main_stream_only = """
def _compile_sync_tp():
    class _Sm100P2pAllReduceKernel:
        @cute.jit
        def __call__(self, n_ctas, stream):
            self.kernel().launch(grid=(n_ctas, 1, 1), block=(512, 1, 1), stream=stream, use_pdl=True)
"""
        chk, hits = _find_unclustered_sm100_concurrent_comm_launches(ast.parse(bad_missing_cluster), "<missing>")
        assert chk == 1 and len(hits) == 1 and "omits `cluster=`" in hits[0]

        chk, hits = _find_unclustered_sm100_concurrent_comm_launches(ast.parse(bad_cluster_one), "<cluster1>")
        assert chk == 1 and len(hits) == 1 and "product=1" in hits[0]

        chk, hits = _find_unclustered_sm100_concurrent_comm_launches(ast.parse(bad_odd_cluster), "<cluster3>")
        assert chk == 1 and len(hits) == 1 and "product=3" in hits[0]

        chk, hits = _find_unclustered_sm100_concurrent_comm_launches(
            ast.parse(good_clustered_and_single_cta), "<good>"
        )
        assert chk == 1 and hits == []

        chk, hits = _find_unclustered_sm100_concurrent_comm_launches(
            ast.parse(good_sync_main_stream_only), "<sync_only>"
        )
        assert chk == 0 and hits == []

        # Scoped deep_gemm.set_num_sms negative controls.
        bad_unscoped_dg = """
def run_gemm(dg):
    dg.set_num_sms(102)
    dg.fp8_gemm()
    dg.set_num_sms(148)
"""
        bad_tuple_no_finally = """
def run_gemm():
    sms_ops = _get_fp8_moe_num_sms_ops()
    prev = sms_ops[0]()
    sms_ops[1](102)
    run()
"""
        good_scoped_dg = """
def run_gemm():
    sms_ops = _get_fp8_moe_num_sms_ops()
    prev = sms_ops[0]()
    try:
        sms_ops[1](102)
        run()
    finally:
        sms_ops[1](prev)
"""
        chk, hits = _find_unscoped_deep_gemm_set_num_sms(ast.parse(bad_unscoped_dg), "<bad_dg>")
        assert chk == 1 and len(hits) == 2

        chk, hits = _find_unscoped_deep_gemm_set_num_sms(ast.parse(bad_tuple_no_finally), "<bad_tuple>")
        assert chk == 1 and len(hits) == 1

        chk, hits = _find_unscoped_deep_gemm_set_num_sms(ast.parse(good_scoped_dg), "<good_dg>")
        assert chk == 1 and hits == []

        # Concurrent droute lockout & unbounded WaitAdmit negative controls.
        bad_droute_and_spin = """
def _launch_comm_stream_droute(ws, comm_stream):
    with torch.cuda.stream(comm_stream):
        _launch_p2p_stream_transfer(ws, row_bytes=4)

def bwd():
    def droute_cb(ds):
        _launch_p2p_stream_transfer(ws, ds, row_bytes=4)

class _Sm100EpWaitAdmitKernel:
    @cute.kernel
    def kernel(self, addr, target):
        done = 0
        while done == 0:
            if ld(addr) >= target:
                done = 1
"""
        good_deferred_and_bounded = """
def bwd():
    def droute_cb(ds):
        deferred_droute.append(ds.contiguous())

class _Sm100EpWaitAdmitKernel:
    @cute.kernel
    def kernel(self, addr, target):
        it = 0
        done = 0
        while (done == 0) and (it < 1024):
            if ld(addr) >= target:
                done = 1
            else:
                it = it + 1
"""
        bad_sched_hits = _find_comm_stream_droute_lockout_or_unbounded_admit(
            ast.parse(bad_droute_and_spin), "<bad_sched>"
        )
        assert len(bad_sched_hits) == 3
        assert any("_launch_comm_stream_droute" in h for h in bad_sched_hits)
        assert any("droute_cb" in h for h in bad_sched_hits)
        assert any("unbounded GPU spin-wait" in h for h in bad_sched_hits)
        assert (
            _find_comm_stream_droute_lockout_or_unbounded_admit(
                ast.parse(good_deferred_and_bounded), "<good_sched>"
            )
            == []
        )

