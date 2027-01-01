# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""CPU anti-regression contracts for P0/P1/P2 review findings.

Guards against:
  1. Eager weight buffering in ``Qwen3_5MoeForCausalLM.load_weights`` (P0-2).
  2. Async pinned-host staging overwrite races in ``Qwen35FA4PagedAttention`` (P0-1).
  3. Missing ``griddepcontrol_wait()`` / ``gdc_wait()`` before global loads in
     PDL-enabled CuTe and Triton kernels (P1-3).
  4. Stride-0 broadcast cache aliasing and missing dtype keying in
     ``run_varlen_paged_virtual`` (P1-6).
  5. Double FLA AST scanning, decorator blindspots, and split ``NB`` canonicalization
     flags across ``verl_default`` and ``kernels/gdn/batch_invariant`` (P1-7/P1-8).
  6. Multi-recipe single-variable isolation drift for ``native_veomni_tis`` (Arm 3).
  7. V2 GDN host block-table sizing/overflow bounds and V1 ``_model_forward``
     exception cleanup (P2-9).
  8. Cached per-device SM count helper ``kernels/common/arch.sm_count`` (P2-12).
  9. Gemma 4 ``Gemma4FA4PagedAttention`` async staging safety, stateless dynamic
     execution (zero shape-keyed plan LRU), and mixed-batch decode batching.
 10. Qwen3.8 ``model_state.py`` V2 request-slot / block-table / metadata bounds.
 11. Shared V2 0-ULP sampler delegation (``sampling_v2.py``) and V2
     ``prompt_logprobs`` fail-closed / strict 0-ULP behavior.
"""

from __future__ import annotations

import ast
import sys
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from torch import nn

from _shared.repo_ast_cache import (
    REPO_ROOT,
    iter_repo_python_files,
    parse_ast_cached,
    read_text_cached,
)
from invariant_kernel.integrations.veomni import verl_default
from invariant_kernel.kernels.common import arch as common_arch
from invariant_kernel.kernels.common.triton_autotune import (
    canonicalize_autotuner_nb_key,
    unwrap_triton_autotuner,
)
from invariant_kernel.kernels.gdn import batch_invariant as gdn_bi
from entry.rl.main import CONFIGS_RL_ROOT, compose_recipe
from entry.rl.validate import validate_arm_isolation, validate_rl_config

KERNELS_ROOT = REPO_ROOT / "src" / "invariant_kernel" / "kernels"


# ---------------------------------------------------------------------------
# 1. P0-2: Qwen3_5MoeForCausalLM.load_weights lazy streaming
# ---------------------------------------------------------------------------


def test_qwen35_load_weights_streams_lazily(monkeypatch: pytest.MonkeyPatch) -> None:
    """``load_weights`` must stream non-per-expert tensors lazily (peak buffered <= 1)."""
    pytest.importorskip("vllm")
    from invariant_kernel.integrations.vllm.qwen3_5 import modeling as modeling_qwen35

    marked_layers: list[int] = []

    class _FakeExperts(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_up_proj = nn.Parameter(torch.zeros((4, 8, 6), dtype=torch.float32))
            self.down_proj = nn.Parameter(torch.zeros((4, 6, 4), dtype=torch.float32))

    class _FakeMoE(nn.Module):
        def __init__(self, idx: int) -> None:
            super().__init__()
            self.idx = idx
            self.experts = _FakeExperts()

        def mark_weights_updated(self) -> None:
            marked_layers.append(self.idx)

    layer0 = SimpleNamespace(mlp=_FakeMoE(0))
    layer1 = SimpleNamespace(mlp=_FakeMoE(1))
    candidate = SimpleNamespace(
        hf_to_vllm_mapper=object(),
        model=SimpleNamespace(layers=[layer0, layer1]),
    )

    yielded_unmatched = 0
    consumed_unmatched = 0
    max_live_unmatched = 0
    seen_loader_names: list[str] = []

    class _StreamingFakeLoader:
        def __init__(self, model, *, ignore_unexpected_prefixes=None):
            assert model is candidate
            assert ignore_unexpected_prefixes == ["mtp."]

        @staticmethod
        def load_weights(weights, *, mapper):
            nonlocal consumed_unmatched
            assert mapper is candidate.hf_to_vllm_mapper
            loaded_here: set[str] = set()
            for name, tensor in weights:
                assert isinstance(tensor, torch.Tensor)
                seen_loader_names.append(name)
                loaded_here.add(name)
                consumed_unmatched += 1
                del tensor
            return loaded_here

    monkeypatch.setattr(modeling_qwen35, "AutoWeightsLoader", _StreamingFakeLoader)

    items: list[tuple[str, torch.Tensor, bool]] = [
        ("model.embed_tokens.weight", torch.full((4, 6), 1.0), False),
        ("model.layers.0.input_layernorm.weight", torch.full((6,), 2.0), False),
        ("model.layers.0.mlp.experts.0.gate_proj.weight", torch.full((4, 6), 3.0), True),
        ("model.layers.0.mlp.experts.0.up_proj.weight", torch.full((4, 6), 4.0), True),
        ("model.layers.1.mlp.experts.gate_up_proj", torch.full((4, 8, 6), 5.0), False),
        ("model.layers.0.mlp.experts.2.gate_up_proj.weight", torch.full((8, 6), 6.0), True),
        ("model.layers.0.mlp.experts.2.down_proj.weight", torch.full((6, 4), 7.0), True),
        ("model.layers.1.mlp.experts.down_proj", torch.full((4, 6, 4), 8.0), False),
        ("lm_head.weight", torch.full((4, 6), 9.0), False),
    ]

    def _tracked_weight_stream():
        nonlocal yielded_unmatched, max_live_unmatched
        for name, tensor, is_per_expert in items:
            if not is_per_expert:
                yielded_unmatched += 1
                max_live_unmatched = max(max_live_unmatched, yielded_unmatched - consumed_unmatched)
            yield name, tensor

    loaded = modeling_qwen35.Qwen3_5MoeForCausalLM.load_weights(candidate, _tracked_weight_stream())

    assert max_live_unmatched == 1, (
        f"load_weights eagerly buffered {max_live_unmatched} tensors instead of streaming (<= 1)"
    )
    assert seen_loader_names == [
        "model.embed_tokens.weight",
        "model.layers.0.input_layernorm.weight",
        "model.layers.1.mlp.experts.gate_up_proj",
        "model.layers.1.mlp.experts.down_proj",
        "lm_head.weight",
    ]
    assert "model.layers.0.mlp.experts.gate_up_proj" in loaded
    assert "model.layers.0.mlp.experts.down_proj" in loaded
    assert "model.layers.1.mlp.experts.gate_up_proj" in loaded
    assert torch.equal(layer0.mlp.experts.gate_up_proj.data[0, :4], torch.full((4, 6), 3.0))
    assert torch.equal(layer0.mlp.experts.gate_up_proj.data[0, 4:], torch.full((4, 6), 4.0))
    assert torch.equal(layer0.mlp.experts.gate_up_proj.data[2], torch.full((8, 6), 6.0))
    assert torch.equal(layer0.mlp.experts.down_proj.data[2], torch.full((6, 4), 7.0))
    assert marked_layers == [0, 1]


# ---------------------------------------------------------------------------
# 2. P1-3: Generic AST contract for PDL kernels calling gdc_wait/griddepcontrol_wait
# ---------------------------------------------------------------------------


def _scan_pdl_wait_violations_in_tree(tree: ast.Module, rel_path: str) -> list[str]:
    """Return violations for Triton ``launch_pdl=True`` and CuTe ``use_pdl=True`` kernels."""
    violations: list[str] = []

    # Single walk over module AST to index @triton.jit functions, launch_pdl dicts, calls, and classes.
    triton_fns: dict[str, ast.FunctionDef] = {}
    pdl_dict_vars: set[str] = set()
    calls: list[ast.Call] = []
    classes: list[ast.ClassDef] = []
    for node in ast.walk(tree):
        node_type = type(node)
        if node_type is ast.FunctionDef and node.decorator_list:
            if any("jit" in ast.unparse(d) for d in node.decorator_list):
                triton_fns[node.name] = node
        elif node_type is ast.Assign:
            has_pdl_true = False
            for sub in ast.walk(node.value):
                if isinstance(sub, ast.Dict):
                    for k, v in zip(sub.keys, sub.values):
                        if (
                            isinstance(k, ast.Constant)
                            and k.value == "launch_pdl"
                            and isinstance(v, ast.Constant)
                            and v.value is True
                        ):
                            has_pdl_true = True
                            break
                if has_pdl_true:
                    break
            if has_pdl_true:
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        pdl_dict_vars.add(tgt.id)
        elif node_type is ast.Call:
            calls.append(node)
        elif node_type is ast.ClassDef:
            classes.append(node)

    # Check every Triton launch passing `launch_pdl=True` or `**pdl_dict_var`.
    checked_triton: set[str] = set()
    for node in calls:
        launches_pdl_true = False
        for kw in node.keywords:
            if (
                kw.arg == "launch_pdl"
                and isinstance(kw.value, ast.Constant)
                and kw.value.value is True
            ):
                launches_pdl_true = True
            elif kw.arg is None and isinstance(kw.value, ast.Name) and kw.value.id in pdl_dict_vars:
                launches_pdl_true = True
        if not launches_pdl_true:
            continue
        if isinstance(node.func, ast.Subscript) and isinstance(node.func.value, ast.Name):
            fn_name = node.func.value.id
        elif isinstance(node.func, ast.Name):
            fn_name = node.func.id
        else:
            continue
        if fn_name in checked_triton or fn_name not in triton_fns:
            continue
        checked_triton.add(fn_name)
        fn_node = triton_fns[fn_name]
        wait_lines = [
            sub.lineno
            for sub in ast.walk(fn_node)
            if isinstance(sub, ast.Call)
            and (
                (isinstance(sub.func, ast.Attribute) and sub.func.attr == "gdc_wait")
                or (isinstance(sub.func, ast.Name) and sub.func.id == "gdc_wait")
            )
        ]
        load_lines = [
            sub.lineno
            for sub in ast.walk(fn_node)
            if isinstance(sub, ast.Call)
            and isinstance(sub.func, ast.Attribute)
            and sub.func.attr == "load"
            and isinstance(sub.func.value, ast.Name)
            and sub.func.value.id == "tl"
        ]
        if not wait_lines:
            violations.append(
                f"{rel_path}:{fn_node.lineno}:{fn_name}: launched with launch_pdl=True "
                "without calling gdc_wait()"
            )
        elif load_lines and min(wait_lines) > max(load_lines):
            # Allow prefetching independent operands before gdc_wait(), but require
            # gdc_wait() to precede at least one dependent tl.load().
            violations.append(
                f"{rel_path}:{fn_node.lineno}:{fn_name}: first gdc_wait() at line "
                f"{min(wait_lines)} comes after all tl.load() calls (last at line {max(load_lines)})"
            )

    # 2. Check CuTe classes with `@cute.kernel` whose `.launch(..., use_pdl=...)` defaults True / is True.
    for node in classes:
        kernel_methods: list[ast.FunctionDef] = []
        init_use_pdl_default_true = False
        launch_uses_pdl_true = False
        launch_uses_self_pdl = False
        for item in node.body:
            if not isinstance(item, ast.FunctionDef):
                continue
            if item.name == "__init__":
                args = item.args.args
                defaults = item.args.defaults
                offset = len(args) - len(defaults)
                for idx, arg in enumerate(args):
                    if arg.arg == "use_pdl" and idx >= offset:
                        dval = defaults[idx - offset]
                        if isinstance(dval, ast.Constant) and dval.value is True:
                            init_use_pdl_default_true = True
                for kw_arg, kw_def in zip(item.args.kwonlyargs, item.args.kw_defaults):
                    if (
                        kw_arg.arg == "use_pdl"
                        and isinstance(kw_def, ast.Constant)
                        and kw_def.value is True
                    ):
                        init_use_pdl_default_true = True
                for sub in ast.walk(item):
                    if (
                        isinstance(sub, ast.Assign)
                        and any(
                            isinstance(t, ast.Attribute)
                            and isinstance(t.value, ast.Name)
                            and t.value.id == "self"
                            and t.attr == "use_pdl"
                            for t in sub.targets
                        )
                        and isinstance(sub.value, ast.Constant)
                        and sub.value.value is True
                    ):
                        init_use_pdl_default_true = True
            if any("cute.kernel" in ast.unparse(d) for d in item.decorator_list):
                kernel_methods.append(item)
            for sub in ast.walk(item):
                if (
                    isinstance(sub, ast.Call)
                    and isinstance(sub.func, ast.Attribute)
                    and sub.func.attr == "launch"
                ):
                    for kw in sub.keywords:
                        if kw.arg == "use_pdl":
                            if isinstance(kw.value, ast.Constant) and kw.value.value is True:
                                launch_uses_pdl_true = True
                            elif (
                                isinstance(kw.value, ast.Attribute)
                                and isinstance(kw.value.value, ast.Name)
                                and kw.value.value.id == "self"
                                and kw.value.attr == "use_pdl"
                            ):
                                launch_uses_self_pdl = True
        if not kernel_methods:
            continue
        if not (launch_uses_pdl_true or (launch_uses_self_pdl and init_use_pdl_default_true)):
            continue
        for kmethod in kernel_methods:
            wait_lines = [
                sub.lineno
                for sub in ast.walk(kmethod)
                if isinstance(sub, ast.Call)
                and isinstance(sub.func, ast.Attribute)
                and sub.func.attr == "griddepcontrol_wait"
            ]
            if not wait_lines:
                violations.append(
                    f"{rel_path}:{kmethod.lineno}:{node.name}.{kmethod.name}: launched with "
                    "use_pdl=True without calling cute.arch.griddepcontrol_wait()"
                )
    return violations


def test_pdl_kernels_call_gdc_wait_before_global_load() -> None:
    """Generic CPU AST guard: every PDL-launched Triton/CuTe kernel must call gdc_wait/griddepcontrol_wait."""
    violations: list[str] = []
    for py_path in iter_repo_python_files(KERNELS_ROOT):
        rel = py_path.relative_to(KERNELS_ROOT).as_posix()
        if rel.startswith("gdn/fla/"):
            continue
        src = read_text_cached(py_path, errors="ignore")
        if "use_pdl" not in src and "launch_pdl" not in src:
            continue
        tree = parse_ast_cached(py_path)
        violations.extend(_scan_pdl_wait_violations_in_tree(tree, rel))
    assert not violations, "PDL kernel wait violations:\n" + "\n".join(violations)

    # Verify ordering inside _Sm100MoeCountingSort.kernel: griddepcontrol_wait precedes mIds load.
    small_m_path = KERNELS_ROOT / "common" / "moe" / "sm100_cute_small_m.py"
    small_m_tree = parse_ast_cached(small_m_path)
    sort_cls = next(
        n for n in ast.walk(small_m_tree) if isinstance(n, ast.ClassDef) and n.name == "_Sm100MoeCountingSort"
    )
    sort_kernel = next(
        n for n in sort_cls.body if isinstance(n, ast.FunctionDef) and n.name == "kernel"
    )
    wait_line = min(
        n.lineno
        for n in ast.walk(sort_kernel)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "griddepcontrol_wait"
    )
    mids_load_line = min(
        n.lineno
        for n in ast.walk(sort_kernel)
        if isinstance(n, ast.Subscript)
        and isinstance(n.value, ast.Name)
        and n.value.id == "mIds"
    )
    assert wait_line < mids_load_line, (
        f"_Sm100MoeCountingSort.kernel griddepcontrol_wait (L{wait_line}) must precede "
        f"mIds read (L{mids_load_line})"
    )

    hist_fn = next(
        n for n in ast.walk(small_m_tree) if isinstance(n, ast.FunctionDef) and n.name == "_sort_hist_pdl_kernel"
    )
    hist_wait_line = min(
        n.lineno
        for n in ast.walk(hist_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "gdc_wait"
    )
    hist_load_line = min(
        n.lineno
        for n in ast.walk(hist_fn)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "load"
    )
    assert hist_wait_line < hist_load_line, (
        f"_sort_hist_pdl_kernel gdc_wait (L{hist_wait_line}) must precede "
        f"ids_ptr tl.load (L{hist_load_line})"
    )

    # Synthetic negative controls: confirm scanner catches missing waits on both Triton & CuTe.
    bad_triton = ast.parse(
        """
@triton.jit
def _bad_pdl(ptr):
    x = tl.load(ptr)
    tl.extra.cuda.gdc_launch_dependents()
def launch(p):
    _bad_pdl[(1,)](p, launch_pdl=True)
"""
    )
    assert _scan_pdl_wait_violations_in_tree(bad_triton, "synthetic_triton.py")

    bad_triton_order = ast.parse(
        """
@triton.jit
def _bad_order(ptr):
    x = tl.load(ptr)
    tl.extra.cuda.gdc_wait()
def launch(p):
    _bad_order[(1,)](p, launch_pdl=True)
"""
    )
    assert _scan_pdl_wait_violations_in_tree(bad_triton_order, "synthetic_triton_order.py")

    bad_cute = ast.parse(
        """
class _BadCute:
    def __init__(self, use_pdl: bool = True):
        self.use_pdl = use_pdl
    @cute.jit
    def __call__(self, mIn, stream):
        self.kernel(mIn).launch(grid=(1, 1, 1), block=(32, 1, 1), stream=stream, use_pdl=self.use_pdl)
    @cute.kernel
    def kernel(self, mIn):
        v = mIn[0]
        cute.arch.griddepcontrol_launch_dependents()
"""
    )
    assert _scan_pdl_wait_violations_in_tree(bad_cute, "synthetic_cute.py")


# ---------------------------------------------------------------------------
# 3. Arm 3 (native_veomni_tis) single-variable isolation across all VeOmni recipes
# ---------------------------------------------------------------------------


def test_native_veomni_tis_single_variable_isolation_all_recipes() -> None:
    """Every VeOmni recipe must isolate native_veomni vs native_veomni_tis to exact 1 key."""
    recipe_names = sorted(p.stem for p in (CONFIGS_RL_ROOT / "recipes").glob("*.yaml"))
    assert recipe_names, "No RL recipes discovered"

    checked = 0
    for recipe in recipe_names:
        native = compose_recipe(recipe, arm="native_veomni")
        if native.config.get("model_engine") != "veomni":
            continue
        tis = compose_recipe(recipe, arm="native_veomni_tis")
        report = validate_rl_config(
            tis.config,
            arm="native_veomni_tis",
            check_paths=False,
            check_reward_exists=True,
            check_verl_schema=False,
        )
        assert report["ok"], f"{recipe} native_veomni_tis failed validation: {report['errors']}"

        isolation = validate_arm_isolation(
            native.config,
            tis.config,
            arm_a="native_veomni",
            arm_b="native_veomni_tis",
        )
        assert isolation["ok"], f"{recipe} isolation violations: {isolation['violations']}"
        assert isolation["diff_count"] == 1, (
            f"{recipe}: expected exact 1-key diff between native_veomni and native_veomni_tis, "
            f"got {isolation['diff']}"
        )
        assert set(isolation["diff"]) == {"algorithm.rollout_correction.rollout_is"}
        assert tis.config["algorithm"]["rollout_correction"]["rollout_is"] == "token"
        checked += 1

    assert checked >= 1, "Expected at least one VeOmni recipe"


# ---------------------------------------------------------------------------
# 4. P1-7 + P1-8: verl_default single AST scan, decorator negative control, shared helper
# ---------------------------------------------------------------------------


def test_verl_default_single_ast_scan_and_decorator_negative_control(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``discover_fla_unused_nb_kernels`` caches AST scan and checks non-key decorators.

    Fresh-import ``cache_info()`` verification is consolidated into the single FLA subprocess in
    ``tests/contracts/test_model_onboarding_contracts.py::
    test_all_installed_fla_unused_nb_kernels_canonicalized_without_shrinking_configs``.
    """
    # 1. Verify in-process lru_cache prevents repeated ast.parse scans across repeated calls.
    verl_default.discover_fla_unused_nb_kernels.cache_clear()
    parse_calls = 0
    real_parse = ast.parse

    def _counting_parse(*args, **kwargs):
        nonlocal parse_calls
        parse_calls += 1
        return real_parse(*args, **kwargs)

    monkeypatch.setattr(ast, "parse", _counting_parse)
    first = verl_default.discover_fla_unused_nb_kernels()
    calls_after_first = parse_calls
    second = verl_default.discover_fla_unused_nb_kernels()
    assert second == first
    assert parse_calls == calls_after_first, "Second discovery call must not re-parse FLA AST"
    info = verl_default.discover_fla_unused_nb_kernels.cache_info()
    assert info.misses == 1, f"Expected 1 AST scan miss, got {info}"
    assert info.hits == 1, f"Expected 1 cache hit, got {info}"

    # 2. Decorator negative control: @triton.heuristics / prune_configs_by referencing NB must NOT be marked unused.
    synthetic_src = """
import triton
import triton.language as tl

@triton.heuristics({
    'USE_FAST_PATH': lambda args: args['NB'] > 1,
})
@triton.autotune(configs=[], key=['D', 'NB'])
@triton.jit
def kernel_heuristics_uses_nb(x, D, NB: tl.constexpr):
    return x

@triton.autotune(
    configs=[],
    key=['D', 'NB'],
    prune_configs_by={
        'early_config_prune': lambda cfgs, named_args, **kw: [c for c in cfgs if named_args['NB'] > 0],
    },
)
@triton.jit
def kernel_prune_uses_nb(x, D, NB: tl.constexpr):
    return x

@triton.heuristics({
    'IS_VARLEN': lambda args: args['cu_seqlens'] is not None,
})
@triton.autotune(configs=[], key=['D', 'NB'])
@triton.jit
def kernel_truly_unused_nb(x, cu_seqlens, D, NB: tl.constexpr):
    return x

@triton.autotune(configs=[], key=['D', 'NB'])
@triton.jit
def kernel_body_uses_nb(x, D, NB: tl.constexpr):
    return NB
"""
    discovered = verl_default._scan_unused_nb_kernels_in_source(synthetic_src, "fla.synthetic")
    assert discovered == [("fla.synthetic", "kernel_truly_unused_nb")], (
        f"Unexpected synthetic unused-NB discovery result: {discovered}"
    )

    # 3. Shared triton_autotune helper: kwargs + positional NB and single idempotency flag across modules.
    class _FakeCfg:
        def __init__(self, bd: int, w: int):
            self.kwargs = {"BD": bd}
            self.num_warps = w
            self.num_stages = 3

    class _FakeAutotuner:
        def __init__(self) -> None:
            self.configs = [_FakeCfg(32, 4), _FakeCfg(64, 4)]
            self.cache = {}
            self.arg_names = ("x", "D", "NB")
            self.calls: list[tuple[tuple, dict]] = []

        def run(self, *args, **kwargs):
            self.calls.append((args, dict(kwargs)))
            return "ok"

    at = _FakeAutotuner()
    wrapped = SimpleNamespace(fn=at)
    assert unwrap_triton_autotuner(wrapped) is at
    assert canonicalize_autotuner_nb_key(at) is True
    run_after_first = at.run
    assert getattr(at, "_invariant_rl_nb_canonicalized", False) is True
    # Running gdn batch_invariant._pin_conv_module AND verl_default on the same autotuner must not double-wrap!
    fake_conv_mod = SimpleNamespace(
        causal_conv1d_fwd_kernel=wrapped,
        causal_conv1d_bwd_kernel=None,
        causal_conv1d_update_kernel=None,
    )
    gdn_bi._pin_conv_module(fake_conv_mod, sm100=True)
    assert at.run is run_after_first
    assert (
        verl_default.canonicalize_fla_unused_nb_keys(
            (("fake.conv", "causal_conv1d_fwd_kernel"),),
            modules={"fake.conv": fake_conv_mod},
        )
        == []
    )
    assert at.run is run_after_first
    # Both keyword and positional NB canonicalize to 0.
    assert at.run("t", 128, 77) == "ok"
    assert at.run("t", D=128, NB=99) == "ok"
    assert at.calls == [(("t", 128, 0), {}), (("t",), {"D": 128, "NB": 0})]


# ---------------------------------------------------------------------------
# 5. P2-9: native_gdn V2 block-table sizing/bounds & V1 _model_forward abort_step
# ---------------------------------------------------------------------------


def test_native_gdn_v2_block_table_bounds_and_v1_abort_on_exception(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify V2 host block-table sizing/overflow guards and V1 _model_forward abort_step."""
    from invariant_kernel.integrations.vllm.qwen3_5 import native_gdn as native

    # Part A: V2 block-table sizing (>= gpu.shape[0] and >= capacity) & overflow bounds guard.
    ws = native.NativeGDNWorkspace.__new__(native.NativeGDNWorkspace)
    ws.owner = native.RequestTails(capacity=4)
    ws.groups = {0: native.GroupRows(4, 16, "cpu"), 1: native.GroupRows(4, 16, "cpu")}
    ws._mamba_host_tables = {}

    class _FakeV2BlockTables:
        def __init__(self, rows: int, cols: int) -> None:
            self.redirect_writes_to_null_block = False
            self.block_tables = [
                SimpleNamespace(gpu=torch.zeros((rows, cols), dtype=torch.int32))
                for _ in range(2)
            ]
            self.num_blocks = SimpleNamespace(np=np.zeros((2, rows), dtype=np.int32))
            self.orig_calls = 0

        def append_block_ids(self, req_index, new_block_ids, overwrite):
            self.orig_calls += 1
            for gid in range(2):
                start = 0 if overwrite else int(self.num_blocks.np[gid, req_index])
                self.num_blocks.np[gid, req_index] = start + len(new_block_ids[gid])

    bt = _FakeV2BlockTables(rows=10, cols=3)
    runner = SimpleNamespace(block_tables=bt)
    ws._bind_v2_block_tables(runner)

    # Sized to gpu.shape[0] = 10 (> owner.capacity = 4).
    assert ws._mamba_host_tables[0].shape == (10, 3)
    assert ws._mamba_host_tables[1].shape == (10, 3)

    # Writing to req_index=7 (>= capacity=4, < gpu.shape[0]=10) succeeds cleanly.
    bt.append_block_ids(7, ([11, 12], [21, 22]), overwrite=True)
    assert list(ws._mamba_host_tables[0][7, :2]) == [11, 12]
    assert list(ws._mamba_host_tables[1][7, :2]) == [21, 22]

    # Overflow write (start=2, len=2 -> end=4 > cols=3) raises RuntimeError atomically.
    with pytest.raises(RuntimeError, match="exceeds row capacity"):
        bt.append_block_ids(7, ([13, 14], [23, 24]), overwrite=False)
    assert list(ws._mamba_host_tables[0][7]) == [11, 12, 0]
    assert list(ws._mamba_host_tables[1][7]) == [21, 22, 0]

    # Overflow with redirect_writes_to_null_block=True must ALSO raise (never silently truncate).
    bt.redirect_writes_to_null_block = True
    with pytest.raises(RuntimeError, match="exceeds row capacity"):
        bt.append_block_ids(7, ([13, 14], [23, 24]), overwrite=False)
    assert list(ws._mamba_host_tables[0][7]) == [11, 12, 0]

    # Out-of-bounds req_index raises IndexError before mutating.
    bt.redirect_writes_to_null_block = False
    with pytest.raises(IndexError, match="req_index"):
        bt.append_block_ids(10, ([1], [2]), overwrite=True)

    # Part B: V2 execute_model wraps exception with workspace.abort_step() and V1 fails closed.
    class _FakeV2Runner:
        def profile_run(self):
            return None

        def profile_cudagraph_memory(self):
            return 0

        def initialize_kv_cache(self):
            return None

        def execute_model(self, scheduler_output, *args, **kwargs):
            raise RuntimeError("injected v2 execute failure")

        def shutdown(self):
            return None

    monkeypatch.setattr(native, "_installed", False)
    monkeypatch.setattr(native, "_sampler_enabled", True)
    monkeypatch.setattr(gdn_bi, "pin_fla_autotune_configs", lambda: 0)
    monkeypatch.setattr(gdn_bi, "pin_gdn_rmsnorm_rows_per_block", lambda: True)
    from invariant_kernel.integrations.vllm.qwen3_5 import gdn_runtime

    monkeypatch.setattr(gdn_runtime, "lift_gdn_batch_invariance_veto", lambda: None)
    monkeypatch.setattr(native, "register_v2_gdn_wake_reset", lambda: True)
    for pkg in ("vllm.v1.worker", "vllm.v1.worker.gpu"):
        if pkg not in sys.modules:
            mod = SimpleNamespace(__path__=[])
            monkeypatch.setitem(sys.modules, pkg, mod)
    monkeypatch.setitem(
        sys.modules,
        "vllm.v1.worker.gpu.model_runner",
        SimpleNamespace(GPUModelRunner=_FakeV2Runner),
    )

    monkeypatch.setenv("VLLM_USE_V2_MODEL_RUNNER", "0")
    with pytest.raises(RuntimeError, match="Model Runner V1"):
        native.install_native_gdn_runtime(install_sampler=False)
    monkeypatch.delenv("VLLM_USE_V2_MODEL_RUNNER", raising=False)

    native.install_native_gdn_runtime(install_sampler=False)

    v2_runner = _FakeV2Runner()
    v2_ws = native.NativeGDNWorkspace.__new__(native.NativeGDNWorkspace)
    grp = native.GroupRows(4, 8, "cpu")
    grp.in_real_step = True
    grp.prefill_host = ([1], [0, 4], [False])
    grp.step_shared = {"stale": True}
    v2_ws.groups = {0: grp}
    v2_ws.step = {"req0": (1, 0, 4)}
    v2_runner._qwen35_gdn_workspace = v2_ws

    with pytest.raises(RuntimeError, match="injected v2 execute failure"):
        v2_runner.execute_model(SimpleNamespace(scheduled_cached_reqs=None))

    assert v2_ws.step == {}
    assert grp.in_real_step is False
    assert grp.prefill_host is None
    assert grp.step_shared is None


# ---------------------------------------------------------------------------
# 6. P0-1, P1-6 & P2-12 CPU contracts
# ---------------------------------------------------------------------------


def test_qwen35_fa4_plan_no_pinned_async_race_and_reuses_device_query_start_loc() -> None:
    """Verify Qwen35FA4PagedAttention avoids pinned async staging races and reuses device cu_q."""
    from invariant_kernel.integrations.vllm.backends.qwen35_fa4 import (
        Qwen35FA4PagedAttention,
    )

    src_path = (
        REPO_ROOT
        / "src"
        / "invariant_kernel"
        / "integrations"
        / "vllm"
        / "backends"
        / "qwen35_fa4.py"
    )
    tree = parse_ast_cached(src_path)
    upload_fn = next(
        n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == "_upload_i32"
    )
    for sub in ast.walk(upload_fn):
        if isinstance(sub, ast.keyword) and sub.arg in {"non_blocking", "pin_memory"}:
            assert not (isinstance(sub.value, ast.Constant) and sub.value.value is True), (
                f"qwen35_fa4._upload_i32 must not pass {sub.arg}=True (async staging overwrite race)"
            )

    dev = torch.device("cpu")
    fe = Qwen35FA4PagedAttention(dev, 64, workspace_bytes=4096)
    assert not hasattr(fe, "_cu_q_host")
    assert not hasattr(fe, "_seqused_q_host")

    # 1. Contiguous pure prefill reuses qo_indptr_dev directly (zero H2D).
    cu_cpu = torch.tensor([0, 32, 96], dtype=torch.int32)
    cu_dev = torch.tensor([0, 32, 96], dtype=torch.int32)
    bt = torch.zeros((2, 2), dtype=torch.int32)
    sl = torch.tensor([32, 64], dtype=torch.int32)
    fe.plan(cu_cpu, bt, seq_lens_cpu=sl, seq_lens=sl, qo_indptr_dev=cu_dev)
    assert fe._mode == "prefill"
    assert fe._prefill_cu_q is cu_dev

    # 2. Mixed batch with prefill at start (pt0 == 0) slices qo_indptr_dev directly.
    mix_cu_cpu = torch.tensor([0, 32, 96, 97, 98], dtype=torch.int32)
    mix_cu_dev = torch.tensor([0, 32, 96, 97, 98], dtype=torch.int32)
    mix_bt = torch.zeros((4, 2), dtype=torch.int32)
    mix_sl = torch.tensor([32, 64, 64, 64], dtype=torch.int32)
    fe.plan(mix_cu_cpu, mix_bt, seq_lens_cpu=mix_sl, seq_lens=mix_sl, qo_indptr_dev=mix_cu_dev)
    assert fe._mode == "mixed"
    assert fe._prefill_cu_q.data_ptr() == mix_cu_dev.data_ptr()
    assert fe._prefill_cu_q.tolist() == [0, 32, 96]

    # 3. Mixed batch with prefill after decode (pt0 > 0) uploads rebased slice synchronously.
    mix2_cu = torch.tensor([0, 1, 2, 34, 98], dtype=torch.int32)
    fe.plan(mix2_cu, mix_bt, seq_lens_cpu=mix_sl, seq_lens=mix_sl, qo_indptr_dev=mix2_cu)
    assert fe._mode == "mixed"
    assert fe._prefill_cu_q.tolist() == [0, 32, 96]


def test_run_varlen_paged_virtual_broadcast_guard_and_gate_dtype_cache_key() -> None:
    """Verify P1-6: stride-0 broadcast tensors bypass fast caches and gate cache keys by dtype."""
    runtime_path = KERNELS_ROOT / "qwen35" / "fa4" / "runtime.py"
    src = read_text_cached(runtime_path)
    tree = parse_ast_cached(runtime_path)
    fn_src = {
        n.name: ast.get_source_segment(src, n) or ""
        for n in ast.walk(tree)
        if isinstance(n, ast.FunctionDef)
    }
    for name in ("_launch_varlen_paged_virtual", "_apply_output_gate"):
        assert "0 in t.stride()" in fn_src[name], (
            f"{name} must reject stride-0 broadcast tensors from fast caches"
        )
    assert "(dev_idx, output.dtype)" in fn_src["_apply_output_gate"], (
        "_apply_output_gate must include output.dtype in _GATE_FAST_CACHE key"
    )


def test_arch_sm_count_caches_per_device_and_handles_cpu(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify ``kernels/common/arch.sm_count`` returns 0 on CPU and caches per CUDA device."""
    assert common_arch.sm_count("cpu") == 0
    assert common_arch.sm_count(torch.zeros(1)) == 0

    calls: list[int] = []
    monkeypatch.setattr(common_arch, "_SM_COUNTS", {})
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)

    def _fake_props(idx: int):
        calls.append(idx)
        return SimpleNamespace(multi_processor_count=148 if idx == 0 else 132)

    monkeypatch.setattr(torch.cuda, "get_device_properties", _fake_props)
    assert common_arch.sm_count(torch.device("cuda", 0)) == 148
    assert common_arch.sm_count(0) == 148
    assert common_arch.sm_count(None) == 148
    assert common_arch.sm_count("cuda:1") == 132
    assert common_arch.sm_count(1) == 132
    assert calls == [0, 1]


# ---------------------------------------------------------------------------
# 7. Gemma 4 Gemma4FA4PagedAttention async staging & stateless dynamic guards
# ---------------------------------------------------------------------------


def test_gemma4_fa4_plan_no_pinned_async_race_no_plan_lru_and_batches_mixed_decode(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Gemma4FA4PagedAttention forbids async pinned staging, OrderedDict plan LRU, and batches mixed decodes."""
    from invariant_kernel.integrations.vllm.backends.gemma4_fa4 import (
        Gemma4FA4PagedAttention,
    )

    src_path = (
        REPO_ROOT
        / "src"
        / "invariant_kernel"
        / "integrations"
        / "vllm"
        / "backends"
        / "gemma4_fa4.py"
    )
    src = read_text_cached(src_path)
    tree = parse_ast_cached(src_path)
    assert "OrderedDict" not in src, "gemma4_fa4.py must not retain a shape-keyed OrderedDict plan LRU"
    for node in ast.walk(tree):
        if isinstance(node, ast.keyword) and node.arg in {"non_blocking", "pin_memory"}:
            assert not (isinstance(node.value, ast.Constant) and node.value.value is True), (
                f"gemma4_fa4.py:{node.lineno} must not pass {node.arg}=True (async staging overwrite race)"
            )
        if isinstance(node, ast.Attribute) and node.attr in {"plans", "_plans"}:
            pytest.fail(f"gemma4_fa4.py:{node.lineno} defines forbidden plan cache attribute {node.attr!r}")

    monkeypatch.setattr(torch.cuda, "is_current_stream_capturing", lambda: False)
    ws = torch.empty((4096,), dtype=torch.uint8)
    fe = Gemma4FA4PagedAttention(torch.device("cpu"), ws)
    assert not hasattr(fe, "plans")
    assert not hasattr(fe, "_plans")

    # 1. Dynamic plan reuses grow-only device buffers across changing shapes and uploads synchronously.
    table1 = torch.tensor([[0, 1], [2, 3]], dtype=torch.int32)
    fe.plan((0, 17, 33), (64, 32), table1, 32)
    t_buf_ptr = fe._table_buf.data_ptr()
    q_buf_ptr = fe._usedq_buf.data_ptr()
    k_buf_ptr = fe._usedk_buf.data_ptr()
    assert fe.usedq.tolist() == [17, 16]
    assert fe.usedk.tolist() == [64, 32]

    # Device lengths_device and query_starts_device validation rejects wrong shapes.
    with pytest.raises(ValueError, match="Invalid FA4 device KV lengths"):
        fe.plan((0, 17, 33), (64, 32), table1, 32, lengths_device=torch.zeros(3, dtype=torch.int32))
    with pytest.raises(ValueError, match="Invalid FA4 device query boundaries"):
        fe.plan((0, 17, 33), (64, 32), table1, 32, query_starts_device=torch.zeros(2, dtype=torch.int32))

    # 2. Mixed batch (1 prefill + 2 decodes) reuses grow-only buffers and collapses decodes into 1 launch.
    table2 = torch.tensor([[0, 1, 2], [3, 4, 0], [5, 0, 0]], dtype=torch.int32)
    fe.plan(
        (0, 17, 18, 19),
        (65, 64, 32),
        table2,
        32,
        lengths_device=torch.tensor([65, 64, 32], dtype=torch.int32),
        query_starts_device=torch.tensor([0, 17, 18, 19], dtype=torch.int32),
    )
    assert fe._table_buf.data_ptr() == t_buf_ptr
    assert fe._usedq_buf.data_ptr() == q_buf_ptr
    assert fe._usedk_buf.data_ptr() == k_buf_ptr
    assert fe._prefill_rows == [0]
    assert fe._decode_contig == (17, 19)

    calls: list[tuple[tuple[int, ...], tuple[int, ...], list[int], int]] = []

    def _fake_run(q, k, v, out, row_table, uq, uk, capacity):
        calls.append((tuple(q.shape), tuple(row_table.shape), uk.tolist(), capacity))
        return out, torch.zeros((q.shape[0], 16, q.shape[1]), dtype=torch.float32)

    monkeypatch.setattr(fe, "_run", _fake_run)
    q = torch.empty((19, 16, 512), dtype=torch.bfloat16)
    kv = torch.empty((6, 32, 2, 512), dtype=torch.bfloat16)
    out = torch.empty_like(q)
    _, lse = fe.run(q, kv, kv, output=out)
    assert lse.shape == (19, 16)
    assert calls == [
        ((1, 17, 16, 512), (1, 3), [65], 96),
        ((2, 1, 16, 512), (2, 2), [64, 32], 64),
    ]


# ---------------------------------------------------------------------------
# 8. Qwen3.8 model_state.py V2 slot / block-table / metadata bounds
# ---------------------------------------------------------------------------


def test_qwen38_model_state_v2_slot_and_metadata_bounds(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify Qwen3.8 ModelState enforces V2 slot bounds, align block-size checks, and metadata sizing."""
    from types import ModuleType

    from invariant_kernel.integrations.vllm.qwen3_8.model_state import (
        _rewrite_one_gdn_metadata,
        build_qwen38_invariant_model_state_cls,
    )

    # Part A: _rewrite_one_gdn_metadata bounds on state-index buffer and prefill slice.
    small_buf = torch.zeros(2, dtype=torch.int32)
    md_small = SimpleNamespace(
        num_decodes=3,
        num_prefills=0,
        spec_sequence_masks=None,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=small_buf,
        prefill_state_indices=None,
    )
    with pytest.raises(RuntimeError, match="smaller than its live rows"):
        _rewrite_one_gdn_metadata(md_small, torch.tensor([1, 2, 3], dtype=torch.int32))

    md_bad_pf = SimpleNamespace(
        num_decodes=1,
        num_prefills=2,
        spec_sequence_masks=None,
        spec_state_indices_tensor=None,
        non_spec_state_indices_tensor=torch.zeros(4, dtype=torch.int32),
        prefill_state_indices=torch.zeros(1, dtype=torch.int32),
    )
    with pytest.raises(RuntimeError, match="prefill state-index shape changed"):
        _rewrite_one_gdn_metadata(md_bad_pf, torch.tensor([1, 2, 3], dtype=torch.int32))

    # Part B: Qwen38InvariantModelState.add_request V2 slot and align block-size bounds.
    for pkg in (
        "vllm.models",
        "vllm.models.qwen4_exp",
        "vllm.models.qwen4_exp.nvidia",
    ):
        mod = ModuleType(pkg)
        mod.__path__ = []
        monkeypatch.setitem(sys.modules, pkg, mod)

    class _FakeBaseState:
        def __init__(self, model) -> None:
            self.model = model
            self.max_num_reqs = 4
            self._align_mode = False
            self.cache_config = SimpleNamespace(mamba_block_size=64)
            self._mamba_state_idx_gpu = torch.zeros(4, dtype=torch.int32)

        def add_request(self, req_index: int, new_req_data) -> None:
            return None

        def remove_request(self, req_id: str) -> None:
            return None

    ms_mod = ModuleType("vllm.models.qwen4_exp.nvidia.model_state")
    ms_mod.Qwen4ExpModelState = _FakeBaseState
    monkeypatch.setitem(sys.modules, ms_mod.__name__, ms_mod)

    gdn_cls = type("QwenGatedDeltaNetAttention", (), {})
    layers = []
    for idx in range(36):
        layer = gdn_cls()
        layer.prefix = f"layers.{idx}.gdn"
        layers.append(layer)
    model = SimpleNamespace(modules=lambda: iter(layers))

    state_cls = build_qwen38_invariant_model_state_cls()
    state = state_cls(model)

    # Out-of-bounds req_index (<0 or >= max_num_reqs) fails closed.
    with pytest.raises(RuntimeError, match="exceeds max_num_seqs"):
        state.add_request(-1, SimpleNamespace(req_id="neg", num_computed_tokens=0))
    with pytest.raises(RuntimeError, match="exceeds max_num_seqs"):
        state.add_request(4, SimpleNamespace(req_id="oob", num_computed_tokens=0))

    # Slot reuse before release and request moving between slots both fail closed.
    state.add_request(0, SimpleNamespace(req_id="req_a", num_computed_tokens=0))
    with pytest.raises(RuntimeError, match="reused before release"):
        state.add_request(0, SimpleNamespace(req_id="req_b", num_computed_tokens=0))
    with pytest.raises(RuntimeError, match="moved between state indices"):
        state.add_request(1, SimpleNamespace(req_id="req_a", num_computed_tokens=0))

    # Align mode requires positive mamba_block_size before indexing block table column.
    state._align_mode = True
    state.cache_config = SimpleNamespace(mamba_block_size=0)
    with pytest.raises(RuntimeError, match="Mamba block size"):
        state.add_request(2, SimpleNamespace(req_id="req_c", num_computed_tokens=128))


# ---------------------------------------------------------------------------
# 9. Shared V2 0-ULP sampler extraction & V2 prompt_logprobs fail-closed guard
# ---------------------------------------------------------------------------


def test_v2_sampler_shared_extraction_and_prompt_logprobs_fail_closed() -> None:
    """Verify Qwen3.5/Qwen3.8/Gemma 4 share sampling_v2 and V2 prompt_logprobs fails closed."""
    from invariant_kernel.integrations.vllm import sampling_v2
    from invariant_kernel.integrations.vllm.qwen3_5 import sampling as q35_sampling

    # 1. Verify Qwen3.5 delegates cleanly to sampling_v2 with zero duplicated V2 Triton/wrapper code.
    q35_src = read_text_cached(
        REPO_ROOT
        / "src"
        / "invariant_kernel"
        / "integrations"
        / "vllm"
        / "qwen3_5"
        / "sampling.py"
    )
    assert "@triton.jit" not in q35_src, "qwen3_5/sampling.py must delegate exact temperature kernel to sampling_v2"
    assert "from invariant_kernel.integrations.vllm.sampling_v2 import" in q35_src
    assert issubclass(q35_sampling.Qwen35V2Sampler, sampling_v2.InvariantV2Sampler)

    # 2. Verify all three model presets carry exact per-model arithmetic parameters.
    cfg_q35 = sampling_v2.get_v2_sampler_config("qwen35")
    cfg_q38 = sampling_v2.get_v2_sampler_config("qwen38")
    cfg_g4 = sampling_v2.get_v2_sampler_config("gemma4")
    assert (cfg_q35.vocab_size, cfg_q35.max_contiguous_4, cfg_q35.scalar_topk_when_single) == (248_320, True, True)
    assert (cfg_q38.vocab_size, cfg_q38.max_contiguous_4, cfg_q38.scalar_topk_when_single) == (248_320, False, False)
    assert (cfg_g4.vocab_size, cfg_g4.use_gemma4_log_softmax, cfg_g4.suppress_token_ids) == (
        262_144,
        True,
        (258880, 258884),
    )

    # 3. InvariantV2Sampler.add_request fails closed when prompt_logprobs is requested without a wired 0-ULP worker.
    added: list[int] = []

    class _FakeBaseSampler:
        def __init__(self) -> None:
            self.use_flashinfer = True
            self.sampling_states = SimpleNamespace(
                temperature=SimpleNamespace(np=np.ones(4, dtype=np.float32), gpu=None)
            )

        def add_request(self, req_idx: int, sampling_params) -> None:
            added.append(req_idx)

    for model_name in ("qwen35", "qwen38", "gemma4"):
        base = _FakeBaseSampler()
        wrapped = sampling_v2.wrap_v2_sampler(base, config=model_name)
        assert base.use_flashinfer is False
        assert getattr(base.sampling_states, "_invariant_exact_temp_installed", False) is True

        # Normal request (no prompt_logprobs) succeeds.
        wrapped.add_request(
            0, SimpleNamespace(prompt_logprobs=None, prompt_logprob_token_ids=None)
        )
        # prompt_logprobs or prompt_logprob_token_ids fails closed!
        with pytest.raises(RuntimeError, match="prompt_logprobs"):
            wrapped.add_request(
                1, SimpleNamespace(prompt_logprobs=0, prompt_logprob_token_ids=None)
            )
        with pytest.raises(RuntimeError, match="prompt_logprobs"):
            wrapped.add_request(
                2,
                SimpleNamespace(
                    prompt_logprobs=None,
                    prompt_logprob_token_ids=np.array([[1, 2]], dtype=np.int64),
                ),
            )

    assert added == [0, 0, 0]

    # 4. Wiring InvariantV2PromptLogprobsWorker unlocks add_request but still fails closed on non-0-ULP paths.
    base_sampler = _FakeBaseSampler()
    wrapped_sampler = sampling_v2.wrap_v2_sampler(base_sampler, config="qwen38")
    fake_prompt_worker = SimpleNamespace(
        logprobs_mode="raw_logprobs",
        token_id_scores={
            "req0": SimpleNamespace(
                token_ids=torch.tensor([[1, 2]], dtype=torch.int64),
                pad=torch.tensor([[False, False]]),
                start=0,
                scores=None,
            )
        },
    )
    wrapped_worker = sampling_v2.wrap_v2_prompt_logprobs_worker(
        fake_prompt_worker, config="qwen38", sampler=wrapped_sampler
    )
    wrapped_sampler.add_request(
        3, SimpleNamespace(prompt_logprobs=1, prompt_logprob_token_ids=None)
    )
    assert added[-1] == 3

    # Running wrapped prompt_logprobs worker on CPU (non-SM100 / non-0-ULP) MUST raise RuntimeError.
    fake_batch = SimpleNamespace(
        req_ids=["req0"],
        idx_mapping_np=np.array([0], dtype=np.intp),
        num_computed_prefill_tokens_np=np.array([0], dtype=np.int32),
        num_scheduled_tokens=np.array([2], dtype=np.int32),
        prefill_len_np=np.array([2], dtype=np.int32),
        query_start_loc_np=np.array([0, 2], dtype=np.int32),
    )
    with pytest.raises(RuntimeError, match="0-ULP"):
        wrapped_worker.compute_prompt_token_id_logprobs(
            logits_fn=lambda h: torch.zeros((h.shape[0], 248_320), dtype=torch.float32),
            hidden_states=torch.zeros((2, 8), dtype=torch.float32),
            input_batch=fake_batch,
            prompt_lens=np.array([2], dtype=np.int32),
        )

    # strict_0ulp=True on wrong vocab size also fails closed cleanly.
    with pytest.raises(RuntimeError, match="0-ULP"):
        sampling_v2.compute_invariant_v2_token_logprobs(
            torch.zeros((2, 16), dtype=torch.float32),
            torch.zeros((2, 1), dtype=torch.int64),
            config=cfg_g4,
            strict_0ulp=True,
        )
