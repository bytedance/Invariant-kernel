# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Skip, rather than fail, when an optional runtime dependency is absent.

Twenty-one test modules already call `pytest.importorskip` for these packages,
but the rest reach them indirectly - through a repository module, a tool under
`tools/`, or a fixture - where an explicit guard would have to be repeated at
every call site. `verl` and `vllm` are not in the `test` extra because they pull
a full GPU stack, so a plain `pip install -e '.[test]'` legitimately lacks them.

Only the names below are converted, and only when the failure is a
`ModuleNotFoundError` naming that exact module: an import error inside this
project's own code still fails the run.
"""
from pathlib import Path
import re
import sys

import pytest

_TESTS_DIR = Path(__file__).resolve().parent
_BOUNDARY_SUBDIRS = frozenset({"kernels", "trainer", "vllm", "verl", "contracts"})


class _GuardedTestsFinder:
    """Prevent tests/<boundary>/ directories from acting as top-level namespace packages."""

    def __init__(self, inner):
        self._inner = inner

    def find_spec(self, fullname, target=None):
        if fullname in _BOUNDARY_SUBDIRS:
            return None
        return self._inner.find_spec(fullname, target)

    def invalidate_caches(self):
        self._inner.invalidate_caches()

    def __getattr__(self, name):
        return getattr(self._inner, name)


def _install_tests_subdir_namespace_guard() -> None:
    """Guard ``tests/`` on ``sys.path`` so ``tests/{vllm,verl}/`` never shadow upstream packages."""
    for entry in list(sys.path):
        try:
            if Path(entry).resolve() != _TESTS_DIR:
                continue
        except OSError:
            continue
        finder = sys.path_importer_cache.get(entry)
        if finder is None:
            for hook in sys.path_hooks:
                try:
                    finder = hook(entry)
                    break
                except ImportError:
                    continue
        if finder is not None and not isinstance(finder, _GuardedTestsFinder):
            sys.path_importer_cache[entry] = _GuardedTestsFinder(finder)


_install_tests_subdir_namespace_guard()

OPTIONAL_RUNTIME_MODULES = frozenset({
    "verl", "vllm", "veomni", "transformers", "tokenizers", "cloudpickle", "omegaconf",
    "flash_attn", "flashinfer", "cutlass", "quack", "deep_gemm", "triton",
    "cuda", "PIL", "pyarrow", "tensordict", "transfer_queue", "mathruler", "datasets",
})

_MISSING = re.compile(r"ModuleNotFoundError: No module named '([\w.]+)'")


def _missing_optional_from_exception(excinfo):
    if excinfo is None:
        return None
    error = excinfo.value
    while error is not None:
        if isinstance(error, ModuleNotFoundError):
            root = (error.name or "").split(".")[0]
            if root in OPTIONAL_RUNTIME_MODULES:
                return root
        error = error.__cause__ or error.__context__
    return None


def _missing_optional_from_longrepr(longrepr):
    for name in _MISSING.findall(str(longrepr)):
        root = name.split(".")[0]
        if root in OPTIONAL_RUNTIME_MODULES:
            return root
    return None


def _as_skip(report, path, name):
    report.outcome = "skipped"
    report.longrepr = (str(path), None, f"Skipped: optional dependency {name!r} is not installed")


@pytest.hookimpl(hookwrapper=True)
def pytest_runtest_makereport(item, call):
    outcome = yield
    report = outcome.get_result()
    if report.failed:
        name = _missing_optional_from_exception(call.excinfo)
        if name is not None:
            _as_skip(report, item.fspath, name)


@pytest.hookimpl(hookwrapper=True)
def pytest_make_collect_report(collector):
    outcome = yield
    report = outcome.get_result()
    if report.outcome == "failed":
        name = _missing_optional_from_longrepr(report.longrepr)
        if name is not None:
            _as_skip(report, collector.fspath, name)
            report.result = []


# ---------------------------------------------------------------------------
# Orthogonal boundary markers: deterministic module-filename classifier.
#
# Every test file under tests/ is deterministically classified into one or more
# orthogonal boundaries (`kernel`, `trainer`, `vllm`, `verl`, `contract`) while
# preserving any explicit markers and leaving resource/tier markers (`gpu`,
# `sm100`, `full`, `e2e`, `gate1`, `gate2`, `tools`, `stack`) untouched.
# ---------------------------------------------------------------------------

BOUNDARY_MARKERS: frozenset[str] = frozenset({
    "kernel",
    "trainer",
    "vllm",
    "verl",
    "contract",
})

ARCH_GPU_MARKERS: frozenset[str] = frozenset({
    "blackwell",
    "hopper",
    "sm90",
    "sm100",
    "sm100_only",
    "sm103",
})

_SM_TO_FAMILY_MARKER: dict[int, str] = {
    90: "hopper",
    100: "blackwell",
    103: "blackwell",
}

# Regex patterns matched against the test module stem (filename without `.py`).
# A module may match multiple boundaries when it verifies a cross-boundary seam.
_BOUNDARY_PATTERNS: dict[str, tuple[re.Pattern[str], ...]] = {
    "kernel": (
        re.compile(
            r"(?:^|_)(?:"
            r"sm100|sm103|sm90|cute|fa4|swa|"
            r"linear_parity|linear_core|controlled_linear_providers|"
            r"rms_norm|rms_backward|"
            r"rope_cached_pair|rope_direct|rope_backward|"
            r"fused_mlp_activation|fused_head|head_logsumexp|"
            r"selected_logprob_backward|selected_softmax_backward|"
            r"moe_capacity_bounds|moe_routing|swiglu_moe|complete_moe|moe_f_contract|"
            r"gated_residual_sm100|gated_norm_stats|"
            r"plus1_eligibility|model_plus1_pdf|"
            r"attention_projection|vision_patch|stable_router_gradient|"
            r"kbench_baseline|kernel_benchmark|precompile_kernels|"
            r"qsa_contract|qsa_cutoff_ties|qsa_sm100_opt|"
            r"gdn_conv_bwd|gdn_cute|gdn_decode_output|gdn_prefill|gdn_sm100|gdn_training_matrix|qwen38_gdn"
            r")(?:_|$)"
        ),
    ),
    "trainer": (
        re.compile(
            r"(?:^|_)(?:"
            r"veomni|fsdp|sequence_packing|chunked_output|forward_rows|"
            r"activation_offload|memory_reductions|installation_lifecycle|"
            r"moe_optimization_installers|native_schedule_moe|memory_efficient_moe|"
            r"moe_default_backward|moe_cute_integration|"
            r"direct_rope_integration|fused_vision_rms_installation|"
            r"vision_fa4|vision_worker_integration|vision_patch|"
            r"training_split_qkv|training_vision|gdn_training_matrix|"
            r"hf_contract|qsa_training|qsa_saved_route|"
            r"attention_backward|native_backward|rms_backward|rope_backward|"
            r"selected_logprob_backward|selected_softmax_backward|"
            r"stable_router_gradient|attention_optimization_swa_backward|"
            r"attention_optimization_cute_swa_backward|"
            r"logprob_policy|logprob_contract|rl_output_policy|old_logprob|"
            r"phase_residency|precision|model_plus1_pdf|"
            r"fused_head|fused_mlp_activation|fused_swa|"
            r"controlled_linear_providers|complete_moe|"
            r"gdn_conv_bwd_autotune_pin|gated_norm_stats|"
            r"qwen35_integration_contract|qwen38_attention_projection_contract|"
            r"wrapper_320k_capacity|model_onboarding|e2e_tiny_model_lifecycle"
            r")(?:_|$)"
        ),
    ),
    "vllm": (
        re.compile(
            r"(?:^|_)(?:"
            r"vllm|v2_runner|dynamic_batching|"
            r"prefix_cache|prefix_manager|partial_tail_guard|"
            r"native_gdn|native_cache_config|gdn_runtime_storage|gdn_decode_output|"
            r"paged_swa|varlen_paged|"
            r"attention_optimization_routes|attention_optimization_workspace|"
            r"moe_stream_policy|moe_plugin|"
            r"rollout_scheduler|rollout_sampling|video_frontend|"
            r"gate3_native_default|model_gate_build|"
            r"qwen38_gdn_contract|qwen38_qsa_contract|"
            r"complete_moe|controlled_linear_providers|"
            r"qwen35_integration_contract|wrapper_320k_capacity|"
            r"e2e_tiny_model_lifecycle"
            r")(?:_|$)"
        ),
    ),
    "verl": (
        re.compile(
            r"(?:^|_)(?:"
            r"verl|rl|reward|geo3k|"
            r"e2e_tiny_model_lifecycle|old_logprob|publication|"
            r"native_sleep|phase_residency|activation_offload|"
            r"rollout_sampling|rollout_scheduler|model_onboarding|"
            r"qwen35_integration_contract|qwen35_fsdp_precision|qwen38_precision|"
            r"3arm_suite_kit|veomni_qwen38_adapter"
            r")(?:_|$)"
        ),
    ),
    "contract": (
        re.compile(
            r"(?:^|_)(?:"
            r"contracts?|license_headers|tool_imports_resolve|"
            r"no_legacy_qwen_traps|runtime_validation|"
            r"kernel_benchmark|kbench_baseline|"
            r"precompile_kernels_cli|init_rl_node_cli|launch_rl_job_cli|prepare_rl_assets|"
            r"prepare_vllm_release|"
            r"upstream_abi|model_onboarding|wrapper_320k_capacity|"
            r"docs_and_reuse|review_anti_regression|kernel_registry|"
            r"vllm_compilation_policy|rl_entry_and_configs|rl_gate1|"
            r"3arm_suite_kit|veomni_qwen38_adapter"
            r")(?:_|$)"
        ),
    ),
}


_DIR_TO_BOUNDARY: dict[str, str] = {
    "kernels": "kernel",
    "trainer": "trainer",
    "vllm": "vllm",
    "verl": "verl",
    "contracts": "contract",
}


def classify_test_module(path: str | Path) -> frozenset[str]:
    """Return the deterministic boundary markers for a test module path or filename.

    Assigns the primary boundary from the parent subdirectory under ``tests/``
    (``kernels`` -> ``kernel``, ``trainer`` -> ``trainer``, ``vllm`` -> ``vllm``,
    ``verl`` -> ``verl``, ``contracts`` -> ``contract``) and merges any secondary
    cross-boundary markers matched by ``_BOUNDARY_PATTERNS``.
    """
    p = Path(path)
    stem = p.stem
    marks: set[str] = {
        boundary
        for boundary, patterns in _BOUNDARY_PATTERNS.items()
        if any(pattern.search(stem) for pattern in patterns)
    }
    try:
        rel_parts = p.resolve().relative_to(_TESTS_DIR).parts
    except ValueError:
        rel_parts = p.parts
    for part in rel_parts[:-1]:
        if part in _DIR_TO_BOUNDARY:
            marks.add(_DIR_TO_BOUNDARY[part])
            break
    return frozenset(marks)


def _resolve_applicable_arch_markers(arch_opt: str) -> frozenset[str] | None:
    """Resolve ``--arch`` into the set of compatible ``sm*`` markers via ``arch_profiles`` fallback chain."""
    if not arch_opt or arch_opt == "all":
        return None
    if arch_opt == "auto":
        try:
            from invariant_kernel.kernels.common import arch as _ik_arch

            cap = _ik_arch.sm_capability()
            target_sm = int(cap[0]) * 10 + int(cap[1])
        except Exception:
            return None
    else:
        target_sm = int(arch_opt.removeprefix("sm"))
    try:
        from invariant_kernel.kernels.common import arch as _ik_arch

        chain = _ik_arch.fallback_chain(target_sm)
    except Exception:
        chain = ()
    effective = chain if chain else (target_sm,)
    markers = {f"sm{s}" for s in effective}
    if target_sm == 100:
        markers.add("sm100_only")
    fam = _SM_TO_FAMILY_MARKER.get(target_sm)
    if fam is not None:
        markers.add(fam)
    return frozenset(markers)


@pytest.hookimpl(tryfirst=True)
def pytest_collection_modifyitems(config, items):
    """Attach orthogonal boundary markers, imply ``gpu`` for ``sm*``, and apply ``--arch`` filtering."""
    for item in items:
        item_path = Path(str(getattr(item, "path", item.fspath)))
        all_names = {mark.name for mark in item.iter_markers()}
        existing = all_names & BOUNDARY_MARKERS
        for boundary in sorted(classify_test_module(item_path) - existing):
            item.add_marker(getattr(pytest.mark, boundary))
        if (all_names & ARCH_GPU_MARKERS) and "gpu" not in all_names:
            item.add_marker(pytest.mark.gpu)

    arch_opt = config.getoption("--arch", default="all") if config is not None else "all"
    applicable = _resolve_applicable_arch_markers(arch_opt)
    if applicable is None:
        return
    kept = []
    deselected = []
    for item in items:
        item_arch = {mark.name for mark in item.iter_markers()} & ARCH_GPU_MARKERS
        if not item_arch or (item_arch & applicable):
            kept.append(item)
        else:
            deselected.append(item)
    if deselected:
        config.hook.pytest_deselected(items=deselected)
        items[:] = kept


# ---------------------------------------------------------------------------
# The contract tier: a skipped gate is not a passed gate.
#
# Most of this suite's skips are legitimate - the GPU stack and a CUDA device are
# absent by design in the CPU environment CI builds. What is not legitimate is a
# test that quietly starts skipping, because `pytest -q` prints that in the same
# green as a pass. Under --contract a skip is compared against the recorded pairs
# in expected_skips.txt: a new one fails the run, a recorded one that did not
# happen does not (on a GPU host the device skips disappear).
# ---------------------------------------------------------------------------
_TESTS = Path(__file__).parent
_EXPECTED_SKIPS = _TESTS / "expected_skips.txt"
_XDIST_OBSERVED_SKIPS_KEY = "contract_observed_skips"

_observed_skips: set[tuple[str, str]] = set()


def _is_xdist_worker(config) -> bool:
    """Return True when running inside a pytest-xdist worker process."""
    return hasattr(config, "workerinput")


def pytest_addoption(parser):
    parser.addoption("--contract", action="store_true",
                     help="Contract tier: a skip not recorded in expected_skips.txt fails the run.")
    parser.addoption("--update-expected-skips", action="store_true",
                     help="Rewrite expected_skips.txt from this run. Use when a new skip is intended.")
    parser.addoption("--arch", action="store", default="all",
                     choices=("all", "auto", "sm90", "sm100", "sm103"),
                     help="Run tests applicable to one target GPU arch (respects fallback_chain; deselects disjoint sm* tests).")


def pytest_sessionstart(session):
    del session
    _observed_skips.clear()


def _listed(path):
    if not path.is_file():
        return frozenset()
    return frozenset(line.strip() for line in path.read_text().splitlines()
                     if line.strip() and not line.startswith("#"))


def _expected_pairs():
    pairs = set()
    for line in _listed(_EXPECTED_SKIPS):
        module, _, reason = line.partition("\t")
        pairs.add((module.strip(), reason.strip()))
    return pairs


def _skip_reason(report):
    longrepr = report.longrepr
    if isinstance(longrepr, tuple) and len(longrepr) == 3:
        return str(longrepr[2]).replace("Skipped: ", "").strip()
    return str(longrepr).replace("Skipped: ", "").strip()


def _observe(report):
    if report.skipped:
        _observed_skips.add((report.nodeid.split("::")[0], _skip_reason(report)))


def pytest_runtest_logreport(report):
    _observe(report)


def pytest_collectreport(report):
    _observe(report)


@pytest.hookimpl(optionalhook=True)
def pytest_testnodedown(node, error):
    """Merge worker-observed skips (including collection skips) into the controller."""
    del error
    workeroutput = getattr(node, "workeroutput", None)
    if not hasattr(workeroutput, "get"):
        return
    for entry in workeroutput.get(_XDIST_OBSERVED_SKIPS_KEY, ()):
        if isinstance(entry, (list, tuple)) and len(entry) == 2:
            module, reason = entry
            _observed_skips.add((str(module), str(reason)))


def pytest_sessionfinish(session, exitstatus):
    del exitstatus
    if _is_xdist_worker(session.config):
        # Workers must never mutate expected_skips.txt or fail --contract on partial
        # skips; forward all observed skips (including collect skips) to the controller.
        workeroutput = getattr(session.config, "workeroutput", None)
        if workeroutput is not None:
            workeroutput[_XDIST_OBSERVED_SKIPS_KEY] = [
                [module, reason] for module, reason in sorted(_observed_skips)
            ]
        return
    if session.config.getoption("--update-expected-skips"):
        header = [line for line in _EXPECTED_SKIPS.read_text().splitlines()
                  if line.startswith("#")] if _EXPECTED_SKIPS.is_file() else []
        body = sorted(f"{module}\t{reason}" for module, reason in _observed_skips)
        _EXPECTED_SKIPS.write_text("\n".join(header + body) + "\n")
        print(f"\nWrote {len(body)} expected-skip pairs to {_EXPECTED_SKIPS}")
        return
    if not session.config.getoption("--contract"):
        return
    unrecorded = sorted(_observed_skips - _expected_pairs())
    if not unrecorded:
        return
    print(f"\nCONTRACT TIER FAILED: {len(unrecorded)} unrecorded skip(s). "
          "A skipped gate is not a passed gate.")
    for module, reason in unrecorded:
        print(f"  {module}: {reason}")
    print("Mark the test for the resource it needs, or record the pair with "
          "--update-expected-skips if the skip is intended.")
    session.exitstatus = 1
