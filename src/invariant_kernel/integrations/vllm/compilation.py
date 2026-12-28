# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Compiler policies for the admitted invariant rollout candidates."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any


_REQUIRED_INDUCTOR_CONFIG: dict[str, object] = {
    "fallback_by_default": False,
    "emulate_precision_casts": True,
    "eager_numerics.division_rounding": True,
}

_TRITON_HOP_FALLBACK_MARKER = "_batch_invariant_gemma4_triton_hop_fallback"
_FX_EXTERN_LIBS_FILTER_MARKER = "_batch_invariant_fx_extern_libs_filter"
_AOT_CACHE_ROLLBACK_MARKER = "_batch_invariant_aot_cache_rollback"

_QWEN35_PIECEWISE_SPLITTING_OPS = (
    "vllm::unified_attention_with_output",
    "vllm::unified_mla_attention_with_output",
    "vllm::mamba_mixer2",
    "vllm::mamba_mixer",
    "vllm::short_conv",
    "vllm::linear_attention",
    "vllm::qwen_gdn_attention_core",
    "vllm::qwen_gdn_attention_core_fused_norm_packed",
    "vllm::gdn_attention_core_xpu",
    "vllm::olmo_hybrid_gdn_full_forward",
    "vllm::sparse_attn_indexer",
    "vllm::rocm_aiter_sparse_attn_indexer",
    "vllm::deepseek_v4_attention",
    "vllm::hpc_rope_norm_forward",
    "vllm::unified_kv_cache_update",
    "vllm::unified_mla_kv_cache_update",
)

_QWEN38_PIECEWISE_SPLITTING_OPS = (
    *_QWEN35_PIECEWISE_SPLITTING_OPS,
    "vllm::qwen4_exp_ple_short_conv",
    "vllm::qwen4_exp_qsa_with_output",
    "vllm::qwen4_exp_qsa_prepare_with_output",
    "vllm::qwen38_qsa_run",
    "vllm::qwen38_ple_start_prefetch",
    "vllm::qwen38_ple_embedding",
    "vllm::qwen38_ple_short_conv",
)

_GLM5_PIECEWISE_SPLITTING_OPS = (
    "vllm::unified_kv_cache_update",
    "vllm::unified_mla_kv_cache_update",
    "vllm::glm5_invariant_indexer",
    "vllm::glm5_invariant_sparse_mla",
)

_INKLING2_PIECEWISE_SPLITTING_OPS = (
    "vllm::unified_kv_cache_update",
    "vllm::inkling2_invariant_attention",
    "vllm::inkling2_invariant_sconv",
)

_DEEPSEEK_V41_PIECEWISE_SPLITTING_OPS = (
    "vllm::unified_kv_cache_update",
    "vllm::unified_mla_kv_cache_update",
    "vllm::deepseek_v41_invariant_attention",
    "vllm::deepseek_v41_invariant_engram_hash",
)


def _align_emulated_precision_libdevice() -> None:
    """Align Triton's ``libdevice_path`` with ``emulate_precision_casts=True`` before cache load.

    PyTorch 2.13 Inductor sets ``triton.knobs.nvidia.libdevice_path`` to the CUDA
    toolkit's ``libdevice.10.bc`` during cold compilation under
    ``emulate_precision_casts=True`` and records its digest in
    ``CompiledFxGraph.extern_libs_key``.  On warm process startup, vLLM calls
    ``CompiledArtifact.load()`` before ``async_compile`` runs, so Triton would
    still point at its bundled ``libdevice.10.bc`` and trigger
    ``FXGraphCacheMiss``.  Calling PyTorch's own helper eagerly aligns both paths.
    """
    import torch

    if not torch.cuda.is_available():
        return
    try:
        from torch._inductor.runtime.compile_tasks import (
            _set_triton_libdevice_path_impl,
        )

        _set_triton_libdevice_path_impl()
    except Exception:
        pass


def _current_triton_extern_libs_key() -> str | None:
    try:
        import torch.utils._triton as triton_utils

        backend = triton_utils.triton_backend()
        return triton_utils._extern_libs_key(backend)
    except Exception:
        return None


def _install_fx_graph_cache_extern_libs_filter() -> None:
    """Filter mismatched ``extern_libs_key`` entries before ``find_guarded_entry`` breaks.

    PyTorch 2.13's ``FxGraphCache._lookup_graph`` validates ``graph.extern_libs_key``
    only *after* ``GuardedCache.find_guarded_entry`` picks the first sorted candidate
    whose shape guards match.  When a shared Inductor cache holds both bundled-libdevice
    and CUDA-toolkit-libdevice entries under the same key, an earlier-sorting mismatched
    file permanently shadows valid entries and forces repeated ``FXGraphCacheMiss`` loops.
    """
    from torch._inductor.codecache import FxGraphCache

    existing = FxGraphCache.__dict__.get("iterate_over_candidates")
    if existing is not None and getattr(
        getattr(existing, "__func__", existing),
        _FX_EXTERN_LIBS_FILTER_MARKER,
        False,
    ):
        return

    base_iterate = FxGraphCache.iterate_over_candidates.__func__

    def _filtered_iterate_over_candidates(
        cls: Any,
        local: bool,
        remote_cache: Any,
        key: str,
    ):
        resolved_current = False
        current_extern_libs_key: str | None = None
        for candidate, content, in_local in base_iterate(cls, local, remote_cache, key):
            candidate_extern_libs_key = getattr(candidate, "extern_libs_key", None)
            if candidate_extern_libs_key is not None:
                if not resolved_current:
                    current_extern_libs_key = _current_triton_extern_libs_key()
                    resolved_current = True
                if current_extern_libs_key != candidate_extern_libs_key:
                    continue
            yield candidate, content, in_local

    setattr(_filtered_iterate_over_candidates, _FX_EXTERN_LIBS_FILTER_MARKER, True)
    FxGraphCache.iterate_over_candidates = classmethod(_filtered_iterate_over_candidates)


def _install_aot_cache_miss_artifact_rollback() -> None:
    """Roll back leaked ``CacheArtifactManager`` entries when ``AOTAutogradCache.try_load`` misses.

    In PyTorch 2.13, ``AOTAutogradCache._lookup`` records the hit entry's pickled bytes
    into ``CacheArtifactManager`` before ``entry.wrap_post_compile`` loads the referenced
    ``FxGraphCache`` artifact.  When ``wrap_post_compile`` raises ``FXGraphCacheMiss``,
    ``try_load`` falls through to recompile and save a fresh entry under the same key.
    Because ``CacheArtifact`` deduplicates by ``(key, content)``, both stale and fresh
    entries survive in ``CacheInfo.aot_autograd_artifacts`` (length 2 != 1), causing
    vLLM's ``is_saveable_2_10`` check to fail with non-serializable artifact errors.
    """
    from torch._functorch._aot_autograd.autograd_cache import AOTAutogradCache
    from torch.compiler._cache import CacheArtifactManager

    existing = AOTAutogradCache.__dict__.get("try_load")
    existing_fn = getattr(existing, "__func__", existing)
    if existing_fn is not None and getattr(existing_fn, _AOT_CACHE_ROLLBACK_MARKER, False):
        return

    base_try_load = AOTAutogradCache.try_load

    def _rollback_recorded_artifacts(
        prev_lens: dict[str, int],
        prev_seen: set[Any],
    ) -> None:
        new_artifacts = CacheArtifactManager._new_cache_artifacts
        for artifact_type in list(new_artifacts.keys()):
            prev_len = prev_lens.get(artifact_type, 0)
            if prev_len == 0:
                del new_artifacts[artifact_type]
            else:
                del new_artifacts[artifact_type][prev_len:]
        seen_artifacts = CacheArtifactManager._seen_artifacts
        for artifact in list(seen_artifacts):
            if artifact not in prev_seen:
                seen_artifacts.discard(artifact)

    def _try_load_with_rollback(*args: Any, **kwargs: Any):
        prev_lens = {
            artifact_type: len(items)
            for artifact_type, items in CacheArtifactManager._new_cache_artifacts.items()
        }
        prev_seen = set(CacheArtifactManager._seen_artifacts)
        try:
            compiled_fn, out_aot_config = base_try_load(*args, **kwargs)
        except Exception:
            _rollback_recorded_artifacts(prev_lens, prev_seen)
            raise
        if compiled_fn is None:
            _rollback_recorded_artifacts(prev_lens, prev_seen)
        return compiled_fn, out_aot_config

    setattr(_try_load_with_rollback, _AOT_CACHE_ROLLBACK_MARKER, True)
    AOTAutogradCache.try_load = staticmethod(_try_load_with_rollback)


def install_gemma4_inductor_compatibility() -> dict[str, object]:
    """Keep Torch's unsupported functional Triton HOP outside Inductor.

    Torch 2.13 exposes ``triton_kernel_wrapper_functional`` to Inductor but
    does not provide a lowering for it.  With vLLM's compilation cache this
    produces a compiled artifact without an AOT-autograd serialization entry.
    Falling back only this HOP is the narrow behavior already used by
    Inductor's lite mode; ordinary ATen regions and all other HOPs remain
    compiled under ``fallback_by_default=False``.

    The adapter is installed only after the exact Gemma 4 model candidate has
    passed its runtime contract, and is idempotent within a worker process.
    """
    import torch
    import torch._inductor.graph as inductor_graph
    import torch._inductor.utils as inductor_utils

    _align_emulated_precision_libdevice()
    _install_fx_graph_cache_extern_libs_filter()
    _install_aot_cache_miss_artifact_rollback()

    graph_decision = inductor_graph.should_fallback_by_default
    utils_decision = inductor_utils.should_fallback_by_default
    graph_installed = bool(
        getattr(graph_decision, _TRITON_HOP_FALLBACK_MARKER, False)
    )
    utils_installed = bool(
        getattr(utils_decision, _TRITON_HOP_FALLBACK_MARKER, False)
    )
    if graph_installed or utils_installed:
        if not (graph_installed and utils_installed):
            raise RuntimeError(
                "partial Gemma 4 Inductor compatibility installation detected"
            )
        return {
            "installed": True,
            "fallback_target": (
                "torch.ops.higher_order.triton_kernel_wrapper_functional"
            ),
        }

    target = torch.ops.higher_order.triton_kernel_wrapper_functional

    def gemma4_fallback_decision(node: Any) -> bool:
        if node.target is target:
            return True
        return utils_decision(node)

    setattr(gemma4_fallback_decision, _TRITON_HOP_FALLBACK_MARKER, True)
    inductor_utils.should_fallback_by_default = gemma4_fallback_decision
    inductor_graph.should_fallback_by_default = gemma4_fallback_decision
    return {
        "installed": True,
        "fallback_target": (
            "torch.ops.higher_order.triton_kernel_wrapper_functional"
        ),
    }


def install_breakable_cudagraph_guard(
    predicate: Callable[[Any], bool],
    *,
    guard_marker: str,
) -> bool:
    """Disable vLLM's breakable-cudagraph downgrade for matching ``VllmConfig`` instances."""
    try:
        from vllm.config.vllm import VllmConfig
    except (ImportError, ModuleNotFoundError):
        return False

    for attr_name in (
        "_uses_breakable_cudagraph_by_default",
        "_uses_breakable_cudagraph_for_batch_invariance",
    ):
        orig = getattr(VllmConfig, attr_name, None)
        if orig is None:
            continue
        existing_guards: frozenset[str] = getattr(
            orig, "_batch_invariant_cg_guards", frozenset()
        )
        if guard_marker in existing_guards or getattr(orig, guard_marker, False):
            continue

        def _make_guarded(
            fn: Callable[[Any], bool],
            prev_guards: frozenset[str],
        ) -> Callable[[Any], bool]:
            def _guarded(self: Any) -> bool:
                if predicate(self):
                    return False
                return fn(self)

            setattr(_guarded, guard_marker, True)
            setattr(_guarded, "_batch_invariant_cg_guards", prev_guards | {guard_marker})
            return _guarded

        setattr(VllmConfig, attr_name, _make_guarded(orig, existing_guards))
    return True


def _build_invariant_compilation_policy(
    requested: Mapping[str, Any] | None,
    *,
    model_label: str,
    cudagraph_mode: str,
    admitted_modes: tuple[str, ...],
    enforce_mode3: bool = True,
    extra_splitting_ops: tuple[str, ...] | None = None,
    default_inductor_passes: Mapping[str, str] | None = None,
) -> dict[str, Any]:
    """Validate and normalize a model-wide invariant Inductor/CUDA-Graph config."""
    if cudagraph_mode not in admitted_modes:
        if len(admitted_modes) == 1:
            modes_desc = admitted_modes[0]
        elif len(admitted_modes) == 2:
            modes_desc = f"{admitted_modes[0]} or {admitted_modes[1]}"
        else:
            modes_desc = f"{', '.join(admitted_modes[:-1])}, or {admitted_modes[-1]}"
        raise RuntimeError(
            f"{model_label} invariant rollout requires {modes_desc} CUDA Graphs; "
            f"found {cudagraph_mode!r}"
        )

    config = dict(requested or {})

    if enforce_mode3:
        supplied_mode = config.get("mode")
        resolved_mode = getattr(supplied_mode, "value", supplied_mode)
        if isinstance(resolved_mode, bool) or resolved_mode not in (None, 3):
            raise RuntimeError(
                f"{model_label} invariant rollout requires VLLM_COMPILE mode=3"
            )
        config["mode"] = 3

    backend = config.get("backend")
    if backend not in (None, "inductor"):
        raise RuntimeError(
            f"{model_label} invariant rollout requires compilation backend=inductor; "
            f"found {backend!r}"
        )
    custom_ops = config.get("custom_ops")
    if custom_ops not in (None, ["all"], ("all",)):
        raise RuntimeError(
            f"{model_label} invariant rollout requires custom_ops=['all']; "
            f"found {custom_ops!r}"
        )

    inductor = dict(config.get("inductor_compile_config") or {})
    for name, required in _REQUIRED_INDUCTOR_CONFIG.items():
        supplied = inductor.get(name, required)
        if supplied != required:
            raise RuntimeError(
                f"{model_label} invariant rollout compiler setting conflicts with "
                f"the qualified policy: {name}={supplied!r}, required {required!r}"
            )
        inductor[name] = required

    if extra_splitting_ops is not None:
        splitting_ops = list(config.get("splitting_ops") or ())
        vllm_attention_ops: tuple[str, ...] = ()
        try:
            from vllm.config.compilation import (
                CompilationConfig as _VllmCompilationConfig,
            )

            vllm_attention_ops = tuple(
                getattr(_VllmCompilationConfig, "_attention_ops", ()) or ()
            )
        except Exception:
            pass
        for op in (*vllm_attention_ops, *extra_splitting_ops):
            if op not in splitting_ops:
                splitting_ops.append(op)
        config["splitting_ops"] = splitting_ops

    if default_inductor_passes:
        passes = dict(config.get("inductor_passes") or {})
        for hook, target in default_inductor_passes.items():
            if hook not in inductor:
                passes.setdefault(hook, target)
        config["inductor_passes"] = passes

    config["backend"] = "inductor"
    config["custom_ops"] = ["all"]
    config["cudagraph_mode"] = cudagraph_mode
    config["inductor_compile_config"] = inductor
    return config


def gemma4_invariant_compilation_config(
    requested: Mapping[str, Any] | None,
    *,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
) -> dict[str, Any]:
    """Return the admitted model-wide Inductor/CUDA-Graph configuration.

    Qualified arithmetic is protected by compile-visible custom-operator
    boundaries in the model integration.  Everything above those boundaries
    remains available to ordinary Inductor graph optimization.  Conflicting
    caller settings fail closed instead of silently selecting eager execution
    or a different arithmetic policy.
    """
    return _build_invariant_compilation_policy(
        requested,
        model_label="Gemma 4",
        cudagraph_mode=cudagraph_mode,
        admitted_modes=("PIECEWISE", "FULL_AND_PIECEWISE"),
        enforce_mode3=True,
        extra_splitting_ops=(),
    )


def qwen35_invariant_compilation_config(
    requested: Mapping[str, Any] | None,
    *,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
) -> dict[str, Any]:
    """Return the Qwen3.5 model-wide Inductor/CUDA-Graph policy.

    Qwen's GDN and gated-attention stateful regions are registered opaque
    custom operators.  Inductor owns residual/model composition around those
    boundaries, and vLLM's outer FULL graph captures the complete uniform
    single-token decode step.  PIECEWISE remains available for dynamic
    prefill/mixed work and as an explicit diagnostic control.
    """
    # The custom gated-attention op encloses vLLM's ordinary attention op, so
    # the latter is no longer visible to the FX partitioner. Preserve the
    # engine's state split set and add our opaque arithmetic boundary. Use
    # vLLM's native custom-pass manager for the MoE add-norm fusion hook.
    return _build_invariant_compilation_policy(
        requested,
        model_label="Qwen3.5",
        cudagraph_mode=cudagraph_mode,
        admitted_modes=("FULL_AND_PIECEWISE", "PIECEWISE"),
        enforce_mode3=True,
        extra_splitting_ops=(
            *_QWEN35_PIECEWISE_SPLITTING_OPS,
            "vllm::qwen35_gated_attention_core",
        ),
        default_inductor_passes={
            "post_grad_custom_post_pass": "invariant_kernel._qwen35_moe_add_norm_pass",
        },
    )


def qwen38_invariant_compilation_config(
    requested: Mapping[str, Any] | None,
    *,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
) -> dict[str, Any]:
    """Return the Qwen3.8 model-wide Inductor/CUDA-Graph policy.

    Qualified 0-ULP arithmetic (SM100 Linear, RowParallel K-tree, GR glue/PDL,
    GDN core/gated norm, QSA, PLE embedding/short-conv, and complete MoE) is
    protected by opaque custom-operator boundaries.  Inductor fuses surrounding
    pointwise/view/gate glue under ``VLLM_COMPILE (mode=3)`` with eager-numerics
    rounding, while ``FULL_AND_PIECEWISE`` captures uniform FULL decode steps
    and piecewise prefill/mixed subgraphs.
    """
    return _build_invariant_compilation_policy(
        requested,
        model_label="Qwen3.8",
        cudagraph_mode=cudagraph_mode,
        admitted_modes=("FULL_AND_PIECEWISE", "FULL_DECODE_ONLY", "PIECEWISE"),
        enforce_mode3=True,
        extra_splitting_ops=_QWEN38_PIECEWISE_SPLITTING_OPS,
    )


def qwen4_35b_invariant_compilation_config(
    requested: Mapping[str, Any] | None,
    *,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
) -> dict[str, Any]:
    """Return the Qwen4-35B-A3B model-wide Inductor/CUDA-Graph policy.

    Reuses the Qwen4-family opaque custom-op splitting boundaries under
    ``VLLM_COMPILE (mode=3)`` and ``FULL_AND_PIECEWISE`` CUDA Graphs.
    """
    return _build_invariant_compilation_policy(
        requested,
        model_label="Qwen4-35B-A3B",
        cudagraph_mode=cudagraph_mode,
        admitted_modes=("FULL_AND_PIECEWISE", "FULL_DECODE_ONLY", "PIECEWISE"),
        enforce_mode3=True,
        extra_splitting_ops=_QWEN38_PIECEWISE_SPLITTING_OPS,
    )


def glm5_invariant_compilation_config(
    requested: Mapping[str, Any] | None,
    *,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
) -> dict[str, Any]:
    """Return the GLM-5.3 model-wide Inductor/CUDA-Graph policy."""
    return _build_invariant_compilation_policy(
        requested,
        model_label="GLM-5.3",
        cudagraph_mode=cudagraph_mode,
        admitted_modes=("FULL_AND_PIECEWISE",),
        enforce_mode3=True,
        extra_splitting_ops=_GLM5_PIECEWISE_SPLITTING_OPS,
    )


def inkling2_invariant_compilation_config(
    requested: Mapping[str, Any] | None,
    *,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
) -> dict[str, Any]:
    """Return the Inkling-2 model-wide Inductor/CUDA-Graph policy.

    Protects stateful Inkling-2 paged attention (local SWA + global full with
    unsheared relative position bias, learned sinks, and sigmoid gate) and paged
    ShortConv cache updates behind opaque splitting ops under
    ``VLLM_COMPILE (mode=3)`` and ``FULL_AND_PIECEWISE`` CUDA Graphs.
    """
    return _build_invariant_compilation_policy(
        requested,
        model_label="Inkling-2",
        cudagraph_mode=cudagraph_mode,
        admitted_modes=("FULL_AND_PIECEWISE",),
        enforce_mode3=True,
        extra_splitting_ops=_INKLING2_PIECEWISE_SPLITTING_OPS,
    )


def deepseek_v41_invariant_compilation_config(
    requested: Mapping[str, Any] | None,
    *,
    cudagraph_mode: str = "FULL_AND_PIECEWISE",
) -> dict[str, Any]:
    """Return the DeepSeek-V4.1-Flash model-wide Inductor/CUDA-Graph policy.

    Protects stateful DeepSeek-V4.1 CSA2 Sparse MQA paged attention (SWA +
    compressed KV + two-level indexer + compressor state) and GPU Engram rolling
    hash lookups behind opaque splitting ops under ``VLLM_COMPILE (mode=3)`` and
    ``FULL_AND_PIECEWISE`` CUDA Graphs.
    """
    return _build_invariant_compilation_policy(
        requested,
        model_label="DeepSeek-V4.1",
        cudagraph_mode=cudagraph_mode,
        admitted_modes=("FULL_AND_PIECEWISE",),
        enforce_mode3=True,
        extra_splitting_ops=_DEEPSEEK_V41_PIECEWISE_SPLITTING_OPS,
    )


def register_vllm_splitting_ops(
    vllm_config: Any,
    ops: tuple[str, ...] | list[str],
    *,
    default_kv_ops: tuple[str, ...] = (
        "vllm::unified_kv_cache_update",
        "vllm::unified_mla_kv_cache_update",
    ),
) -> None:
    """Ensure model-specific stateful ops are registered in ``vllm_config.compilation_config.splitting_ops``."""
    comp = getattr(vllm_config, "compilation_config", None)
    if comp is None:
        return
    splitting_ops = getattr(comp, "splitting_ops", None)
    if splitting_ops is None or len(splitting_ops) == 0:
        base_ops = list(getattr(comp, "_attention_ops", ()))
        for kv_op in default_kv_ops:
            if kv_op not in base_ops:
                base_ops.append(kv_op)
        for op in ops:
            if op not in base_ops:
                base_ops.append(op)
        comp.splitting_ops = base_ops
    else:
        updated = list(splitting_ops)
        for op in ops:
            if op not in updated:
                updated.append(op)
        comp.splitting_ops = updated


__all__ = [
    "deepseek_v41_invariant_compilation_config",
    "gemma4_invariant_compilation_config",
    "glm5_invariant_compilation_config",
    "inkling2_invariant_compilation_config",
    "install_breakable_cudagraph_guard",
    "install_gemma4_inductor_compatibility",
    "qwen35_invariant_compilation_config",
    "qwen38_invariant_compilation_config",
    "qwen4_35b_invariant_compilation_config",
    "register_vllm_splitting_ops",
]
