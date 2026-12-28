# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Install the Qwen3.8 TP={2,4,8} canonical binary-tree reduction in vLLM.

This general plugin installs the shared ``SymmetricMemory`` NVLink P2P
backend (``integrations/vllm/symm_p2p.py``, ``dist_p2p.py``, ``tp_tree.py``)
for ``TP in {2, 4, 8}``, copy-only NCCL all-gather isolation, and qualified
Qwen3.8 linear/GR/PLE bindings on untouched vLLM 0.32.0 when
``VLLM_BATCH_INVARIANT=1``.
"""

from __future__ import annotations

import importlib.metadata
import importlib.util
import os

from invariant_kernel.kernels.qwen38.spec import QWEN4_FAMILY_ARCHITECTURES


_VLLM_INVARIANT_ENV = "VLLM_BATCH_INVARIANT"
_ALGORITHM_ENV = "VLLM_CUSTOM_ALLREDUCE_ALGO"
_SYMM_ALGORITHM = "symm_p2p"
_SUPPORTED_ALGORITHMS = frozenset({None, _SYMM_ALGORITHM, "1stage"})
_QWEN4_EXP_ARCHITECTURES = QWEN4_FAMILY_ARCHITECTURES
_TORCH_COMPILE_INSTALLED = False
_INSTALLED = False


def _vllm_installed() -> bool:
    """Return True when the ``vllm`` distribution is present in the active environment."""
    return importlib.util.find_spec("vllm") is not None


def _module_prefix_chain(target: str) -> frozenset[str]:
    parts = target.split(".")
    return frozenset(".".join(parts[: idx + 1]) for idx in range(len(parts)))


def _is_missing_optional_targets(
    exc: ModuleNotFoundError,
    targets: tuple[str, ...],
) -> bool:
    """Return True only when ``exc`` directly names an optional upstream target or its parents."""
    missing = exc.name
    if not missing:
        return False
    return any(missing in _module_prefix_chain(target) for target in targets)


def _is_missing_vllm_namespace(exc: ModuleNotFoundError) -> bool:
    """Return True only when ``exc`` names ``vllm`` or a ``vllm.*`` submodule (never ``vllm_foo``)."""
    missing = exc.name
    return bool(missing) and (missing == "vllm" or missing.startswith("vllm."))


def _is_plugin_explicitly_selected(plugin_name: str) -> bool:
    raw = os.environ.get("VLLM_PLUGINS")
    if not raw:
        return False
    tokens = {tok.strip() for tok in raw.split(",") if tok.strip()}
    return plugin_name in tokens


def install_qwen38_torch_compile_vllm() -> bool:
    """Enable ``@support_torch_compile`` on NVIDIA ``Qwen4ExpModel`` for ``mode=3``."""
    global _TORCH_COMPILE_INSTALLED
    if _TORCH_COMPILE_INSTALLED:
        return True

    from invariant_kernel.integrations.vllm.compilation import (
        install_breakable_cudagraph_guard,
        install_gemma4_inductor_compatibility,
    )

    try:
        from vllm.compilation.decorators import (
            TorchCompileWithNoGuardsWrapper,
            support_torch_compile,
        )
        from vllm.models.qwen4_exp.nvidia.model import Qwen4ExpModel
    except ModuleNotFoundError as exc:
        if _is_missing_optional_targets(
            exc,
            (
                "vllm.compilation.decorators",
                "vllm.models.qwen4_exp.nvidia.model",
            ),
        ):
            return False
        raise

    install_gemma4_inductor_compatibility()

    if TorchCompileWithNoGuardsWrapper not in Qwen4ExpModel.__bases__:
        decorated = support_torch_compile(
            dynamic_arg_dims={
                "input_ids": 0,
                "positions": -1,
                "intermediate_tensors": 0,
                "inputs_embeds": 0,
                "query_start_loc": 0,
                "ngram_context": 0,
                "deepstack_input_embeds": 0,
            }
        )(Qwen4ExpModel)
        target_cls = decorated if isinstance(decorated, type) else Qwen4ExpModel
        if TorchCompileWithNoGuardsWrapper not in target_cls.__bases__:
            return False

    def _is_qwen4_exp_vllm_compile(cfg: object) -> bool:
        model_cfg = getattr(cfg, "model_config", None)
        comp_cfg = getattr(cfg, "compilation_config", None)
        if model_cfg is None or comp_cfg is None:
            return False
        archs = set(getattr(model_cfg, "architectures", None) or ())
        mode = getattr(comp_cfg, "mode", None)
        mode_val = getattr(mode, "value", mode)
        return bool(archs & _QWEN4_EXP_ARCHITECTURES) and mode_val == 3

    if not install_breakable_cudagraph_guard(
        _is_qwen4_exp_vllm_compile,
        guard_marker="_qwen38_mode3_guard",
    ):
        return False

    _TORCH_COMPILE_INSTALLED = True
    return True


def _has_qwen38_vllm_model() -> bool:
    """Return True when Qwen3.8 (`qwen4_exp`) exists in the active vLLM runtime (or vLLM is mocked)."""
    if importlib.util.find_spec("vllm") is None:
        return True
    for mod_name in (
        "vllm.models.qwen4_exp",
        "vllm.model_executor.models.qwen4_exp",
    ):
        try:
            if importlib.util.find_spec(mod_name) is not None:
                return True
        except ModuleNotFoundError:
            continue
    return False


def register() -> None:
    """Enable the canonical Qwen3.8 TP={2,4,8} route (SymmetricMemory P2P)."""
    global _INSTALLED
    invariant = os.environ.get(_VLLM_INVARIANT_ENV)
    if invariant is None:
        return
    if invariant not in {"0", "1"}:
        raise RuntimeError(f"{_VLLM_INVARIANT_ENV} must be exactly 0 or 1")
    explicitly_selected = _is_plugin_explicitly_selected("invariant_kernel_qwen38")
    strict_vllm_hooks = explicitly_selected or _vllm_installed()
    if invariant == "0":
        # Zero-arithmetic architecture alias (upstream vLLM PR #71659) so stock/native
        # vLLM 0.32.0 EngineCore workers can also resolve Qwen4Moe* checkpoints without
        # patching any operator or arithmetic.
        if _has_qwen38_vllm_model():
            from .qwen4_moe_bridge import install_vllm_qwen4_moe_bridge

            bridge_ok = install_vllm_qwen4_moe_bridge()
            if strict_vllm_hooks and bridge_ok is False:
                raise RuntimeError("failed to install the Qwen4 MoE vLLM bridge")
        return

    requested = os.environ.get(_ALGORITHM_ENV)
    if requested is None and not _has_qwen38_vllm_model():
        if explicitly_selected:
            raise ModuleNotFoundError(
                "VLLM_PLUGINS explicitly selected 'invariant_kernel_qwen38', "
                "but 'vllm.models.qwen4_exp' is not available in this vLLM runtime.",
                name="vllm.models.qwen4_exp",
            )
        return

    if requested not in _SUPPORTED_ALGORITHMS:
        raise RuntimeError(
            f"Qwen3.8 P2P TP requires {_ALGORITHM_ENV} in "
            f"{{None, {_SYMM_ALGORITHM!r}, '1stage'}}; got {requested!r}"
        )

    from .qwen4_moe_bridge import install_vllm_qwen4_moe_bridge

    try:
        bridge_installed = install_vllm_qwen4_moe_bridge()
    except ModuleNotFoundError as exc:
        if strict_vllm_hooks or not (
            _is_missing_vllm_namespace(exc)
            or (
                exc.name is not None
                and (exc.name == "transformers" or exc.name.startswith("transformers."))
            )
        ):
            raise
        bridge_installed = False
    if strict_vllm_hooks and bridge_installed is False:
        raise RuntimeError("failed to install the Qwen4 MoE vLLM bridge")

    from invariant_kernel.integrations.vllm.rope_alignment import (
        register_training_aligned_rope,
    )

    try:
        register_training_aligned_rope()
    except importlib.metadata.PackageNotFoundError as exc:
        if strict_vllm_hooks or (exc.name != "vllm" and exc.args != ("vllm",)):
            raise
    except ModuleNotFoundError as exc:
        if strict_vllm_hooks or not _is_missing_optional_targets(
            exc,
            (
                "vllm.logger",
                "vllm.model_executor.layers.rotary_embedding.base",
                "vllm.model_executor.layers.rotary_embedding.gemma4_rope",
            ),
        ):
            raise

    from .all_gather import install_qwen38_all_gather

    try:
        all_gather_res = install_qwen38_all_gather()
    except ModuleNotFoundError as exc:
        if strict_vllm_hooks or not _is_missing_vllm_namespace(exc):
            raise
        all_gather_res = False
    if strict_vllm_hooks and all_gather_res is False:
        raise RuntimeError("failed to install the Qwen3.8 copy-only all-gather hook")

    from invariant_kernel.integrations.vllm.symm_p2p import install_symm_p2p_vllm

    try:
        symm_p2p_res = install_symm_p2p_vllm()
    except ModuleNotFoundError as exc:
        if strict_vllm_hooks or not _is_missing_vllm_namespace(exc):
            raise
        symm_p2p_res = False
    if strict_vllm_hooks and symm_p2p_res is False:
        raise RuntimeError("failed to install the Qwen3.8 SymmetricMemory P2P TP route")

    from .linear_configs import install_qwen38_linear_configs_vllm

    linear_configs = install_qwen38_linear_configs_vllm()
    if int(linear_configs["shape_count"]) < 12:
        raise RuntimeError("failed to install all Qwen3.8/Qwen4 Linear configs")
    from .gr import install_qwen38_gr_vllm

    if not install_qwen38_gr_vllm():
        raise RuntimeError("failed to install the Qwen3.8 gated-residual route")
    from .ple import install_qwen38_ple_norm_vllm

    if not install_qwen38_ple_norm_vllm():
        raise RuntimeError("failed to install the Qwen3.8 PLE norm route")

    torch_compile_ok = bool(install_qwen38_torch_compile_vllm())
    if not torch_compile_ok and strict_vllm_hooks:
        raise RuntimeError(
            "failed to install Qwen3.8 VLLM_COMPILE (mode=3) torch-compile / CUDA Graph guard"
        )
    from invariant_kernel.integrations.vllm.reload_compat import (
        install_layerwise_reload_clone_guard,
    )

    reload_guard_ok = bool(install_layerwise_reload_clone_guard())
    if not reload_guard_ok and strict_vllm_hooks:
        raise RuntimeError(
            "failed to install the vLLM layerwise reload deferred-clone guard"
        )
    from invariant_kernel.integrations.vllm.fp8_weights import (
        install_fp8_sleep_discardable_patch,
    )

    fp8_sleep_ok = bool(install_fp8_sleep_discardable_patch())
    if not fp8_sleep_ok and strict_vllm_hooks:
        raise RuntimeError(
            "failed to install the vLLM FP8 level-2 sleep discardable-parameter hook"
        )

    all_hooks_installed = (
        bridge_installed is not False
        and all_gather_res is not False
        and symm_p2p_res is not False
        and torch_compile_ok
        and reload_guard_ok
        and fp8_sleep_ok
    )
    if all_hooks_installed:
        _INSTALLED = True


__all__ = ["install_qwen38_torch_compile_vllm", "register"]
