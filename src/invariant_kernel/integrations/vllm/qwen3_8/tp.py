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

import importlib.util
import os

from invariant_kernel.kernels.qwen38.spec import QWEN4_FAMILY_ARCHITECTURES


_VLLM_INVARIANT_ENV = "VLLM_BATCH_INVARIANT"
_ALGORITHM_ENV = "VLLM_CUSTOM_ALLREDUCE_ALGO"
_SYMM_ALGORITHM = "symm_p2p"
_SUPPORTED_ALGORITHMS = frozenset({None, _SYMM_ALGORITHM, "1stage"})
_QWEN4_EXP_ARCHITECTURES = QWEN4_FAMILY_ARCHITECTURES
_TORCH_COMPILE_INSTALLED = False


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
    except (ImportError, ModuleNotFoundError):
        return False

    install_gemma4_inductor_compatibility()

    if TorchCompileWithNoGuardsWrapper not in Qwen4ExpModel.__bases__:
        support_torch_compile(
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
    invariant = os.environ.get(_VLLM_INVARIANT_ENV)
    if invariant is None:
        return
    if invariant not in {"0", "1"}:
        raise RuntimeError(f"{_VLLM_INVARIANT_ENV} must be exactly 0 or 1")
    if invariant == "0":
        # Zero-arithmetic architecture alias (upstream vLLM PR #71659) so stock/native
        # vLLM 0.32.0 EngineCore workers can also resolve Qwen4Moe* checkpoints without
        # patching any operator or arithmetic.
        if _has_qwen38_vllm_model():
            from .qwen4_moe_bridge import install_vllm_qwen4_moe_bridge

            install_vllm_qwen4_moe_bridge()
        return

    requested = os.environ.get(_ALGORITHM_ENV)
    if requested is None and not _has_qwen38_vllm_model():
        return

    if requested not in _SUPPORTED_ALGORITHMS:
        raise RuntimeError(
            f"Qwen3.8 P2P TP requires {_ALGORITHM_ENV} in "
            f"{{None, {_SYMM_ALGORITHM!r}, '1stage'}}; got {requested!r}"
        )

    from .qwen4_moe_bridge import install_vllm_qwen4_moe_bridge

    try:
        install_vllm_qwen4_moe_bridge()
    except (ImportError, ModuleNotFoundError):
        pass

    from invariant_kernel.integrations.vllm.rope_alignment import (
        register_training_aligned_rope,
    )

    try:
        register_training_aligned_rope()
    except (ImportError, ModuleNotFoundError):
        pass

    from .all_gather import install_qwen38_all_gather

    try:
        install_qwen38_all_gather()
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("vllm")):
            raise

    from invariant_kernel.integrations.vllm.symm_p2p import install_symm_p2p_vllm

    try:
        install_symm_p2p_vllm()
    except ModuleNotFoundError as exc:
        if not (exc.name and exc.name.startswith("vllm")):
            raise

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

    install_qwen38_torch_compile_vllm()


__all__ = ["install_qwen38_torch_compile_vllm", "register"]
