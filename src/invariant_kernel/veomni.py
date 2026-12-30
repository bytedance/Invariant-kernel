# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Drop-in VeOmni FSDP2 (× EP) training adapters for Invariant Kernel.

Provides minimal, zero-Parameter-mutation helpers for running VeOmni
sequence-packed FSDP2 + Expert Parallelism training at 0-ULP parity with
vLLM rollout across ``qwen35``, ``qwen38``, ``qwen4_35b``, ``glm5``,
``inkling2``, and ``deepseek_v41`` (Gemma 4 uses
:mod:`invariant_kernel.transformers` + PyTorch FSDP2 because pinned
``veomni==0.1.15`` has no ``gemma4`` foundation-model loader):

- :func:`veomni_eager_ops_config`: returns an ``OpsImplementationConfig`` that
  prevents VeOmni from installing conflicting Liger/FLA/QuACK hooks before
  Invariant Kernel binds its SM100 operators, and installs runtime bridges for
  ``Qwen4-35B-A3B``, ``GLM-5.3``, ``Inkling-2``, and ``DeepSeek-V4.1``.
- :func:`apply_invariant_kernel_to_veomni`: binds the complete 0-ULP forward,
  SM100 backward, varlen row-metadata propagation, and chunked LM-head hooks
  onto a VeOmni foundation model (both ``init_device="meta"`` and materialized
  models, full or ``--tiny-random`` shallow checkpoints).
- :func:`veomni_fp32_param_context`: context manager wrapping
  ``build_parallelize_model`` / ``parallelize_model_fsdp2`` to keep FP32
  ``A_log`` / routers / ShortConv / AttnRes / mHC params in separate FP32
  FSDP2 parameter groups and optionally exclude CPU-offloaded PLE n-gram tables
  from GPU sharding.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
import os
from typing import Any

from invariant_kernel.vllm import (
    VALID_MODEL_PROFILES,
    resolve_default_tp_size,
    resolve_model_profile,
)

_PROFILE_FULL_LAYERS: dict[str, int] = {
    "qwen35": 40,
    "gemma4": 30,
    "qwen38": 48,
    "qwen4_35b": 40,
    "glm5": 78,
    "inkling2": 48,
    "deepseek_v41": 40,
}


def _resolve_strict(model: Any, *, profile: str, strict: bool | None) -> bool:
    if strict is not None:
        if not isinstance(strict, bool):
            raise TypeError(f"strict must be a bool or None, got {type(strict).__name__}")
        return strict
    from invariant_kernel.integrations.veomni._common import text_model

    text = text_model(model)
    num_layers = len(getattr(text, "layers", ()))
    return num_layers == _PROFILE_FULL_LAYERS[profile]


def veomni_eager_ops_config(model: str | os.PathLike[str] | Any = "auto") -> Any:
    """Return a VeOmni ``OpsImplementationConfig`` ready for Invariant Kernel binding.

    Installs zero-arithmetic VeOmni compatibility seams and ``qwen4_moe`` /
    ``glm_moe_dsa`` / ``inkling2`` / ``deepseek_v41`` runtime bridges so
    ``veomni.models.auto.build_foundation_model`` succeeds cleanly across
    ``qwen35``, ``qwen38``, ``qwen4_35b``, ``glm5``, ``inkling2``, and
    ``deepseek_v41`` without overwriting invariant operators with Liger, FLA,
    or QuACK kernels. Fails fast with :class:`ValueError` on ``gemma4``
    (unsupported by pinned ``veomni==0.1.15``; use
    :mod:`invariant_kernel.transformers` + PyTorch FSDP2).
    """
    profile: str | None = None
    if model is not None and not (isinstance(model, str) and model.strip().lower() == "auto"):
        profile = resolve_model_profile(model)
    if profile == "gemma4":
        raise ValueError(
            "Gemma 4 is not supported by pinned VeOmni 0.1.15 (no 'gemma4' foundation-model "
            "loader in veomni.models). Use invariant_kernel.transformers "
            "(AutoInvariantModelForConditionalGeneration / apply_invariant_kernel_to_gemma4) "
            "with PyTorch FSDP2 instead."
        )

    from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
        install_hf_qwen4_moe_bridge,
    )
    from invariant_kernel.integrations.veomni._common import (
        build_veomni_eager_ops_config,
        install_qwen4_moe_veomni_verl_bridges,
    )
    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat

    install_veomni_verl_compat()
    install_hf_qwen4_moe_bridge()
    install_qwen4_moe_veomni_verl_bridges()

    if profile in (None, "inkling2"):
        from invariant_kernel.integrations.veomni.inkling2_modeling import (
            register_inkling2_veomni_modeling,
        )

        register_inkling2_veomni_modeling()

    if profile in (None, "deepseek_v41"):
        from invariant_kernel.integrations.veomni.deepseek_v41_modeling import (
            register_deepseek_v41_veomni_modeling,
        )

        register_deepseek_v41_veomni_modeling()

    if profile == "glm5":
        from invariant_kernel.integrations.veomni.glm5 import (
            build_glm5_veomni_eager_ops_config,
            patch_veomni_glm_moe_dsa_mask_abi,
        )

        patch_veomni_glm_moe_dsa_mask_abi()
        return build_glm5_veomni_eager_ops_config()

    if profile == "inkling2":
        from invariant_kernel.integrations.veomni.inkling2 import (
            build_inkling2_veomni_eager_ops_config,
        )

        return build_inkling2_veomni_eager_ops_config()

    if profile == "deepseek_v41":
        from invariant_kernel.integrations.veomni.deepseek_v41 import (
            build_deepseek_v41_veomni_eager_ops_config,
        )

        return build_deepseek_v41_veomni_eager_ops_config()

    return build_veomni_eager_ops_config()


def _materialize_gemma4_meta_buffers(model: Any) -> None:
    import torch

    for _, submod in model.named_modules():
        for buf_name, buf in list(submod._buffers.items()):
            if buf is not None and buf.is_meta and buf_name == "_gemma4_vllm_identity_weight":
                submod.register_buffer(
                    buf_name,
                    torch.ones(buf.shape, dtype=buf.dtype, device="cpu"),
                    persistent=False,
                )


def apply_invariant_kernel_to_veomni(
    model: Any,
    *,
    fp8_w8a8: bool = False,
    strict: bool | None = None,
    tp_size: int | None = None,
    install_vision: bool = False,
    on_unsupported: str | None = None,
) -> dict[str, Any]:
    """Install the complete 0-ULP invariant operator bundle onto a VeOmni foundation model.

    Supports both ``init_device="meta"`` models (before ``build_parallelize_model``)
    and materialized models, auto-deriving ``strict`` and ``tp_size`` symmetrically
    with :func:`invariant_kernel.vllm.vllm_engine_kwargs` across full checkpoints
    and shallow ``--tiny-random`` checkpoints.
    """
    if not isinstance(fp8_w8a8, bool):
        raise TypeError(f"fp8_w8a8 must be a bool, got {type(fp8_w8a8).__name__}")

    profile = resolve_model_profile(model)
    from invariant_kernel.support import enforce_model_support

    support_report = enforce_model_support(
        model, profile=profile, on_unsupported=on_unsupported
    )
    if support_report is not None and not support_report.supported:
        return {
            "applied": False,
            "fallback": True,
            "profile": profile,
            "current_sm": support_report.current_sm,
            "supported_sms": support_report.supported_sms,
            "missing_ops": support_report.missing_ops,
            "reason": support_report.reason,
        }

    from invariant_kernel.integrations.transformers.gemma4._installation import (
        modules_before_fsdp,
    )
    from invariant_kernel.integrations.veomni._common import ensure_meta_a_log_fp32
    from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat

    if profile == "gemma4":
        raise ValueError(
            "Gemma 4 is not supported by pinned VeOmni 0.1.15 (no 'gemma4' foundation-model "
            "loader in veomni.models). Use invariant_kernel.transformers "
            "(AutoInvariantModelForConditionalGeneration / apply_invariant_kernel_to_gemma4) "
            "with PyTorch FSDP2 instead."
        )
    if fp8_w8a8 and profile == "gemma4":
        raise ValueError(
            "Gemma 4 invariant candidate is qualified for BF16 only (fp8_w8a8=False)."
        )

    modules_before_fsdp(model, f"{profile} VeOmni invariant kernel installation")
    install_veomni_verl_compat()
    effective_strict = _resolve_strict(model, profile=profile, strict=strict)
    resolved_tp = (
        resolve_default_tp_size(profile, strict=effective_strict)
        if tp_size is None
        else int(tp_size)
    )

    if profile == "qwen35":
        if isinstance(tp_size, bool) or resolved_tp != 1:
            raise ValueError(f"Qwen3.5 VeOmni invariant forward requires tp_size=1, got {tp_size!r}")
        from invariant_kernel.integrations.veomni.qwen3_5 import (
            install_qwen35_veomni_forward,
        )

        ensure_meta_a_log_fp32(model)
        census = dict(
            install_qwen35_veomni_forward(
                model,
                strict=effective_strict,
                install_vision=bool(install_vision),
                fp8_w8a8=fp8_w8a8,
            )
        )
    elif profile in ("qwen38", "qwen4_35b"):
        from invariant_kernel.integrations.transformers.qwen3_8.qwen4_moe_bridge import (
            install_hf_qwen4_moe_bridge,
        )
        from invariant_kernel.integrations.veomni.qwen3_8 import (
            install_qwen38_veomni_forward,
            install_qwen4_moe_veomni_verl_bridges,
            install_qwen4_veomni_forward,
        )

        if isinstance(tp_size, bool):
            raise ValueError(f"{profile} VeOmni invariant forward requires integer tp_size, got {tp_size!r}")
        if profile == "qwen4_35b":
            install_hf_qwen4_moe_bridge()
            install_qwen4_moe_veomni_verl_bridges()
        ensure_meta_a_log_fp32(model)
        install_fn = (
            install_qwen4_veomni_forward
            if profile == "qwen4_35b"
            else install_qwen38_veomni_forward
        )
        census = dict(
            install_fn(
                model,
                strict=effective_strict,
                install_vision=bool(install_vision),
                fp8_w8a8=fp8_w8a8,
                tp_size=resolved_tp,
            )
        )
    elif profile == "glm5":
        from invariant_kernel.integrations.transformers.glm5.modeling import (
            ensure_meta_glm5_fp32_params,
        )
        from invariant_kernel.integrations.veomni.glm5 import (
            install_glm5_veomni_forward,
        )

        if isinstance(tp_size, bool) or resolved_tp not in (1, 2, 4, 8):
            raise ValueError(
                f"GLM-5.3 VeOmni invariant forward requires rollout tp_size in (1, 2, 4, 8), got {tp_size!r}"
            )
        ensure_meta_glm5_fp32_params(model)
        tp_leaves = 1 if resolved_tp == 1 else resolved_tp
        ep_leaves = 0 if resolved_tp == 1 else resolved_tp
        census = dict(
            install_glm5_veomni_forward(
                model,
                fp8_w8a8=fp8_w8a8,
                strict=effective_strict,
                tp_tree_leaves=tp_leaves,
                ep_tree_leaves=ep_leaves,
            )
        )
    elif profile == "inkling2":
        from invariant_kernel.integrations.transformers.inkling2.modeling import (
            ensure_meta_inkling2_fp32_params,
        )
        from invariant_kernel.integrations.veomni.inkling2 import (
            install_inkling2_veomni_forward,
        )

        if isinstance(tp_size, bool) or resolved_tp not in (1, 2, 4, 8):
            raise ValueError(
                f"Inkling-2 VeOmni invariant forward requires rollout tp_size in (1, 2, 4, 8), got {tp_size!r}"
            )
        ensure_meta_inkling2_fp32_params(model)
        tp_leaves = 1 if resolved_tp == 1 else resolved_tp
        ep_leaves = 0 if resolved_tp == 1 else resolved_tp
        census = dict(
            install_inkling2_veomni_forward(
                model,
                fp8_w8a8=fp8_w8a8,
                strict=effective_strict,
                tp_tree_leaves=tp_leaves,
                ep_tree_leaves=ep_leaves,
            )
        )
    elif profile == "deepseek_v41":
        from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
            ensure_meta_deepseek_v41_fp32_params,
        )
        from invariant_kernel.integrations.veomni.deepseek_v41 import (
            install_deepseek_v41_veomni_forward,
        )

        if isinstance(tp_size, bool) or resolved_tp not in (1, 2, 4, 8):
            raise ValueError(
                f"DeepSeek-V4.1 VeOmni invariant forward requires rollout tp_size in (1, 2, 4, 8), got {tp_size!r}"
            )
        ensure_meta_deepseek_v41_fp32_params(model)
        tp_leaves = 1 if resolved_tp == 1 else resolved_tp
        ep_leaves = 0 if resolved_tp == 1 else resolved_tp
        census = dict(
            install_deepseek_v41_veomni_forward(
                model,
                fp8_w8a8=fp8_w8a8,
                strict=effective_strict,
                tp_tree_leaves=tp_leaves,
                ep_tree_leaves=ep_leaves,
            )
        )
    elif profile == "gemma4":
        from invariant_kernel.transformers import apply_invariant_kernel_to_gemma4

        census = dict(
            apply_invariant_kernel_to_gemma4(
                model,
                fp8_w8a8=False,
                strict=effective_strict,
                tp_size=tp_size,
                install_vision=bool(install_vision),
            )
        )
        _materialize_gemma4_meta_buffers(model)
    else:
        raise ValueError(f"Unsupported profile {profile!r}")

    model._invariant_kernel_profile = profile
    model._invariant_kernel_backend = "veomni"
    return census


def _align_materialized_rope_and_gemma_buffers(model: Any, profile: str) -> None:
    import torch
    from invariant_kernel.integrations.veomni._common import text_model

    if profile in ("qwen35", "qwen38", "qwen4_35b"):
        text = text_model(model)
        rotary_emb = getattr(text, "rotary_emb", None)
        if rotary_emb is None:
            return
        existing = getattr(rotary_emb, "inv_freq", None)
        if not isinstance(existing, torch.Tensor) or existing.is_meta:
            return
        cfg = getattr(rotary_emb, "config", None)
        rope = getattr(cfg, "rope_parameters", None) if cfg is not None else None
        if not isinstance(rope, dict) or rope.get("rope_type", "default") != "default":
            return
        base = float(rope["rope_theta"])
        partial_rotary_factor = float(rope.get("partial_rotary_factor", 1.0))
        head_dim = getattr(cfg, "head_dim", None) or (cfg.hidden_size // cfg.num_attention_heads)
        dim = int(head_dim * partial_rotary_factor)
        inv_freq = (
            1.0 / (base ** (torch.arange(0, dim, 2, dtype=torch.float32, device="cpu") / dim))
        ).to(device=existing.device, dtype=torch.float32)
        rotary_emb.register_buffer("inv_freq", inv_freq, persistent=False)
        if "original_inv_freq" in rotary_emb._buffers or hasattr(rotary_emb, "original_inv_freq"):
            rotary_emb.register_buffer("original_inv_freq", inv_freq.clone(), persistent=False)
    elif profile == "gemma4":
        for submod in model.modules():
            root_size = getattr(submod, "_gemma4_root_size_bf16", None)
            if (
                isinstance(root_size, torch.Tensor)
                and not root_size.is_meta
                and hasattr(submod, "scalar_root_size")
            ):
                submod.register_buffer(
                    "_gemma4_root_size_bf16",
                    torch.tensor(submod.scalar_root_size, dtype=torch.float32).to(
                        device=root_size.device,
                        dtype=torch.bfloat16,
                    ),
                    persistent=False,
                )


@contextmanager
def veomni_fp32_param_context(
    model: Any,
    *,
    ple_cpu_offload: bool | None = None,
    weights_path: str | os.PathLike[str] | None = None,
):
    """Context manager preserving FP32 parameter groups & CPU PLE tables across VeOmni FSDP2 wrap.

    Wrap ``veomni.distributed.torch_parallelize.build_parallelize_model`` (or
    ``parallelize_model_fsdp2``) inside ``with veomni_fp32_param_context(model,
    weights_path=...):`` so GDN ``A_log`` (Qwen3.5 / Qwen3.8 / Qwen4-35B) and
    FP32 routers/indexer projections (GLM-5.3) remain in dedicated FP32 FSDP2
    parameter groups instead of being cast to BF16 ``param_dtype``, and frozen
    PLE n-gram tables stay off GPU HBM when ``ple_cpu_offload`` is enabled.
    """
    from invariant_kernel.integrations.veomni._common import (
        a_log_parameters,
        ensure_meta_a_log_fp32,
        exclude_cpu_params_from_fsdp2,
        text_model,
    )
    from invariant_kernel.integrations.verl._common import native_fp32_param_groups

    profile = getattr(model, "_invariant_kernel_profile", None) or resolve_model_profile(model)
    weights_str = os.fspath(weights_path) if weights_path is not None else None

    if ple_cpu_offload is None:
        num_layers = len(getattr(text_model(model), "layers", ()))
        use_ple_offload = (
            profile in ("qwen38", "qwen4_35b")
            and num_layers == _PROFILE_FULL_LAYERS[profile]
            and weights_str is not None
        )
    else:
        use_ple_offload = bool(ple_cpu_offload)

    cpu_ignored_params: list[Any] = []
    cpu_preloaded_names: set[str] = set()
    if use_ple_offload and profile in ("qwen38", "qwen4_35b"):
        from invariant_kernel.integrations.veomni.qwen3_8 import (
            install_qwen38_ple_cpu_offload,
        )

        ple_info = install_qwen38_ple_cpu_offload(model, weights_path=weights_str)
        cpu_ignored_params = list(ple_info["ple_ngram_params"])
        cpu_preloaded_names = set(ple_info["ple_ngram_preloaded_names"])

    if profile in ("qwen35", "qwen38", "qwen4_35b"):
        ensure_meta_a_log_fp32(model)
        fp32_params = a_log_parameters(model)
    elif profile == "glm5":
        from invariant_kernel.integrations.transformers.glm5.modeling import (
            ensure_meta_glm5_fp32_params,
            glm5_fp32_parameters,
        )

        ensure_meta_glm5_fp32_params(model)
        fp32_params = glm5_fp32_parameters(model)
    elif profile == "inkling2":
        from invariant_kernel.integrations.transformers.inkling2.modeling import (
            ensure_meta_inkling2_fp32_params,
            inkling2_fp32_parameters,
        )

        ensure_meta_inkling2_fp32_params(model)
        fp32_params = inkling2_fp32_parameters(model)
    elif profile == "deepseek_v41":
        from invariant_kernel.integrations.transformers.deepseek_v41.modeling import (
            deepseek_v41_fp32_parameters,
            ensure_meta_deepseek_v41_fp32_params,
        )

        ensure_meta_deepseek_v41_fp32_params(model)
        fp32_params = deepseek_v41_fp32_parameters(model)
    else:
        fp32_params = []

    with (
        native_fp32_param_groups(fp32_params) if fp32_params else nullcontext(),
        exclude_cpu_params_from_fsdp2(cpu_ignored_params, cpu_preloaded_names),
    ):
        yield
    _align_materialized_rope_and_gemma_buffers(model, profile)


__all__ = [
    "VALID_MODEL_PROFILES",
    "apply_invariant_kernel_to_veomni",
    "veomni_eager_ops_config",
    "veomni_fp32_param_context",
]
