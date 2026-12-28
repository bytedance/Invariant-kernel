# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""VeRL ``external_lib`` entry point for the untouched default VeOmni arm.

Installs ONLY zero-arithmetic runtime compatibility bridges so VeRL 0.9.1
``WorkerDict`` actors can instantiate ``VeOmniEngine`` against VeOmni 0.1.12,
maintain symmetric vision-tower freezing across arms, and eliminate spurious
FLA Triton ``do_bench()`` autotune/JIT bubbles caused by unused ``NB`` keys on
dynamic packed sequence lengths while preserving 100% native OSS config selection.
"""

from __future__ import annotations

import ast
import functools
import importlib
import importlib.util
import logging
import os
from pathlib import Path
from typing import Any

from invariant_kernel.integrations.veomni._common import (
    exclude_cpu_params_from_fsdp2,
    freeze_visual_encoder_keep_merger,
    install_qwen4_moe_veomni_verl_bridges,
)
from invariant_kernel.integrations.veomni.compat import install_veomni_verl_compat
from invariant_kernel.integrations.veomni.fast_stream_load import (
    install_veomni_fast_ep_stream_load,
)
from invariant_kernel.integrations.veomni.inkling2_modeling import (
    register_inkling2_veomni_modeling,
)
from invariant_kernel.integrations.verl._common import (
    is_qwen35_config,
    is_qwen4_family_config,
    patch_verl_padding_without_flash_attn,
)
from invariant_kernel.kernels.common.triton_autotune import (
    canonicalize_autotuner_nb_key as _canonicalize_autotuner_nb,
    unwrap_triton_autotuner as _unwrap_autotuner,
)

logger = logging.getLogger(__name__)

# Standard VLM vision module attribute paths frozen symmetrically before
# optimizer construction so Arm 1 (native_veomni) matches Arm 2's trainable set.
_VLM_VISION_ATTR_PATHS: tuple[tuple[str, ...], ...] = (
    ("model", "visual"),
    ("visual",),
    ("model", "vision_tower"),
    ("vision_tower",),
)


def _is_autotune_decorator(dec: ast.expr) -> bool:
    """Return True iff ``dec`` is an ``@*autotune(...)`` call."""
    if not isinstance(dec, ast.Call):
        return False
    callee = (
        dec.func.attr
        if isinstance(dec.func, ast.Attribute)
        else (dec.func.id if isinstance(dec.func, ast.Name) else "")
    )
    return "autotune" in callee


def _decorator_has_nb_autotune_key(dec: ast.expr) -> bool:
    """Return True iff ``dec`` is an ``@*autotune(..., key=[..., 'NB'])`` call."""
    if not _is_autotune_decorator(dec):
        return False
    assert isinstance(dec, ast.Call)
    for kw in dec.keywords:
        if kw.arg == "key" and isinstance(kw.value, (ast.List, ast.Tuple)):
            if any(isinstance(elt, ast.Constant) and elt.value == "NB" for elt in kw.value.elts):
                return True
    return False


def _expr_references_nb(node: ast.AST) -> bool:
    """Return True if an expression references ``NB`` as an identifier, arg, or dict/string key."""
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id == "NB":
            return True
        if isinstance(sub, ast.arg) and sub.arg == "NB":
            return True
        if isinstance(sub, ast.Constant) and isinstance(sub.value, str) and sub.value == "NB":
            return True
    return False


def _non_key_decorators_reference_nb(decorators: list[ast.expr]) -> bool:
    """Return True if any non-``autotune`` decorator (e.g. ``@triton.heuristics``)
    or any non-``key`` kwarg of ``@*autotune(...)`` (e.g. ``prune_configs_by``)
    references ``NB``.
    """
    for dec in decorators:
        if not _is_autotune_decorator(dec):
            if _expr_references_nb(dec):
                return True
        else:
            assert isinstance(dec, ast.Call)
            if any(_expr_references_nb(arg) for arg in dec.args):
                return True
            for kw in dec.keywords:
                if kw.arg != "key" and _expr_references_nb(kw.value):
                    return True
    return False


def _scan_unused_nb_kernels_in_source(src: str, module_name: str, filename: str = "<string>") -> list[tuple[str, str]]:
    """Return ``(module_name, fn_name)`` pairs for ``@*autotune(key=[..., 'NB'])``
    kernels whose body and non-key decorators have zero references to ``NB``.
    """
    if "'NB'" not in src and '"NB"' not in src:
        return []
    try:
        tree = ast.parse(src, filename=filename)
    except SyntaxError:
        return []

    found: list[tuple[str, str]] = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        if not any(_decorator_has_nb_autotune_key(dec) for dec in node.decorator_list):
            continue
        if _non_key_decorators_reference_nb(node.decorator_list):
            continue
        nb_refs = [
            n.lineno
            for n in ast.walk(ast.Module(body=node.body, type_ignores=[]))
            if isinstance(n, ast.Name) and n.id == "NB"
        ]
        if not nb_refs:
            found.append((module_name, node.name))
    return found


@functools.lru_cache(maxsize=1)
def discover_fla_unused_nb_kernels() -> tuple[tuple[str, str], ...]:
    """Dynamically AST-scan installed ``fla`` for ``@*autotune(key=[..., 'NB'])``
    kernels whose body and non-key decorators have zero references to ``NB``.

    Cached via ``@functools.lru_cache(maxsize=1)`` so importing ``verl_default``
    and invoking ``canonicalize_fla_unused_nb_keys()`` scans ``fla`` at most once.
    Fail-open returning ``()`` when ``fla`` is not installed. Canonicalizing
    unused ``NB -> 0`` preserves the full native OSS autotune candidate pool
    and exact SASS/arithmetic while preventing multi-second per-unseen-NB
    ``do_bench()`` and JIT recompilation stalls on dynamic packed lengths.
    """
    try:
        spec = importlib.util.find_spec("fla")
    except ModuleNotFoundError:
        return ()
    except Exception as exc:
        logger.warning("[veomni-default] failed to locate fla package: %s", exc)
        return ()
    if spec is None or not spec.submodule_search_locations:
        return ()

    root = Path(next(iter(spec.submodule_search_locations))).resolve()
    if not root.is_dir():
        return ()

    discovered: list[tuple[str, str]] = []
    for py_path in sorted(root.rglob("*.py")):
        try:
            src = py_path.read_text(encoding="utf-8", errors="ignore")
        except OSError:
            continue
        rel_mod = "fla." + ".".join(py_path.relative_to(root).with_suffix("").parts)
        if rel_mod.endswith(".__init__"):
            rel_mod = rel_mod[:-9]
        discovered.extend(_scan_unused_nb_kernels_in_source(src, rel_mod, filename=str(py_path)))

    return tuple(discovered)


_FLA_UNUSED_NB_KERNELS: tuple[tuple[str, str], ...] = discover_fla_unused_nb_kernels()


def canonicalize_fla_unused_nb_keys(
    kernel_targets: tuple[tuple[str, str], ...] | None = None,
    *,
    modules: dict[str, Any] | None = None,
) -> list[str]:
    """Canonicalize unused ``NB`` autotune keys to ``0`` on native FLA Triton kernels.

    Idempotent and fail-open when ``fla`` is not installed. Never mutates
    ``at.configs`` or kernel arithmetic; native Triton disk-cached autotuning
    (``cache_results=True`` in ``$TRITON_CACHE_DIR``) selects the optimal OSS
    config once under ``NB=0`` and reuses it across all dynamic packed lengths.
    """
    targets = discover_fla_unused_nb_kernels() if kernel_targets is None else kernel_targets
    patched: list[str] = []
    loaded: dict[str, Any] = {} if modules is None else dict(modules)

    for mod_name, kernel_name in targets:
        mod = loaded.get(mod_name)
        if mod is None:
            try:
                mod = importlib.import_module(mod_name)
            except ModuleNotFoundError:
                continue
            except Exception as exc:
                logger.warning(
                    "[veomni-default] skipping FLA module %s during NB canonicalization: %s",
                    mod_name,
                    exc,
                )
                continue
            loaded[mod_name] = mod
        at = _unwrap_autotuner(getattr(mod, kernel_name, None))
        if _canonicalize_autotuner_nb(at):
            patched.append(f"{mod_name}.{kernel_name}")

    if patched:
        logger.info(
            "[veomni-default] canonicalized unused NB autotune key to 0 on %d FLA kernels: %s",
            len(patched),
            ", ".join(patched),
        )
    return patched


def _freeze_vision_submodules(module: Any) -> list[str]:
    """Freeze any standard VLM vision submodule attached to ``module``.

    For Qwen3.5 VLMs, freezes the vision encoder while keeping ``visual.merger``
    trainable symmetrically with ``invariant_veomni``. Other VLMs preserve the
    exact full-vision freeze.
    """
    if is_qwen35_config(getattr(module, "config", None)):
        audit = freeze_visual_encoder_keep_merger(module, is_ref=False)
        return ["visual_encoder"] if audit else []

    frozen: list[str] = []
    seen: set[int] = set()
    for attr_path in _VLM_VISION_ATTR_PATHS:
        cur = module
        for attr in attr_path:
            cur = getattr(cur, attr, None)
            if cur is None:
                break
        if cur is not None and id(cur) not in seen and hasattr(cur, "requires_grad_"):
            cur.requires_grad_(False)
            seen.add(id(cur))
            frozen.append(".".join(attr_path))
    return frozen


def _enable_qwen4_native_vllm_alias_env() -> None:
    """Expose the zero-arithmetic ``Qwen4Moe* -> Qwen4Exp*`` vLLM alias when native.

    Ensures ``VLLM_BATCH_INVARIANT="0"`` is explicit when unset so ``tp:register``
    installs strictly the PR #71659 architecture alias without touching any operator.
    """
    if os.environ.get("VLLM_BATCH_INVARIANT", "0") == "0" and not os.environ.get(
        "VLLM_PLUGINS"
    ):
        os.environ.setdefault("VLLM_BATCH_INVARIANT", "0")
        os.environ["VLLM_PLUGINS"] = "invariant_kernel_qwen38"


def _preserve_qwen4_native_ple_dtype(module: Any) -> int:
    """Guard native VeOmni ``Qwen4ExpTextPLELayer`` against VeRL CUDA autocast FP32 promotion.

    VeRL wraps ``VeOmniEngine.forward_step`` in ``torch.autocast('cuda', dtype=bfloat16)``,
    which promotes ``(key_normed * query_normed).sum(dim=-1)`` inside upstream
    ``Qwen4ExpTextPLELayer.forward`` to ``float32``.  That promotes layer-1 ``hidden_states``
    to ``float32`` before layer-1 ``fused_quack`` MoE (whose FSDP2 weights are ``bfloat16``),
    raising ``TypeError: Type must match: Float32 != BFloat16``.  Disabling autocast around
    the frozen PLE layer matches standalone VeOmni's native ``bfloat16`` execution.
    """
    import torch

    layers = getattr(getattr(getattr(module, "model", module), "language_model", None), "layers", None)
    if layers is None:
        return 0
    wrapped = 0
    for layer in layers:
        ple = getattr(layer, "ple", None)
        if ple is None or getattr(ple.forward, "_qwen4_native_ple_dtype_guarded", False):
            continue
        orig_forward = ple.forward

        @functools.wraps(orig_forward)
        def _guarded_ple_forward(hidden_states, *args, _orig=orig_forward, **kwargs):
            target_dtype = hidden_states.dtype
            with torch.autocast(device_type=hidden_states.device.type, enabled=False):
                out = _orig(hidden_states, *args, **kwargs)
            return out.to(target_dtype) if out.dtype != target_dtype else out

        _guarded_ple_forward._qwen4_native_ple_dtype_guarded = True
        ple.forward = _guarded_ple_forward
        wrapped += 1
    return wrapped


def _install_symmetric_vision_freeze() -> None:
    """Ensure ``VeOmniEngine`` freezes VLM vision (and Qwen3.8 PLE + CPU offload) symmetrically."""
    try:
        import verl.workers.engine.veomni.transformer_impl as veomni_ti
    except ModuleNotFoundError:
        return
    except Exception as exc:
        logger.warning(
            "[veomni-default] failed to install symmetric vision freeze hook: %s", exc
        )
        return
    if not getattr(veomni_ti, "_invariant_rl_symmetric_vision_freeze", False):
        orig_build_model = veomni_ti.build_foundation_model

        def _wrapped_build_foundation_model(*args, **kwargs):
            module = orig_build_model(*args, **kwargs)
            _freeze_vision_submodules(module)
            if is_qwen4_family_config(getattr(module, "config", None)):
                for name, param in module.named_parameters():
                    if ".ple." in name:
                        param.requires_grad_(False)
                _preserve_qwen4_native_ple_dtype(module)
                _enable_qwen4_native_vllm_alias_env()
            return module

        veomni_ti.build_foundation_model = _wrapped_build_foundation_model
        veomni_ti._invariant_rl_symmetric_vision_freeze = True

    orig_parallelize = getattr(veomni_ti, "build_parallelize_model", None)
    if orig_parallelize is not None and not getattr(
        orig_parallelize, "_qwen38_ple_cpu_offload_patched", False
    ):

        @functools.wraps(orig_parallelize)
        def _wrapped_build_parallelize_model(module, *args, **kwargs):
            if not is_qwen4_family_config(getattr(module, "config", None)) or getattr(
                module, "_qwen38_veomni_invariant_installed", False
            ):
                return orig_parallelize(module, *args, **kwargs)

            from invariant_kernel.integrations.veomni.qwen3_8 import (
                install_qwen38_ple_cpu_offload,
            )

            info = install_qwen38_ple_cpu_offload(
                module,
                weights_path=kwargs.get("weights_path"),
            )
            with exclude_cpu_params_from_fsdp2(
                info["ple_ngram_params"],
                info["ple_ngram_preloaded_names"],
            ):
                return orig_parallelize(module, *args, **kwargs)

        _wrapped_build_parallelize_model._qwen38_ple_cpu_offload_patched = True
        veomni_ti.build_parallelize_model = _wrapped_build_parallelize_model


def _install_qwen4_native_vllm_bridge_hook() -> None:
    """Allow untouched native vLLM EngineCore workers to resolve ``Qwen4Moe*``.

    ``vLLMHttpServer`` runs in its own Ray actor separate from VeOmni actor/ref
    workers.  When ``VLLM_BATCH_INVARIANT=="0"`` and ``VLLM_PLUGINS`` is empty,
    setting ``VLLM_PLUGINS="invariant_kernel_qwen38"`` activates ONLY the
    zero-arithmetic PR #71659 ``Qwen4Moe* -> Qwen4Exp*`` alias in ``tp:register``
    without touching any native operator or arithmetic.
    """
    try:
        from verl.workers.rollout.vllm_rollout import vllm_async_server as vllm_srv_mod
    except ModuleNotFoundError:
        return
    except Exception as exc:
        logger.warning(
            "[veomni-default] failed to install Qwen4 native vLLM bridge hook: %s", exc
        )
        return
    cls = getattr(vllm_srv_mod, "vLLMHttpServer", None)
    orig = getattr(cls, "_preprocess_engine_kwargs", None)
    if cls is None or orig is None or getattr(orig, "_qwen4_native_bridge_patched", False):
        return

    @functools.wraps(orig)
    def _wrapped_preprocess(self, engine_kwargs: dict) -> None:
        hf_cfg = getattr(getattr(self, "model_config", None), "hf_config", None)
        is_q4 = is_qwen4_family_config(hf_cfg)
        if is_q4:
            from invariant_kernel.integrations.vllm.qwen3_8.qwen4_moe_bridge import (
                install_vllm_qwen4_moe_bridge,
            )

            install_vllm_qwen4_moe_bridge()
            _enable_qwen4_native_vllm_alias_env()
        result = orig(self, engine_kwargs)
        if is_q4:
            from invariant_kernel.integrations.verl.qwen3_8.worker import (
                qwen38_sleep_preserve_parameter_names,
            )
            from invariant_kernel.integrations.verl.sleep_preserve import (
                merge_preserve_patterns,
                vllm_supports_sleep_preserve_parameter_names,
            )

            # Preserve frozen ViT + GPU-resident PLE weights across vLLM sleep(level=2)
            # symmetrically with invariant_veomni (VeOmni export_trainable_only=True
            # skips frozen weights on update_weights; wiping them blinds Step 1 rollout).
            patterns = qwen38_sleep_preserve_parameter_names(hf_cfg, engine_kwargs)
            if patterns and vllm_supports_sleep_preserve_parameter_names():
                engine_kwargs["sleep_preserve_parameter_names"] = merge_preserve_patterns(
                    engine_kwargs.get("sleep_preserve_parameter_names"),
                    patterns,
                )
        elif getattr(hf_cfg, "model_type", None) in ("inkling2", "inkling2_text"):
            from invariant_kernel.integrations.veomni.inkling2 import (
                inkling2_sleep_preserve_patterns,
            )
            from invariant_kernel.integrations.verl.sleep_preserve import (
                merge_preserve_patterns,
                vllm_supports_sleep_preserve_parameter_names,
            )

            patterns = inkling2_sleep_preserve_patterns(hf_cfg, engine_kwargs)
            if patterns and vllm_supports_sleep_preserve_parameter_names():
                engine_kwargs["sleep_preserve_parameter_names"] = merge_preserve_patterns(
                    engine_kwargs.get("sleep_preserve_parameter_names"),
                    patterns,
                )
        return result

    _wrapped_preprocess._qwen4_native_bridge_patched = True
    cls._preprocess_engine_kwargs = _wrapped_preprocess


def _install_qwen4_native_tilelang_qsa_selector() -> None:
    """Select VeOmni's native ``tilelang`` QSA backend when VeRL omits the field.

    VeRL 0.10.0's ``VeOmniEngineConfig`` does not yet expose ``qsa_attention_implementation``,
    so ``_build_ops_implementation_config`` leaves VeOmni 0.1.15 on ``"eager"`` (which
    materializes a quadratic ``[1, H, S, S]`` score tensor and OOMs at ~287 GiB on packed
    RL micro-batches).  Forwarding ``"tilelang"`` activates VeOmni's own sparse QSA kernel
    when ``tilelang`` is installed, without introducing any custom arithmetic.
    """
    if importlib.util.find_spec("tilelang") is None:
        return
    try:
        import verl.workers.engine.veomni.transformer_impl as veomni_ti
    except ModuleNotFoundError:
        return
    except Exception as exc:
        logger.warning(
            "[veomni-default] failed to install Qwen4 native tilelang QSA selector: %s",
            exc,
        )
        return
    orig = getattr(veomni_ti, "_build_ops_implementation_config", None)
    if orig is None or getattr(orig, "_qwen4_native_tilelang_qsa_patched", False):
        return

    @functools.wraps(orig)
    def _wrapped_build_ops(engine_config):
        ops_cfg = orig(engine_config)
        if getattr(ops_cfg, "qsa_attention_implementation", None) == "eager":
            ops_cfg.qsa_attention_implementation = "tilelang"
        return ops_cfg

    _wrapped_build_ops._qwen4_native_tilelang_qsa_patched = True
    veomni_ti._build_ops_implementation_config = _wrapped_build_ops


install_veomni_verl_compat()
install_qwen4_moe_veomni_verl_bridges()
register_inkling2_veomni_modeling()
install_veomni_fast_ep_stream_load()
patch_verl_padding_without_flash_attn()
_install_symmetric_vision_freeze()
_install_qwen4_native_tilelang_qsa_selector()
_install_qwen4_native_vllm_bridge_hook()
canonicalize_fla_unused_nb_keys()
try:
    from invariant_kernel.integrations.veomni.inkling2 import (
        install_inkling2_flops_counter_patch,
    )

    install_inkling2_flops_counter_patch()
except Exception:
    pass


__all__ = [
    "canonicalize_fla_unused_nb_keys",
    "discover_fla_unused_nb_kernels",
    "install_qwen4_moe_veomni_verl_bridges",
    "install_veomni_fast_ep_stream_load",
    "install_veomni_verl_compat",
    "register_inkling2_veomni_modeling",
]
