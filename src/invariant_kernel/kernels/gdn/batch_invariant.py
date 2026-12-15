# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Pin GDN launch geometry that participates in the invariant arithmetic contract.

FLA chunk kernels otherwise autotune independently in the trainer and engine processes, which can select
different reduction orders. ``pin_fla_autotune_configs`` pins a single deterministic, SM-capability-selected
config in both runtimes; ``pin_gdn_rmsnorm_rows_per_block`` fixes the gated-norm tile height to one row so its
reduction order cannot depend on batch size. Both are active unconditionally without environment switches.
"""

from __future__ import annotations

import importlib
import logging

from ..common.arch import is_sm100
from ..common.triton_autotune import (
    canonicalize_autotuner_nb_key,
    unwrap_triton_autotuner,
)

logger = logging.getLogger(__name__)

# Every autotuned Triton kernel reachable from `chunk_gated_delta_rule`. Missing entries are
# tolerated (vLLM moves kernels between versions) but reported: an unpinned kernel silently
# reintroduces per-process autotuning.
_FLA_KERNELS: tuple[tuple[str, str], ...] = (
    ("chunk_scaled_dot_kkt", "chunk_scaled_dot_kkt_fwd_kernel"),
    ("solve_tril", "merge_16x16_to_64x64_inverse_kernel"),
    ("wy_fast", "recompute_w_u_fwd_kernel"),
    ("chunk_delta_h", "chunk_gated_delta_rule_fwd_kernel_h_blockdim64"),
    ("cumsum", "chunk_local_cumsum_scalar_kernel"),
)

# SM100-calibrated config indices verified 0-ULP identical to index=0 across all 262K boundary tensors.
_SM100_CONFIG_INDICES: dict[str, int] = {
    "chunk_scaled_dot_kkt_fwd_kernel": 10,                # BK=64, w=2, s=3 (0-ULP vs idx=0)
    "merge_16x16_to_64x64_inverse_kernel": 1,             # w=2, s=3 (0-ULP vs idx=0)
    "recompute_w_u_fwd_kernel": 7,                        # w=8, s=3 (0-ULP vs idx=0)
    "chunk_gated_delta_rule_fwd_kernel_h_blockdim64": 5,  # BV=16, w=2, s=3 (0-ULP vs BV=32; fills 148 SMs, 0 stack spill)
}

# Every autotuned Triton kernel reachable from `fla.modules.conv.triton.kernels`.
_FLA_CONV_KERNELS: tuple[str, ...] = (
    "causal_conv1d_fwd_kernel",
    "causal_conv1d_bwd_kernel",
    "causal_conv1d_update_kernel",
)

# SM100-calibrated (BD, num_warps) configs for Qwen3.5/3.8 conv backward (D=8192, W=4, 16K..262K).
_SM100_CONV_CONFIG_SPECS: dict[str, tuple[int, int]] = {
    "causal_conv1d_fwd_kernel": (64, 4),     # index 8: BD=64, w=4, s=3 (fastest across 16K..262K)
    "causal_conv1d_bwd_kernel": (32, 4),     # index 4: BD=32, w=4, s=3 (fastest across 16K..262K)
    "causal_conv1d_update_kernel": (64, 4),  # index 12: BD=64, w=4, s=3
}

_pinned = False


def _fla_state_bv(bv: int | None = None) -> int | None:
    if bv is None:
        return None
    if bv not in (16, 32, 64):
        raise ValueError(f"FLA state BV must be one of 16, 32, 64; got {bv!r}")
    return bv


_unwrap_autotuner = unwrap_triton_autotuner


def _autotuner(module_name: str, kernel_name: str):
    """Return the Autotuner behind a (possibly Heuristics-wrapped) Triton kernel, or None."""
    try:
        mod = importlib.import_module(f"{__package__}.fla.{module_name}")
    except Exception as e:  # pragma: no cover - vLLM without the vendored FLA ops
        logger.info("[qwen35-gdn] no fla.ops.%s (%s)", module_name, e)
        return None
    return unwrap_triton_autotuner(getattr(mod, kernel_name, None))


def _select_conv_config(configs, kernel_name: str, sm100: bool):
    if sm100 and kernel_name in _SM100_CONV_CONFIG_SPECS:
        target_bd, target_warps = _SM100_CONV_CONFIG_SPECS[kernel_name]
        for cfg in configs:
            if cfg.kwargs.get("BD") == target_bd and cfg.num_warps == target_warps:
                return cfg
    return configs[0]


def _pin_conv_module(mod, sm100: bool) -> list[str]:
    pinned: list[str] = []
    for kernel_name in _FLA_CONV_KERNELS:
        at = unwrap_triton_autotuner(getattr(mod, kernel_name, None))
        if at is None:
            continue
        configs = list(at.configs)
        if len(configs) > 1:
            chosen = _select_conv_config(configs, kernel_name, sm100)
            at.configs = [chosen]
            at.cache.clear()
            pinned.append(f"{kernel_name}:{chosen.kwargs}/w{chosen.num_warps}/s{chosen.num_stages}")
        # `NB` is an unused tl.constexpr autotune key in causal_conv1d_{fwd,bwd}_kernel;
        # canonicalizing it avoids ~800ms per-NB Triton JIT recompilation on unseen dynamic lengths.
        canonicalize_autotuner_nb_key(at)
    return pinned


_conv_pinned_default = False
_conv_pinned_aux_ids: set[int] = set()


def pin_fla_conv_autotune_configs(conv_module=None, *, device=None) -> int:
    """Pin ``fla.modules.conv.triton.kernels`` autotuners to deterministic configs. Idempotent."""
    global _conv_pinned_default
    if conv_module is None and _conv_pinned_default and device is None:
        try:
            from . import fla_backward

            aux_conv = fla_backward._fla_auxiliary.get("conv")
            if aux_conv is None or id(aux_conv) in _conv_pinned_aux_ids:
                return 0
            sm100 = is_sm100()
            pinned = _pin_conv_module(aux_conv, sm100)
            _conv_pinned_aux_ids.add(id(aux_conv))
            if pinned:
                logger.info(
                    "[qwen35-gdn] pinned %d FLA conv autotune configs (sm100=%s): %s",
                    len(pinned),
                    sm100,
                    "; ".join(pinned),
                )
            return len(pinned)
        except Exception:  # pragma: no cover
            return 0

    sm100 = is_sm100(device)
    modules = []
    if conv_module is not None:
        modules.append(conv_module)
    else:
        for mod_name in ("fla.modules.conv.triton.kernels", "fla.modules.conv.triton.ops"):
            try:
                modules.append(importlib.import_module(mod_name))
            except Exception as e:  # pragma: no cover - environments without external fla
                logger.debug("[qwen35-gdn] no %s (%s)", mod_name, e)
        try:
            from . import fla_backward

            aux_conv = fla_backward._fla_auxiliary.get("conv")
            if aux_conv is not None:
                modules.append(aux_conv)
                _conv_pinned_aux_ids.add(id(aux_conv))
        except Exception:  # pragma: no cover
            pass

    pinned: list[str] = []
    for mod in modules:
        pinned.extend(_pin_conv_module(mod, sm100))
    if conv_module is None and device is None:
        _conv_pinned_default = True
    if pinned:
        logger.info(
            "[qwen35-gdn] pinned %d FLA conv autotune configs (sm100=%s): %s",
            len(pinned),
            sm100,
            "; ".join(pinned),
        )
    return len(pinned)


def pin_fla_autotune_configs() -> int:
    """Pin every FLA chunk and conv kernel to one statically-chosen deterministic config. Idempotent."""
    global _pinned

    pinned_count = 0
    sm100 = is_sm100()
    if not _pinned:
        pinned, missing = [], []
        for module_name, kernel_name in _FLA_KERNELS:
            at = _autotuner(module_name, kernel_name)
            if at is None:
                missing.append(f"{module_name}.{kernel_name}")
                continue
            configs = list(at.configs)
            if not configs:
                missing.append(f"{module_name}.{kernel_name}(no configs)")
                continue
            idx = _SM100_CONFIG_INDICES.get(kernel_name, 0) if sm100 else 0
            chosen = configs[idx] if idx < len(configs) else configs[0]
            at.configs = [chosen]
            at.cache.clear()
            pinned.append(f"{kernel_name}:{chosen.kwargs}/w{chosen.num_warps}/s{chosen.num_stages}")

        if missing:
            logger.warning("[qwen35-gdn] could not pin: %s", ", ".join(missing))
        _pinned = True
        pinned_count += len(pinned)
        logger.info("[qwen35-gdn] pinned %d FLA autotune configs (sm100=%s): %s", len(pinned), sm100, "; ".join(pinned))

    pinned_count += pin_fla_conv_autotune_configs()
    return pinned_count


_norm_pinned = False


def pin_gdn_rmsnorm_rows_per_block() -> bool:
    """Make ``RMSNormGated`` (the GDN output norm) batch-invariant. Idempotent."""
    global _norm_pinned

    if _norm_pinned:
        return True
    try:
        from vllm.third_party.flash_linear_attention.ops import layernorm_guard as lg
    except Exception as e:  # pragma: no cover
        logger.warning("[qwen35-gdn] cannot pin RMSNormGated tile height: %s", e)
        return False

    rows = 1
    lg.calc_rows_per_block = lambda M, device: rows
    _norm_pinned = True
    return True
