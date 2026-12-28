# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Install repository-owned Qwen3.8 TP4 Linear schedules and SM100 CuTe dispatch into pinned vLLM."""

from __future__ import annotations

from functools import wraps
import hashlib
from importlib.metadata import version
from pathlib import Path

import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.qwen38.linear_configs import (
    QWEN38_LINEAR_CONFIG_CANDIDATE,
    QWEN38_TP4_SM100_LINEAR_CONFIGS,
    QWEN4_35B_SM100_LINEAR_CONFIGS,
    Qwen38LinearShapeConfig,
)
from invariant_kernel.kernels.qwen38.linear_sm100 import (
    QWEN38_VLLM_SM100_SHAPES,
    QWEN4_35B_VLLM_SM100_SHAPES,
    run_qwen38_vllm_sm100_linear_into,
)
from .fp8 import (
    install_qwen38_fp8_linear_hooks,
    maybe_run_qwen38_sm100_fp8_linear,
)


QWEN4_VLLM_SM100_SHAPES: frozenset[tuple[int, int]] = (
    QWEN38_VLLM_SM100_SHAPES | QWEN4_35B_VLLM_SM100_SHAPES
)

# Stock vLLM 0.32 Blackwell matmul table keys (never overwrite to preserve Qwen2/3/3.5 fallback).
_BUILTIN_VLLM_BLACKWELL_SHAPES: frozenset[tuple[int, int]] = frozenset(
    {
        (2048, 2048),
        (2048, 6144),
        (4096, 2048),
        (12288, 2048),
        (151936, 2048),
    }
)


# Pinned vLLM releases with verified native batch-invariant config tables.
_SUPPORTED_VLLM_VERSIONS = {"0.28.1rc1.dev132+ge126687a9", "0.29.0", "0.32.0", "0.35.0rc1", "0.35.0"}
_EXPECTED_CONFIG_SOURCE_SHA256 = (
    "c950070fdb91ffe7f1e3e01420d64dcbda666edc3c2d692a21f96bd18f218802"
)
_V35_CONFIG_SOURCE_SHA256 = (
    "c76c3f24aaab067a72b869c73e5c767c08418e162508290a41ee79217abc4bb3"
)
_EXPECTED_CONFIG_SOURCE_SHA256S = frozenset(
    {
        "67f8e2a98d55511fe28c43e0ebce6d0101942e905857f87383e8b9ac0080a4e5",
        _EXPECTED_CONFIG_SOURCE_SHA256,
        _V35_CONFIG_SOURCE_SHA256,
    }
)
_INSTALLED = False
_SM100_DISPATCH_INSTALLED = False
_SM100_DEVICE = False
_SM100_LINEAR_MARKER = "_batch_invariant_qwen38_sm100_linear_dispatch"


def _validate_qwen38_sm100_linear_inputs(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
) -> tuple[int, int] | None:
    """Validate dtype, CUDA placement, and shape shared by eager and compiled SM100 linear."""
    if (
        bias is not None
        or x.dtype is not torch.bfloat16
        or weight.dtype is not torch.bfloat16
        or not x.is_cuda
        or not weight.is_cuda
        or x.device != weight.device
        or x.ndim < 2
        or weight.ndim != 2
    ):
        return None
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if (n, k) not in QWEN4_VLLM_SM100_SHAPES or int(x.shape[-1]) != k:
        return None
    return n, k


@torch.library.custom_op("invariant_kernel::qwen38_sm100_linear", mutates_args=())
def qwen38_sm100_linear(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """Opaque 0-ULP SM100 CuTe/DeepGEMM linear boundary for TorchDynamo/Inductor."""
    out = _maybe_run_qwen38_sm100_linear(x, weight, None, _from_custom_op=True)
    if out is None:
        raise RuntimeError(
            "qwen38_sm100_linear requires bias-free SM100 CUDA BF16 inputs with a "
            f"supported Qwen3.8/Qwen4 shape, got x={tuple(x.shape)} ({x.dtype}, {x.device}), "
            f"weight={tuple(weight.shape)} ({weight.dtype}, {weight.device})"
        )
    return out


@qwen38_sm100_linear.register_fake
def _qwen38_sm100_linear_fake(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    return x.new_empty((*x.shape[:-1], weight.shape[0]))


def _maybe_run_qwen38_sm100_linear(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None,
    *,
    _from_custom_op: bool = False,
) -> torch.Tensor | None:
    """Route bias-free SM100 BF16 Qwen3.8 linear shapes to 0-ULP CuTe/DeepGEMM."""
    shape = _validate_qwen38_sm100_linear_inputs(x, weight, bias)
    if shape is None:
        return None
    n, k = shape
    if not _from_custom_op:
        if torch.compiler.is_compiling():
            if not _SM100_DEVICE:
                return None
            return qwen38_sm100_linear(x, weight)
        if not is_sm100(x.device):
            return None
    x_2d = x.reshape(-1, k)
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()
    if (x_2d.data_ptr() & 15) != 0:
        x_2d = x_2d.clone()
        if (x_2d.data_ptr() & 15) != 0:
            raise RuntimeError(
                "Qwen3.8 SM100 0-ULP linear activation x_2d remained 16B-unaligned after clone "
                f"(data_ptr={x_2d.data_ptr():#x})"
            )
    w_2d = weight
    if not w_2d.is_contiguous():
        w_2d = w_2d.contiguous()
    if (w_2d.data_ptr() & 15) != 0:
        w_2d = w_2d.clone()
        if (w_2d.data_ptr() & 15) != 0:
            raise RuntimeError(
                "Qwen3.8 SM100 0-ULP linear weight remained 16B-unaligned after clone "
                f"(data_ptr={w_2d.data_ptr():#x})"
            )
    out = torch.empty((int(x_2d.shape[0]), n), dtype=torch.bfloat16, device=x.device)
    run_qwen38_vllm_sm100_linear_into(x_2d, w_2d, out)
    if x.ndim == 2:
        return out
    return out.view(*x.shape[:-1], n)


def _install_qwen38_sm100_vllm_linear_dispatch() -> bool:
    """Patch vLLM unquantized linear & LM-head methods to dispatch Qwen3.8 shapes on SM100."""
    global _SM100_DISPATCH_INSTALLED, _SM100_DEVICE
    if _SM100_DISPATCH_INSTALLED:
        return True
    try:
        import vllm.envs as envs
        from vllm.model_executor.layers.linear import UnquantizedLinearMethod
        from vllm.model_executor.layers.vocab_parallel_embedding import (
            UnquantizedEmbeddingMethod,
        )
    except ModuleNotFoundError as exc:
        if exc.name and exc.name.startswith("vllm"):
            return False
        raise

    _SM100_DEVICE = is_sm100()

    if not getattr(UnquantizedLinearMethod.apply, _SM100_LINEAR_MARKER, False):
        orig_linear_apply = UnquantizedLinearMethod.apply

        @wraps(orig_linear_apply)
        def sm100_linear_apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if getattr(layer, "_qwen38_fp8_w8a8", False):
                fp8_out = maybe_run_qwen38_sm100_fp8_linear(layer, x, bias)
                if fp8_out is not None:
                    return fp8_out
            if envs.VLLM_BATCH_INVARIANT:
                out = _maybe_run_qwen38_sm100_linear(x, layer.weight, bias)
                if out is not None:
                    return out
            return orig_linear_apply(self, layer, x, bias)

        setattr(sm100_linear_apply, _SM100_LINEAR_MARKER, True)
        UnquantizedLinearMethod.apply = sm100_linear_apply

    if not getattr(UnquantizedEmbeddingMethod.apply, _SM100_LINEAR_MARKER, False):
        orig_embed_apply = UnquantizedEmbeddingMethod.apply

        @wraps(orig_embed_apply)
        def sm100_embedding_apply(
            self,
            layer: torch.nn.Module,
            x: torch.Tensor,
            bias: torch.Tensor | None = None,
        ) -> torch.Tensor:
            if envs.VLLM_BATCH_INVARIANT:
                out = _maybe_run_qwen38_sm100_linear(x, layer.weight, bias)
                if out is not None:
                    return out
            return orig_embed_apply(self, layer, x, bias)

        setattr(sm100_embedding_apply, _SM100_LINEAR_MARKER, True)
        UnquantizedEmbeddingMethod.apply = sm100_embedding_apply

    _SM100_DISPATCH_INSTALLED = True
    return True


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def install_qwen38_linear_configs_vllm() -> dict[str, object]:
    """Register the shared schedules before Qwen3.8 model compilation."""

    global _INSTALLED
    installed_version = version("vllm")
    if (
        installed_version not in _SUPPORTED_VLLM_VERSIONS
        and installed_version.partition("+")[0] not in _SUPPORTED_VLLM_VERSIONS
    ):
        raise RuntimeError(
            "unsupported Qwen3.8 invariant Linear vLLM version "
            f"{installed_version!r}"
        )
    from vllm.model_executor.determinism import batch_invariant_configs as target

    source = Path(target.__file__).resolve()
    actual_sha = _sha256(source)
    if actual_sha not in _EXPECTED_CONFIG_SOURCE_SHA256S:
        raise RuntimeError(
            f"unsupported Qwen3.8 invariant Linear config source {source}: "
            f"{actual_sha}, expected one of {sorted(_EXPECTED_CONFIG_SOURCE_SHA256S)}"
        )

    blackwell = target._BATCH_INVARIANT_MATMUL_TUNED_CONFIGS["blackwell"]
    combined_configs: dict[tuple[int, int], Qwen38LinearShapeConfig] = dict(
        QWEN4_35B_SM100_LINEAR_CONFIGS
    )
    combined_configs.update(QWEN38_TP4_SM100_LINEAR_CONFIGS)

    installed = {}
    for shape_key, source_shape in combined_configs.items():
        candidate = target._MatmulShapeConfig(
            block_k=source_shape.block_k,
            m_buckets=tuple(
                (
                    max_m,
                    target._MatmulMConfig(
                        source_m.block_m,
                        source_m.block_n,
                        source_m.num_warps,
                        source_m.num_stages,
                    ),
                )
                for max_m, source_m in source_shape.m_buckets
            ),
        )
        existing = blackwell.get(shape_key)
        if existing is not None and existing != candidate:
            if shape_key in _BUILTIN_VLLM_BLACKWELL_SHAPES:
                installed[shape_key] = existing
                continue
            raise RuntimeError(
                f"conflicting Qwen3.8 invariant Linear config for {shape_key}: "
                f"{existing!r}"
            )
        blackwell[shape_key] = candidate
        installed[shape_key] = candidate

    resolved = target._TUNED_MATMUL_CONFIGS_FOR_DEVICE
    if target._TUNED_MATMUL_CONFIGS_RESOLVED and resolved is not None:
        if resolved is not blackwell:
            raise RuntimeError(
                "Qwen3.8 invariant Linear configs require the resolved Blackwell table"
            )
        for shape_key, candidate in installed.items():
            if resolved.get(shape_key) != candidate:
                raise RuntimeError(
                    f"resolved Qwen3.8 invariant Linear config missing {shape_key}"
                )

    sm100_dispatch = _install_qwen38_sm100_vllm_linear_dispatch()
    fp8_hooks = install_qwen38_fp8_linear_hooks()
    _INSTALLED = True
    return {
        "candidate": QWEN38_LINEAR_CONFIG_CANDIDATE,
        "shape_count": len(installed),
        "config_source": str(source),
        "config_source_sha256": actual_sha,
        "resolved_table_updated": resolved is blackwell,
        "sm100_dispatch_installed": sm100_dispatch,
        "fp8_linear_hooks_installed": fp8_hooks,
    }


__all__ = ["install_qwen38_linear_configs_vllm"]
