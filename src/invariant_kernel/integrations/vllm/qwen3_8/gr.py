# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Install the Qwen3.8 gated-residual rollout glue with SM100 hardware dispatch.

Retains vLLM's checkpoint-native merged down/injection Parameter, replicated TP
placement, grouped RMSNorm custom op, and S10/SM100 Linear dispatch. On SM100
(B200), fused PDL combine+norm, SiLU, and gate-mix kernels execute
unconditionally without environment-variable switches (Decision 0011).
"""

from __future__ import annotations

import hashlib
from importlib.metadata import version
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F


_SUPPORTED_VLLM_VERSIONS = {"0.28.1rc1.dev132+ge126687a9", "0.29.0", "0.32.0", "0.35.0rc1", "0.35.0"}
_EXPECTED_HYPERCONNECTION_SHA256 = (
    "3cf42672bbf21b97a070fc8901ddb4eacfa66db4e05913187e5431f9ee905601"
)
_V35_HYPERCONNECTION_SHA256 = (
    "7ec1ba499fc11eaceb630ea2edbf04fb0ba8ea9152c699b31355dd18d29b9ee7"
)
_EXPECTED_HYPERCONNECTION_SHA256S = frozenset(
    {
        "6457124bb3710630bae671848c50864b1d0fc9217135bcec955659e0a0e38f28",
        _EXPECTED_HYPERCONNECTION_SHA256,
        _V35_HYPERCONNECTION_SHA256,
    }
)
_EXPECTED_HC_OPS_SHA256 = (
    "f4af1d4bf4564c6ce18b59f5aa3bc6e4c07a8e785a671de26ff4a92f62927813"
)
_V35_HC_OPS_SHA256 = (
    "de73d0404cf7d9a4342bf5241a148037bbf7b6bcacb27ff2741c16f9d178e0c3"
)
_EXPECTED_HC_OPS_SHA256S = frozenset(
    {
        "1de6e4780d25aecbaf3e36394cef4ac8d58375c708cc41891be36577341393fc",
        _EXPECTED_HC_OPS_SHA256,
        _V35_HC_OPS_SHA256,
    }
)
_PROVIDER = "qwen38_gr_cute_s10_inductor_eager_numerics_v1"
_HC_COUNT = 4

_INSTALLED = False
_GATED_RESIDUAL_CLASS: type | None = None
_EAGER_CAPTURE_GATE_MIX: Any = None
_FUSED_GLUE = True
_PDL_GLUE = True


from invariant_kernel.kernels.common.arch import is_sm100 as _is_sm100
from invariant_kernel.kernels.qwen38.spec import ALL_QWEN4_SPECS

_ALLOWED_GR_GEOMETRIES: frozenset[tuple[int, int, int]] = frozenset(
    (s.gr.hc_count, s.gr.hidden_size, s.gr.low_rank) for s in ALL_QWEN4_SPECS
)


@torch.library.custom_op("invariant_kernel::qwen38_gr_combine", mutates_args=())
def qwen38_gr_combine(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
) -> torch.Tensor:
    from invariant_kernel.kernels.qwen38.gr.glue import combine_norm

    if hidden_states.stride(-1) != 1:
        hidden_states = hidden_states.contiguous()
    if block_output.stride(-1) != 1:
        block_output = block_output.contiguous()
    if injection_logits.stride(-1) != 1:
        injection_logits = injection_logits.contiguous()
    return combine_norm(hidden_states, block_output, injection_logits)[0]


@qwen38_gr_combine.register_fake
def _qwen38_gr_combine_fake(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
) -> torch.Tensor:
    del block_output, injection_logits
    return torch.empty_like(hidden_states, memory_format=torch.contiguous_format)


@torch.library.custom_op("invariant_kernel::qwen38_gr_combine_norm", mutates_args=())
def qwen38_gr_combine_norm(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    from invariant_kernel.kernels.qwen38.gr.glue import combine_norm

    if hidden_states.stride(-1) != 1:
        hidden_states = hidden_states.contiguous()
    if block_output.stride(-1) != 1:
        block_output = block_output.contiguous()
    if injection_logits.stride(-1) != 1:
        injection_logits = injection_logits.contiguous()
    if weight.stride(-1) != 1:
        weight = weight.contiguous()
    return combine_norm(hidden_states, block_output, injection_logits, weight, eps)


@qwen38_gr_combine_norm.register_fake
def _qwen38_gr_combine_norm_fake(
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    del block_output, injection_logits, weight, eps
    return (
        torch.empty_like(hidden_states, memory_format=torch.contiguous_format),
        torch.empty_like(hidden_states, memory_format=torch.contiguous_format),
    )


@torch.library.custom_op("invariant_kernel::qwen38_gr_silu", mutates_args=())
def qwen38_gr_silu(lora: torch.Tensor) -> torch.Tensor:
    from invariant_kernel.kernels.qwen38.gr.glue import silu

    if lora.stride(-1) != 1:
        lora = lora.contiguous()
    return silu(lora)


@qwen38_gr_silu.register_fake
def _qwen38_gr_silu_fake(lora: torch.Tensor) -> torch.Tensor:
    return torch.empty_like(lora, memory_format=torch.contiguous_format)


@torch.library.custom_op("invariant_kernel::qwen38_gr_gate_pdl", mutates_args=())
def qwen38_gr_gate_pdl(
    normalized: torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    from invariant_kernel.kernels.qwen38.gr.gate_pdl import gr_gate_pdl

    if normalized.stride(-1) != 1:
        normalized = normalized.contiguous()
    if gate_logits.stride(-1) != 1:
        gate_logits = gate_logits.contiguous()
    return gr_gate_pdl(normalized, gate_logits)


@qwen38_gr_gate_pdl.register_fake
def _qwen38_gr_gate_pdl_fake(
    normalized: torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    del gate_logits
    return normalized.new_empty((normalized.shape[0], normalized.shape[-1] // _HC_COUNT))


@torch.library.custom_op(
    "invariant_kernel::qwen38_gr_grouped_gemma_rmsnorm", mutates_args=()
)
def qwen38_gr_grouped_gemma_rmsnorm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> torch.Tensor:
    """Opaque wrapper around vLLM's ``grouped_gemma_rmsnorm`` Triton kernel.

    Prevents TorchDynamo from tracing into ``vllm>=0.35`` ``hc.py::grouped_gemma_rmsnorm``,
    which calls ``@functools.lru_cache``-wrapped ``current_platform.is_arch_support_pdl()``
    (fatal ``gb0177`` graph break under ``VLLM_COMPILE mode=3``), while preserving exact
    0-ULP kernel dispatch.
    """
    from vllm.models.qwen4_exp.nvidia.ops.hc import grouped_gemma_rmsnorm

    if hidden_states.stride(-1) != 1:
        hidden_states = hidden_states.contiguous()
    if not weight.is_contiguous():
        weight = weight.contiguous()
    return grouped_gemma_rmsnorm(hidden_states, weight, eps, hc_count)


@qwen38_gr_grouped_gemma_rmsnorm.register_fake
def _qwen38_gr_grouped_gemma_rmsnorm_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    hc_count: int,
) -> torch.Tensor:
    del weight, eps, hc_count
    return torch.empty_like(hidden_states, memory_format=torch.contiguous_format)


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _module_lowrank(module: Any) -> int:
    """Resolve GatedResidual low-rank width across vLLM <=0.32 (`lora_rank`) and >=0.35 (`hc_lowrank`)."""
    rank = getattr(module, "hc_lowrank", None)
    if rank is None:
        rank = module.lora_rank
    return int(rank)


def _validate_instance(module: Any, hidden_states: torch.Tensor) -> tuple[int, int, int]:
    observed = (
        int(module.hc_count),
        int(module.hidden_size),
        _module_lowrank(module),
    )
    if observed not in _ALLOWED_GR_GEOMETRIES:
        raise RuntimeError(
            f"Qwen4 rollout GR geometry changed: {observed}, expected one of {sorted(_ALLOWED_GR_GEOMETRIES)}"
        )
    hc_count, hidden_size, _ = observed
    hyper_hidden_size = hc_count * hidden_size
    if hidden_states.ndim != 2 or hidden_states.shape[-1] != hyper_hidden_size:
        raise RuntimeError(
            f"Qwen4 rollout GR requires packed [M,{hyper_hidden_size}] hidden states; "
            f"got {tuple(hidden_states.shape)}"
        )
    if hidden_states.dtype is not torch.bfloat16 or not hidden_states.is_cuda:
        raise RuntimeError("Qwen4 rollout GR requires CUDA BF16 hidden states")
    return observed


def _hf_default_gate_mix(
    normalized: torch.Tensor,
    gate_logits: torch.Tensor,
) -> torch.Tensor:
    """Compiler-visible reference expression matching Transformers eager GR glue."""

    hidden_size = normalized.shape[-1] // _HC_COUNT
    normalized_streams = normalized.unflatten(-1, (_HC_COUNT, hidden_size))
    gate_streams = gate_logits.unflatten(-1, (_HC_COUNT, hidden_size))
    return (torch.sigmoid(gate_streams) * normalized_streams).mean(dim=-2)


def _get_eager_capture_gate_mix() -> Any:
    global _EAGER_CAPTURE_GATE_MIX
    if _EAGER_CAPTURE_GATE_MIX is None:
        _EAGER_CAPTURE_GATE_MIX = torch.compile(
            _hf_default_gate_mix,
            backend="inductor",
            fullgraph=True,
            dynamic=True,
            options={
                "fallback_by_default": False,
                "emulate_precision_casts": True,
                "eager_numerics.division_rounding": True,
            },
        )
    return _EAGER_CAPTURE_GATE_MIX


def _combine_from_logits(
    module: Any,
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection_logits: torch.Tensor,
) -> torch.Tensor:
    hc_count, hidden_size, _ = _validate_instance(module, hidden_states)
    expected_m = hidden_states.shape[0]
    if tuple(block_output.shape) != (expected_m, hidden_size):
        raise RuntimeError(
            "Qwen4 rollout GR block output changed: "
            f"{tuple(block_output.shape)}"
        )
    if tuple(injection_logits.shape) != (expected_m, hc_count):
        raise RuntimeError(
            "Qwen4 rollout GR injection logits changed: "
            f"{tuple(injection_logits.shape)}"
        )
    on_sm100 = (
        _FUSED_GLUE
        if torch.compiler.is_compiling()
        else (_FUSED_GLUE and _is_sm100(hidden_states.device))
    )
    if on_sm100:
        return qwen38_gr_combine(hidden_states, block_output, injection_logits)
    injection_weights = 2 * torch.sigmoid(injection_logits / module.hc_count)
    streams = hidden_states.unflatten(-1, (hc_count, hidden_size))
    combined = streams + block_output.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return combined.flatten(-2)


def _project_gate(module: Any, normalized: torch.Tensor):
    from invariant_kernel.kernels.qwen38.gr.gated_residual import (
        qwen38_gr_linear_forward,
    )

    if module.use_combine:
        split_sizes = [_module_lowrank(module), module.hc_count, module.pad_size]
        projected = qwen38_gr_linear_forward(
            normalized, module.input_mix_weight_down_block_inject.weight
        )
        lora, injection_logits, _ = projected.split(split_sizes, dim=-1)
    else:
        lora = qwen38_gr_linear_forward(
            normalized, module.input_mix_weight_down.weight
        )
        injection_logits = None
    on_sm100 = (
        True
        if torch.compiler.is_compiling()
        else _is_sm100(normalized.device)
    )
    if _FUSED_GLUE and on_sm100:
        lora = qwen38_gr_silu(lora)
    else:
        lora = F.silu(lora / module.hc_count)
    if _PDL_GLUE and on_sm100:
        gate_logits = qwen38_gr_linear_forward(
            lora.contiguous(), module.input_mix_weight_up.weight
        )
        block_input = qwen38_gr_gate_pdl(normalized, gate_logits)
    else:
        gate_logits = module.input_mix_weight_up(lora)
        gate_mix = _get_eager_capture_gate_mix()
        block_input = gate_mix(normalized, gate_logits)
    if block_input.dtype is not torch.bfloat16:
        raise RuntimeError(
            "Qwen3.8 rollout GR changed the model-dtype edge: "
            f"normalized={normalized.dtype}, gate={gate_logits.dtype}, "
            f"block_input={block_input.dtype}"
        )
    if injection_logits is not None and injection_logits.dtype is not torch.bfloat16:
        raise RuntimeError(
            "Qwen3.8 rollout GR injection logits must remain BF16, got "
            f"{injection_logits.dtype}"
        )
    return block_input, injection_logits


def _mix(
    self: Any,
    hidden_states: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    _validate_instance(self, hidden_states)
    normalized = qwen38_gr_grouped_gemma_rmsnorm(
        hidden_states,
        self.hc_norm.weight,
        float(self.config.rms_norm_eps),
        int(self.hc_count),
    )
    block_input, injection_logits = _project_gate(self, normalized)
    return hidden_states, block_input, injection_logits


def _combine_and_mix(
    self: Any,
    hidden_states: torch.Tensor,
    prev_block_output: torch.Tensor,
    prev_injection: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    on_sm100 = (
        _FUSED_GLUE
        if torch.compiler.is_compiling()
        else (_FUSED_GLUE and _is_sm100(hidden_states.device))
    )
    if on_sm100:
        _validate_instance(self, hidden_states)
        hidden_states, normalized = qwen38_gr_combine_norm(
            hidden_states,
            prev_block_output,
            prev_injection,
            self.hc_norm.weight,
            float(self.config.rms_norm_eps),
        )
        block_input, injection_logits = _project_gate(self, normalized)
        return hidden_states, block_input, injection_logits

    hidden_states = _combine_from_logits(
        self, hidden_states, prev_block_output, prev_injection
    )
    normalized = qwen38_gr_grouped_gemma_rmsnorm(
        hidden_states,
        self.hc_norm.weight,
        float(self.config.rms_norm_eps),
        int(self.hc_count),
    )
    block_input, injection_logits = _project_gate(self, normalized)
    return hidden_states, block_input, injection_logits


def _combine(
    self: Any,
    hidden_states: torch.Tensor,
    block_output: torch.Tensor,
    injection: torch.Tensor,
) -> torch.Tensor:
    return _combine_from_logits(self, hidden_states, block_output, injection)


for _function in (_mix, _combine_and_mix, _combine):
    _function._batch_invariant_qwen38_gr_provider = _PROVIDER


def install_qwen38_gr_vllm() -> bool:
    """Bind the SM100-dispatched GR policy to vLLM Qwen4Exp."""

    global _INSTALLED, _GATED_RESIDUAL_CLASS, _FUSED_GLUE, _PDL_GLUE
    from vllm.models.qwen4_exp.nvidia import hyperconnection
    from vllm.models.qwen4_exp.nvidia.ops import hc as hc_ops

    installed_version = version("vllm")
    if (
        installed_version not in _SUPPORTED_VLLM_VERSIONS
        and installed_version.partition("+")[0] not in _SUPPORTED_VLLM_VERSIONS
    ):
        raise RuntimeError(
            f"unsupported Qwen3.8 GR vLLM version {installed_version!r}"
        )
    locked_sources = (
        (Path(hyperconnection.__file__).resolve(), _EXPECTED_HYPERCONNECTION_SHA256S),
        (Path(hc_ops.__file__).resolve(), _EXPECTED_HC_OPS_SHA256S),
    )
    for path, expected in locked_sources:
        actual = _sha256(path)
        if actual not in expected:
            raise RuntimeError(
                f"unsupported Qwen3.8 GR source {path}: {actual}, expected one of {sorted(expected)}"
            )

    sm100 = _is_sm100()
    from invariant_kernel.kernels.qwen38.gr.virtual import configure_pdl

    configure_pdl(sm100)
    _FUSED_GLUE = sm100
    _PDL_GLUE = sm100
    if not sm100:
        _get_eager_capture_gate_mix()

    cls = hyperconnection.GatedResidual
    if _INSTALLED:
        if (
            cls is not _GATED_RESIDUAL_CLASS
            or cls.mix is not _mix
            or cls.combine_and_mix is not _combine_and_mix
            or cls.combine is not _combine
        ):
            raise RuntimeError("Qwen3.8 rollout GR binding changed after install")
        return True
    if getattr(cls, "_batch_invariant_qwen38_gr_provider", None) is not None:
        raise RuntimeError("Qwen3.8 rollout GR had an unexpected pre-existing patch")

    cls.mix = _mix
    cls.combine_and_mix = _combine_and_mix
    cls.combine = _combine
    cls._batch_invariant_qwen38_gr_provider = _PROVIDER
    cls._batch_invariant_qwen38_gr_eager_capture = True
    cls._batch_invariant_qwen38_gr_pdl = _PDL_GLUE
    _GATED_RESIDUAL_CLASS = cls
    _INSTALLED = True
    return True


__all__ = ["install_qwen38_gr_vllm"]
