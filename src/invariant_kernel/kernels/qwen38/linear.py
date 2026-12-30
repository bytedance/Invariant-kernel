# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 rank-local BF16 projection and F-side four-leaf O projection.

The rollout QSA and GDN modules use different producers, but both terminate in
the same row-parallel projection: a rank-local ``[M, 1536]`` activation times a
``[2560, 1536]`` weight shard.  Training runs one full-head body (the
vLLM-derived contiguous QSA body or the retained HF GDN body), then reproduces
only that projection's rollout reduction arithmetic in one standalone CuTe kernel:
four independent K=1536 accumulators stay in TMEM until the epilogue casts each
leaf to BF16 and applies the literal tree
``(P0 + P1) + (P2 + P3)``.  A materialized implementation remains only as the
qualification oracle.

All projection shapes below are the physical TP4-local shapes instantiated by
``Qwen/Qwen3.8-Flash-Next``.  The calibrated SM100 Lean/QuACK/DeepGEMM
schedules in :mod:`.linear_sm100` match ``deep_gemm.bf16_gemm_nt``
(``compiled_dims="nk"``) at 0-ULP; this module owns strict shape/layout checks
and the shared local reduction.  It does not own Parameters, checkpoint
packing, distributed transport, or autograd.
"""

from __future__ import annotations

from typing import Any

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100, is_sm103
from ..common.linear.deep_gemm_loader import (
    DEFAULT_DEEP_GEMM_VERSION,
    make_deep_gemm_loader,
)
from .spec import QWEN38_FLASH_NEXT_SPEC, QWEN4_35B_A3B_SPEC


QWEN38_HIDDEN_SIZE = QWEN38_FLASH_NEXT_SPEC.linear.hidden_size
QWEN38_ATTN_TOTAL_WIDTH = QWEN38_FLASH_NEXT_SPEC.linear.attn_total_width
QWEN38_ROLLOUT_TP = QWEN38_FLASH_NEXT_SPEC.default_rollout_tp
QWEN38_ATTN_LOCAL_WIDTH = QWEN38_ATTN_TOTAL_WIDTH // QWEN38_ROLLOUT_TP
QWEN4_35B_HIDDEN_SIZE = QWEN4_35B_A3B_SPEC.linear.hidden_size
QWEN4_35B_ATTN_TOTAL_WIDTH = QWEN4_35B_A3B_SPEC.linear.attn_total_width
QWEN4_35B_ROLLOUT_TP = QWEN4_35B_A3B_SPEC.default_rollout_tp
QWEN38_DEEP_GEMM_VERSION = DEFAULT_DEEP_GEMM_VERSION
QWEN38_FSDP_O_PROJECTION_ABI = "cute_sm100_tp4_bf16_tree"

QWEN38_QSA_OFFICIAL_PROJECTION_SHAPES = {
    "index": (640, 2560),
    "q": (12288, 2560),
    "k": (512, 2560),
    "v": (512, 2560),
    "out": (2560, 6144),
}

QWEN38_GDN_OFFICIAL_PROJECTION_SHAPES = {
    "in_qkv": (10240, 2560),
    "in_z": (6144, 2560),
    "in_b": (48, 2560),
    "in_a": (48, 2560),
    "out": (2560, 6144),
}

QWEN4_35B_QSA_OFFICIAL_PROJECTION_SHAPES = {
    "index": (640, 2048),
    "q": (8192, 2048),
    "k": (512, 2048),
    "v": (512, 2048),
    "out": (2048, 4096),
}

QWEN4_35B_GDN_OFFICIAL_PROJECTION_SHAPES = {
    "in_qkv": (8192, 2048),
    "in_z": (4096, 2048),
    "in_b": (32, 2048),
    "in_a": (32, 2048),
    "out": (2048, 4096),
}

# ``(N, K)`` rather than PyTorch weight notation.  Packed projection shapes
# match the actual vLLM modules.  The F-side adapter may assemble these exact
# physical weights transiently from the official split Parameters.
QWEN38_ATTENTION_BF16_LINEAR_SHAPES = {
    (3584, 2560): "qsa_rank_local_qkv_gate",
    (640, 2560): "qsa_replicated_index_qk",
    (4096, 2560): "gdn_rank_local_qkvz",
    (24, 2560): "gdn_rank_local_ba",
    (2560, 1536): "qsa_or_gdn_rank_local_output",
    # Training-forward shapes preserve the official checkpoint/FSDP Parameter
    # topology.  They are separate GEMM calls, never persistent packed weights.
    (12288, 2560): "qsa_official_q_gate",
    (512, 2560): "qsa_official_k_or_v",
    (10240, 2560): "gdn_official_qkv",
    (6144, 2560): "gdn_official_z",
    (48, 2560): "gdn_official_b_or_a",
}

QWEN4_35B_ATTENTION_BF16_LINEAR_SHAPES = {
    (9856, 2048): "qsa_tp1_qkv_index_gate",
    (9216, 2048): "qsa_tp1_qkv_gate",
    (5248, 2048): "qsa_tp2_qkv_index_gate",
    (4608, 2048): "qsa_tp2_qkv_gate",
    (3200, 2048): "qsa_tp4_qkv_index_gate",
    (2560, 2048): "qsa_tp4_qkv_gate",
    (2176, 2048): "qsa_tp8_qkv_index_gate",
    (640, 2048): "qsa_replicated_index_qk",
    (8192, 2048): "qsa_official_q_gate_or_gdn_official_qkv_or_ple_key",
    (512, 2048): "qsa_official_k_or_v",
    (12288, 2048): "gdn_tp1_qkvz",
    (6144, 2048): "gdn_tp2_qkvz",
    (3072, 2048): "gdn_tp4_qkvz",
    (1536, 2048): "gdn_tp8_qkvz_or_qsa_tp8_qkv",
    (4096, 2048): "gdn_official_z",
    (64, 2048): "gdn_tp1_ba",
    (32, 2048): "gdn_official_b_or_a_or_tp2_ba",
    (16, 2048): "gdn_tp4_ba",
    (8, 2048): "gdn_tp8_ba",
    (2048, 4096): "qsa_or_gdn_tp1_output",
    (2048, 2048): "qsa_or_gdn_tp2_output_or_ple_value",
    (2048, 1024): "qsa_or_gdn_tp4_output",
    (2048, 512): "qsa_or_gdn_tp8_output",
    (10240, 2048): "ple_merged_kv",
    (256, 2048): "moe_router_bf16",
}

QWEN4_FAMILY_ATTENTION_BF16_LINEAR_SHAPES = {
    **QWEN38_ATTENTION_BF16_LINEAR_SHAPES,
    **QWEN4_35B_ATTENTION_BF16_LINEAR_SHAPES,
}

_SUPPORTED_O_PROJ_SHAPES: dict[tuple[int, int], tuple[int, tuple[int, ...]]] = {
    # (hidden_size, attn_total_width) -> (default_tp_size, supported_tp_sizes)
    (QWEN38_HIDDEN_SIZE, QWEN38_ATTN_TOTAL_WIDTH): (QWEN38_ROLLOUT_TP, (4,)),
    (QWEN4_35B_HIDDEN_SIZE, QWEN4_35B_ATTN_TOTAL_WIDTH): (QWEN4_35B_ROLLOUT_TP, (1, 2, 4)),
}
_SUPPORTED_STRIDED_O_PROJ_VIEWS: dict[tuple[int, int], int] = {
    (QWEN38_HIDDEN_SIZE, QWEN38_ATTN_LOCAL_WIDTH): QWEN38_ATTN_TOTAL_WIDTH,
    (QWEN4_35B_HIDDEN_SIZE, QWEN4_35B_ATTN_TOTAL_WIDTH // 2): QWEN4_35B_ATTN_TOTAL_WIDTH,
    (QWEN4_35B_HIDDEN_SIZE, QWEN4_35B_ATTN_TOTAL_WIDTH // 4): QWEN4_35B_ATTN_TOTAL_WIDTH,
    (QWEN4_35B_HIDDEN_SIZE, QWEN4_35B_ATTN_TOTAL_WIDTH // 8): QWEN4_35B_ATTN_TOTAL_WIDTH,
}


_load_deep_gemm = make_deep_gemm_loader(
    required_version=QWEN38_DEEP_GEMM_VERSION,
    consumer_label="Qwen3.8 invariant attention projections",
    allow_vllm_vendored=True,
    require_bf16_gemm_nt=True,
    track_sys_modules=False,
)


def qwen38_deep_gemm_runtime_info() -> dict[str, Any]:
    """Return the executed BF16 linear backend provenance."""
    if is_sm103():
        import importlib
        import importlib.metadata as _im
        import importlib.util as _iu

        spec = _iu.find_spec("quack")
        if spec is None:
            raise RuntimeError("Qwen3.8 invariant attention projections on SM103 require quack CuTe kernels")
        quack_mod = importlib.import_module("quack")
        try:
            ver = str(_im.version("quack-kernels"))
        except Exception:
            ver = str(getattr(quack_mod, "__version__", "sm103-quack"))
        return {
            "module": str(quack_mod.__name__),
            "module_path": str(getattr(quack_mod, "__file__", "")),
            "version": ver,
            "extension_path": "",
        }

    deep_gemm = _load_deep_gemm()
    extension = getattr(deep_gemm, "_C", None)
    return {
        "module": str(deep_gemm.__name__),
        "module_path": str(getattr(deep_gemm, "__file__", "")),
        "version": str(getattr(deep_gemm, "__version__", "")),
        "extension_path": str(getattr(extension, "__file__", "")),
    }


def _validate_projection(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor | None,
) -> tuple[int, int]:
    if hidden_states.ndim != 2 or weight.ndim != 2:
        raise RuntimeError("Qwen3.8 invariant projection requires 2D tensors")
    if hidden_states.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        raise RuntimeError("Qwen3.8 invariant projection requires BF16 tensors")
    if hidden_states.shape[1] != weight.shape[1]:
        raise RuntimeError("Qwen3.8 invariant projection K dimensions differ")
    n, k = map(int, weight.shape)
    if (
        (n, k) not in QWEN4_FAMILY_ATTENTION_BF16_LINEAR_SHAPES
        and (n, k) not in _SUPPORTED_O_PROJ_SHAPES
    ):
        raise RuntimeError(
            f"unsupported Qwen3.8 attention projection shape {(n, k)}"
        )
    if not hidden_states.is_cuda or hidden_states.device != weight.device:
        raise RuntimeError("Qwen3.8 invariant projection requires one CUDA device")
    if not is_sm100(hidden_states.device):
        raise RuntimeError("Qwen3.8 invariant projection supports only B200/SM100")
    # A full HF/FSDP O-projection Parameter is [2560, 6144] (Qwen3.8) or
    # [2048, 4096] (Qwen4-35B).  Its rollout-rank K slices are regular K-major
    # views with row stride equal to the full O-proj width, and DeepGEMM's TMA
    # descriptor consumes that stride directly.  Accept those physical views in
    # addition to ordinary contiguous tensors; no weight repack is needed.
    expected_full_stride = _SUPPORTED_STRIDED_O_PROJ_VIEWS.get((n, k))

    def is_supported_layout(tensor: torch.Tensor) -> bool:
        if tensor.is_contiguous():
            return True
        return (
            expected_full_stride is not None
            and tensor.stride(1) == 1
            and tensor.stride(0) == expected_full_stride
            and tensor.data_ptr() % 16 == 0
            and tensor.stride(0) * tensor.element_size() % 16 == 0
        )

    if not is_supported_layout(hidden_states) or not is_supported_layout(weight):
        raise RuntimeError(
            "Qwen3.8 invariant projection requires contiguous tensors or "
            "aligned official-O-projection K views"
        )
    expected = (int(hidden_states.shape[0]), n)
    if output is not None and (
        tuple(output.shape) != expected
        or output.dtype is not torch.bfloat16
        or output.device != hidden_states.device
        or not output.is_contiguous()
    ):
        raise RuntimeError(
            f"Qwen3.8 invariant projection output must be contiguous BF16 {expected}"
        )
    return expected


def qwen38_bf16_linear_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Run one physical Qwen3.8 attention projection with fixed N/K."""

    m, n = _validate_projection(hidden_states, weight, output)
    if output is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Qwen3.8 invariant projection output must be prepared before graph capture"
            )
        output = torch.empty(
            (m, n), dtype=torch.bfloat16, device=hidden_states.device
        )
    k = int(weight.shape[1])
    from .linear_sm100 import (
        QWEN4_FAMILY_SM100_DISPATCH,
        run_deepgemm_nt_into,
        run_qwen38_sm100_linear_into,
    )

    if (n, k) in QWEN4_FAMILY_SM100_DISPATCH:
        run_qwen38_sm100_linear_into(
            hidden_states,
            weight,
            output,
            load_deep_gemm_fn=_load_deep_gemm,
        )
    else:
        run_deepgemm_nt_into(
            hidden_states,
            weight,
            output,
            load_deep_gemm_fn=_load_deep_gemm,
            compiled_dims="nk",
        )
    return output


@triton.jit
def _qwen38_attention_tp2_tree_kernel(
    leaves_ptr,
    output_ptr,
    numel,
    plane_stride,
    BLOCK: tl.constexpr,
) -> None:
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    ps64 = plane_stride.to(tl.int64)
    mask = offset < numel.to(tl.int64)
    leaf_0 = tl.load(leaves_ptr + offset, mask=mask)
    leaf_1 = tl.load(leaves_ptr + ps64 + offset, mask=mask)
    result = (leaf_0.to(tl.float32) + leaf_1.to(tl.float32)).to(tl.bfloat16)
    tl.store(output_ptr + offset, result, mask=mask)


@triton.jit
def _qwen38_attention_tp4_tree_kernel(
    leaves_ptr,
    output_ptr,
    numel,
    plane_stride,
    BLOCK: tl.constexpr,
) -> None:
    offset = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK).to(tl.int64)
    ps64 = plane_stride.to(tl.int64)
    mask = offset < numel.to(tl.int64)
    leaf_0 = tl.load(leaves_ptr + offset, mask=mask)
    leaf_1 = tl.load(leaves_ptr + ps64 + offset, mask=mask)
    leaf_2 = tl.load(leaves_ptr + 2 * ps64 + offset, mask=mask)
    leaf_3 = tl.load(leaves_ptr + 3 * ps64 + offset, mask=mask)

    # Every edge is a model-dtype edge.  Keeping the casts explicit prevents
    # Triton from turning the tree into one FP32 reassociation.
    pair_01 = (leaf_0.to(tl.float32) + leaf_1.to(tl.float32)).to(tl.bfloat16)
    pair_23 = (leaf_2.to(tl.float32) + leaf_3.to(tl.float32)).to(tl.bfloat16)
    result = (pair_01.to(tl.float32) + pair_23.to(tl.float32)).to(tl.bfloat16)
    tl.store(output_ptr + offset, result, mask=mask)


def _validate_attention_leaves(
    leaves: torch.Tensor,
    *,
    expected_tp: int = QWEN38_ROLLOUT_TP,
    hidden_size: int | None = None,
) -> tuple[int, int]:
    allowed_hidden = (
        (hidden_size,)
        if hidden_size is not None
        else (QWEN38_HIDDEN_SIZE, QWEN4_35B_HIDDEN_SIZE)
    )
    if (
        leaves.ndim != 3
        or leaves.shape[0] != expected_tp
        or leaves.shape[2] not in allowed_hidden
    ):
        h_desc = (
            str(hidden_size)
            if hidden_size is not None
            else f"{QWEN38_HIDDEN_SIZE}|{QWEN4_35B_HIDDEN_SIZE}"
        )
        raise RuntimeError(
            f"Qwen3.8 attention projection leaves must be [{expected_tp}, M, {h_desc}]"
        )
    if leaves.dtype is not torch.bfloat16:
        raise RuntimeError("Qwen3.8 attention projection leaves must be BF16")
    if not leaves.is_cuda or not leaves.is_contiguous():
        raise RuntimeError(
            "Qwen3.8 attention projection leaves require contiguous CUDA storage"
        )
    return int(leaves.shape[1]), int(leaves.shape[2])


def _run_attention_tp_tree(
    leaves: torch.Tensor,
    *,
    expected_tp: int,
    kernel: Any,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    m, hidden = _validate_attention_leaves(leaves, expected_tp=expected_tp)
    expected = (m, hidden)
    if output is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                f"Qwen3.8 attention TP{expected_tp} tree output must be prepared before graph capture"
            )
        output = torch.empty(expected, dtype=torch.bfloat16, device=leaves.device)
    if (
        tuple(output.shape) != expected
        or output.dtype is not torch.bfloat16
        or output.device != leaves.device
        or not output.is_cuda
        or not output.is_contiguous()
    ):
        raise RuntimeError(
            f"Qwen3.8 attention TP{expected_tp} tree output must be contiguous BF16 {expected}"
        )
    plane_stride = m * hidden
    kernel[(triton.cdiv(plane_stride, 256),)](
        leaves,
        output,
        plane_stride,
        plane_stride,
        BLOCK=256,
        num_warps=4,
        num_stages=1,
    )
    return output


def qwen38_attention_tp2_tree(
    leaves: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the local oracle for a rollout TP2 BF16 binary reduction tree."""

    return _run_attention_tp_tree(
        leaves,
        expected_tp=2,
        kernel=_qwen38_attention_tp2_tree_kernel,
        output=output,
    )


def qwen38_attention_tp4_tree(
    leaves: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
) -> torch.Tensor:
    """Apply the local oracle for the rollout TP4 BF16 reduction tree."""

    return _run_attention_tp_tree(
        leaves,
        expected_tp=QWEN38_ROLLOUT_TP,
        kernel=_qwen38_attention_tp4_tree_kernel,
        output=output,
    )


def _squeeze_tp1_operand(tensor: torch.Tensor, label: str, shape_desc: str) -> torch.Tensor:
    if tensor.ndim == 2:
        return tensor
    if tensor.ndim == 3 and tensor.shape[0] == 1:
        return tensor[0]
    raise RuntimeError(f"Qwen3.8 attention O-projection tp_size=1 {label} must be {shape_desc}")


def qwen38_attention_output_projection(
    rank_inputs: torch.Tensor,
    rank_weights: torch.Tensor,
    *,
    leaves: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    tp_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize rank-local O-projection leaves and reduce them (direct GEMM for ``tp_size == 1``).

    ``rank_inputs`` and ``rank_weights`` are physical rollout views.  For
    ``tp_size == 1`` (Qwen4-35B default ``(2048, 4096)``), runs a direct
    single-GEMM projection without a TP tree and returns ``(output, output.unsqueeze(0))``.
    Passing preallocated ``leaves`` and ``output`` is required during CUDA Graph
    capture and avoids allocation from the timed complete region.
    """

    if tp_size is not None and (isinstance(tp_size, bool) or tp_size not in (1, 2, 4)):
        raise RuntimeError(
            f"Qwen3.8 attention O-projection tp_size must be in (1, 2, 4), got {tp_size!r}"
        )

    is_tp1 = tp_size == 1 or (
        tp_size is None
        and rank_inputs.ndim == 2
        and rank_weights.ndim == 2
        and tuple(rank_weights.shape) in _SUPPORTED_O_PROJ_SHAPES
    )
    if is_tp1:
        x_2d = _squeeze_tp1_operand(rank_inputs, "inputs", "[M, K] or [1, M, K]")
        w_2d = _squeeze_tp1_operand(rank_weights, "weights", "[H, K] or [1, H, K]")
        if tuple(w_2d.shape) not in _SUPPORTED_O_PROJ_SHAPES:
            allowed = ", ".join(str(list(s)) for s in sorted(_SUPPORTED_O_PROJ_SHAPES))
            raise RuntimeError(
                f"Qwen3.8 attention O-projection tp_size=1 weight must be one of {allowed}, "
                f"got {tuple(w_2d.shape)}"
            )
        hidden_size = int(w_2d.shape[0])
        out_2d = qwen38_bf16_linear_forward(x_2d, w_2d, output=output)
        if leaves is not None:
            m_out = int(x_2d.shape[0])
            if _validate_attention_leaves(
                leaves, expected_tp=1, hidden_size=hidden_size
            ) != (m_out, hidden_size) or leaves.device != x_2d.device:
                raise RuntimeError("Qwen3.8 attention O-projection leaf buffer is invalid")
            leaves[0].copy_(out_2d)
            return out_2d, leaves
        return out_2d, out_2d.unsqueeze(0)

    resolved_tp = (
        int(tp_size)
        if tp_size is not None
        else (int(rank_weights.shape[0]) if rank_weights.ndim == 3 else QWEN38_ROLLOUT_TP)
    )
    if resolved_tp not in (2, 4):
        raise RuntimeError(
            f"Qwen3.8 attention O-projection tp_size must be in (1, 2, 4), got {resolved_tp!r}"
        )
    matched_shape = next(
        (
            (h, total_w // resolved_tp)
            for (h, total_w) in _SUPPORTED_O_PROJ_SHAPES
            if total_w % resolved_tp == 0
            and rank_weights.ndim == 3
            and tuple(rank_weights.shape) == (resolved_tp, h, total_w // resolved_tp)
        ),
        None,
    )
    if matched_shape is not None:
        hidden_size, local_width = matched_shape
    else:
        resolved_tp = QWEN38_ROLLOUT_TP
        hidden_size = QWEN38_HIDDEN_SIZE
        local_width = QWEN38_ATTN_LOCAL_WIDTH

    if (
        rank_inputs.ndim != 3
        or rank_inputs.shape[0] != resolved_tp
        or rank_inputs.shape[2] != local_width
    ):
        raise RuntimeError(
            f"Qwen3.8 attention O-projection inputs must be [{resolved_tp}, M, {local_width}]"
        )
    if tuple(rank_weights.shape) != (resolved_tp, hidden_size, local_width):
        raise RuntimeError(
            f"Qwen3.8 attention O-projection weights must be [{resolved_tp}, {hidden_size}, {local_width}]"
        )
    if (
        rank_inputs.dtype is not torch.bfloat16
        or rank_weights.dtype is not torch.bfloat16
        or not rank_inputs.is_cuda
        or rank_inputs.device != rank_weights.device
        or not rank_inputs.is_contiguous()
        or not rank_weights.is_contiguous()
    ):
        raise RuntimeError(
            "Qwen3.8 attention O-projection inputs/weights must be contiguous "
            "BF16 on one CUDA device"
        )
    m = int(rank_inputs.shape[1])
    if leaves is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Qwen3.8 attention O-projection leaves must be prepared before graph capture"
            )
        leaves = torch.empty(
            (resolved_tp, m, hidden_size),
            dtype=torch.bfloat16,
            device=rank_inputs.device,
        )
    if _validate_attention_leaves(
        leaves, expected_tp=resolved_tp, hidden_size=hidden_size
    ) != (m, hidden_size) or leaves.device != rank_inputs.device:
        raise RuntimeError("Qwen3.8 attention O-projection leaf buffer is invalid")
    for rank in range(resolved_tp):
        qwen38_bf16_linear_forward(
            rank_inputs[rank], rank_weights[rank], output=leaves[rank]
        )
    if resolved_tp == 2:
        return qwen38_attention_tp2_tree(leaves, output=output), leaves
    return qwen38_attention_tp4_tree(leaves, output=output), leaves


def _prepare_fsdp_attention_output_projection(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    output: torch.Tensor | None,
    *,
    tp_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor, int, int, int]:
    if weight.ndim != 2 or tuple(weight.shape) not in _SUPPORTED_O_PROJ_SHAPES:
        allowed = " or ".join(str(list(s)) for s in sorted(_SUPPORTED_O_PROJ_SHAPES, reverse=True))
        raise RuntimeError(
            f"Qwen3.8 FSDP attention O-projection weight must be {allowed}"
        )
    hidden_size, attn_total_width = map(int, weight.shape)
    default_tp, supported_tps = _SUPPORTED_O_PROJ_SHAPES[(hidden_size, attn_total_width)]
    resolved_tp = default_tp if tp_size is None else int(tp_size)
    if isinstance(tp_size, bool) or resolved_tp not in supported_tps:
        raise RuntimeError(
            f"Qwen3.8 FSDP attention O-projection {(hidden_size, attn_total_width)} "
            f"requires tp_size in {supported_tps}, got {tp_size!r}"
        )
    if hidden_states.ndim < 2 or hidden_states.shape[-1] != attn_total_width:
        raise RuntimeError(
            f"Qwen3.8 FSDP attention O-projection input must end in {attn_total_width}"
        )
    if (
        hidden_states.dtype is not torch.bfloat16
        or weight.dtype is not torch.bfloat16
        or not hidden_states.is_cuda
        or hidden_states.device != weight.device
        or not hidden_states.is_contiguous()
        or not weight.is_contiguous()
    ):
        raise RuntimeError(
            "Qwen3.8 FSDP attention O-projection requires contiguous BF16 "
            "input/full weight on one CUDA device"
        )
    if not is_sm100(hidden_states.device):
        raise RuntimeError(
            "Qwen3.8 FSDP attention O-projection supports only B200/SM100"
        )

    m = hidden_states.numel() // attn_total_width
    if m <= 0:
        raise RuntimeError("Qwen3.8 FSDP attention O-projection requires M > 0")
    flat_input = hidden_states.view(m, attn_total_width)
    expected_output = (*hidden_states.shape[:-1], hidden_size)
    if output is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Qwen3.8 FSDP attention O-projection output must be prepared "
                "before graph capture"
            )
        output = torch.empty(
            expected_output,
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )
    if (
        tuple(output.shape) != expected_output
        or output.dtype is not torch.bfloat16
        or output.device != hidden_states.device
        or not output.is_cuda
        or not output.is_contiguous()
    ):
        raise RuntimeError(
            "Qwen3.8 FSDP attention O-projection output has an invalid "
            "shape, dtype, device, or layout"
        )
    return flat_input, output, hidden_size, attn_total_width, resolved_tp


def qwen38_fsdp_attention_output_projection(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    output: torch.Tensor | None = None,
    tp_size: int | None = None,
) -> torch.Tensor:
    """Run the one-kernel F-side O projection (TP=4 tree for Q38, direct TP=1 or TP=2/4 for Q4-35B).

    The checkpoint/FSDP-visible weight remains one contiguous
    ``[2560, 6144]`` (Qwen3.8) or ``[2048, 4096]`` (Qwen4-35B) Parameter.
    For ``tp_size == 1`` (Qwen4-35B default), runs a single direct SM100 GEMM
    without any TP reduction tree.  For ``tp_size in (2, 4)``, the repository
    CuTe kernel keeps independent per-rank accumulators in TMEM and performs
    the BF16 leaf/tree boundaries in the projection epilogue.
    """

    flat_input, output, hidden_size, _attn_total_width, resolved_tp = (
        _prepare_fsdp_attention_output_projection(
            hidden_states, weight, output, tp_size=tp_size
        )
    )
    if resolved_tp == 1:
        qwen38_bf16_linear_forward(
            flat_input,
            weight,
            output=output.view(flat_input.shape[0], hidden_size),
        )
        return output

    from .o_projection_cute import qwen38_o_projection_cute_forward

    qwen38_o_projection_cute_forward(
        flat_input,
        weight,
        output.view(flat_input.shape[0], hidden_size),
        tp_size=resolved_tp,
    )
    return output


def qwen38_fsdp_attention_output_projection_leaf(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    leaf: int,
    *,
    output: torch.Tensor | None = None,
    tp_size: int | None = None,
) -> torch.Tensor:
    """Expose one in-kernel accumulator leaf for Gate-1 qualification."""

    flat_input, output, hidden_size, _attn_total_width, resolved_tp = (
        _prepare_fsdp_attention_output_projection(
            hidden_states, weight, output, tp_size=tp_size
        )
    )
    if leaf not in range(resolved_tp):
        raise RuntimeError(
            f"Qwen3.8 FSDP O-projection leaf must be in [0, {resolved_tp})"
        )
    if resolved_tp == 1:
        qwen38_bf16_linear_forward(
            flat_input,
            weight,
            output=output.view(flat_input.shape[0], hidden_size),
        )
        return output

    from .o_projection_cute import qwen38_o_projection_cute_forward

    qwen38_o_projection_cute_forward(
        flat_input,
        weight,
        output.view(flat_input.shape[0], hidden_size),
        output_leaf=leaf,
        tp_size=resolved_tp,
    )
    return output


def qwen38_fsdp_attention_output_projection_oracle(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    *,
    leaves: torch.Tensor | None = None,
    output: torch.Tensor | None = None,
    tp_size: int | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Materialize official-weight leaves for qualification only.

    This deliberately launches per-rank ordinary DeepGEMMs and the standalone
    tree kernel.  It is the inspectable Gate-1 oracle, never the FSDP default.
    """

    flat_input, output, hidden_size, attn_total_width, resolved_tp = (
        _prepare_fsdp_attention_output_projection(
            hidden_states, weight, output, tp_size=tp_size
        )
    )
    m = int(flat_input.shape[0])
    if leaves is None:
        if torch.cuda.is_current_stream_capturing():
            raise RuntimeError(
                "Qwen3.8 FSDP attention O-projection oracle leaves must be prepared "
                "before graph capture"
            )
        leaves = torch.empty(
            (resolved_tp, m, hidden_size),
            dtype=torch.bfloat16,
            device=hidden_states.device,
        )
    if _validate_attention_leaves(
        leaves, expected_tp=resolved_tp, hidden_size=hidden_size
    ) != (m, hidden_size) or leaves.device != hidden_states.device:
        raise RuntimeError("Qwen3.8 FSDP attention O-projection leaf buffer is invalid")

    if resolved_tp == 1:
        out_2d = output.view(m, hidden_size)
        qwen38_bf16_linear_forward(flat_input, weight, output=out_2d)
        leaves[0].copy_(out_2d)
        return output, leaves

    local_width = attn_total_width // resolved_tp
    ranks = range(QWEN38_ROLLOUT_TP) if resolved_tp == QWEN38_ROLLOUT_TP else range(resolved_tp)
    for rank in ranks:
        start = rank * local_width
        end = start + local_width
        qwen38_bf16_linear_forward(
            flat_input[:, start:end],
            weight[:, start:end],
            output=leaves[rank],
        )
    tree_fn = qwen38_attention_tp2_tree if resolved_tp == 2 else qwen38_attention_tp4_tree
    tree_fn(leaves, output=output.view(m, hidden_size))
    return output, leaves


__all__ = [
    "QWEN38_ATTENTION_BF16_LINEAR_SHAPES",
    "QWEN38_ATTN_LOCAL_WIDTH",
    "QWEN38_ATTN_TOTAL_WIDTH",
    "QWEN38_DEEP_GEMM_VERSION",
    "QWEN38_FSDP_O_PROJECTION_ABI",
    "QWEN38_HIDDEN_SIZE",
    "QWEN38_GDN_OFFICIAL_PROJECTION_SHAPES",
    "QWEN38_QSA_OFFICIAL_PROJECTION_SHAPES",
    "QWEN38_ROLLOUT_TP",
    "QWEN4_35B_ATTENTION_BF16_LINEAR_SHAPES",
    "QWEN4_35B_ATTN_TOTAL_WIDTH",
    "QWEN4_35B_GDN_OFFICIAL_PROJECTION_SHAPES",
    "QWEN4_35B_HIDDEN_SIZE",
    "QWEN4_35B_QSA_OFFICIAL_PROJECTION_SHAPES",
    "QWEN4_35B_ROLLOUT_TP",
    "QWEN4_FAMILY_ATTENTION_BF16_LINEAR_SHAPES",
    "qwen38_attention_output_projection",
    "qwen38_attention_tp2_tree",
    "qwen38_attention_tp4_tree",
    "qwen38_bf16_linear_forward",
    "qwen38_deep_gemm_runtime_info",
    "qwen38_fsdp_attention_output_projection",
    "qwen38_fsdp_attention_output_projection_leaf",
    "qwen38_fsdp_attention_output_projection_oracle",
]
