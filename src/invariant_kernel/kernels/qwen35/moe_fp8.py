# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.5-specific FP8 W8A8 MoE composition, precision policy, and STE backward."""

from __future__ import annotations

import contextlib
import sys
from typing import Any

import torch
import triton
import triton.language as tl

from ..common.arch import is_sm100, is_sm103
from ..common.fp8.linear import (
    sm100_fp8_linear_eligible,
    sm100_fp8_linear_forward_prequant,
)
from ..common.fp8.moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_forward,
    sm100_fp8_swiglu_moe_forward_with_state,
)
from ..common.fp8.quant import (
    FP8_BLOCK_SIZE,
    _load_fp8_deep_gemm,
    dequant_fp8_weight_blocks as _dequant_fp8_weight_blocks,
    fp8_quantize_act_1x128,
    fp8_quantize_weight_128x128,
)
from ..common.fp8.shared_expert import (
    DEFAULT_SHARED_INTERMEDIATE_SIZE,
    _get_pack_shared_gate_up_sm100_runner,
    _get_shared_silu_mul_quant_sm100_runner,
    fp8_shared_silu_mul_quant_packed_ue8m0 as _fp8_shared_silu_mul_quant_packed_ue8m0,
    pack_shared_gate_up_live as _pack_shared_gate_up_live,
)
from ..common.moe.shared_expert_vjp import (
    _router_softmax_vjp_kernel,
    _shared_add_scalar_dx_kernel,
    _shared_scalar_gate_bwd_kernel,
)
from ..common.moe.sm100_swiglu_backward import sm100_swiglu_moe_backward_from_state
from ..common.moe.triton_sort import sm100_cast_expert_weights_bf16
from .moe import (
    QWEN35_MOE_HIDDEN_SIZE,
    qwen35_fused_scalar_gate_into,
    qwen35_fused_scalar_gate_mul_into,
    qwen35_route,
)

QWEN35_MOE_TOP_K: int = 8
QWEN35_SHARED_INTERMEDIATE_SIZE: int = DEFAULT_SHARED_INTERMEDIATE_SIZE

_DEEP_GEMM_CACHE: Any = None
_DEEP_GEMM_CACHE_NAME: str | None = None


def _get_fp8_deep_gemm() -> Any:
    global _DEEP_GEMM_CACHE, _DEEP_GEMM_CACHE_NAME
    mod = _DEEP_GEMM_CACHE
    if (
        mod is not None
        and _DEEP_GEMM_CACHE_NAME is not None
        and sys.modules.get(_DEEP_GEMM_CACHE_NAME) is mod
    ):
        return mod
    mod = _load_fp8_deep_gemm()
    _DEEP_GEMM_CACHE = mod
    _DEEP_GEMM_CACHE_NAME = getattr(mod, "__name__", "deep_gemm")
    return mod

_FP8_TEXT_LINEAR_LEAVES: frozenset[str] = frozenset(
    {
        "self_attn.q_proj",
        "self_attn.k_proj",
        "self_attn.v_proj",
        "self_attn.o_proj",
        "shared_expert.gate_proj",
        "shared_expert.up_proj",
        "shared_expert.down_proj",
    }
)
_FP8_GDN_LINEAR_LEAVES: frozenset[str] = frozenset(
    {
        "linear_attn.in_proj_qkv",
        "linear_attn.in_proj_z",
        "linear_attn.out_proj",
    }
)


def qwen35_is_fp8_linear_name(
    name: str,
    weight_shape: tuple[int, int],
    *,
    include_gdn: bool = False,
    include_lm_head: bool = False,
) -> bool:
    """Return True when a Qwen3.5 text linear module should use FP8 W8A8 forward."""
    if len(weight_shape) != 2:
        return False
    out_features, in_features = int(weight_shape[0]), int(weight_shape[1])
    if not sm100_fp8_linear_eligible(in_features, out_features):
        return False
    parts = name.split(".")
    if "visual" in parts:
        return False
    if name == "lm_head" or parts[-1] == "lm_head":
        return bool(include_lm_head)
    if parts[-1] == "shared_expert_gate" or (len(parts) >= 2 and parts[-2:] == ["mlp", "gate"]):
        return False
    if len(parts) >= 2:
        suffix2 = f"{parts[-2]}.{parts[-1]}"
        if suffix2 in _FP8_TEXT_LINEAR_LEAVES:
            return True
        if suffix2 in _FP8_GDN_LINEAR_LEAVES:
            return bool(include_gdn)
    return False


def qwen35_fp8_complete_moe_parts(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_w13_fp8: torch.Tensor,
    expert_w13_scale: torch.Tensor,
    expert_w2_fp8: torch.Tensor,
    expert_w2_scale: torch.Tensor,
    shared_gate_fp8: torch.Tensor | None,
    shared_gate_scale: torch.Tensor | None,
    shared_up_fp8: torch.Tensor | None,
    shared_up_scale: torch.Tensor | None,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    expert_offset: int = 0,
    shared_expert_stream: torch.cuda.Stream | None = None,
    shared_gate_up_fp8: torch.Tensor | None = None,
    shared_gate_up_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run batch-invariant Qwen3.5 FP8 W8A8 MoE returning ``(routed, shared, ids)``."""
    if not use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 MoE requires UE8M0 hardware scales (use_ue8m0=True); "
            "unpacked FP32 scales are unsupported on SM100"
        )
    if (
        hidden_states.ndim == 2
        and hidden_states.shape[1] == QWEN35_MOE_HIDDEN_SIZE
        and hidden_states.is_contiguous()
    ):
        hidden_2d = hidden_states
    else:
        hidden_2d = hidden_states.reshape(-1, QWEN35_MOE_HIDDEN_SIZE).contiguous()

    device = hidden_2d.device
    if not hidden_2d.is_cuda or not is_sm100(device):
        raise RuntimeError("qwen35_fp8_complete_moe_forward requires SM100 CUDA tensors")

    m = int(hidden_2d.shape[0])
    if m == 0:
        empty = torch.empty((0, QWEN35_MOE_HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
        empty_ids = torch.empty((0, QWEN35_MOE_TOP_K), dtype=torch.int32, device=device)
        return empty, empty, empty_ids

    has_prepacked_sgu = (
        shared_gate_up_fp8 is not None and shared_gate_up_scale is not None
    )
    if not has_prepacked_sgu and (
        shared_gate_fp8 is None
        or shared_gate_scale is None
        or shared_up_fp8 is None
        or shared_up_scale is None
    ):
        raise ValueError(
            "qwen35_fp8_complete_moe_forward requires either packed "
            "(shared_gate_up_fp8, shared_gate_up_scale) or split "
            "(shared_gate_fp8, shared_gate_scale, shared_up_fp8, shared_up_scale)"
        )

    dev_idx = device.index
    need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
    dev_ctx = torch.cuda.device(device) if need_dev_ctx else contextlib.nullcontext()
    with dev_ctx:
        router_bf16 = (
            router_weight
            if router_weight.dtype is torch.bfloat16 and router_weight.is_contiguous()
            else router_weight.to(torch.bfloat16).contiguous()
        )
        scalar_gate_bf16 = (
            shared_scalar_gate_weight
            if (
                shared_scalar_gate_weight.dtype is torch.bfloat16
                and shared_scalar_gate_weight.is_contiguous()
            )
            else shared_scalar_gate_weight.to(torch.bfloat16).contiguous()
        )

        current = torch.cuda.current_stream(device)
        deep_gemm = _get_fp8_deep_gemm()
        x_fp8, x_scale = fp8_quantize_act_1x128(
            hidden_2d, use_ue8m0=True, pack_ue8m0=True
        )

        def _shared_forward() -> torch.Tensor:
            if has_prepacked_sgu:
                packed_w = shared_gate_up_fp8
                packed_s = shared_gate_up_scale
            else:
                packed_w, packed_s = _pack_shared_gate_up_live(
                    shared_gate_fp8,  # type: ignore[arg-type]
                    shared_gate_scale,  # type: ignore[arg-type]
                    shared_up_fp8,  # type: ignore[arg-type]
                    shared_up_scale,  # type: ignore[arg-type]
                )
            two_i = int(packed_w.shape[0])  # type: ignore[union-attr]
            gate_up_act = torch.empty((m, two_i), dtype=torch.bfloat16, device=device)
            if is_sm103(device):
                sm100_fp8_linear_forward_prequant(
                    x_fp8, x_scale, packed_w, packed_s, out=gate_up_act
                )
            else:
                deep_gemm.fp8_gemm_nt(
                    (x_fp8, x_scale),
                    (packed_w, packed_s),
                    gate_up_act,
                    compiled_dims="nk",
                    disable_ue8m0_cast=False,
                )
            act_fp8, act_scale = _fp8_shared_silu_mul_quant_packed_ue8m0(gate_up_act)
            shared_out = torch.empty(
                (m, QWEN35_MOE_HIDDEN_SIZE), dtype=torch.bfloat16, device=device
            )
            if is_sm103(device):
                sm100_fp8_linear_forward_prequant(
                    act_fp8, act_scale, shared_down_fp8, shared_down_scale, out=shared_out
                )
            else:
                deep_gemm.fp8_gemm_nt(
                    (act_fp8, act_scale),
                    (shared_down_fp8, shared_down_scale),
                    shared_out,
                    compiled_dims="nk",
                    disable_ue8m0_cast=False,
                )
            qwen35_fused_scalar_gate_mul_into(
                hidden_2d, scalar_gate_bf16, shared_out, shared_out
            )
            return shared_out

        def _routed_forward() -> tuple[torch.Tensor, torch.Tensor]:
            _, weights, ids = qwen35_route(hidden_2d, router_bf16)
            routed_out = sm100_fp8_swiglu_moe_forward(
                hidden_2d,
                expert_w13_fp8,
                expert_w13_scale,
                expert_w2_fp8,
                expert_w2_scale,
                weights,
                ids,
                use_ue8m0=True,
                expert_offset=expert_offset,
                prequant_x=(x_fp8, x_scale),
            )
            return routed_out, ids

        if shared_expert_stream is not None:
            if shared_expert_stream.device != device:
                raise ValueError("Qwen3.5 shared expert stream must match the input device")
            shared_expert_stream.wait_stream(current)
            borrowed: tuple[torch.Tensor, ...] = (
                hidden_2d,
                x_fp8,
                x_scale,
                shared_down_fp8,
                shared_down_scale,
                scalar_gate_bf16,
                *(
                    (shared_gate_up_fp8, shared_gate_up_scale)  # type: ignore[arg-type]
                    if has_prepacked_sgu
                    else (
                        shared_gate_fp8,  # type: ignore[arg-type]
                        shared_gate_scale,  # type: ignore[arg-type]
                        shared_up_fp8,  # type: ignore[arg-type]
                        shared_up_scale,  # type: ignore[arg-type]
                    )
                ),
            )
            for tensor in borrowed:
                tensor.record_stream(shared_expert_stream)
            try:
                routed, ids = _routed_forward()
                with torch.cuda.stream(shared_expert_stream):
                    shared = _shared_forward()
            finally:
                # Join even when dispatch raises so no auxiliary work escapes this
                # invocation's stream contract, including during CUDA Graph capture.
                current.wait_stream(shared_expert_stream)
            shared.record_stream(current)
            return routed, shared, ids

        routed, ids = _routed_forward()
        shared = _shared_forward()
        return routed, shared, ids


def qwen35_fp8_complete_moe_forward(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_w13_fp8: torch.Tensor,
    expert_w13_scale: torch.Tensor,
    expert_w2_fp8: torch.Tensor,
    expert_w2_scale: torch.Tensor,
    shared_gate_fp8: torch.Tensor | None,
    shared_gate_scale: torch.Tensor | None,
    shared_up_fp8: torch.Tensor | None,
    shared_up_scale: torch.Tensor | None,
    shared_down_fp8: torch.Tensor,
    shared_down_scale: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    expert_offset: int = 0,
    shared_expert_stream: torch.cuda.Stream | None = None,
    shared_gate_up_fp8: torch.Tensor | None = None,
    shared_gate_up_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Run batch-invariant Qwen3.5 FP8 W8A8 MoE (BF16 router + FP8 routed/shared)."""
    routed, shared, ids = qwen35_fp8_complete_moe_parts(
        hidden_states,
        router_weight,
        expert_w13_fp8,
        expert_w13_scale,
        expert_w2_fp8,
        expert_w2_scale,
        shared_gate_fp8,
        shared_gate_scale,
        shared_up_fp8,
        shared_up_scale,
        shared_down_fp8,
        shared_down_scale,
        shared_scalar_gate_weight,
        use_ue8m0=use_ue8m0,
        expert_offset=expert_offset,
        shared_expert_stream=shared_expert_stream,
        shared_gate_up_fp8=shared_gate_up_fp8,
        shared_gate_up_scale=shared_gate_up_scale,
    )
    if routed.shape[0] == 0:
        return routed, routed, shared, ids
    output = routed + shared
    return output, routed, shared, ids


def qwen35_fp8_complete_moe_from_weights(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_gate_up_weight: Any,
    expert_down_weight: Any,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    *,
    use_ue8m0: bool = True,
    expert_offset: int = 0,
    shared_expert_stream: torch.cuda.Stream | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize HF/VeOmni MoE weights to 128x128 FP8 and execute complete forward."""
    if shared_gate_weight.shape[0] % FP8_BLOCK_SIZE != 0:
        raise ValueError(
            "Qwen3.5 FP8 shared gate/up quantization requires shared_gate_weight.shape[0] "
            f"to be a multiple of {FP8_BLOCK_SIZE}, got {shared_gate_weight.shape[0]}"
        )
    (w13_fp8, w13_scale), (w2_fp8, w2_scale) = fp8_moe_prepare_expert_weights(
        expert_gate_up_weight, expert_down_weight, use_ue8m0=use_ue8m0
    )
    sgu_fp8, sgu_scale = fp8_quantize_weight_128x128(
        torch.cat((shared_gate_weight, shared_up_weight), dim=0),
        use_ue8m0=use_ue8m0,
    )
    sd_fp8, sd_scale = fp8_quantize_weight_128x128(shared_down_weight, use_ue8m0=use_ue8m0)
    return qwen35_fp8_complete_moe_forward(
        hidden_states,
        router_weight,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        None,
        None,
        None,
        None,
        sd_fp8,
        sd_scale,
        shared_scalar_gate_weight,
        use_ue8m0=use_ue8m0,
        expert_offset=expert_offset,
        shared_expert_stream=shared_expert_stream,
        shared_gate_up_fp8=sgu_fp8,
        shared_gate_up_scale=sgu_scale,
    )


@triton.jit(do_not_specialize=["rows"])
def _fp8_shared_swiglu_bwd_packed_kernel(
    GU_PTR,
    DACT_PTR,
    ACT_PTR,
    DGDU_PTR,
    rows,
    INTER: tl.constexpr,
    BLOCK_I: tl.constexpr,
    NEED_ACT: tl.constexpr,
    NEED_DGDU: tl.constexpr,
) -> None:
    """Single-pass shared SwiGLU backward over packed ``[M, 2*INTER]`` emitting ``act`` and ``[dg, du]``."""
    row = tl.program_id(0).to(tl.int64)
    rows_i64 = rows + tl.zeros((), dtype=tl.int64)
    if row >= rows_i64:
        return
    inter64 = tl.full((), INTER, tl.int64)
    gu_base = GU_PTR + row * (2 * inter64)
    dact_base = DACT_PTR + row * inter64
    act_base = ACT_PTR + row * inter64
    dgdu_base = DGDU_PTR + row * (2 * inter64)
    for c0 in tl.static_range(0, INTER, BLOCK_I):
        cols = c0 + tl.arange(0, BLOCK_I).to(tl.int64)
        mask = cols < inter64
        g = tl.load(gu_base + cols, mask=mask, other=0.0).to(tl.float32)
        u = tl.load(gu_base + inter64 + cols, mask=mask, other=0.0).to(tl.float32)
        sig = tl.sigmoid(g)
        silu_g = g * sig
        if NEED_ACT:
            sg_bf16 = silu_g.to(tl.bfloat16).to(tl.float32)
            tl.store(act_base + cols, (sg_bf16 * u).to(tl.bfloat16), mask=mask)
        if NEED_DGDU:
            da = tl.load(dact_base + cols, mask=mask, other=0.0).to(tl.float32)
            dsilu = sig * (1.0 + g * (1.0 - sig))
            tl.store(dgdu_base + cols, (da * u * dsilu).to(tl.bfloat16), mask=mask)
            tl.store(dgdu_base + inter64 + cols, (da * silu_g).to(tl.bfloat16), mask=mask)


def _ensure_bf16_contig(tensor: torch.Tensor) -> torch.Tensor:
    if tensor.dtype is torch.bfloat16 and tensor.is_contiguous():
        return tensor
    return tensor.to(torch.bfloat16).contiguous()


def _qwen35_fp8_complete_moe_from_weights_with_state(
    hidden_2d: torch.Tensor,
    router_weight: torch.Tensor,
    expert_gate_up_weight: Any,
    expert_down_weight: Any,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    *,
    use_ue8m0: bool = True,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    list[Any],
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
    torch.Tensor,
]:
    """Training forward used only by ``_Qwen35Fp8CompleteMoEFn`` (0-ULP identical output, saves all backward state)."""
    if not use_ue8m0:
        raise ValueError(
            "SM100 DeepGEMM FP8 W8A8 MoE requires UE8M0 hardware scales (use_ue8m0=True); "
            "unpacked FP32 scales are unsupported on SM100"
        )
    device = hidden_2d.device
    if not hidden_2d.is_cuda or not is_sm100(device):
        raise RuntimeError("_Qwen35Fp8CompleteMoEFn requires SM100 CUDA tensors")
    if shared_gate_weight.shape[0] % FP8_BLOCK_SIZE != 0:
        raise ValueError(
            "Qwen3.5 FP8 shared gate/up quantization requires shared_gate_weight.shape[0] "
            f"to be a multiple of {FP8_BLOCK_SIZE}, got {shared_gate_weight.shape[0]}"
        )

    dev_idx = device.index
    need_dev_ctx = dev_idx is not None and torch.cuda.current_device() != dev_idx
    dev_ctx = torch.cuda.device(device) if need_dev_ctx else contextlib.nullcontext()
    with dev_ctx:
        x_bf16 = _ensure_bf16_contig(hidden_2d)
        router_bf16 = _ensure_bf16_contig(router_weight)
        sg_bf16 = _ensure_bf16_contig(shared_gate_weight)
        su_bf16 = _ensure_bf16_contig(shared_up_weight)
        sd_bf16 = _ensure_bf16_contig(shared_down_weight)
        scalar_gate_bf16 = _ensure_bf16_contig(shared_scalar_gate_weight)
        sgu_bf16 = torch.cat((sg_bf16, su_bf16), dim=0)

        m = int(x_bf16.shape[0])
        w13_is_tensor = isinstance(expert_gate_up_weight, torch.Tensor)
        w2_is_tensor = isinstance(expert_down_weight, torch.Tensor)
        if m == 0:
            empty_out = torch.empty((0, QWEN35_MOE_HIDDEN_SIZE), dtype=torch.bfloat16, device=device)
            empty_logits = torch.empty((0, int(router_bf16.shape[0])), dtype=torch.float32, device=device)
            empty_ids = torch.empty((0, QWEN35_MOE_TOP_K), dtype=torch.int32, device=device)
            empty_i32 = torch.empty((0,), dtype=torch.int32, device=device)
            w13_b = expert_gate_up_weight if w13_is_tensor else None
            w2_b = expert_down_weight if w2_is_tensor else None
            num_exp = int(w13_b.shape[0]) if w13_b is not None else int(router_bf16.shape[0])
            two_i = int(w13_b.shape[1]) if w13_b is not None else 2 * QWEN35_SHARED_INTERMEDIATE_SIZE
            routed_state: list[Any] = [
                x_bf16,
                w13_b,
                w2_b,
                torch.empty((0, QWEN35_MOE_TOP_K), dtype=torch.float32, device=device),
                torch.empty((0, two_i), dtype=torch.bfloat16, device=device),
                torch.zeros((num_exp + 1,), dtype=torch.int32, device=device),
                empty_i32,
                empty_i32,
                empty_i32,
                torch.empty((0,), dtype=torch.float32, device=device),
                0,
            ]
            empty_sgu = torch.empty((0, int(sgu_bf16.shape[0])), dtype=torch.bfloat16, device=device)
            empty_scalar = torch.empty((0, 1), dtype=torch.bfloat16, device=device)
            return (
                empty_out,
                empty_logits,
                empty_ids,
                routed_state,
                empty_sgu,
                empty_out,
                empty_scalar,
                router_bf16,
                sgu_bf16,
                sd_bf16,
                scalar_gate_bf16,
            )

        if w13_is_tensor and w2_is_tensor:
            w13_b, w2_b = sm100_cast_expert_weights_bf16(expert_gate_up_weight, expert_down_weight)
            (w13_fp8, w13_scale), (w2_fp8, w2_scale) = fp8_moe_prepare_expert_weights(
                w13_b, w2_b, use_ue8m0=True
            )
        else:
            (w13_fp8, w13_scale), (w2_fp8, w2_scale) = fp8_moe_prepare_expert_weights(
                expert_gate_up_weight, expert_down_weight, use_ue8m0=True
            )
            w13_b = (
                expert_gate_up_weight
                if (w13_is_tensor and expert_gate_up_weight.dtype is torch.bfloat16)
                else (expert_gate_up_weight.to(torch.bfloat16) if w13_is_tensor else None)
            )
            w2_b = (
                expert_down_weight
                if (w2_is_tensor and expert_down_weight.dtype is torch.bfloat16)
                else (expert_down_weight.to(torch.bfloat16) if w2_is_tensor else None)
            )

        sgu_fp8, sgu_scale = fp8_quantize_weight_128x128(sgu_bf16, use_ue8m0=True)
        sd_fp8, sd_scale = fp8_quantize_weight_128x128(sd_bf16, use_ue8m0=True)

        deep_gemm = _get_fp8_deep_gemm()
        x_fp8, x_scale = fp8_quantize_act_1x128(x_bf16, use_ue8m0=True, pack_ue8m0=True)

        # 1. Routed branch (captures compact backward state with zero BF16 GEMM1/sort recompute).
        router_logits, topk_weights, ids = qwen35_route(x_bf16, router_bf16)
        routed_out, routed_state = sm100_fp8_swiglu_moe_forward_with_state(
            x_bf16,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            topk_weights,
            ids,
            use_ue8m0=True,
            expert_offset=0,
            prequant_x=(x_fp8, x_scale),
            w13_bf16=w13_b,
            w2_bf16=w2_b,
        )
        del w13_fp8, w13_scale, w2_fp8, w2_scale

        # 2. Shared branch (keeps shared_gate_up_out, shared_down_out, and shared_scalar for backward).
        two_i_shared = int(sgu_fp8.shape[0])
        shared_gate_up_out = torch.empty((m, two_i_shared), dtype=torch.bfloat16, device=device)
        if is_sm103(device):
            sm100_fp8_linear_forward_prequant(
                x_fp8, x_scale, sgu_fp8, sgu_scale, out=shared_gate_up_out
            )
        else:
            deep_gemm.fp8_gemm_nt(
                (x_fp8, x_scale),
                (sgu_fp8, sgu_scale),
                shared_gate_up_out,
                compiled_dims="nk",
                disable_ue8m0_cast=False,
            )
        del x_fp8, x_scale, sgu_fp8, sgu_scale
        act_fp8, act_scale = _fp8_shared_silu_mul_quant_packed_ue8m0(shared_gate_up_out)
        shared_down_out = torch.empty(
            (m, QWEN35_MOE_HIDDEN_SIZE), dtype=torch.bfloat16, device=device
        )
        if is_sm103(device):
            sm100_fp8_linear_forward_prequant(
                act_fp8, act_scale, sd_fp8, sd_scale, out=shared_down_out
            )
        else:
            deep_gemm.fp8_gemm_nt(
                (act_fp8, act_scale),
                (sd_fp8, sd_scale),
                shared_down_out,
                compiled_dims="nk",
                disable_ue8m0_cast=False,
            )
        del act_fp8, act_scale, sd_fp8, sd_scale

        shared_scalar = torch.empty((m, 1), dtype=torch.bfloat16, device=device)
        qwen35_fused_scalar_gate_into(x_bf16, scalar_gate_bf16, shared_scalar)
        shared_out = torch.mul(shared_down_out, shared_scalar)
        routed_out.add_(shared_out)
        del shared_out

        return (
            routed_out,
            router_logits,
            ids,
            routed_state,
            shared_gate_up_out,
            shared_down_out,
            shared_scalar,
            router_bf16,
            sgu_bf16,
            sd_bf16,
            scalar_gate_bf16,
        )


class _Qwen35Fp8CompleteMoEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx,
        hidden_states: torch.Tensor,
        router_weight: torch.Tensor,
        expert_gate_up_weight: Any,
        expert_down_weight: Any,
        shared_gate_weight: torch.Tensor,
        shared_up_weight: torch.Tensor,
        shared_down_weight: torch.Tensor,
        shared_scalar_gate_weight: torch.Tensor,
        use_ue8m0: bool,
    ) -> torch.Tensor:
        shape = hidden_states.shape
        x_2d = (
            hidden_states
            if (
                hidden_states.ndim == 2
                and hidden_states.shape[1] == QWEN35_MOE_HIDDEN_SIZE
                and hidden_states.is_contiguous()
            )
            else hidden_states.reshape(-1, QWEN35_MOE_HIDDEN_SIZE).contiguous()
        )
        (
            output,
            router_logits,
            ids,
            routed_state,
            shared_gate_up_out,
            shared_down_out,
            shared_scalar,
            router_bf16,
            sgu_bf16,
            sd_bf16,
            scalar_gate_bf16,
        ) = _qwen35_fp8_complete_moe_from_weights_with_state(
            x_2d,
            router_weight,
            expert_gate_up_weight,
            expert_down_weight,
            shared_gate_weight,
            shared_up_weight,
            shared_down_weight,
            shared_scalar_gate_weight,
            use_ue8m0=use_ue8m0,
        )
        w13_is_tensor = isinstance(expert_gate_up_weight, torch.Tensor)
        w2_is_tensor = isinstance(expert_down_weight, torch.Tensor)
        ctx.input_shape = shape
        ctx.input_dtypes = (
            hidden_states.dtype,
            router_weight.dtype,
            expert_gate_up_weight.dtype if w13_is_tensor else torch.bfloat16,
            expert_down_weight.dtype if w2_is_tensor else torch.bfloat16,
            shared_gate_weight.dtype,
            shared_up_weight.dtype,
            shared_down_weight.dtype,
            shared_scalar_gate_weight.dtype,
        )
        ctx.raw_w13 = None if w13_is_tensor else expert_gate_up_weight
        ctx.raw_w2 = None if w2_is_tensor else expert_down_weight
        ctx.expert_offset = routed_state[10]
        ctx.save_for_backward(
            routed_state[0],  # x_bf16
            routed_state[1],  # w13_b
            routed_state[2],  # w2_b
            routed_state[3],  # topk_weights
            routed_state[4],  # fc1_compact
            routed_state[5],  # cu
            routed_state[6],  # rows
            routed_state[8],  # inverse_compact
            routed_state[9],  # sorted_scores
            router_logits,
            ids,
            shared_gate_up_out,
            shared_down_out,
            shared_scalar,
            router_bf16,
            sgu_bf16,
            sd_bf16,
            scalar_gate_bf16,
        )
        del routed_state
        return output.view(shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        needs = tuple(bool(n) for n in ctx.needs_input_grad[:8])
        raw_w13 = ctx.raw_w13
        raw_w2 = ctx.raw_w2
        ctx.raw_w13 = None
        ctx.raw_w2 = None
        if not any(needs):
            return (None,) * 9

        # Bind CUDA primary context on PyTorch's autograd worker thread before
        # QuACK / CUTLASS Driver API queries (e.g., HardwareInfo).
        if grad_output.is_cuda:
            torch.cuda.set_device(grad_output.device)

        (
            x,
            w13_b,
            w2_b,
            topk_weights,
            fc1_compact,
            cu,
            rows_idx,
            inverse_compact,
            sorted_scores,
            router_logits,
            ids,
            shared_gate_up_out,
            shared_down_out,
            shared_scalar,
            router_bf16,
            sgu_bf16,
            sd_bf16,
            scalar_gate_bf16,
        ) = ctx.saved_tensors
        (
            need_x,
            need_router,
            need_w13,
            need_w2,
            need_sgate,
            need_sup,
            need_sdown,
            need_sscalar,
        ) = needs
        (
            x_dtype,
            router_dtype,
            w13_dtype,
            w2_dtype,
            sg_dtype,
            su_dtype,
            sd_dtype,
            ss_dtype,
        ) = ctx.input_dtypes
        shape = ctx.input_shape
        m = int(x.shape[0])
        device = x.device
        inter_s = int(sgu_bf16.shape[0]) // 2

        if m == 0:
            if w13_b is None and raw_w13 is not None:
                w13_shape = tuple(raw_w13.qdata.shape)
            else:
                w13_shape = tuple(w13_b.shape)
            if w2_b is None and raw_w2 is not None:
                w2_shape = tuple(raw_w2.qdata.shape)
            else:
                w2_shape = tuple(w2_b.shape)
            return (
                torch.zeros(shape, dtype=x_dtype, device=device) if need_x else None,
                torch.zeros(router_bf16.shape, dtype=router_dtype, device=device) if need_router else None,
                torch.zeros(w13_shape, dtype=w13_dtype, device=device) if need_w13 else None,
                torch.zeros(w2_shape, dtype=w2_dtype, device=device) if need_w2 else None,
                torch.zeros((inter_s, QWEN35_MOE_HIDDEN_SIZE), dtype=sg_dtype, device=device) if need_sgate else None,
                torch.zeros((inter_s, QWEN35_MOE_HIDDEN_SIZE), dtype=su_dtype, device=device) if need_sup else None,
                torch.zeros(sd_bf16.shape, dtype=sd_dtype, device=device) if need_sdown else None,
                torch.zeros(scalar_gate_bf16.shape, dtype=ss_dtype, device=device) if need_sscalar else None,
                None,
            )

        grad_2d = (
            grad_output
            if (
                grad_output.ndim == 2
                and grad_output.shape[1] == QWEN35_MOE_HIDDEN_SIZE
                and grad_output.dtype is torch.bfloat16
                and grad_output.is_contiguous()
            )
            else grad_output.reshape(m, QWEN35_MOE_HIDDEN_SIZE).to(torch.bfloat16).contiguous()
        )

        # 1. Routed expert backward directly from forward-saved state (zero BF16 GEMM1 / sort).
        need_droute = need_x or need_router
        routed_needs = (need_x, need_w13, need_w2, need_droute)
        if any(routed_needs):
            if w13_b is None and raw_w13 is not None:
                w13_b = _dequant_fp8_weight_blocks(raw_w13.qdata, raw_w13.scale, dtype=torch.bfloat16)
            if w2_b is None and raw_w2 is not None:
                w2_b = _dequant_fp8_weight_blocks(raw_w2.qdata, raw_w2.scale, dtype=torch.bfloat16)
            routed_state = [
                x,
                w13_b,
                w2_b,
                topk_weights,
                fc1_compact,
                cu,
                rows_idx,
                rows_idx,
                inverse_compact,
                sorted_scores,
                ctx.expert_offset,
            ]
            del w13_b, w2_b
            dw_dtype = (
                torch.float32
                if (
                    (need_w13 and w13_dtype == torch.float32)
                    or (need_w2 and w2_dtype == torch.float32)
                )
                else torch.bfloat16
            )
            grad_routed_x, grad_w13, grad_w2, grad_topk_weights = (
                sm100_swiglu_moe_backward_from_state(
                    routed_state,
                    grad_2d,
                    needs=routed_needs,
                    dw_dtype=dw_dtype,
                    droute_dtype=torch.float32,
                    release_state=True,
                )
            )
            del routed_state
        else:
            grad_routed_x = grad_w13 = grad_w2 = grad_topk_weights = None

        dx: torch.Tensor | None = None
        if need_x and grad_routed_x is not None:
            dx = grad_routed_x if grad_routed_x.is_contiguous() else grad_routed_x.contiguous()
        del grad_routed_x

        # 2. Shared-expert backward directly from forward-saved intermediates (zero forward GEMMs).
        d_sgate = d_sup = d_sdown = d_sscalar = None
        need_shared_any = need_x or need_sgate or need_sup or need_sdown or need_sscalar
        if need_shared_any:
            from ..common.dummy_buf import get_dummy_out_buf

            need_ddown = need_x or need_sgate or need_sup or need_sdown
            need_ds = need_x or need_sscalar
            d_down_out = (
                torch.empty_like(grad_2d)
                if need_ddown
                else get_dummy_out_buf(device, grad_2d.dtype)
            )
            d_s_logit = (
                torch.empty((m, 1), dtype=torch.bfloat16, device=device)
                if need_ds
                else get_dummy_out_buf(device, torch.bfloat16)
            )
            with torch.cuda.device(device):
                _shared_scalar_gate_bwd_kernel[(m,)](
                    grad_2d,
                    shared_down_out,
                    shared_scalar,
                    d_down_out,
                    d_s_logit,
                    m,
                    grad_2d.stride(0),
                    shared_down_out.stride(0),
                    shared_scalar.stride(0),
                    HIDDEN=QWEN35_MOE_HIDDEN_SIZE,
                    NUM_CHUNKS=QWEN35_MOE_HIDDEN_SIZE // 512,
                    NEED_DDOWN=need_ddown,
                    NEED_DS=need_ds,
                    FROM_SIG=True,
                    num_warps=4,
                    num_stages=2,
                )

            need_dgdu = need_x or need_sgate or need_sup
            d_act = torch.mm(d_down_out, sd_bf16) if need_dgdu else shared_gate_up_out
            act = (
                torch.empty((m, inter_s), dtype=torch.bfloat16, device=device)
                if need_sdown
                else get_dummy_out_buf(device, torch.bfloat16)
            )
            dg_du = (
                torch.empty((m, 2 * inter_s), dtype=torch.bfloat16, device=device)
                if need_dgdu
                else get_dummy_out_buf(device, torch.bfloat16)
            )
            if need_sdown or need_dgdu:
                block_i = min(512, triton.next_power_of_2(inter_s))
                with torch.cuda.device(device):
                    _fp8_shared_swiglu_bwd_packed_kernel[(m,)](
                        shared_gate_up_out,
                        d_act,
                        act,
                        dg_du,
                        m,
                        INTER=inter_s,
                        BLOCK_I=block_i,
                        NEED_ACT=need_sdown,
                        NEED_DGDU=need_dgdu,
                        num_warps=4,
                        num_stages=1,
                    )
            del d_act

            if need_sdown:
                d_sdown = torch.mm(d_down_out.t(), act)
            del d_down_out, act

            if need_dgdu:
                if need_sgate and need_sup:
                    d_sgu = torch.mm(dg_du.t(), x)
                    d_sgate = (
                        d_sgu[:inter_s].clone()
                        if sg_dtype is torch.bfloat16
                        else d_sgu[:inter_s].to(sg_dtype)
                    )
                    d_sup = (
                        d_sgu[inter_s:].clone()
                        if su_dtype is torch.bfloat16
                        else d_sgu[inter_s:].to(su_dtype)
                    )
                    del d_sgu
                elif need_sgate:
                    d_sgate = torch.mm(dg_du[:, :inter_s].t(), x)
                elif need_sup:
                    d_sup = torch.mm(dg_du[:, inter_s:].t(), x)
                if need_x:
                    if dx is None:
                        dx = torch.mm(dg_du, sgu_bf16)
                    else:
                        torch.addmm(dx, dg_du, sgu_bf16, out=dx)
            del dg_du

            if need_sscalar:
                d_sscalar = torch.mm(d_s_logit.t(), x)
            if need_x:
                if dx is not None:
                    with torch.cuda.device(device):
                        _shared_add_scalar_dx_kernel[(triton.cdiv(m, 8),)](
                            dx,
                            d_s_logit,
                            scalar_gate_bf16,
                            m,
                            dx.stride(0),
                            d_s_logit.stride(0),
                            HIDDEN=QWEN35_MOE_HIDDEN_SIZE,
                            BLOCK_C=QWEN35_MOE_HIDDEN_SIZE,
                            BLOCK_R=8,
                            num_warps=4,
                            num_stages=1,
                        )
                else:
                    dx = torch.mm(d_s_logit, scalar_gate_bf16)
            del d_s_logit

        # 3. Router softmax VJP directly from saved router_logits (zero F.linear recompute).
        d_router = None
        if need_droute and grad_topk_weights is not None:
            num_experts = int(router_bf16.shape[0])
            d_logits = torch.zeros((m, num_experts), dtype=torch.bfloat16, device=device)
            ids_c = ids if ids.is_contiguous() else ids.contiguous()
            dr_c = (
                grad_topk_weights
                if (grad_topk_weights.dtype is torch.float32 and grad_topk_weights.is_contiguous())
                else grad_topk_weights.to(torch.float32).contiguous()
            )
            with torch.cuda.device(device):
                _router_softmax_vjp_kernel[(m,)](
                    router_logits,
                    ids_c,
                    dr_c,
                    d_logits,
                    m,
                    router_logits.stride(0),
                    ids_c.stride(0),
                    dr_c.stride(0),
                    NUM_EXPERTS=num_experts,
                    TOP_K=QWEN35_MOE_TOP_K,
                    K_PAD=triton.next_power_of_2(QWEN35_MOE_TOP_K),
                    num_warps=1,
                    num_stages=1,
                )
            del ids_c, grad_topk_weights, dr_c
            if need_router:
                d_router = torch.mm(d_logits.t(), x)
            if need_x:
                if dx is not None:
                    torch.addmm(dx, d_logits, router_bf16, out=dx)
                else:
                    dx = torch.mm(d_logits, router_bf16)
            del d_logits
        else:
            del grad_topk_weights

        grad_hidden = None
        if need_x and dx is not None:
            grad_hidden = dx.view(shape)
            if grad_hidden.dtype is not x_dtype:
                grad_hidden = grad_hidden.to(x_dtype)
        if d_router is not None and d_router.dtype is not router_dtype:
            d_router = d_router.to(router_dtype)
        if grad_w13 is not None and grad_w13.dtype is not w13_dtype:
            grad_w13 = grad_w13.to(w13_dtype)
        if grad_w2 is not None and grad_w2.dtype is not w2_dtype:
            grad_w2 = grad_w2.to(w2_dtype)
        if d_sgate is not None and d_sgate.dtype is not sg_dtype:
            d_sgate = d_sgate.to(sg_dtype)
        if d_sup is not None and d_sup.dtype is not su_dtype:
            d_sup = d_sup.to(su_dtype)
        if d_sdown is not None and d_sdown.dtype is not sd_dtype:
            d_sdown = d_sdown.to(sd_dtype)
        if d_sscalar is not None and d_sscalar.dtype is not ss_dtype:
            d_sscalar = d_sscalar.to(ss_dtype)

        return (
            grad_hidden,
            d_router,
            grad_w13,
            grad_w2,
            d_sgate,
            d_sup,
            d_sdown,
            d_sscalar,
            None,
        )


def qwen35_fp8_complete_moe_autograd(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    expert_gate_up_weight: Any,
    expert_down_weight: Any,
    shared_gate_weight: torch.Tensor,
    shared_up_weight: torch.Tensor,
    shared_down_weight: torch.Tensor,
    shared_scalar_gate_weight: torch.Tensor,
    *,
    use_ue8m0: bool = True,
) -> torch.Tensor:
    """Apply Qwen3.5 FP8 W8A8 MoE forward with STE BF16 backward."""
    requires_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (
            hidden_states,
            router_weight,
            expert_gate_up_weight,
            expert_down_weight,
            shared_gate_weight,
            shared_up_weight,
            shared_down_weight,
            shared_scalar_gate_weight,
        )
    )
    if requires_grad:
        return _Qwen35Fp8CompleteMoEFn.apply(
            hidden_states,
            router_weight,
            expert_gate_up_weight,
            expert_down_weight,
            shared_gate_weight,
            shared_up_weight,
            shared_down_weight,
            shared_scalar_gate_weight,
            use_ue8m0,
        )
    shape = hidden_states.shape
    out, _, _, _ = qwen35_fp8_complete_moe_from_weights(
        hidden_states,
        router_weight,
        expert_gate_up_weight,
        expert_down_weight,
        shared_gate_weight,
        shared_up_weight,
        shared_down_weight,
        shared_scalar_gate_weight,
        use_ue8m0=use_ue8m0,
    )
    return out.view(shape)


__all__ = [
    "qwen35_fp8_complete_moe_autograd",
    "qwen35_fp8_complete_moe_forward",
    "qwen35_fp8_complete_moe_from_weights",
    "qwen35_fp8_complete_moe_parts",
    "qwen35_is_fp8_linear_name",
]
