# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Public SM100 0-ULP MoE routing, routed SwiGLU MoE (BF16 & FP8 W8A8), and SymmetricMemory EP operators."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import torch

from invariant_kernel.kernels.common.fp8.moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_autograd,
    sm100_fp8_swiglu_moe_forward,
)
from invariant_kernel.kernels.common.moe.ep_all2all import ep_all2all_moe
from invariant_kernel.kernels.common.moe.routing import ordered_topk as _kernel_ordered_topk
from invariant_kernel.kernels.common.moe.sm100_swiglu import (
    infer_geometry,
    sm100_cast_expert_weights_bf16,
    sm100_swiglu_moe_forward,
    sm100_swiglu_moe_forward_with_state,
)
from invariant_kernel.kernels.common.moe.sm100_swiglu_backward import (
    sm100_swiglu_moe_backward,
    sm100_swiglu_moe_backward_from_state,
)
from invariant_kernel.ops._validation import _require_sm100_cuda

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup


def ordered_topk(
    router_logits: torch.Tensor,
    top_k: int,
    *,
    is_padding: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Deterministic SM100 softmax + Top-K expert selection with ascending expert-ID tie-breaking.

    Executes an SM100 CuTe bitonic sort on BF16 ``(E=256, K=8)`` / ``(E=512, K=10)`` and a
    fixed-order Triton sort on general ``top_k``, returning **renormalized Top-K FP32 softmax
    weights** (summing to ``1.0`` across ``top_k``) and canonical ``int32`` expert IDs
    (`0-ULP` invariant across ``bs=1 == bs=N``).

    Note: ``ordered_topk`` is a forward-only discrete routing primitive and raises
    ``RuntimeError`` if ``router_logits.requires_grad`` is ``True`` under grad mode. For
    end-to-end differentiable MoE routing in training, select discrete indices via
    ``_, topk_ids = ops.ordered_topk(router_logits.detach(), top_k)`` and compute differentiable
    renormalized Top-K weights via ``F.softmax(router_logits.gather(1, topk_ids.long()),
    dim=-1, dtype=torch.float32)`` before passing into :func:`swiglu_moe` or
    :func:`fp8_swiglu_moe`.

    Args:
        router_logits: Router logits ``[M, E]`` (`E in {256, 512}`) in ``torch.bfloat16`` or
            ``torch.float32`` on an SM100 CUDA device.
        top_k: Number of selected experts per token (`1 <= top_k <= E`).
        is_padding: Optional boolean padding mask ``[M]`` on the same device.

    Returns:
        Tuple ``(topk_weights, topk_ids)`` with shapes ``([M, top_k] float32, [M, top_k] int32)``,
        where ``topk_weights.sum(dim=-1) == 1.0`` on non-padding rows.
    """
    if (
        torch.is_grad_enabled()
        and isinstance(router_logits, torch.Tensor)
        and router_logits.requires_grad
    ):
        raise RuntimeError(
            "ordered_topk is a forward-only discrete routing primitive and rejects "
            "requires_grad=True router_logits; pass router_logits.detach() for discrete "
            "selection and compute differentiable weights via "
            "F.softmax(router_logits.gather(1, topk_ids.long()), dim=-1, dtype=torch.float32)"
        )
    _require_sm100_cuda(router_logits, "ordered_topk")
    if router_logits.ndim != 2 or int(router_logits.shape[1]) not in (256, 512):
        raise ValueError(
            f"ordered_topk expects 2D router_logits [M, E] with E in (256, 512), "
            f"got {tuple(router_logits.shape)}"
        )
    if router_logits.dtype not in (torch.bfloat16, torch.float32):
        raise ValueError(
            f"ordered_topk requires router_logits in bfloat16 or float32, got {router_logits.dtype}"
        )
    logits_c = router_logits if router_logits.is_contiguous() else router_logits.contiguous()
    pad_c = None
    if is_padding is not None:
        pad_c = is_padding if is_padding.is_contiguous() else is_padding.contiguous()
    return _kernel_ordered_topk(logits_c, int(top_k), is_padding=pad_c)


class _SwiGLUMoEFn(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any,
        hidden_states: torch.Tensor,
        gate_up_weight: torch.Tensor,
        down_weight: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
        expert_offset: int,
        ep_tree_leaves: int,
        activation: str,
    ) -> torch.Tensor:
        input_shape = hidden_states.shape
        h_dim = int(input_shape[-1])
        m_rows = int(hidden_states.numel() // h_dim)
        x_2d = (
            hidden_states
            if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
            else hidden_states.reshape(m_rows, h_dim).contiguous()
        )
        w13_bf16, w2_bf16 = sm100_cast_expert_weights_bf16(gate_up_weight, down_weight)
        ids_2d = topk_ids.reshape(m_rows, int(topk_ids.shape[-1]))
        if not ids_2d.is_contiguous():
            ids_2d = ids_2d.contiguous()
        weights_2d = topk_weights.reshape(m_rows, int(topk_weights.shape[-1]))
        if not weights_2d.is_contiguous():
            weights_2d = weights_2d.contiguous()

        geom = infer_geometry(w13_bf16, w2_bf16, int(ids_2d.shape[1]))
        if m_rows >= geom.quack_cutoff:
            out_2d, state = sm100_swiglu_moe_forward_with_state(
                x_2d,
                w13_bf16,
                w2_bf16,
                weights_2d,
                ids_2d,
                expert_offset=int(expert_offset),
                ep_tree_leaves=int(ep_tree_leaves),
                activation=activation,
            )
            state_tensors = tuple(state[:10])
            ctx.use_state = True
            ctx.save_for_backward(*state_tensors)
        else:
            out_2d = sm100_swiglu_moe_forward(
                x_2d,
                w13_bf16,
                w2_bf16,
                weights_2d,
                ids_2d,
                expert_offset=int(expert_offset),
                ep_tree_leaves=int(ep_tree_leaves),
                activation=activation,
            )
            ctx.use_state = False
            ctx.save_for_backward(x_2d, w13_bf16, w2_bf16, weights_2d, ids_2d)

        ctx.input_shape = input_shape
        ctx.w13_dtype = gate_up_weight.dtype
        ctx.w2_dtype = down_weight.dtype
        ctx.weights_shape = topk_weights.shape
        ctx.weights_dtype = topk_weights.dtype
        ctx.expert_offset = int(expert_offset)
        ctx.activation = activation
        return out_2d if len(input_shape) == 2 else out_2d.view(*input_shape[:-1], h_dim)

    @staticmethod
    def backward(
        ctx: Any,
        grad_output: torch.Tensor,
    ) -> tuple[torch.Tensor | None, ...]:
        needs = (
            bool(ctx.needs_input_grad[0]),
            bool(ctx.needs_input_grad[1]),
            bool(ctx.needs_input_grad[2]),
            bool(ctx.needs_input_grad[3]),
        )
        if not any(needs):
            return (None,) * 8

        h_dim = int(ctx.input_shape[-1])
        m_rows = int(grad_output.numel() // h_dim)
        dy_2d = grad_output.reshape(m_rows, h_dim)
        if dy_2d.dtype is not torch.bfloat16 or not dy_2d.is_contiguous():
            dy_2d = dy_2d.to(torch.bfloat16).contiguous()

        if ctx.use_state:
            routed_state = [*ctx.saved_tensors, ctx.expert_offset]
            dx, dw13, dw2, droute = sm100_swiglu_moe_backward_from_state(
                routed_state,
                dy_2d,
                needs=needs,
                dw_dtype=torch.bfloat16,
                droute_dtype=ctx.weights_dtype,
                release_state=True,
                act=ctx.activation,
            )
        else:
            x_2d, w13_bf16, w2_bf16, weights_2d, ids_2d = ctx.saved_tensors
            dx, dw13, dw2, droute = sm100_swiglu_moe_backward(
                x_2d,
                w13_bf16,
                w2_bf16,
                weights_2d,
                dy_2d,
                ids_2d,
                needs=needs,
                dw13_dtype=torch.bfloat16,
                dw2_dtype=torch.bfloat16,
                expert_offset=ctx.expert_offset,
                act=ctx.activation,
            )

        dx_out = dx.view(ctx.input_shape) if (needs[0] and dx is not None) else None
        dw13_out = dw13.to(ctx.w13_dtype) if (needs[1] and dw13 is not None) else None
        dw2_out = dw2.to(ctx.w2_dtype) if (needs[2] and dw2 is not None) else None
        droute_out = (
            droute.to(ctx.weights_dtype).view(ctx.weights_shape)
            if (needs[3] and droute is not None)
            else None
        )
        return dx_out, dw13_out, dw2_out, droute_out, None, None, None, None


def swiglu_moe(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_offset: int = 0,
    ep_tree_leaves: int = 0,
    activation: str = "swiglu",
) -> torch.Tensor:
    """Batch-invariant SM100 routed SwiGLU Mixture-of-Experts (`0-ULP` across all `M`).

    Dispatches small-`M` batches through fused Triton/CuTe kernels and large-`M` batches
    through QuACK SM100 grouped GEMM with identical scalar SwiGLU rounding and slot-ordered
    FP32 combine, guaranteeing ``torch.equal(swiglu_moe(x[:1], ...), swiglu_moe(x, ...)[:1])``.

    Args:
        hidden_states: Input tokens ``[M, H]`` (or ``[..., H]``) in ``torch.bfloat16`` on SM100.
        gate_up_weight: Packed ``[gate; up]`` expert weights ``[E_local, 2*I, H]`` BF16/FP32.
        down_weight: Expert down-projection weights ``[E_local, H, I]`` BF16/FP32.
        topk_weights: Routing weights ``[M, K]`` (or ``[..., K]``) in ``float32`` or ``bfloat16``.
        topk_ids: Selected expert IDs ``[M, K]`` (or ``[..., K]``) in ``int32`` or ``int64``
            (backward supports ``K in {1, 2, 4, 8, 10}``).
        expert_offset: Global index of local expert ``0`` for expert-parallel shards (default ``0``).

    Returns:
        Combined expert output matching ``hidden_states.shape`` in ``torch.bfloat16``.
        Autograd is supported for ``(hidden_states, gate_up_weight, down_weight, topk_weights)``.
    """
    act = str(activation).lower()
    if act not in ("swiglu", "geglu"):
        raise ValueError(
            f"swiglu_moe supports activation in ('swiglu', 'geglu'), got {activation!r}"
        )
    _require_sm100_cuda(hidden_states, "swiglu_moe")
    if hidden_states.ndim < 2 or hidden_states.dtype is not torch.bfloat16:
        raise ValueError(
            f"swiglu_moe requires >=2D bfloat16 hidden_states [..., H], "
            f"got shape={tuple(hidden_states.shape)} dtype={hidden_states.dtype}"
        )
    if (
        gate_up_weight.ndim != 3
        or down_weight.ndim != 3
        or gate_up_weight.device != hidden_states.device
        or down_weight.device != hidden_states.device
    ):
        raise ValueError(
            "swiglu_moe requires 3D gate_up_weight [E, 2*I, H] and down_weight [E, H, I] "
            "on hidden_states.device"
        )
    if topk_weights.shape != topk_ids.shape or topk_weights.shape[:-1] != hidden_states.shape[:-1]:
        raise ValueError(
            f"swiglu_moe routing shape mismatch: hidden_states={tuple(hidden_states.shape)}, "
            f"topk_weights={tuple(topk_weights.shape)}, topk_ids={tuple(topk_ids.shape)}"
        )

    needs_grad = torch.is_grad_enabled() and (
        hidden_states.requires_grad
        or gate_up_weight.requires_grad
        or down_weight.requires_grad
        or topk_weights.requires_grad
    )
    if needs_grad:
        top_k = int(topk_ids.shape[-1])
        if top_k not in (1, 2, 4, 8, 10):
            raise ValueError(
                f"swiglu_moe autograd backward supports top_k in (1, 2, 4, 8, 10), got top_k={top_k}"
            )
        return _SwiGLUMoEFn.apply(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
            int(expert_offset),
            int(ep_tree_leaves),
            act,
        )

    shape = hidden_states.shape
    h_dim = int(shape[-1])
    m_rows = int(hidden_states.numel() // h_dim)
    x_2d = (
        hidden_states
        if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
        else hidden_states.reshape(m_rows, h_dim).contiguous()
    )
    w13_bf16, w2_bf16 = sm100_cast_expert_weights_bf16(gate_up_weight, down_weight)
    out_2d = sm100_swiglu_moe_forward(
        x_2d,
        w13_bf16,
        w2_bf16,
        topk_weights.reshape(m_rows, int(topk_weights.shape[-1])).contiguous(),
        topk_ids.reshape(m_rows, int(topk_ids.shape[-1])).contiguous(),
        expert_offset=int(expert_offset),
        ep_tree_leaves=int(ep_tree_leaves),
        activation=act,
    )
    return out_2d if len(shape) == 2 else out_2d.view(*shape[:-1], h_dim)


def fp8_prepare_moe_weights(
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
) -> tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]]:
    """Pre-quantize 3D expert weights into ``128x128`` FP8 E4M3 + packed ``int32`` UE8M0 scales.

    Args:
        gate_up_weight: ``[E_local, 2*I, H]`` BF16/FP32 expert weights (`H % 128 == 0, I % 128 == 0`).
        down_weight: ``[E_local, H, I]`` BF16/FP32 expert weights (`E_local <= 512`).

    Returns:
        ``((w13_fp8, w13_scale), (w2_fp8, w2_scale))`` tuples accepted directly by
        :func:`fp8_swiglu_moe` for zero-weight-quant-overhead inference.
    """
    if torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (gate_up_weight, down_weight)
    ):
        raise RuntimeError(
            "fp8_prepare_moe_weights is a forward-only quantizer and rejects "
            "requires_grad=True inputs; pass .detach() or pass BF16/FP32 weights directly "
            "to fp8_swiglu_moe for straight-through estimator (STE) autograd"
        )
    _require_sm100_cuda(gate_up_weight, "fp8_prepare_moe_weights")
    if not isinstance(down_weight, torch.Tensor) or down_weight.device != gate_up_weight.device:
        raise ValueError("fp8_prepare_moe_weights requires gate_up_weight and down_weight on one device")
    return fp8_moe_prepare_expert_weights(gate_up_weight, down_weight, use_ue8m0=True)


def fp8_swiglu_moe(
    hidden_states: torch.Tensor,
    gate_up_weight: Any,
    down_weight: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_offset: int = 0,
    ep_tree_leaves: int = 0,
    swiglu_limit: float = 0.0,
    fp8_backward: bool = False,
    activation: str = "swiglu",
) -> torch.Tensor:
    """Batch-invariant SM100 FP8 W8A8 routed SwiGLU MoE (`0-ULP` across small-M CuTe & DeepGEMM).

    Combines fused swapped-AB SM100 CuTe small-`M` block-scaled FP8 MoE with DeepGEMM grouped
    FP8 GEMM at exact ``0-ULP`` forward parity across all batch sizes ``M`` (``bs=1 == bs=N``).
    Requires ``H % 128 == 0``, ``I % 128 == 0``, and ``E_local <= 512``.

    Args:
        hidden_states: Input tokens ``[M, H]`` (or ``[..., H]``) in ``torch.bfloat16`` on SM100.
        gate_up_weight: Either unquantized ``[E_local, 2*I, H]`` BF16/FP32 weights (quantized
            on the fly with BF16 STE autograd), OR a pre-quantized ``(w13_fp8, w13_scale)``
            tuple from :func:`fp8_prepare_moe_weights` (forward-only).
        down_weight: Either unquantized ``[E_local, H, I]`` BF16/FP32 weights, OR a pre-quantized
            ``(w2_fp8, w2_scale)`` tuple (forward-only).
        topk_weights: Routing weights ``[M, K]`` (or ``[..., K]``) in ``float32`` or ``bfloat16``.
        topk_ids: Selected expert IDs ``[M, K]`` (or ``[..., K]``) in ``int32`` or ``int64``.
        expert_offset: Global index of local expert ``0`` (default ``0``).

    Returns:
        Combined expert output matching ``hidden_states.shape`` in ``torch.bfloat16``.
        Autograd (BF16 STE) is supported when unquantized BF16/FP32 weights are passed.
    """
    if str(activation).lower() != "swiglu":
        raise ValueError(
            f"fp8_swiglu_moe supports only activation='swiglu', got activation={activation!r}"
        )
    _require_sm100_cuda(hidden_states, "fp8_swiglu_moe")
    if hidden_states.ndim < 2 or hidden_states.dtype is not torch.bfloat16:
        raise ValueError(
            f"fp8_swiglu_moe requires >=2D bfloat16 hidden_states [..., H], "
            f"got shape={tuple(hidden_states.shape)} dtype={hidden_states.dtype}"
        )
    if topk_weights.shape != topk_ids.shape or topk_weights.shape[:-1] != hidden_states.shape[:-1]:
        raise ValueError(
            f"fp8_swiglu_moe routing shape mismatch: hidden_states={tuple(hidden_states.shape)}, "
            f"topk_weights={tuple(topk_weights.shape)}, topk_ids={tuple(topk_ids.shape)}"
        )

    is_prequant = isinstance(gate_up_weight, tuple) or isinstance(down_weight, tuple)
    if is_prequant:
        if not (
            isinstance(gate_up_weight, tuple)
            and len(gate_up_weight) == 2
            and isinstance(down_weight, tuple)
            and len(down_weight) == 2
        ):
            raise ValueError(
                "fp8_swiglu_moe requires both gate_up_weight and down_weight as (w_fp8, w_scale) "
                "tuples when using pre-quantized weights"
            )
        w13_fp8, w13_scale = gate_up_weight
        w2_fp8, w2_scale = down_weight
        if not all(isinstance(t, torch.Tensor) for t in (w13_fp8, w13_scale, w2_fp8, w2_scale)):
            raise TypeError(
                "fp8_swiglu_moe pre-quantized (w_fp8, w_scale) tuples must contain torch.Tensor entries"
            )
        if torch.is_grad_enabled() and any(
            t.requires_grad
            for t in (hidden_states, topk_weights, w13_fp8, w13_scale, w2_fp8, w2_scale)
        ):
            raise RuntimeError(
                "fp8_swiglu_moe with pre-quantized (w_fp8, w_scale) tuples is forward-only; "
                "pass BF16/FP32 expert weights for STE autograd"
            )
        shape = hidden_states.shape
        h_dim = int(shape[-1])
        if (
            w13_fp8.ndim != 3
            or w2_fp8.ndim != 3
            or w13_fp8.dtype is not torch.float8_e4m3fn
            or w2_fp8.dtype is not torch.float8_e4m3fn
            or any(
                t.device != hidden_states.device
                for t in (w13_fp8, w13_scale, w2_fp8, w2_scale)
            )
        ):
            raise ValueError(
                "fp8_swiglu_moe pre-quantized weights must be 3D float8_e4m3fn tensors "
                "with scales on hidden_states.device"
            )
        e_loc, two_i, h_w13 = (int(d) for d in w13_fp8.shape)
        i_dim = two_i // 2
        if (
            (two_i % 2) != 0
            or h_w13 != h_dim
            or tuple(w2_fp8.shape) != (e_loc, h_dim, i_dim)
            or not (1 <= e_loc <= 512)
            or h_dim < 128
            or (h_dim % 128) != 0
            or i_dim < 128
            or (i_dim % 128) != 0
        ):
            raise ValueError(
                f"fp8_swiglu_moe ineligible pre-quantized expert shapes w13={tuple(w13_fp8.shape)} "
                f"w2={tuple(w2_fp8.shape)} for H={h_dim} (requires H%128==0, I%128==0, 1<=E<=512)"
            )
        exp_w13_scale = (e_loc, two_i, (h_dim + 511) // 512)
        exp_w2_scale = (e_loc, h_dim, (i_dim + 511) // 512)
        if (
            w13_scale.dtype is not torch.int32
            or w2_scale.dtype is not torch.int32
            or w13_scale.ndim != 3
            or w2_scale.ndim != 3
            or tuple(w13_scale.shape) != exp_w13_scale
            or tuple(w2_scale.shape) != exp_w2_scale
            or w13_scale.stride(1) != 1
            or w2_scale.stride(1) != 1
        ):
            raise ValueError(
                f"fp8_swiglu_moe requires packed int32 UE8M0 scales of shapes "
                f"{exp_w13_scale} and {exp_w2_scale} with stride(1) == 1 (from "
                f"fp8_prepare_moe_weights or fp8_quantize_weight_128x128(..., "
                f"transform_for_deepgemm=True)), got w13_scale={tuple(w13_scale.shape)} "
                f"({w13_scale.dtype}, stride={w13_scale.stride()}) and "
                f"w2_scale={tuple(w2_scale.shape)} ({w2_scale.dtype}, stride={w2_scale.stride()})"
            )
        m_rows = int(hidden_states.numel() // h_dim)
        x_2d = (
            hidden_states
            if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
            else hidden_states.reshape(m_rows, h_dim).contiguous()
        )
        out_2d = sm100_fp8_swiglu_moe_forward(
            x_2d,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            topk_weights.reshape(m_rows, int(topk_weights.shape[-1])).contiguous(),
            topk_ids.reshape(m_rows, int(topk_ids.shape[-1])).contiguous(),
            use_ue8m0=True,
            expert_offset=int(expert_offset),
            ep_tree_leaves=int(ep_tree_leaves),
            swiglu_limit=float(swiglu_limit),
        )
        return out_2d if len(shape) == 2 else out_2d.view(*shape[:-1], h_dim)

    shape = hidden_states.shape
    h_dim = int(shape[-1])
    m_rows = int(hidden_states.numel() // h_dim)
    x_2d = (
        hidden_states
        if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
        else hidden_states.reshape(m_rows, h_dim).contiguous()
    )
    out_2d = sm100_fp8_swiglu_moe_autograd(
        x_2d,
        gate_up_weight,
        down_weight,
        topk_weights.reshape(m_rows, int(topk_weights.shape[-1])),
        topk_ids.reshape(m_rows, int(topk_ids.shape[-1])),
        use_ue8m0=True,
        expert_offset=int(expert_offset),
        ep_tree_leaves=int(ep_tree_leaves),
        fp8_backward=bool(fp8_backward),
        swiglu_limit=float(swiglu_limit),
    )
    return out_2d if len(shape) == 2 else out_2d.view(*shape[:-1], h_dim)


def ep_all2all_swiglu_moe(
    hidden_states: torch.Tensor,
    gate_up_weight: Any,
    down_weight: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    ep_group: ProcessGroup | None = None,
    fp8_w8a8: bool = False,
    use_symm_p2p: bool = True,
    ep_tree_leaves: int = 0,
    swiglu_limit: float = 0.0,
    fp8_backward: bool = False,
    activation: str = "swiglu",
) -> torch.Tensor:
    """Topology-invariant SM100 Expert-Parallel all-to-all SwiGLU MoE (`EP=1 == EP=2 == EP=4 == EP=8`).

    Dispatches tokens across expert-parallel ranks over a 126 MiB L2-resident PyTorch
    ``SymmetricMemory`` NVLink P2P ring (with automatic NCCL ``all_to_all_single`` fallback) and
    recombines in canonical slot order so forward outputs are ``0-ULP`` bitwise identical across
    ``EP in {1, 2, 4, 8}`` in both BF16 and FP8 W8A8 modes.

    Args:
        hidden_states: Rank-local tokens ``[M_local, H]`` (or ``[..., H]``) BF16 on SM100.
        gate_up_weight: Rank-local expert weights ``[E_local, 2*I, H]`` BF16/FP32.
        down_weight: Rank-local expert weights ``[E_local, H, I]`` BF16/FP32.
        topk_weights: Global routing weights ``[M_local, K]`` (or ``[..., K]``) FP32/BF16.
        topk_ids: Global selected expert IDs ``[M_local, K]`` (or ``[..., K]``) int32/int64.
        ep_group: Distributed expert-parallel ``ProcessGroup`` (``None`` for ``EP=1``).
        fp8_w8a8: Execute routed expert GEMMs in SM100 FP8 W8A8 with UE8M0 scales.
        use_symm_p2p: Prefer ``SymmetricMemory`` NVLink P2P when available (default ``True``).

    Returns:
        Combined output matching ``hidden_states.shape`` in ``torch.bfloat16``. Autograd is supported.
    """
    act = str(activation).lower()
    if act not in ("swiglu", "geglu"):
        raise ValueError(
            f"ep_all2all_swiglu_moe supports activation in ('swiglu', 'geglu'), got {activation!r}"
        )
    if fp8_w8a8 and act != "swiglu":
        raise ValueError(
            f"ep_all2all_swiglu_moe fp8_w8a8=True supports only activation='swiglu', got {activation!r}"
        )
    _require_sm100_cuda(hidden_states, "ep_all2all_swiglu_moe")
    if hidden_states.ndim < 2 or hidden_states.dtype is not torch.bfloat16:
        raise ValueError(
            f"ep_all2all_swiglu_moe requires >=2D bfloat16 hidden_states, "
            f"got shape={tuple(hidden_states.shape)} dtype={hidden_states.dtype}"
        )
    shape = hidden_states.shape
    h_dim = int(shape[-1])
    m_rows = int(hidden_states.numel() // h_dim)
    x_2d = (
        hidden_states
        if (hidden_states.ndim == 2 and hidden_states.is_contiguous())
        else hidden_states.reshape(m_rows, h_dim).contiguous()
    )
    out_2d = ep_all2all_moe(
        x_2d,
        gate_up_weight,
        down_weight,
        topk_weights.reshape(m_rows, int(topk_weights.shape[-1])),
        topk_ids.reshape(m_rows, int(topk_ids.shape[-1])),
        ep_group=ep_group,
        use_symm_p2p=bool(use_symm_p2p),
        ep_tree_leaves=int(ep_tree_leaves),
        fp8_w8a8=bool(fp8_w8a8),
        fp8_use_ue8m0=True,
        fp8_backward=bool(fp8_backward),
        activation=act,
        swiglu_limit=float(swiglu_limit),
    )
    return out_2d if len(shape) == 2 else out_2d.view(*shape[:-1], h_dim)


__all__ = [
    "ep_all2all_swiglu_moe",
    "fp8_prepare_moe_weights",
    "fp8_swiglu_moe",
    "ordered_topk",
    "swiglu_moe",
]
