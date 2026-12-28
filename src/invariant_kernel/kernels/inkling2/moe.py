# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Inkling-2-Small MoE composition and W13 Interleave helpers.

Thin model-specific entrypoint delegating all SM100 device execution and shared
checkpoint/EP primitives to shared cores under ``invariant_kernel.kernels.common``:

- BF16 SiTU MoE forward/backward -> :mod:`invariant_kernel.kernels.common.moe.sm100_swiglu`
  and :mod:`invariant_kernel.kernels.common.moe.sm100_swiglu_backward`
- FP8 W8A8 UE8M0 SiTU MoE forward/STE-backward -> :mod:`invariant_kernel.kernels.common.fp8.moe`
- Topology-invariant ``EP >= 1`` canonical BF16 binary-tree reduction & K=8 virtual-EP
  combine -> :mod:`invariant_kernel.kernels.common.moe.ep_tree`
- Exact OCP MXFP8 / NVFP4 dequantization & ``Interleave(dim=1)`` gate/up conversion ->
  :mod:`invariant_kernel.kernels.common.fp8.mxfp8`

Acyclic boundary: imports strictly from ``invariant_kernel.kernels.common``
and uses zero non-I/O environment knobs.
"""

from __future__ import annotations

from typing import Any

import torch
import torch.distributed as dist

from ..common.fp8.moe import (
    fp8_moe_prepare_expert_weights,
    sm100_fp8_swiglu_moe_autograd,
    sm100_fp8_swiglu_moe_forward,
)
from ..common.fp8.mxfp8 import (
    MXFP8_BLOCK_SIZE as INKLING2_MXFP8_BLOCK_SIZE,
    NVFP4_BLOCK_SIZE as INKLING2_NVFP4_BLOCK_SIZE,
    NVFP4_OUTER_SCALE_DENOMINATOR as INKLING2_NVFP4_OUTER_SCALE_DENOMINATOR,
    deinterleave_w13_weight,
    interleave_w13_weight,
)
from ..common.fp8.quant import (
    is_fp8_weight_carrier as _is_fp8_weight_carrier,
)
from ..common.moe.ep_all2all import (
    ep_all2all_moe,
    ep_all2all_moe_forward,
)
from ..common.moe.ep_tree import (
    EpAllReduceGradFn,
    EpTreeReduceOutputFn,
    combine_k8_ep_tree,
    reduce_ep_bf16_tree,
    resolve_ep_rank_world,
)
from ..common.moe.sm100_swiglu import (
    INKLING2_GATE_SOFTCAP,
    INKLING2_LOCAL_SM100_MOE,
    INKLING2_SM100_MOE,
    INKLING2_UP_SOFTCAP,
    W13_ACTIVATION_SITU,
    sm100_swiglu_moe_forward,
)
from ..common.moe.sm100_swiglu_backward import (
    sm100_swiglu_moe_autograd,
)

INKLING2_MOE_HIDDEN_SIZE: int = 4608
INKLING2_MOE_INTERMEDIATE_SIZE: int = 2304
INKLING2_MOE_NUM_EXPERTS: int = 384
INKLING2_MOE_TOP_K: int = 8
SUPPORTED_INKLING2_EP_TREE_LEAVES: tuple[int, ...] = (0, 1, 2, 4, 8)
_INKLING2_EP_SYMM_TAG: str = "inkling2_moe_ep"


def deinterleave_w13_gate_up(tensor: torch.Tensor, *, dim: int = 1) -> torch.Tensor:
    """Alias for :func:`deinterleave_w13_weight`."""
    return deinterleave_w13_weight(tensor, dim=dim)


def interleave_w13_gate_up(tensor: torch.Tensor, *, dim: int = 1) -> torch.Tensor:
    """Alias for :func:`interleave_w13_weight`."""
    return interleave_w13_weight(tensor, dim=dim)


# ============================================================================
# 1. Inkling-2 EP Tree Leaves Validation & Local-vs-Global Resolution
# ============================================================================


def _validate_inkling2_ep_tree_leaves(ep_tree_leaves: int) -> int:
    if isinstance(ep_tree_leaves, bool) or ep_tree_leaves not in SUPPORTED_INKLING2_EP_TREE_LEAVES:
        raise ValueError(
            f"Inkling-2 ep_tree_leaves must be in {SUPPORTED_INKLING2_EP_TREE_LEAVES}, "
            f"got {ep_tree_leaves!r}"
        )
    return int(ep_tree_leaves)


def _resolve_local_and_global_tree(
    ep_tree_leaves: int,
    ep_size: int,
    local_experts: int,
) -> int:
    """Return local ``ep_tree_leaves`` passed into the single-rank combine kernel."""
    leaves = _validate_inkling2_ep_tree_leaves(ep_tree_leaves)
    if ep_size == 1:
        resolved = 0 if leaves <= 1 else leaves
        if resolved > 0 and local_experts % resolved != 0:
            raise ValueError(
                f"local_experts={local_experts} must be divisible by ep_tree_leaves={resolved}"
            )
        return resolved

    if ep_size not in (2, 4, 8):
        raise ValueError(f"Inkling-2 EP tree reduction supports ep_size in (1, 2, 4, 8), got {ep_size}")
    if leaves in (0, 1):
        # Default canonical tree for EP=ep_size: 1 BF16 leaf per rank, binary-tree reduced.
        return 0
    if leaves < ep_size or (leaves % ep_size) != 0:
        raise ValueError(
            f"Inkling-2 ep_tree_leaves={leaves} must be 0, 1, or a multiple of ep_size={ep_size}"
        )
    sub_leaves = leaves // ep_size
    if sub_leaves == 1:
        return 0
    if local_experts % sub_leaves != 0:
        raise ValueError(
            f"local_experts={local_experts} must be divisible by sub_leaves={sub_leaves}"
        )
    return sub_leaves


# ============================================================================
# 3. CPU/GPU Reference Oracle (Exact SiTU + Exact K=8 EP Binary Tree)
# ============================================================================


def inkling2_moe_reference(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    gate_softcap: float = INKLING2_GATE_SOFTCAP,
    up_softcap: float = INKLING2_UP_SOFTCAP,
    expert_offset: int = 0,
    ep_tree_leaves: int = 0,
    weights_interleaved: bool = False,
) -> torch.Tensor:
    """Reference BF16/FP32 Inkling-2 SiTU MoE with optional canonical K=8 EP tree."""
    leaves = _validate_inkling2_ep_tree_leaves(ep_tree_leaves)
    if leaves == 1:
        leaves = 0
    w13 = (
        deinterleave_w13_gate_up(gate_up_weight, dim=1)
        if weights_interleaved
        else gate_up_weight
    )
    m, hidden = int(hidden_states.shape[0]), int(hidden_states.shape[1])
    local_experts = int(w13.shape[0])
    top_k = int(topk_ids.shape[1])
    if leaves > 0 and (top_k != 8 or local_experts % leaves != 0):
        raise ValueError(
            f"ep_tree_leaves={leaves} requires top_k=8 and local_experts divisible by {leaves}"
        )
    if m == 0:
        return torch.empty_like(hidden_states)

    x_f = hidden_states.to(torch.float32)
    w13_f = w13.to(torch.float32)
    w2_f = down_weight.to(torch.float32)
    wts_f = topk_weights.to(torch.float32)
    ids_i = topk_ids.to(torch.int64) - int(expert_offset)

    # Compute per-slot expert outputs [M, K, H] in BF16 (matching SM100 W2 exit dtype),
    # vectorized per slot so there are zero host-sync .item()/.tolist() calls.
    slot_out = torch.zeros((m, top_k, hidden), dtype=torch.bfloat16, device=hidden_states.device)
    zero_ids = torch.zeros((m,), dtype=torch.int64, device=hidden_states.device)
    for k_i in range(top_k):
        eid_k = ids_i[:, k_i]
        valid_k = (eid_k >= 0) & (eid_k < local_experts)
        safe_k = torch.where(valid_k, eid_k, zero_ids)
        gu_k = (
            torch.bmm(w13_f[safe_k], x_f.unsqueeze(-1))
            .squeeze(-1)
            .to(torch.bfloat16)
            .to(torch.float32)
        )
        g_k, u_k = gu_k.chunk(2, dim=-1)
        sig_k = torch.sigmoid(g_k)
        g_cap = gate_softcap * torch.tanh(g_k / gate_softcap) if gate_softcap > 0.0 else g_k
        u_cap = up_softcap * torch.tanh(u_k / up_softcap) if up_softcap > 0.0 else u_k
        act_k = ((g_cap * sig_k) * u_cap).to(torch.bfloat16).to(torch.float32)
        y_k = torch.bmm(w2_f[safe_k], act_k.unsqueeze(-1)).squeeze(-1).to(torch.bfloat16)
        slot_out[:, k_i] = torch.where(valid_k.unsqueeze(-1), y_k, torch.zeros_like(y_k))

    if leaves == 0:
        # Match _wcomb_k8_1d_kernel left-associative pair order for K=8.
        weighted = slot_out.to(torch.float32) * wts_f.unsqueeze(-1)
        if top_k == 8:
            p04 = weighted[:, 0] + weighted[:, 4]
            p15 = weighted[:, 1] + weighted[:, 5]
            p26 = weighted[:, 2] + weighted[:, 6]
            p37 = weighted[:, 3] + weighted[:, 7]
            acc = ((p04 + p15) + p26) + p37
        else:
            acc = weighted.sum(dim=1)
        acc = torch.where(acc == 0.0, torch.zeros_like(acc), acc)
        return acc.to(hidden_states.dtype)

    e_per_leaf = local_experts // leaves
    valid = (ids_i >= 0) & (ids_i < local_experts)
    leaf_id = torch.where(valid, ids_i // e_per_leaf, torch.full_like(ids_i, -1))
    weighted = slot_out.to(torch.float32) * wts_f.unsqueeze(-1)
    leaf_bf16: list[torch.Tensor] = []
    for r in range(leaves):
        mask_r = (leaf_id == r).unsqueeze(-1)
        w_r = torch.where(mask_r, weighted, torch.zeros_like(weighted))
        p04 = w_r[:, 0] + w_r[:, 4]
        p15 = w_r[:, 1] + w_r[:, 5]
        p26 = w_r[:, 2] + w_r[:, 6]
        p37 = w_r[:, 3] + w_r[:, 7]
        s_r = ((p04 + p15) + p26) + p37
        s_r = torch.where(s_r == 0.0, torch.zeros_like(s_r), s_r)
        leaf_bf16.append(s_r.to(torch.bfloat16))

    # Canonical binary-tree BF16 reduction matching _wcomb_k8_ep_tree_kernel & dist_p2p.
    cur = leaf_bf16
    while len(cur) > 1:
        cur = [(cur[i] + cur[i + 1]).to(torch.bfloat16) for i in range(0, len(cur), 2)]
    return cur[0].to(hidden_states.dtype)


# ============================================================================
# 4. SM100 Forward & Autograd Composition Entrypoints
# ============================================================================


def _is_fp8_carrier_or_pair(weight: Any) -> bool:
    return bool(_is_fp8_weight_carrier(weight) or (isinstance(weight, tuple) and len(weight) == 2))


def _weight_shape_0_1(weight: Any) -> tuple[int, int]:
    if _is_fp8_weight_carrier(weight):
        q = weight.qdata
        return int(q.shape[0]), int(q.shape[1])
    if isinstance(weight, tuple) and len(weight) == 2:
        q = weight[0]
        return int(q.shape[0]), int(q.shape[1])
    return int(weight.shape[0]), int(weight.shape[1])


def _prepare_moe_weight_arg(weight: Any, *, preserve_fp8_carrier: bool) -> Any:
    if preserve_fp8_carrier and _is_fp8_carrier_or_pair(weight):
        return weight
    if isinstance(weight, torch.Tensor):
        return (
            weight
            if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
            else weight.to(torch.bfloat16).contiguous()
        )
    return weight


def inkling2_moe_forward(
    hidden_states: torch.Tensor,
    gate_up_weight: Any,
    down_weight: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    fp8_w8a8: bool = False,
    use_ue8m0: bool = True,
    gate_up_scale: torch.Tensor | None = None,
    down_scale: torch.Tensor | None = None,
    expert_offset: int | None = None,
    ep_group: dist.ProcessGroup | None = None,
    ep_tree_leaves: int = 0,
    use_symm_p2p: bool = True,
    gate_softcap: float = INKLING2_GATE_SOFTCAP,
    up_softcap: float = INKLING2_UP_SOFTCAP,
    out: torch.Tensor | None = None,
    num_total_experts: int | None = None,
) -> torch.Tensor:
    """Execute 0-ULP Inkling-2 SiTU MoE forward (BF16 or FP8 W8A8 UE8M0, ``EP >= 1``).

    Expects canonical contiguous ``gate_up_weight [E_local, 2*I, H]`` (de-interleaved
    via :func:`deinterleave_w13_gate_up` if loaded from an interleaved checkpoint) and
    ``down_weight [E_local, H, I]``. When ``fp8_w8a8=True`` and ``gate_up_scale`` /
    ``down_scale`` are ``None``, prepares SM100 DeepGEMM UE8M0 blocks on the fly.
    """
    rank, ep_size = resolve_ep_rank_world(ep_group)
    local_experts, _ = _weight_shape_0_1(gate_up_weight)
    resolved_offset = rank * local_experts if expert_offset is None else int(expert_offset)
    local_leaves = _resolve_local_and_global_tree(ep_tree_leaves, ep_size, local_experts)
    total_e = local_experts * ep_size if num_total_experts is None else int(num_total_experts)

    if not hidden_states.is_cuda:
        if ep_size > 1:
            raise RuntimeError("Inkling-2 multi-rank EP MoE requires CUDA tensors")
        return inkling2_moe_reference(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            expert_offset=resolved_offset,
            ep_tree_leaves=local_leaves,
        )

    dev = hidden_states.device
    with torch.cuda.device(dev):
        if fp8_w8a8:
            if gate_up_scale is not None and down_scale is not None:
                w13_fp8, w13_s = gate_up_weight, gate_up_scale
                w2_fp8, w2_s = down_weight, down_scale
            else:
                (w13_fp8, w13_s), (w2_fp8, w2_s) = fp8_moe_prepare_expert_weights(
                    gate_up_weight, down_weight, use_ue8m0=use_ue8m0
                )
            local_out = sm100_fp8_swiglu_moe_forward(
                hidden_states,
                w13_fp8,
                w13_s,
                w2_fp8,
                w2_s,
                topk_weights,
                topk_ids,
                use_ue8m0=use_ue8m0,
                expert_offset=resolved_offset,
                ep_tree_leaves=local_leaves,
                out=out if ep_size == 1 else None,
                num_total_experts=total_e,
                activation=W13_ACTIVATION_SITU,
                gate_softcap=gate_softcap,
                up_softcap=up_softcap,
            )
        else:
            local_out = sm100_swiglu_moe_forward(
                hidden_states,
                gate_up_weight,
                down_weight,
                topk_weights,
                topk_ids,
                expert_offset=resolved_offset,
                out=out if ep_size == 1 else None,
                ep_tree_leaves=local_leaves,
                activation=W13_ACTIVATION_SITU,
                gate_softcap=gate_softcap,
                up_softcap=up_softcap,
            )

        if ep_size > 1:
            assert ep_group is not None
            reduced = reduce_ep_bf16_tree(
                local_out,
                ep_group=ep_group,
                ep_size=ep_size,
                use_symm_p2p=use_symm_p2p,
                tag=_INKLING2_EP_SYMM_TAG,
            )
            if out is not None and out is not reduced:
                out.copy_(reduced)
                return out
            return reduced
        return local_out


def inkling2_moe_autograd(
    hidden_states: torch.Tensor,
    gate_up_weight: Any,
    down_weight: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    fp8_w8a8: bool = False,
    use_ue8m0: bool = True,
    fp8_backward: bool = False,
    expert_offset: int | None = None,
    ep_group: dist.ProcessGroup | None = None,
    ep_tree_leaves: int = 0,
    use_symm_p2p: bool = True,
    gate_softcap: float = INKLING2_GATE_SOFTCAP,
    up_softcap: float = INKLING2_UP_SOFTCAP,
) -> torch.Tensor:
    """Execute Inkling-2 SiTU MoE forward (BF16 or FP8 W8A8 UE8M0) via shared SM100 autograd."""
    rank, ep_size = resolve_ep_rank_world(ep_group)
    local_experts, _ = _weight_shape_0_1(gate_up_weight)
    resolved_offset = rank * local_experts if expert_offset is None else int(expert_offset)
    local_leaves = _resolve_local_and_global_tree(ep_tree_leaves, ep_size, local_experts)

    requires_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (hidden_states, gate_up_weight, down_weight, topk_weights)
    )
    if not requires_grad:
        return inkling2_moe_forward(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
            fp8_w8a8=fp8_w8a8,
            use_ue8m0=use_ue8m0,
            expert_offset=resolved_offset,
            ep_group=ep_group,
            ep_tree_leaves=ep_tree_leaves,
            use_symm_p2p=use_symm_p2p,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
        )

    if not hidden_states.is_cuda:
        if ep_size > 1:
            raise RuntimeError("Inkling-2 multi-rank EP MoE requires CUDA tensors")
        return inkling2_moe_reference(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            expert_offset=resolved_offset,
            ep_tree_leaves=local_leaves,
        )

    x_in = (
        EpAllReduceGradFn.apply(hidden_states, ep_group)
        if (ep_size > 1 and ep_group is not None and hidden_states.requires_grad)
        else hidden_states
    )
    w_in = (
        EpAllReduceGradFn.apply(topk_weights, ep_group)
        if (ep_size > 1 and ep_group is not None and topk_weights.requires_grad)
        else topk_weights
    )
    if fp8_w8a8:
        local_out = sm100_fp8_swiglu_moe_autograd(
            x_in,
            gate_up_weight,
            down_weight,
            w_in,
            topk_ids,
            use_ue8m0=use_ue8m0,
            expert_offset=resolved_offset,
            ep_tree_leaves=local_leaves,
            num_total_experts=local_experts * ep_size,
            activation=W13_ACTIVATION_SITU,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            fp8_backward=bool(fp8_backward),
        )
    else:
        local_out = sm100_swiglu_moe_autograd(
            x_in,
            gate_up_weight,
            down_weight,
            w_in,
            topk_ids,
            expert_offset=resolved_offset,
            ep_tree_leaves=local_leaves,
            activation=W13_ACTIVATION_SITU,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
        )
    if ep_size > 1:
        assert ep_group is not None
        return EpTreeReduceOutputFn.apply(
            local_out, ep_group, ep_size, bool(use_symm_p2p), _INKLING2_EP_SYMM_TAG
        )
    return local_out


def inkling2_combine_k8_ep_tree(
    y_rows: torch.Tensor,
    inv_perm: torch.Tensor | None,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    out: torch.Tensor | None = None,
    *,
    num_experts: int,
    ep_tree_leaves: int,
) -> torch.Tensor:
    """Combine ``K=8`` Inkling-2 routed slots across ``ep_tree_leaves in (2, 4, 8)`` virtual EP leaves."""
    return combine_k8_ep_tree(
        y_rows,
        inv_perm,
        topk_ids,
        topk_weights,
        out,
        num_experts=num_experts,
        ep_tree_leaves=ep_tree_leaves,
        caller_name="inkling2_combine_k8_ep_tree",
    )


def inkling2_ep_all2all_moe(
    hidden_states: torch.Tensor,
    gate_up_weight: Any,
    down_weight: Any,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    ep_group: dist.ProcessGroup | None = None,
    fp8_w8a8: bool = False,
    use_ue8m0: bool = True,
    fp8_backward: bool = False,
    ep_tree_leaves: int = 0,
    use_symm_p2p: bool = True,
    gate_softcap: float = INKLING2_GATE_SOFTCAP,
    up_softcap: float = INKLING2_UP_SOFTCAP,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Execute ``FSDP x EP`` All-to-All Inkling-2 SiTU MoE (BF16 or FP8 W8A8 UE8M0).

    Routes distinct DP tokens per EP rank through :func:`ep_all2all_moe` (training)
    or :func:`ep_all2all_moe_forward` (inference) with ``activation="situ"``,
    ``gate_softcap``, ``up_softcap``, and canonical ``K=8`` ``ep_tree_leaves``
    combine (``0-ULP`` vs ``EP=1`` and vLLM ``TP=EP`` rollout). Preserves FP8
    weight carriers (e.g. FSDP2 FP8 AllGather wrappers and ``(qdata, scale)`` pairs)
    without dequantizing them to BF16 when ``fp8_w8a8=True``.
    """
    leaves = _validate_inkling2_ep_tree_leaves(ep_tree_leaves)
    resolved_leaves = 0 if leaves <= 1 else leaves
    _, ep_size = resolve_ep_rank_world(ep_group)

    if not hidden_states.is_cuda:
        if ep_size > 1:
            raise RuntimeError("Inkling-2 multi-rank EP All-to-All MoE requires CUDA tensors")
        return inkling2_moe_reference(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_weights,
            topk_ids,
            gate_softcap=gate_softcap,
            up_softcap=up_softcap,
            expert_offset=0,
            ep_tree_leaves=resolved_leaves,
        )

    x_dtype = hidden_states.dtype
    x_c = (
        hidden_states
        if (hidden_states.dtype is torch.bfloat16 and hidden_states.is_contiguous())
        else hidden_states.to(torch.bfloat16).contiguous()
    )
    w13_arg = _prepare_moe_weight_arg(gate_up_weight, preserve_fp8_carrier=bool(fp8_w8a8))
    w2_arg = _prepare_moe_weight_arg(down_weight, preserve_fp8_carrier=bool(fp8_w8a8))
    w_f32 = (
        topk_weights
        if (topk_weights.dtype is torch.float32 and topk_weights.is_contiguous())
        else topk_weights.to(torch.float32).contiguous()
    )
    ids_i32 = (
        topk_ids
        if (topk_ids.dtype is torch.int32 and topk_ids.is_contiguous())
        else topk_ids.to(torch.int32).contiguous()
    )

    needs_grad = torch.is_grad_enabled() and any(
        isinstance(t, torch.Tensor) and t.requires_grad
        for t in (hidden_states, gate_up_weight, down_weight, topk_weights)
    )
    if needs_grad:
        result = ep_all2all_moe(
            x_c,
            w13_arg,
            w2_arg,
            w_f32,
            ids_i32,
            ep_group=ep_group,
            use_symm_p2p=bool(use_symm_p2p),
            ep_tree_leaves=resolved_leaves,
            fp8_w8a8=bool(fp8_w8a8),
            fp8_use_ue8m0=bool(use_ue8m0),
            fp8_backward=bool(fp8_backward),
            activation="situ",
            gate_softcap=float(gate_softcap),
            up_softcap=float(up_softcap),
        )
    else:
        result = ep_all2all_moe_forward(
            x_c,
            w13_arg,
            w2_arg,
            w_f32,
            ids_i32,
            ep_group=ep_group,
            out=out,
            use_symm_p2p=bool(use_symm_p2p),
            ep_tree_leaves=resolved_leaves,
            fp8_w8a8=bool(fp8_w8a8),
            fp8_use_ue8m0=bool(use_ue8m0),
            activation="situ",
            gate_softcap=float(gate_softcap),
            up_softcap=float(up_softcap),
        )
    return result if result.dtype is x_dtype else result.to(x_dtype)


__all__ = [
    "INKLING2_GATE_SOFTCAP",
    "INKLING2_LOCAL_SM100_MOE",
    "INKLING2_MOE_HIDDEN_SIZE",
    "INKLING2_MOE_INTERMEDIATE_SIZE",
    "INKLING2_MOE_NUM_EXPERTS",
    "INKLING2_MOE_TOP_K",
    "INKLING2_MXFP8_BLOCK_SIZE",
    "INKLING2_NVFP4_BLOCK_SIZE",
    "INKLING2_NVFP4_OUTER_SCALE_DENOMINATOR",
    "INKLING2_SM100_MOE",
    "INKLING2_UP_SOFTCAP",
    "SUPPORTED_INKLING2_EP_TREE_LEAVES",
    "deinterleave_w13_gate_up",
    "deinterleave_w13_weight",
    "inkling2_combine_k8_ep_tree",
    "inkling2_ep_all2all_moe",
    "inkling2_moe_autograd",
    "inkling2_moe_forward",
    "inkling2_moe_reference",
    "interleave_w13_gate_up",
    "interleave_w13_weight",
]
