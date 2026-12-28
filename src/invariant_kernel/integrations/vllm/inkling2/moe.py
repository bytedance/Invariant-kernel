# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Inkling-2 batch-invariant 0-ULP MoE module for vLLM (BF16 & FP8 W8A8 UE8M0 / MXFP8).

Implements the exact Inkling-2-Small routed MoE layer (``E=384, K=8, H=4608, I=2304``,
``n_shared_experts=0``, ``EP == TP``, ``E_local = E // TP``):

* **Router** (:class:`Inkling2InvariantRouter`): fixed-order BF16->FP32 GEMM
  + sigmoid + FP32 bias + deterministic lower-expert-ID tie-break top-8 +
  log-space ``_sum8`` renormalization ``* route_scale`` (``8.0``).
* **Experts** (:class:`Inkling2InvariantExperts`):
  - Fixed-address GPU buffers (CUDA-Graph safe across ``load_weights``, RL
    ``update_weights``, and ``sleep(level=2)`` / ``wake_up()``).
  - Supports streaming Thinking Machines MXFP8 (``[1, 32]`` UE8M0) interleaved
    ``w13_weight`` + ``w13_weight_scale`` and ``w2_weight`` + ``w2_weight_scale``
    checkpoint pairs (EP-sliced on arrival, bit-exact UE8M0->BF16 dequant +
    dim-1 de-interleave, then written in-place into BF16 or FP8 W8A8 UE8M0
    DeepGEMM fixed-address buffers).
  - Supports BF16 RL ``update_weights`` / HF canonical 3D ``gate_up_proj`` and
    ``down_proj`` re-quantizing **in-place** into the exact same fixed addresses.
* **Activation & Combine**: softcapped SwiGLU (SiTU: ``gate_cap=4.0``,
  ``up_cap=25.0``) + per-rank canonical ``K=8`` BF16 combine + canonical
  ``SymmP2P`` EP binary-tree reduction ``((r0+r1)+(r2+r3))+((r4+r5)+(r6+r7))``.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
from torch import nn

from vllm.utils.torch_utils import direct_register_custom_op

from ..fp8_weights import (
    alloc_fp8_weight_buffers,
    copy_fp8_slice,
    init_dummy_fp8_buffers,
    move_fp8_buffers,
    quantize_for_fp8_dst,
    register_discardable_weight_attrs,
)
from ..symm_p2p import get_tp_rank_and_size, model_ep_all_reduce_symm
from .config import _cfg_get

_DEFAULT_GATE_SOFTCAP: float = 4.0
_DEFAULT_UP_SOFTCAP: float = 25.0
_DEFAULT_ROUTE_SCALE: float = 8.0
_MXFP8_GROUP_SIZE: int = 32


def _use_custom_op(tensor: torch.Tensor) -> bool:
    return bool(tensor.is_cuda or tensor.is_meta or torch.compiler.is_compiling())


def dequant_mxfp8_to_bf16_chunked(
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    block_size: int = _MXFP8_GROUP_SIZE,
    expert_chunk_size: int = 4,
) -> torch.Tensor:
    """Lazy delegator to canonical ``kernels/common/fp8/mxfp8.py::dequantize_mxfp8_to_bf16``."""
    from invariant_kernel.kernels.common.fp8.mxfp8 import dequantize_mxfp8_to_bf16

    return dequantize_mxfp8_to_bf16(
        weight_fp8,
        weight_scale,
        block_size=block_size,
        expert_chunk_size=expert_chunk_size,
    )


def dequant_nvfp4_to_bf16_chunked(
    weight_nvfp4: torch.Tensor,
    weight_scale: torch.Tensor,
    weight_amax: torch.Tensor,
    outer_scale_denominator: torch.Tensor | float | None = None,
    *,
    deinterleave_dim1: bool = False,
    block_size: int = 16,
    expert_chunk_size: int = 4,
) -> torch.Tensor:
    """Lazy delegator to canonical ``kernels/common/fp8/mxfp8.py::dequantize_nvfp4_to_bf16``."""
    from invariant_kernel.kernels.common.fp8.mxfp8 import dequantize_nvfp4_to_bf16

    return dequantize_nvfp4_to_bf16(
        weight_nvfp4,
        weight_scale,
        weight_amax,
        outer_scale_denominator,
        deinterleave_dim1=deinterleave_dim1,
        block_size=block_size,
        expert_chunk_size=expert_chunk_size,
    )


def deinterleave_w13_gate_up(tensor: torch.Tensor, dim: int = 1) -> torch.Tensor:
    """Lazy delegator to canonical ``kernels/common/fp8/mxfp8.py::deinterleave_w13_weight``."""
    from invariant_kernel.kernels.common.fp8.mxfp8 import deinterleave_w13_weight

    return deinterleave_w13_weight(tensor, dim=dim)


def _dequant_deepgemm_fp8_cpu(w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """Dequantize CPU ``128x128`` FP8 test buffers back to BF16 for CPU-only forward tests."""
    from invariant_kernel.kernels.common.fp8.quant import FP8_BLOCK_SIZE

    e, n, k = int(w_fp8.shape[0]), int(w_fp8.shape[1]), int(w_fp8.shape[2])
    s_f32 = w_scale.to(torch.float32)
    s_rep = (
        s_f32.repeat_interleave(FP8_BLOCK_SIZE, dim=1)[:, :n, :]
        .repeat_interleave(FP8_BLOCK_SIZE, dim=2)[:, :, :k]
    )
    return (w_fp8.to(torch.float32) * s_rep).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Opaque MoE Custom Ops (Inductor-opaque under VLLM_COMPILE mode=3)
# ---------------------------------------------------------------------------


def _inkling2_bf16_moe_impl(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    top_k: int,
    route_scale: float,
    gate_softcap: float,
    up_softcap: float,
    expert_offset: int,
    num_total_experts: int,
    ep_size: int,
) -> torch.Tensor:
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states)

    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    from invariant_kernel.kernels.inkling2.moe import inkling2_moe_forward
    from invariant_kernel.kernels.inkling2.router import inkling2_moe_router

    topk_weights, topk_ids = inkling2_moe_router(
        x_2d, router_weight, router_bias, top_k=int(top_k), route_scale=float(route_scale)
    )
    local_out = inkling2_moe_forward(
        x_2d,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
        fp8_w8a8=False,
        expert_offset=int(expert_offset),
        ep_group=None,
        ep_tree_leaves=0,
        gate_softcap=float(gate_softcap),
        up_softcap=float(up_softcap),
        num_total_experts=int(num_total_experts),
    )
    if x_2d.is_cuda and int(ep_size) > 1:
        local_out = model_ep_all_reduce_symm(local_out, int(ep_size), model_label="Inkling-2")
    return local_out.view(hidden_states.shape)


def _inkling2_bf16_moe_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    top_k: int,
    route_scale: float,
    gate_softcap: float,
    up_softcap: float,
    expert_offset: int,
    num_total_experts: int,
    ep_size: int,
) -> torch.Tensor:
    del (
        router_weight,
        router_bias,
        gate_up_weight,
        down_weight,
        top_k,
        route_scale,
        gate_softcap,
        up_softcap,
        expert_offset,
        num_total_experts,
        ep_size,
    )
    return torch.empty_like(hidden_states)


def _inkling2_fp8_moe_impl(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    use_ue8m0: bool,
    top_k: int,
    route_scale: float,
    gate_softcap: float,
    up_softcap: float,
    expert_offset: int,
    num_total_experts: int,
    ep_size: int,
) -> torch.Tensor:
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states)

    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    from invariant_kernel.kernels.inkling2.moe import inkling2_moe_forward
    from invariant_kernel.kernels.inkling2.router import inkling2_moe_router

    if x_2d.is_cuda:
        topk_weights, topk_ids = inkling2_moe_router(
            x_2d, router_weight, router_bias, top_k=int(top_k), route_scale=float(route_scale)
        )
        local_out = inkling2_moe_forward(
            x_2d,
            w13_fp8,
            w2_fp8,
            topk_weights,
            topk_ids,
            fp8_w8a8=True,
            use_ue8m0=bool(use_ue8m0),
            gate_up_scale=w13_scale,
            down_scale=w2_scale,
            expert_offset=int(expert_offset),
            ep_group=None,
            ep_tree_leaves=0,
            gate_softcap=float(gate_softcap),
            up_softcap=float(up_softcap),
            num_total_experts=int(num_total_experts),
        )
        if int(ep_size) > 1:
            local_out = model_ep_all_reduce_symm(local_out, int(ep_size), model_label="Inkling-2")
        return local_out.view(hidden_states.shape)

    # CPU testing path: dequantize FP8 test buffers and run canonical inkling2_moe_forward.
    w13_bf16 = _dequant_deepgemm_fp8_cpu(w13_fp8, w13_scale)
    w2_bf16 = _dequant_deepgemm_fp8_cpu(w2_fp8, w2_scale)
    topk_weights, topk_ids = inkling2_moe_router(
        x_2d, router_weight, router_bias, top_k=int(top_k), route_scale=float(route_scale)
    )
    local_out = inkling2_moe_forward(
        x_2d,
        w13_bf16,
        w2_bf16,
        topk_weights,
        topk_ids,
        fp8_w8a8=False,
        expert_offset=int(expert_offset),
        ep_group=None,
        ep_tree_leaves=0,
        gate_softcap=float(gate_softcap),
        up_softcap=float(up_softcap),
        num_total_experts=int(num_total_experts),
    )
    return local_out.view(hidden_states.shape)


def _inkling2_fp8_moe_fake(
    hidden_states: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    use_ue8m0: bool,
    top_k: int,
    route_scale: float,
    gate_softcap: float,
    up_softcap: float,
    expert_offset: int,
    num_total_experts: int,
    ep_size: int,
) -> torch.Tensor:
    del (
        router_weight,
        router_bias,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        use_ue8m0,
        top_k,
        route_scale,
        gate_softcap,
        up_softcap,
        expert_offset,
        num_total_experts,
        ep_size,
    )
    return torch.empty_like(hidden_states)


def _register_moe_custom_ops() -> None:
    if not hasattr(torch.ops.vllm, "inkling2_invariant_bf16_moe"):
        direct_register_custom_op(
            op_name="inkling2_invariant_bf16_moe",
            op_func=_inkling2_bf16_moe_impl,
            fake_impl=_inkling2_bf16_moe_fake,
        )
    if not hasattr(torch.ops.vllm, "inkling2_invariant_fp8_moe"):
        direct_register_custom_op(
            op_name="inkling2_invariant_fp8_moe",
            op_func=_inkling2_fp8_moe_impl,
            fake_impl=_inkling2_fp8_moe_fake,
        )


_register_moe_custom_ops()


# ---------------------------------------------------------------------------
# Inkling-2 Router, Experts & Complete MoE Modules
# ---------------------------------------------------------------------------


class Inkling2InvariantRouter(nn.Module):
    """0-ULP Inkling-2 MoE router (BF16 weight, FP32 bias, FP32 logits & log-space renorm)."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        *,
        top_k: int = 8,
        route_scale: float = _DEFAULT_ROUTE_SCALE,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.route_scale = float(route_scale)

        self.weight = nn.Parameter(
            torch.empty((self.num_experts, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.zeros((self.num_experts,), dtype=torch.float32),
            requires_grad=False,
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name == "weight":
                if not self.weight.is_meta:
                    self.weight.data.copy_(
                        tensor.to(device=self.weight.device, dtype=torch.bfloat16)
                    )
                loaded.add("weight")
            elif name in ("bias", "e_score_correction_bias"):
                if not self.bias.is_meta:
                    self.bias.data.copy_(
                        tensor.to(device=self.bias.device, dtype=torch.float32)
                    )
                loaded.add("bias")
            else:
                raise KeyError(f"Unexpected Inkling-2 router weight name {name!r}")
        return loaded


class Inkling2InvariantExperts(nn.Module):
    """0-ULP Inkling-2 routed SiTU experts with fixed-address BF16 or FP8 W8A8 UE8M0 buffers.

    Handles:
    1. Streaming interleaved MXFP8 (``[1, 32]`` UE8M0) checkpoint pairs:
       ``w13_weight`` + ``w13_weight_scale`` and ``w2_weight`` + ``w2_weight_scale``
       (arriving in any order; EP-sliced to ``E_local`` immediately).
    2. BF16 RL ``update_weights`` / HF canonical 3D tensors:
       ``gate_up_proj`` (de-interleaved ``[E or E_local, 2*I, H]``) and
       ``down_proj`` (``[E or E_local, H, I]``), re-quantizing **in-place** into
       the exact same CUDA-Graph-safe fixed GPU addresses.
    """

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        fp8_w8a8: bool = True,
        fp8_use_ue8m0: bool = True,
        ep_rank: int = 0,
        ep_size: int = 1,
    ) -> None:
        super().__init__()
        self.num_global_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.ep_size = max(1, int(ep_size))
        self.ep_rank = int(ep_rank) if self.ep_size > 1 else 0
        if self.num_global_experts % self.ep_size != 0:
            raise ValueError(
                f"n_routed_experts={self.num_global_experts} not divisible by ep_size={self.ep_size}"
            )
        self.local_experts = self.num_global_experts // self.ep_size
        self.expert_offset = self.ep_rank * self.local_experts

        self._fp8_w8a8 = bool(fp8_w8a8)
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._fp8_loaded = False
        self._w13_shape = (self.local_experts, 2 * self.intermediate_size, self.hidden_size)
        self._w2_shape = (self.local_experts, self.hidden_size, self.intermediate_size)

        # Transient streaming pairs for MXFP8 [1, 32] checkpoint loading (always cleared after commit).
        self._pending_mxfp8: dict[str, torch.Tensor] = {}

        if self._fp8_w8a8:
            dev = torch.empty((), dtype=torch.bfloat16).device
            self._w13_fp8, self._w13_scale = alloc_fp8_weight_buffers(
                self._w13_shape, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
            self._w2_fp8, self._w2_scale = alloc_fp8_weight_buffers(
                self._w2_shape, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
            register_discardable_weight_attrs(
                self, ("_w13_fp8", "_w13_scale", "_w2_fp8", "_w2_scale")
            )
            self.gate_up_proj = None
            self.down_proj = None
        else:
            self.gate_up_proj = nn.Parameter(
                torch.empty(self._w13_shape, dtype=torch.bfloat16),
                requires_grad=False,
            )
            self.down_proj = nn.Parameter(
                torch.empty(self._w2_shape, dtype=torch.bfloat16),
                requires_grad=False,
            )
            self._w13_fp8 = None
            self._w13_scale = None
            self._w2_fp8 = None
            self._w2_scale = None

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self._fp8_w8a8:
            move_fp8_buffers(
                self,
                (
                    ("_w13_fp8", "_w13_scale", self._w13_shape),
                    ("_w2_fp8", "_w2_scale", self._w2_shape),
                ),
                fn,
                use_ue8m0=self._fp8_use_ue8m0,
                loaded=self._fp8_loaded,
            )
        return self

    def _slice_ep(self, tensor: torch.Tensor) -> torch.Tensor:
        if (
            self.ep_size > 1
            and tensor.ndim >= 1
            and int(tensor.shape[0]) == self.num_global_experts
        ):
            return tensor[self.expert_offset : self.expert_offset + self.local_experts]
        return tensor

    @torch.no_grad()
    def _commit_bf16_tensor(self, which: str, bf16_local: torch.Tensor) -> None:
        """Write canonical de-interleaved local BF16 experts in place into fixed buffers."""
        if which == "w13":
            expected = self._w13_shape
            if tuple(bf16_local.shape) != expected:
                raise ValueError(
                    f"Inkling-2 w13 shape mismatch: expected {expected}, got {tuple(bf16_local.shape)}"
                )
            if self._fp8_w8a8:
                assert self._w13_fp8 is not None and self._w13_scale is not None
                w_q, w_s = quantize_for_fp8_dst(
                    bf16_local, self._w13_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                copy_fp8_slice(self._w13_fp8, self._w13_scale, w_q, w_s)
                self._fp8_loaded = True
            else:
                assert self.gate_up_proj is not None
                if not self.gate_up_proj.is_meta:
                    self.gate_up_proj.data.copy_(
                        bf16_local.to(device=self.gate_up_proj.device, dtype=torch.bfloat16)
                    )
        elif which == "w2":
            expected = self._w2_shape
            if tuple(bf16_local.shape) != expected:
                raise ValueError(
                    f"Inkling-2 w2 shape mismatch: expected {expected}, got {tuple(bf16_local.shape)}"
                )
            if self._fp8_w8a8:
                assert self._w2_fp8 is not None and self._w2_scale is not None
                w_q, w_s = quantize_for_fp8_dst(
                    bf16_local, self._w2_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                copy_fp8_slice(self._w2_fp8, self._w2_scale, w_q, w_s)
                self._fp8_loaded = True
            else:
                assert self.down_proj is not None
                if not self.down_proj.is_meta:
                    self.down_proj.data.copy_(
                        bf16_local.to(device=self.down_proj.device, dtype=torch.bfloat16)
                    )
        else:
            raise KeyError(f"Unknown expert tensor kind {which!r}")

    @torch.no_grad()
    def _maybe_flush_mxfp8_pair(self, which: str) -> bool:
        w_key = f"{which}_weight"
        s_key = f"{which}_weight_scale"
        if w_key not in self._pending_mxfp8 or s_key not in self._pending_mxfp8:
            return False
        w_t = self._pending_mxfp8[w_key]
        if w_t.dtype is torch.uint8:
            amax_key = f"{which}_weight_amax"
            denom_key = f"{which}_weight_outer_scale_denominator"
            if amax_key not in self._pending_mxfp8 or denom_key not in self._pending_mxfp8:
                return False
            w_nvfp4 = self._pending_mxfp8.pop(w_key)
            w_scale = self._pending_mxfp8.pop(s_key)
            w_amax = self._pending_mxfp8.pop(amax_key)
            w_denom = self._pending_mxfp8.pop(denom_key)
            bf16_local = dequant_nvfp4_to_bf16_chunked(
                w_nvfp4,
                w_scale,
                w_amax,
                w_denom,
                deinterleave_dim1=(which == "w13"),
            )
            del w_nvfp4, w_scale, w_amax, w_denom
            self._commit_bf16_tensor(which, bf16_local)
            return True

        w_fp8 = self._pending_mxfp8.pop(w_key)
        w_scale = self._pending_mxfp8.pop(s_key)
        # Dequantize MXFP8 [1, 32] UE8M0 -> exact BF16 (0.0 error bijection),
        # de-interleaving w13 from [g0, u0, ...] to [gate; up].
        bf16_local = dequant_mxfp8_to_bf16_chunked(w_fp8, w_scale)
        del w_fp8, w_scale
        if which == "w13":
            bf16_local = deinterleave_w13_gate_up(bf16_local, dim=1)
        self._commit_bf16_tensor(which, bf16_local)
        return True

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        """Load MXFP8/NVFP4 checkpoint groups OR BF16 HF/VeOmni RL weights into fixed addresses."""
        loaded: set[str] = set()
        for name, tensor in weights:
            if name in ("w13_weight", "w2_weight"):
                which = "w13" if name == "w13_weight" else "w2"
                local = self._slice_ep(tensor)
                if local.dtype in (torch.float8_e4m3fn, torch.uint8):
                    self._pending_mxfp8[name] = local.contiguous()
                    self._maybe_flush_mxfp8_pair(which)
                else:
                    # Interleaved BF16 w13_weight / BF16 w2_weight path.
                    bf16_local = local.to(torch.bfloat16)
                    if which == "w13":
                        bf16_local = deinterleave_w13_gate_up(bf16_local, dim=1)
                    self._commit_bf16_tensor(which, bf16_local)
                loaded.add("gate_up_proj" if which == "w13" else "down_proj")
            elif name in ("w13_weight_scale", "w2_weight_scale", "w13_weight_amax", "w2_weight_amax"):
                which = "w13" if name.startswith("w13_") else "w2"
                local = self._slice_ep(tensor)
                self._pending_mxfp8[name] = local.contiguous()
                self._maybe_flush_mxfp8_pair(which)
                loaded.add("gate_up_proj" if which == "w13" else "down_proj")
            elif name in ("w13_weight_outer_scale_denominator", "w2_weight_outer_scale_denominator"):
                which = "w13" if name.startswith("w13_") else "w2"
                self._pending_mxfp8[name] = tensor.contiguous()
                self._maybe_flush_mxfp8_pair(which)
                loaded.add("gate_up_proj" if which == "w13" else "down_proj")
            elif name == "gate_up_proj":
                # Canonical HF / VeOmni RL update_weights (already de-interleaved [gate; up]).
                local = self._slice_ep(tensor)
                self._commit_bf16_tensor("w13", local.to(torch.bfloat16))
                loaded.add("gate_up_proj")
            elif name == "down_proj":
                local = self._slice_ep(tensor)
                self._commit_bf16_tensor("w2", local.to(torch.bfloat16))
                loaded.add("down_proj")
            else:
                parts = name.split(".")
                if (
                    len(parts) in (2, 3)
                    and parts[0].isdigit()
                    and (len(parts) == 2 or parts[2] == "weight")
                    and parts[1] in ("gate_proj", "up_proj", "gate_up_proj", "down_proj")
                ):
                    loaded.add(self._load_per_expert_2d(int(parts[0]), parts[1], tensor))
                else:
                    raise KeyError(f"Unexpected Inkling-2 experts weight name {name!r}")
        return loaded

    @torch.no_grad()
    def _load_per_expert_2d(
        self,
        global_expert_idx: int,
        proj: str,
        tensor: torch.Tensor,
    ) -> str:
        if global_expert_idx < 0 or global_expert_idx >= self.num_global_experts:
            raise IndexError(
                f"Inkling-2 expert index {global_expert_idx} out of range [0, {self.num_global_experts})"
            )
        local_idx = global_expert_idx - self.expert_offset
        if local_idx < 0 or local_idx >= self.local_experts:
            return "down_proj" if proj == "down_proj" else "gate_up_proj"

        if proj == "down_proj":
            expected = (self.hidden_size, self.intermediate_size)
            if tuple(tensor.shape) != expected:
                raise ValueError(
                    f"Inkling-2 expert {global_expert_idx} down_proj shape mismatch: "
                    f"expected {expected}, got {tuple(tensor.shape)}"
                )
            bf16_local = tensor.to(torch.bfloat16)
            if self._fp8_w8a8:
                assert self._w2_fp8 is not None and self._w2_scale is not None
                w_q, w_s = quantize_for_fp8_dst(
                    bf16_local, self._w2_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                copy_fp8_slice(
                    self._w2_fp8, self._w2_scale, w_q, w_s, expert_idx=local_idx
                )
                self._fp8_loaded = True
            else:
                assert self.down_proj is not None
                if not self.down_proj.is_meta:
                    self.down_proj.data[local_idx].copy_(
                        bf16_local.to(device=self.down_proj.device, dtype=torch.bfloat16)
                    )
            return "down_proj"

        if proj == "gate_up_proj":
            expected = (2 * self.intermediate_size, self.hidden_size)
            row_start = 0
        else:
            expected = (self.intermediate_size, self.hidden_size)
            row_start = 0 if proj == "gate_proj" else self.intermediate_size
        if tuple(tensor.shape) != expected:
            raise ValueError(
                f"Inkling-2 expert {global_expert_idx} {proj} shape mismatch: "
                f"expected {expected}, got {tuple(tensor.shape)}"
            )
        bf16_local = tensor.to(torch.bfloat16)
        if self._fp8_w8a8:
            assert self._w13_fp8 is not None and self._w13_scale is not None
            w_q, w_s = quantize_for_fp8_dst(
                bf16_local, self._w13_fp8, use_ue8m0=self._fp8_use_ue8m0
            )
            copy_fp8_slice(
                self._w13_fp8,
                self._w13_scale,
                w_q,
                w_s,
                expert_idx=local_idx,
                row_start=row_start,
            )
            self._fp8_loaded = True
        else:
            assert self.gate_up_proj is not None
            if not self.gate_up_proj.is_meta:
                n = int(bf16_local.shape[0])
                self.gate_up_proj.data[local_idx, row_start : row_start + n, :].copy_(
                    bf16_local.to(device=self.gate_up_proj.device, dtype=torch.bfloat16)
                )
        return "gate_up_proj"

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        if self._pending_mxfp8:
            missing = sorted(self._pending_mxfp8.keys())
            self._pending_mxfp8.clear()
            raise RuntimeError(
                f"Incomplete Inkling-2 MXFP8 expert weight/scale pair(s) remaining: {missing}"
            )
        if self._fp8_w8a8 and not self._fp8_loaded:
            assert self._w13_fp8 is not None and self._w13_scale is not None
            assert self._w2_fp8 is not None and self._w2_scale is not None
            init_dummy_fp8_buffers(self._w13_fp8, self._w13_scale)
            init_dummy_fp8_buffers(self._w2_fp8, self._w2_scale)


class Inkling2InvariantMoE(nn.Module):
    """Complete 0-ULP Inkling-2 MoE layer (FP32 router + SiTU experts + canonical EP tree)."""

    def __init__(
        self,
        text_config: Any,
        *,
        fp8_w8a8: bool = True,
        fp8_use_ue8m0: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = int(_cfg_get(text_config, "hidden_size", 4608))
        self.num_experts = int(
            _cfg_get(
                text_config,
                "n_routed_experts",
                _cfg_get(text_config, "num_local_experts", 384),
            )
        )
        self.top_k = int(_cfg_get(text_config, "num_experts_per_tok", 8))
        self.intermediate_size = int(
            _cfg_get(
                text_config,
                "moe_intermediate_size",
                _cfg_get(text_config, "intermediate_size", 2304),
            )
        )
        self.gate_softcap = float(_cfg_get(text_config, "mlp_gate_softcap", _DEFAULT_GATE_SOFTCAP))
        self.up_softcap = float(_cfg_get(text_config, "mlp_up_softcap", _DEFAULT_UP_SOFTCAP))
        self.route_scale = float(
            _cfg_get(
                text_config,
                "route_scale",
                _cfg_get(text_config, "routed_scaling_factor", _DEFAULT_ROUTE_SCALE),
            )
        )
        # Inkling-2 ties EP == TP (experts contiguously sharded across TP ranks).
        self.ep_size = max(1, int(tp_size))
        self.ep_rank = int(tp_rank) if self.ep_size > 1 else 0
        self._fp8_w8a8 = bool(fp8_w8a8)
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)

        self.gate = Inkling2InvariantRouter(
            self.hidden_size,
            self.num_experts,
            top_k=self.top_k,
            route_scale=self.route_scale,
        )
        self.experts = Inkling2InvariantExperts(
            self.num_experts,
            self.hidden_size,
            self.intermediate_size,
            fp8_w8a8=self._fp8_w8a8,
            fp8_use_ue8m0=self._fp8_use_ue8m0,
            ep_rank=self.ep_rank,
            ep_size=self.ep_size,
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name.startswith("gate."):
                sub = name[len("gate.") :]
                for key in self.gate.load_weights([(sub, tensor)]):
                    loaded.add(f"gate.{key}")
            elif name.startswith("experts."):
                sub = name[len("experts.") :]
                for key in self.experts.load_weights([(sub, tensor)]):
                    loaded.add(f"experts.{key}")
            else:
                raise KeyError(f"Unexpected Inkling-2 MoE weight name {name!r}")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        self.experts.refresh_runtime_buffers()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._fp8_w8a8:
            assert (
                self.experts._w13_fp8 is not None
                and self.experts._w13_scale is not None
                and self.experts._w2_fp8 is not None
                and self.experts._w2_scale is not None
            )
            args = (
                hidden_states,
                self.gate.weight,
                self.gate.bias,
                self.experts._w13_fp8,
                self.experts._w13_scale,
                self.experts._w2_fp8,
                self.experts._w2_scale,
                self._fp8_use_ue8m0,
                self.top_k,
                self.route_scale,
                self.gate_softcap,
                self.up_softcap,
                self.experts.expert_offset,
                self.num_experts,
                self.ep_size,
            )
            if _use_custom_op(hidden_states):
                return torch.ops.vllm.inkling2_invariant_fp8_moe(*args)
            return _inkling2_fp8_moe_impl(*args)

        assert self.experts.gate_up_proj is not None and self.experts.down_proj is not None
        args_bf16 = (
            hidden_states,
            self.gate.weight,
            self.gate.bias,
            self.experts.gate_up_proj,
            self.experts.down_proj,
            self.top_k,
            self.route_scale,
            self.gate_softcap,
            self.up_softcap,
            self.experts.expert_offset,
            self.num_experts,
            self.ep_size,
        )
        if _use_custom_op(hidden_states):
            return torch.ops.vllm.inkling2_invariant_bf16_moe(*args_bf16)
        return _inkling2_bf16_moe_impl(*args_bf16)


__all__ = [
    "Inkling2InvariantExperts",
    "Inkling2InvariantMoE",
    "Inkling2InvariantRouter",
    "deinterleave_w13_gate_up",
    "dequant_mxfp8_to_bf16_chunked",
    "dequant_nvfp4_to_bf16_chunked",
    "get_tp_rank_and_size",
]
