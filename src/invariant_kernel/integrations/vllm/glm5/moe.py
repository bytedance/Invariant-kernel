# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""GLM-5.3 batch-invariant Linear, Dense/Shared MLP, Router, and MoE modules for vLLM.

Supports BOTH:
* **BF16 control mode** (``additional_config.get("glm5_fp8_w8a8", False) == False``):
  DeepGEMM ``bf16_gemm_nt(..., compiled_dims="nk")`` linears and SM100
  ``sm100_swiglu_moe_forward`` routed experts.
* **FP8 W8A8 primary mode** (``additional_config.get("glm5_fp8_w8a8", False) == True``):
  ``1x128`` dynamic activation / ``128x128`` weight E4M3 UE8M0 via
  ``sm100_fp8_linear_forward`` and ``sm100_fp8_swiglu_moe_forward`` on
  quantizable leaves (routed experts, ``shared_experts``, dense MLPs, and
  128-aligned MLA projections), while keeping router weights/bias and
  non-quantizable projections in FP32/BF16.

Supports BOTH split 2D per-expert HF safetensors AND canonical fused 3D
VeOmni/FSDP2 expert tensors in ``load_weights`` (including in-place fixed-address
updates for ``sleep(2)`` / ``wake_up`` and captured CUDA Graphs), plus clean
``TP >= 1`` and ``EP >= 1`` sharding.
"""

from __future__ import annotations

from collections.abc import Iterable
import re
from typing import Any, Literal

import torch
from torch import nn

from ..fp8_weights import (
    alloc_fp8_weight_buffers,
    copy_fp8_slice,
    init_dummy_fp8_buffers,
    move_fp8_buffers,
    quantize_for_fp8_dst,
)
from .operators import (
    glm5_invariant_bf16_complete_moe,
    glm5_invariant_bf16_complete_moe_parts,
    glm5_invariant_bf16_linear,
    glm5_invariant_fp8_complete_moe,
    glm5_invariant_fp8_complete_moe_parts,
    glm5_invariant_fp8_linear,
    glm5_invariant_fp8_swiglu_mlp,
    glm5_invariant_silu_mul,
    glm5_invariant_tp_all_reduce,
)

ShardMode = Literal["replicated", "column", "row"]

_PER_EXPERT_WEIGHT_RE = re.compile(
    r"^experts\.(\d+)\.(gate_proj|up_proj|down_proj|gate_up_proj)\.weight$"
)


def get_tp_rank_and_size(vllm_config: Any = None) -> tuple[int, int]:
    """Return ``(tp_rank, tp_size)`` safely even when distributed groups are uninitialized."""
    try:
        from vllm.distributed import (
            get_tensor_model_parallel_rank,
            get_tensor_model_parallel_world_size,
        )

        tp_size = int(get_tensor_model_parallel_world_size())
        tp_rank = int(get_tensor_model_parallel_rank()) if tp_size > 1 else 0
        return tp_rank, tp_size
    except Exception:
        if vllm_config is not None:
            parallel = getattr(vllm_config, "parallel_config", None)
            if parallel is not None:
                return 0, max(1, int(getattr(parallel, "tensor_parallel_size", 1)))
        return 0, 1


def get_ep_rank_and_size(vllm_config: Any = None) -> tuple[int, int, bool]:
    """Return ``(ep_rank, ep_size, enable_ep)`` safely."""
    enable_ep = bool(
        getattr(getattr(vllm_config, "parallel_config", None), "enable_expert_parallel", False)
    )
    if not enable_ep:
        return 0, 1, False
    try:
        from vllm.distributed import get_ep_group

        ep_group = get_ep_group()
        return int(ep_group.rank_in_group), int(ep_group.world_size), True
    except Exception:
        tp_rank, tp_size = get_tp_rank_and_size(vllm_config)
        return tp_rank, tp_size, tp_size > 1


def tp_all_reduce(tensor: torch.Tensor, tp_size: int) -> torch.Tensor:
    """Apply canonical TP all-reduce when ``tp_size > 1``."""
    if tp_size <= 1:
        return tensor
    return glm5_invariant_tp_all_reduce(tensor, tp_size)


def _slice_linear_weight_for_tp(
    tensor: torch.Tensor,
    *,
    shard_mode: ShardMode,
    tp_rank: int,
    tp_size: int,
    local_out: int,
    local_in: int,
) -> torch.Tensor:
    if tp_size <= 1 or shard_mode == "replicated":
        return tensor
    if shard_mode == "column":
        if int(tensor.shape[0]) == local_out:
            return tensor
        start = tp_rank * local_out
        return tensor[start : start + local_out, :]
    if shard_mode == "row":
        if int(tensor.shape[1]) == local_in:
            return tensor
        start = tp_rank * local_in
        return tensor[:, start : start + local_in]
    raise ValueError(f"Unsupported shard_mode={shard_mode!r}")


class Glm5InvariantLinear(nn.Module):
    """0-ULP BF16 (DeepGEMM) or FP8 W8A8 (E4M3 UE8M0) linear projection."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        fp8_w8a8: bool = False,
        fp8_use_ue8m0: bool = True,
        shard_mode: ShardMode = "replicated",
        tp_rank: int = 0,
        tp_size: int = 1,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.full_in_features = int(in_features)
        self.full_out_features = int(out_features)
        self.shard_mode: ShardMode = shard_mode
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.reduce_results = bool(reduce_results)

        if shard_mode == "column":
            if self.full_out_features % self.tp_size != 0:
                raise ValueError(
                    f"out_features={self.full_out_features} not divisible by tp_size={self.tp_size}"
                )
            self.in_features = self.full_in_features
            self.out_features = self.full_out_features // self.tp_size
        elif shard_mode == "row":
            if self.full_in_features % self.tp_size != 0:
                raise ValueError(
                    f"in_features={self.full_in_features} not divisible by tp_size={self.tp_size}"
                )
            self.in_features = self.full_in_features // self.tp_size
            self.out_features = self.full_out_features
        else:
            self.in_features = self.full_in_features
            self.out_features = self.full_out_features

        self._fp8_w8a8 = bool(fp8_w8a8)
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._fp8_loaded = False
        self._weight_shape = (self.out_features, self.in_features)

        if self._fp8_w8a8:
            dev = torch.empty((), dtype=torch.bfloat16).device
            self._fp8_weight, self._fp8_scale = alloc_fp8_weight_buffers(
                self._weight_shape, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
        else:
            self.weight = nn.Parameter(
                torch.empty(self._weight_shape, dtype=torch.bfloat16),
                requires_grad=False,
            )
            self._fp8_weight = None
            self._fp8_scale = None

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self._fp8_w8a8:
            move_fp8_buffers(
                self,
                (("_fp8_weight", "_fp8_scale", self._weight_shape),),
                fn,
                use_ue8m0=self._fp8_use_ue8m0,
                loaded=self._fp8_loaded,
            )
        return self

    @torch.no_grad()
    def load_weight_tensor(self, tensor: torch.Tensor) -> None:
        local = _slice_linear_weight_for_tp(
            tensor,
            shard_mode=self.shard_mode,
            tp_rank=self.tp_rank,
            tp_size=self.tp_size,
            local_out=self.out_features,
            local_in=self.in_features,
        )
        if tuple(local.shape) != self._weight_shape:
            raise ValueError(
                f"Linear weight shape mismatch: expected {self._weight_shape}, "
                f"got {tuple(local.shape)} (incoming {tuple(tensor.shape)})"
            )
        if self._fp8_w8a8:
            assert self._fp8_weight is not None and self._fp8_scale is not None
            w_q, w_s = quantize_for_fp8_dst(
                local, self._fp8_weight, use_ue8m0=self._fp8_use_ue8m0
            )
            copy_fp8_slice(self._fp8_weight, self._fp8_scale, w_q, w_s)
            self._fp8_loaded = True
        else:
            if not self.weight.is_meta:
                self.weight.data.copy_(local.to(device=self.weight.device, dtype=self.weight.dtype))

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        if self._fp8_w8a8 and not self._fp8_loaded:
            assert self._fp8_weight is not None and self._fp8_scale is not None
            init_dummy_fp8_buffers(self._fp8_weight, self._fp8_scale)

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._fp8_w8a8:
            assert self._fp8_weight is not None and self._fp8_scale is not None
            out = glm5_invariant_fp8_linear(
                hidden_states,
                self._fp8_weight,
                self._fp8_scale,
                self._fp8_use_ue8m0,
            )
        else:
            out = glm5_invariant_bf16_linear(hidden_states, self.weight)
        if self.shard_mode == "row" and self.reduce_results and self.tp_size > 1:
            out = tp_all_reduce(out, self.tp_size)
        return out


class Glm5InvariantMLP(nn.Module):
    """0-ULP SwiGLU MLP used for GLM-5.3 dense layers and MoE ``shared_experts``.

    In BF16 mode, runs ``gate_proj`` and ``up_proj`` as separate linears followed
    by ``bf16_silu_mul`` and ``down_proj``. In FP8 W8A8 mode, packs
    ``[gate_proj; up_proj]`` into a single fixed-address 128-aligned FP8 weight
    buffer (verified 0-ULP identical to separate DeepGEMM ``fp8_gemm_nt`` calls)
    to eliminate duplicate activation quantization and merge the two GEMMs.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        fp8_w8a8: bool = False,
        fp8_use_ue8m0: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
        reduce_results: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.reduce_results = bool(reduce_results)
        self._fp8_w8a8 = bool(fp8_w8a8)
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        if self.intermediate_size % self.tp_size != 0:
            raise ValueError(
                f"intermediate_size={self.intermediate_size} not divisible by tp_size={self.tp_size}"
            )
        self.local_intermediate_size = self.intermediate_size // self.tp_size

        self.gate_proj: Glm5InvariantLinear | None
        self.up_proj: Glm5InvariantLinear | None
        if self._fp8_w8a8:
            self._gate_up_shape = (2 * self.local_intermediate_size, self.hidden_size)
            dev = torch.empty((), dtype=torch.bfloat16).device
            self._gate_up_fp8, self._gate_up_scale = alloc_fp8_weight_buffers(
                self._gate_up_shape, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
            self._gate_up_loaded = False
            self.gate_proj = None
            self.up_proj = None
        else:
            self._gate_up_shape = (0, 0)
            self._gate_up_fp8 = None
            self._gate_up_scale = None
            self._gate_up_loaded = False
            self.gate_proj = Glm5InvariantLinear(
                self.hidden_size,
                self.intermediate_size,
                fp8_w8a8=False,
                fp8_use_ue8m0=fp8_use_ue8m0,
                shard_mode="column",
                tp_rank=tp_rank,
                tp_size=tp_size,
            )
            self.up_proj = Glm5InvariantLinear(
                self.hidden_size,
                self.intermediate_size,
                fp8_w8a8=False,
                fp8_use_ue8m0=fp8_use_ue8m0,
                shard_mode="column",
                tp_rank=tp_rank,
                tp_size=tp_size,
            )
        self.down_proj = Glm5InvariantLinear(
            self.intermediate_size,
            self.hidden_size,
            fp8_w8a8=fp8_w8a8,
            fp8_use_ue8m0=fp8_use_ue8m0,
            shard_mode="row",
            tp_rank=tp_rank,
            tp_size=tp_size,
            reduce_results=reduce_results,
        )

    def _apply(self, fn, recurse=True):
        super()._apply(fn, recurse=recurse)
        if self._fp8_w8a8:
            move_fp8_buffers(
                self,
                (("_gate_up_fp8", "_gate_up_scale", self._gate_up_shape),),
                fn,
                use_ue8m0=self._fp8_use_ue8m0,
                loaded=self._gate_up_loaded,
            )
        return self

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name in ("gate_proj.weight", "up_proj.weight"):
                if self._fp8_w8a8:
                    assert self._gate_up_fp8 is not None and self._gate_up_scale is not None
                    local = _slice_linear_weight_for_tp(
                        tensor,
                        shard_mode="column",
                        tp_rank=self.tp_rank,
                        tp_size=self.tp_size,
                        local_out=self.local_intermediate_size,
                        local_in=self.hidden_size,
                    )
                    if tuple(local.shape) != (self.local_intermediate_size, self.hidden_size):
                        raise ValueError(
                            f"MLP {name} shape mismatch: expected "
                            f"{(self.local_intermediate_size, self.hidden_size)}, got {tuple(local.shape)}"
                        )
                    w_q, w_s = quantize_for_fp8_dst(
                        local, self._gate_up_fp8, use_ue8m0=self._fp8_use_ue8m0
                    )
                    row_start = 0 if name == "gate_proj.weight" else self.local_intermediate_size
                    copy_fp8_slice(
                        self._gate_up_fp8,
                        self._gate_up_scale,
                        w_q,
                        w_s,
                        row_start=row_start,
                    )
                    self._gate_up_loaded = True
                elif name == "gate_proj.weight":
                    assert self.gate_proj is not None
                    self.gate_proj.load_weight_tensor(tensor)
                else:
                    assert self.up_proj is not None
                    self.up_proj.load_weight_tensor(tensor)
                loaded.add(name)
            elif name == "down_proj.weight":
                self.down_proj.load_weight_tensor(tensor)
                loaded.add(name)
            else:
                raise KeyError(f"Unexpected GLM-5.3 MLP weight name {name!r}")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        if self._fp8_w8a8:
            if not self._gate_up_loaded:
                assert self._gate_up_fp8 is not None and self._gate_up_scale is not None
                init_dummy_fp8_buffers(self._gate_up_fp8, self._gate_up_scale)
        else:
            assert self.gate_proj is not None and self.up_proj is not None
            self.gate_proj.refresh_runtime_buffers()
            self.up_proj.refresh_runtime_buffers()
        self.down_proj.refresh_runtime_buffers()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self._fp8_w8a8:
            assert self._gate_up_fp8 is not None and self._gate_up_scale is not None
            assert self.down_proj._fp8_weight is not None and self.down_proj._fp8_scale is not None
            out = glm5_invariant_fp8_swiglu_mlp(
                hidden_states,
                self._gate_up_fp8,
                self._gate_up_scale,
                self.down_proj._fp8_weight,
                self.down_proj._fp8_scale,
                self._fp8_use_ue8m0,
            )
            if self.reduce_results and self.tp_size > 1:
                out = tp_all_reduce(out, self.tp_size)
            return out
        assert self.gate_proj is not None and self.up_proj is not None
        gate = self.gate_proj(hidden_states)
        up = self.up_proj(hidden_states)
        act = glm5_invariant_silu_mul(gate, up)
        return self.down_proj(act)


class Glm5InvariantTopkRouter(nn.Module):
    """FP32 GLM-5.3 NoAux-TC sigmoid router (lossless for both BF16 & FP32 weights)."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        *,
        top_k: int,
        n_group: int,
        topk_group: int,
        routed_scaling_factor: float,
        norm_topk_prob: bool,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.n_group = int(n_group)
        self.topk_group = int(topk_group)
        self.routed_scaling_factor = float(routed_scaling_factor)
        self.norm_topk_prob = bool(norm_topk_prob)
        # Keep FP32 storage so FSDP2 FP32 master weights published during RL
        # never lose precision; BF16 checkpoint loads are lossless in FP32 and
        # glm5_router_logits Mode 1 (BF16 x FP32) is 0-ULP identical to Mode 0.
        self.weight = nn.Parameter(
            torch.empty((self.num_experts, self.hidden_size), dtype=torch.float32),
            requires_grad=False,
        )
        self.register_buffer(
            "e_score_correction_bias",
            torch.zeros((self.num_experts,), dtype=torch.float32),
            persistent=True,
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name == "weight":
                if not self.weight.is_meta:
                    self.weight.data.copy_(
                        tensor.to(device=self.weight.device, dtype=torch.float32)
                    )
                loaded.add(name)
            elif name == "e_score_correction_bias":
                if not self.e_score_correction_bias.is_meta:
                    self.e_score_correction_bias.copy_(
                        tensor.to(
                            device=self.e_score_correction_bias.device,
                            dtype=torch.float32,
                        )
                    )
                loaded.add(name)
            else:
                raise KeyError(f"Unexpected GLM-5.3 router weight name {name!r}")
        return loaded


class Glm5InvariantExperts(nn.Module):
    """Routed SwiGLU experts supporting BF16 or FP8 W8A8 and dual 2D/3D loading."""

    def __init__(
        self,
        num_experts: int,
        hidden_size: int,
        intermediate_size: int,
        *,
        fp8_w8a8: bool = False,
        fp8_use_ue8m0: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
        ep_rank: int = 0,
        ep_size: int = 1,
        enable_ep: bool = False,
    ) -> None:
        super().__init__()
        self.num_global_experts = int(num_experts)
        self.hidden_size = int(hidden_size)
        self.full_intermediate_size = int(intermediate_size)
        self.enable_ep = bool(enable_ep and ep_size > 1)
        self.tp_rank = int(tp_rank)
        self.tp_size = int(tp_size)
        self.ep_rank = int(ep_rank) if self.enable_ep else 0
        self.ep_size = int(ep_size) if self.enable_ep else 1

        if self.enable_ep:
            if self.num_global_experts % self.ep_size != 0:
                raise ValueError(
                    f"n_routed_experts={self.num_global_experts} not divisible by ep_size={self.ep_size}"
                )
            self.local_experts = self.num_global_experts // self.ep_size
            self.expert_offset = self.ep_rank * self.local_experts
            self.local_intermediate_size = self.full_intermediate_size
            self._shard_intermediate = False
        else:
            if self.full_intermediate_size % self.tp_size != 0:
                raise ValueError(
                    f"moe_intermediate_size={self.full_intermediate_size} not divisible by tp_size={self.tp_size}"
                )
            self.local_experts = self.num_global_experts
            self.expert_offset = 0
            self.local_intermediate_size = self.full_intermediate_size // self.tp_size
            self._shard_intermediate = self.tp_size > 1

        self._fp8_w8a8 = bool(fp8_w8a8)
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._fp8_loaded = False
        self._w13_shape = (
            self.local_experts,
            2 * self.local_intermediate_size,
            self.hidden_size,
        )
        self._w2_shape = (
            self.local_experts,
            self.hidden_size,
            self.local_intermediate_size,
        )

        if self._fp8_w8a8:
            dev = torch.empty((), dtype=torch.bfloat16).device
            self._w13_fp8, self._w13_scale = alloc_fp8_weight_buffers(
                self._w13_shape, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
            self._w2_fp8, self._w2_scale = alloc_fp8_weight_buffers(
                self._w2_shape, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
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

    def _slice_3d_gate_up(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.enable_ep and int(tensor.shape[0]) == self.num_global_experts:
            tensor = tensor[self.expert_offset : self.expert_offset + self.local_experts]
        if self._shard_intermediate and int(tensor.shape[1]) == 2 * self.full_intermediate_size:
            full_i = self.full_intermediate_size
            loc_i = self.local_intermediate_size
            s = self.tp_rank * loc_i
            gate = tensor[:, s : s + loc_i, :]
            up = tensor[:, full_i + s : full_i + s + loc_i, :]
            tensor = torch.cat((gate, up), dim=1).contiguous()
        return tensor

    def _slice_3d_down(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.enable_ep and int(tensor.shape[0]) == self.num_global_experts:
            tensor = tensor[self.expert_offset : self.expert_offset + self.local_experts]
        if self._shard_intermediate and int(tensor.shape[2]) == self.full_intermediate_size:
            loc_i = self.local_intermediate_size
            s = self.tp_rank * loc_i
            tensor = tensor[:, :, s : s + loc_i].contiguous()
        return tensor

    @torch.no_grad()
    def load_fused_3d(self, proj: str, tensor: torch.Tensor) -> None:
        if proj == "gate_up_proj":
            local = self._slice_3d_gate_up(tensor)
            if tuple(local.shape) != self._w13_shape:
                raise ValueError(
                    f"experts.gate_up_proj shape mismatch: expected {self._w13_shape}, "
                    f"got {tuple(local.shape)}"
                )
            if self._fp8_w8a8:
                assert self._w13_fp8 is not None and self._w13_scale is not None
                w_q, w_s = quantize_for_fp8_dst(
                    local, self._w13_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                copy_fp8_slice(self._w13_fp8, self._w13_scale, w_q, w_s)
                self._fp8_loaded = True
            elif not self.gate_up_proj.is_meta:
                self.gate_up_proj.data.copy_(
                    local.to(device=self.gate_up_proj.device, dtype=self.gate_up_proj.dtype)
                )
        elif proj == "down_proj":
            local = self._slice_3d_down(tensor)
            if tuple(local.shape) != self._w2_shape:
                raise ValueError(
                    f"experts.down_proj shape mismatch: expected {self._w2_shape}, "
                    f"got {tuple(local.shape)}"
                )
            if self._fp8_w8a8:
                assert self._w2_fp8 is not None and self._w2_scale is not None
                w_q, w_s = quantize_for_fp8_dst(
                    local, self._w2_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                copy_fp8_slice(self._w2_fp8, self._w2_scale, w_q, w_s)
                self._fp8_loaded = True
            elif not self.down_proj.is_meta:
                self.down_proj.data.copy_(
                    local.to(device=self.down_proj.device, dtype=self.down_proj.dtype)
                )
        else:
            raise KeyError(f"Unexpected fused expert projection {proj!r}")

    @torch.no_grad()
    def load_per_expert_2d(
        self,
        global_expert_idx: int,
        proj: str,
        tensor: torch.Tensor,
    ) -> str | None:
        if global_expert_idx < 0 or global_expert_idx >= self.num_global_experts:
            raise IndexError(
                f"Expert index {global_expert_idx} out of range [0, {self.num_global_experts})"
            )
        if self.enable_ep:
            local_idx = global_expert_idx - self.expert_offset
            if local_idx < 0 or local_idx >= self.local_experts:
                return "experts.down_proj" if proj == "down_proj" else "experts.gate_up_proj"
        else:
            local_idx = global_expert_idx

        loc_i = self.local_intermediate_size
        if proj == "down_proj":
            local = tensor
            if self._shard_intermediate and int(tensor.shape[1]) == self.full_intermediate_size:
                s = self.tp_rank * loc_i
                local = tensor[:, s : s + loc_i].contiguous()
            if self._fp8_w8a8:
                assert self._w2_fp8 is not None and self._w2_scale is not None
                w_q, w_s = quantize_for_fp8_dst(
                    local, self._w2_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                copy_fp8_slice(
                    self._w2_fp8, self._w2_scale, w_q, w_s, expert_idx=local_idx
                )
                self._fp8_loaded = True
            elif not self.down_proj.is_meta:
                self.down_proj.data[local_idx].copy_(
                    local.to(device=self.down_proj.device, dtype=self.down_proj.dtype)
                )
            return "experts.down_proj"

        if proj == "gate_up_proj":
            local = tensor
            if self._shard_intermediate and int(tensor.shape[0]) == 2 * self.full_intermediate_size:
                full_i = self.full_intermediate_size
                s = self.tp_rank * loc_i
                local = torch.cat(
                    (tensor[s : s + loc_i, :], tensor[full_i + s : full_i + s + loc_i, :]),
                    dim=0,
                ).contiguous()
            row_start = 0
        elif proj in ("gate_proj", "up_proj"):
            local = tensor
            if self._shard_intermediate and int(tensor.shape[0]) == self.full_intermediate_size:
                s = self.tp_rank * loc_i
                local = tensor[s : s + loc_i, :].contiguous()
            row_start = 0 if proj == "gate_proj" else loc_i
        else:
            raise KeyError(f"Unexpected per-expert projection {proj!r}")

        if self._fp8_w8a8:
            assert self._w13_fp8 is not None and self._w13_scale is not None
            w_q, w_s = quantize_for_fp8_dst(
                local, self._w13_fp8, use_ue8m0=self._fp8_use_ue8m0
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
        elif not self.gate_up_proj.is_meta:
            n = int(local.shape[0])
            self.gate_up_proj.data[local_idx, row_start : row_start + n, :].copy_(
                local.to(device=self.gate_up_proj.device, dtype=self.gate_up_proj.dtype)
            )
        return "experts.gate_up_proj"

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        if self._fp8_w8a8 and not self._fp8_loaded:
            assert self._w13_fp8 is not None and self._w13_scale is not None
            assert self._w2_fp8 is not None and self._w2_scale is not None
            init_dummy_fp8_buffers(self._w13_fp8, self._w13_scale)
            init_dummy_fp8_buffers(self._w2_fp8, self._w2_scale)


class Glm5InvariantMoE(nn.Module):
    """Complete GLM-5.3 MoE block (FP32 NoAux-TC router + routed experts + shared_experts)."""

    def __init__(
        self,
        config: Any,
        *,
        fp8_w8a8: bool = False,
        fp8_use_ue8m0: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
        ep_rank: int = 0,
        ep_size: int = 1,
        enable_ep: bool = False,
    ) -> None:
        super().__init__()
        self.hidden_size = int(config.hidden_size)
        self.num_experts = int(config.n_routed_experts)
        self.top_k = int(config.num_experts_per_tok)
        self.moe_intermediate_size = int(config.moe_intermediate_size)
        self.n_shared_experts = int(getattr(config, "n_shared_experts", 0) or 0)
        if self.n_shared_experts < 1:
            raise ValueError(
                f"GLM-5.3 MoE requires n_shared_experts >= 1, got {self.n_shared_experts}"
            )
        self.tp_size = int(tp_size)
        self.enable_ep = bool(enable_ep and ep_size > 1)
        self.ep_size = int(ep_size) if self.enable_ep else 1
        self._fp8_w8a8 = bool(fp8_w8a8)
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._moe_runtime_ready = False

        self.gate = Glm5InvariantTopkRouter(
            self.hidden_size,
            self.num_experts,
            top_k=self.top_k,
            n_group=int(getattr(config, "n_group", 1)),
            topk_group=int(getattr(config, "topk_group", 1)),
            routed_scaling_factor=float(getattr(config, "routed_scaling_factor", 1.0)),
            norm_topk_prob=bool(getattr(config, "norm_topk_prob", True)),
        )
        self.experts = Glm5InvariantExperts(
            self.num_experts,
            self.hidden_size,
            self.moe_intermediate_size,
            fp8_w8a8=self._fp8_w8a8,
            fp8_use_ue8m0=self._fp8_use_ue8m0,
            tp_rank=tp_rank,
            tp_size=tp_size,
            ep_rank=ep_rank,
            ep_size=ep_size,
            enable_ep=self.enable_ep,
        )
        self.shared_experts = Glm5InvariantMLP(
            self.hidden_size,
            self.moe_intermediate_size * self.n_shared_experts,
            fp8_w8a8=self._fp8_w8a8,
            fp8_use_ue8m0=self._fp8_use_ue8m0,
            tp_rank=tp_rank,
            tp_size=tp_size,
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name == "gate.weight":
                self.gate.load_weights([("weight", tensor)])
                loaded.add(name)
            elif name == "gate.e_score_correction_bias":
                self.gate.load_weights([("e_score_correction_bias", tensor)])
                loaded.add(name)
            elif name in ("experts.gate_up_proj", "experts.down_proj"):
                self.experts.load_fused_3d(name.split(".", 1)[1], tensor)
                loaded.add(name)
            elif (match := _PER_EXPERT_WEIGHT_RE.match(name)) is not None:
                canonical = self.experts.load_per_expert_2d(
                    int(match.group(1)), match.group(2), tensor
                )
                if canonical is not None:
                    loaded.add(canonical)
            elif name.startswith("shared_experts."):
                sub = name[len("shared_experts.") :]
                for key in self.shared_experts.load_weights([(sub, tensor)]):
                    loaded.add(f"shared_experts.{key}")
            else:
                raise KeyError(f"Unexpected GLM-5.3 MoE weight name {name!r}")
        if loaded:
            self.mark_weights_updated()
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        self.experts.refresh_runtime_buffers()
        self.shared_experts.refresh_runtime_buffers()
        self._moe_runtime_ready = True

    def mark_weights_updated(self) -> None:
        self._moe_runtime_ready = False

    def _reduce_ep_and_shared(
        self,
        routed: torch.Tensor,
        shared: torch.Tensor,
    ) -> torch.Tensor:
        """Reduce EP routed and TP shared branches separately, then sum (0-ULP invariant).

        Matches training (``transformers/glm5/modeling.py``: ``routed + shared``):
        never fuses with pre-addend and fails closed when ``ep_size != tp_size``.
        """
        if self.ep_size != self.tp_size or self.tp_size not in (2, 4, 8):
            raise RuntimeError(
                "GLM-5.3 batch-invariant EP AllReduce requires ep_size == tp_size "
                f"in (2, 4, 8) for canonical 0-ULP tree reduction, got "
                f"ep_size={self.ep_size}, tp_size={self.tp_size} "
                "(refusing non-canonical NCCL AllReduce fallback)."
            )
        routed = tp_all_reduce(routed, self.tp_size)
        shared = tp_all_reduce(shared, self.tp_size)
        return routed + shared

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if not self._moe_runtime_ready:
            if torch.compiler.is_compiling():
                raise RuntimeError(
                    "GLM-5.3 MoE runtime buffers are not ready during torch.compile; "
                    "call process_weights_after_loading() or refresh_runtime_buffers() first."
                )
            self.refresh_runtime_buffers()

        orig_shape = hidden_states.shape
        x_2d = hidden_states.reshape(-1, self.hidden_size)
        if not x_2d.is_contiguous():
            x_2d = x_2d.contiguous()

        if self._fp8_w8a8:
            assert self.experts._w13_fp8 is not None and self.experts._w13_scale is not None
            assert self.experts._w2_fp8 is not None and self.experts._w2_scale is not None
            assert self.shared_experts._gate_up_fp8 is not None
            assert self.shared_experts._gate_up_scale is not None
            assert self.shared_experts.down_proj._fp8_weight is not None
            assert self.shared_experts.down_proj._fp8_scale is not None
            if self.enable_ep:
                routed, shared = glm5_invariant_fp8_complete_moe_parts(
                    x_2d,
                    self.gate.weight,
                    self.gate.e_score_correction_bias,
                    self.experts._w13_fp8,
                    self.experts._w13_scale,
                    self.experts._w2_fp8,
                    self.experts._w2_scale,
                    self.shared_experts._gate_up_fp8,
                    self.shared_experts._gate_up_scale,
                    self.shared_experts.down_proj._fp8_weight,
                    self.shared_experts.down_proj._fp8_scale,
                    top_k=self.gate.top_k,
                    n_group=self.gate.n_group,
                    topk_group=self.gate.topk_group,
                    routed_scaling_factor=self.gate.routed_scaling_factor,
                    norm_topk_prob=self.gate.norm_topk_prob,
                    expert_offset=self.experts.expert_offset,
                    use_ue8m0=self._fp8_use_ue8m0,
                )
                out = self._reduce_ep_and_shared(routed, shared)
            else:
                out = glm5_invariant_fp8_complete_moe(
                    x_2d,
                    self.gate.weight,
                    self.gate.e_score_correction_bias,
                    self.experts._w13_fp8,
                    self.experts._w13_scale,
                    self.experts._w2_fp8,
                    self.experts._w2_scale,
                    self.shared_experts._gate_up_fp8,
                    self.shared_experts._gate_up_scale,
                    self.shared_experts.down_proj._fp8_weight,
                    self.shared_experts.down_proj._fp8_scale,
                    top_k=self.gate.top_k,
                    n_group=self.gate.n_group,
                    topk_group=self.gate.topk_group,
                    routed_scaling_factor=self.gate.routed_scaling_factor,
                    norm_topk_prob=self.gate.norm_topk_prob,
                    expert_offset=self.experts.expert_offset,
                    use_ue8m0=self._fp8_use_ue8m0,
                )
                if self.tp_size > 1:
                    out = tp_all_reduce(out, self.tp_size)
            return out.view(orig_shape)

        assert self.shared_experts.gate_proj is not None
        assert self.shared_experts.up_proj is not None
        if self.enable_ep:
            routed, shared = glm5_invariant_bf16_complete_moe_parts(
                x_2d,
                self.gate.weight,
                self.gate.e_score_correction_bias,
                self.experts.gate_up_proj,
                self.experts.down_proj,
                self.shared_experts.gate_proj.weight,
                self.shared_experts.up_proj.weight,
                self.shared_experts.down_proj.weight,
                top_k=self.gate.top_k,
                n_group=self.gate.n_group,
                topk_group=self.gate.topk_group,
                routed_scaling_factor=self.gate.routed_scaling_factor,
                norm_topk_prob=self.gate.norm_topk_prob,
                expert_offset=self.experts.expert_offset,
            )
            out = self._reduce_ep_and_shared(routed, shared)
        else:
            out = glm5_invariant_bf16_complete_moe(
                x_2d,
                self.gate.weight,
                self.gate.e_score_correction_bias,
                self.experts.gate_up_proj,
                self.experts.down_proj,
                self.shared_experts.gate_proj.weight,
                self.shared_experts.up_proj.weight,
                self.shared_experts.down_proj.weight,
                top_k=self.gate.top_k,
                n_group=self.gate.n_group,
                topk_group=self.gate.topk_group,
                routed_scaling_factor=self.gate.routed_scaling_factor,
                norm_topk_prob=self.gate.norm_topk_prob,
                expert_offset=self.experts.expert_offset,
            )
            if self.tp_size > 1:
                out = tp_all_reduce(out, self.tp_size)
        return out.view(orig_shape)


__all__ = [
    "Glm5InvariantExperts",
    "Glm5InvariantLinear",
    "Glm5InvariantMLP",
    "Glm5InvariantMoE",
    "Glm5InvariantTopkRouter",
    "get_ep_rank_and_size",
    "get_tp_rank_and_size",
    "tp_all_reduce",
]
