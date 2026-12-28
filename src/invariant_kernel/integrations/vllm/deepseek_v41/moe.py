# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""DeepSeek-V4.1 batch-invariant 0-ULP MoE, Linear & Checkpoint Quantization Loaders for vLLM.

Implements:
1. **Bit-exact Checkpoint Dequantization Helpers** (SSOT shared across attention,
   MoE, and Engram loaders):
   - :func:`dequantize_fp8_32x32_to_bf16`: exact 0-error ``32x32`` UE8M0 FP8 -> BF16
     for official DeepSeek-V4.1 dense linear projections (``wq_a``, ``wq_b``,
     ``wkv``, ``wo_a``, ``wo_b``, ``indexer.wq_b``, ``engram.wkv``,
     ``shared_experts.{w1,w2,w3}``).
   - :func:`dequantize_mxfp4_1x32_to_bf16`: exact ``1x32`` UE8M0 MXFP4
     (packed ``int8``/``uint8`` ``float4_e2m1fn_x2``) -> BF16 for official
     DeepSeek-V4.1 routed experts (``layers.L.ffn.experts.E.w{1,2,3}``).
2. **Fixed-Address 0-ULP Linear** (:class:`DeepseekV41InvariantLinear`):
   Supports BF16 single-K-chain SM100 linear AND ``1x128/128x128`` UE8M0 FP8
   W8A8 DeepGEMM/Lean CuTe linear with CUDA-Graph-safe fixed GPU addresses across
   initial load, ``sleep(level=2)`` / ``wake_up()``, and VeRL BF16 refits.
3. **``noaux_tc_for_vl`` Router** (:class:`DeepseekV41InvariantRouter`):
   Exact FP32 ``sqrt(softplus(x @ w.T / gate_temp))``, modality-conditioned bias
   (``bias_vl`` on ``input_ids == 129264`` else ``bias``), deterministic top-6
   selection, ``+1e-20`` renormalization, and ``* 1.5`` scaling.
4. **Routed Experts** (:class:`DeepseekV41InvariantRoutedExperts`):
   ``E=384, K=6, H=5120, I=2304, swiglu_limit=10.0``, ``EP == TP`` contiguous
   sharding (``384 // tp_size`` local experts/rank), streaming ``1x32`` MXFP4
   checkpoint loading + VeRL BF16 in-place refit, and canonical ``SymmP2P``
   EP binary-tree combine.
5. **Replicated Shared Expert** (:class:`DeepseekV41InvariantSharedExpert`):
   ``1`` shared expert (``I=2304, H=5120``, both exact multiples of ``128``)
   with ``swiglu_limit=10.0``. Replicated across TP ranks so ``TP=1 == TP=8 == FSDP``
   at exact ``0-ULP`` with zero ``288 -> 384`` block-alignment distortion and
   40 fewer TP AllReduces per step.
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any

import torch
import torch.nn.functional as F
from torch import nn

from vllm.utils.torch_utils import direct_register_custom_op

from invariant_kernel.kernels.common.fp8.mxfp8 import (
    dequantize_fp8_2d_blockwise_to_bf16 as _common_dequantize_fp8_2d_blockwise_to_bf16,
    dequantize_mxfp4_1x32_to_bf16 as _common_dequantize_mxfp4_1x32_to_bf16,
)
from invariant_kernel.kernels.deepseek_v41.spec import DeepseekV41ModelSpec

from ..fp8_weights import (
    alloc_fp8_weight_buffers,
    copy_fp8_slice,
    init_dummy_fp8_buffers,
    move_fp8_buffers,
    quantize_for_fp8_dst,
    register_discardable_weight_attrs,
)
from ..symm_p2p import (
    canonical_bf16_binary_tree_reduce_local,
    model_ep_all_reduce_symm,
)
from .config import DEEPSEEK_V41_SWIGLU_LIMIT
from .vision import IMAGE_SENTINEL_BASE_ID

_FP8_32X32_BLOCK: int = 32
_MXFP4_BLOCK: int = 32
_SM100_LINEAR_RT: tuple[Any, Any, Any] | None = None


def _use_custom_op(tensor: torch.Tensor) -> bool:
    return bool(tensor.is_cuda or tensor.is_meta or torch.compiler.is_compiling())


@torch.no_grad()
def dequantize_fp8_32x32_to_bf16(
    weight_fp8: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    block_size: int = _FP8_32X32_BLOCK,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Exact 0-error ``32x32`` UE8M0 FP8 -> BF16 dequantization for DeepSeek-V4.1 weights."""
    exec_dev = (
        device
        if (device is not None and device.type == "cuda")
        else weight_fp8.device
    )
    return _common_dequantize_fp8_2d_blockwise_to_bf16(
        weight_fp8,
        weight_scale,
        block_size=block_size,
        out_dtype=torch.bfloat16,
        compute_device=exec_dev,
        return_on_compute_device=True,
    )


@torch.no_grad()
def dequantize_mxfp4_1x32_to_bf16(
    weight_packed: torch.Tensor,
    weight_scale: torch.Tensor,
    *,
    block_size: int = _MXFP4_BLOCK,
    device: torch.device | None = None,
) -> torch.Tensor:
    """Exact ``1x32`` UE8M0 MXFP4 (packed ``int8``/``uint8`` E2M1 pairs) -> BF16."""
    exec_dev = (
        device
        if (device is not None and device.type == "cuda")
        else weight_packed.device
    )
    return _common_dequantize_mxfp4_1x32_to_bf16(
        weight_packed,
        weight_scale,
        block_size=block_size,
        out_dtype=torch.bfloat16,
        compute_device=exec_dev,
        return_on_compute_device=True,
    )


def _dequant_deepgemm_fp8_cpu(w_fp8: torch.Tensor, w_scale: torch.Tensor) -> torch.Tensor:
    """Dequantize CPU ``128x128`` FP8 test buffers back to BF16 for CPU-only tests."""
    from invariant_kernel.kernels.common.fp8.quant import FP8_BLOCK_SIZE

    n, k = int(w_fp8.shape[-2]), int(w_fp8.shape[-1])
    s_f32 = w_scale.to(torch.float32)
    s_rep = (
        s_f32.repeat_interleave(FP8_BLOCK_SIZE, dim=-2)[..., :n, :]
        .repeat_interleave(FP8_BLOCK_SIZE, dim=-1)[..., :, :k]
    )
    return (w_fp8.to(torch.float32) * s_rep).to(torch.bfloat16)


def _get_sm100_linear_rt() -> tuple[Any, Any, Any]:
    global _SM100_LINEAR_RT
    if _SM100_LINEAR_RT is None:
        from invariant_kernel.kernels.common.arch import is_sm100
        from invariant_kernel.kernels.common.linear.deep_gemm_loader import (
            make_deep_gemm_loader,
        )
        from invariant_kernel.kernels.common.linear.sm100_core import (
            run_sm100_bf16_padded_n_linear,
        )

        dg_loader = make_deep_gemm_loader(
            required_version=None,
            consumer_label="vLLM DeepSeek-V4.1 SM100 BF16 linear",
            allow_vllm_vendored=True,
            require_bf16_gemm_nt=True,
            track_sys_modules=False,
        )
        _SM100_LINEAR_RT = (is_sm100, run_sm100_bf16_padded_n_linear, dg_loader)
    return _SM100_LINEAR_RT


def bf16_linear_fixed(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """0-ULP single-K-chain BF16 linear (SM100 CuTe/DeepGEMM or exact FP32-acc fallback)."""
    out_shape = (*x.shape[:-1], int(weight.shape[0]))
    if x.numel() == 0:
        return x.new_empty(out_shape, dtype=torch.bfloat16)
    x_2d = x.reshape(-1, int(x.shape[-1]))
    n, k = int(weight.shape[0]), int(weight.shape[1])
    if x_2d.is_cuda and k >= 64 and (k % 64) == 0 and n >= 8:
        is_sm100, run_padded, dg_loader = _get_sm100_linear_rt()
        if is_sm100(x_2d.device):
            x_c = (
                x_2d
                if (x_2d.dtype is torch.bfloat16 and x_2d.is_contiguous())
                else x_2d.to(torch.bfloat16).contiguous()
            )
            w_c = (
                weight
                if (weight.dtype is torch.bfloat16 and weight.is_contiguous())
                else weight.to(device=x_c.device, dtype=torch.bfloat16).contiguous()
            )
            if (x_c.data_ptr() & 15) != 0:
                x_c = x_c.clone(memory_format=torch.contiguous_format)
            if (w_c.data_ptr() & 15) != 0:
                w_c = w_c.clone(memory_format=torch.contiguous_format)
            out_2d = run_padded(
                x_c,
                w_c,
                n_align=64,
                k_align=64,
                load_deep_gemm_fn=dg_loader,
                caller_name="deepseek_v41_bf16_linear",
            )
            return out_2d.view(out_shape)
    return F.linear(
        x_2d.to(torch.bfloat16).to(torch.float32),
        weight.to(device=x_2d.device, dtype=torch.bfloat16).to(torch.float32),
    ).to(torch.bfloat16).view(out_shape)


def bf16_linear_f32out(x: torch.Tensor, weight: torch.Tensor) -> torch.Tensor:
    """0-ULP single-K-chain BF16 x BF16 -> FP32 linear (for LM head & router)."""
    out_shape = (*x.shape[:-1], int(weight.shape[0]))
    if x.numel() == 0:
        return x.new_empty(out_shape, dtype=torch.float32)
    x_2d = x.reshape(-1, int(x.shape[-1]))
    if x_2d.is_cuda:
        try:
            from invariant_kernel.kernels.deepseek_v41.compressor import (
                dsv41_compressor_linear,
            )

            return dsv41_compressor_linear(
                x_2d.to(torch.bfloat16),
                weight.to(device=x_2d.device, dtype=torch.bfloat16),
                out_dtype=torch.float32,
            ).view(out_shape)
        except (ImportError, ModuleNotFoundError):
            pass
    return F.linear(
        x_2d.to(torch.bfloat16).to(torch.float32),
        weight.to(device=x_2d.device, dtype=torch.bfloat16).to(torch.float32),
    ).view(out_shape)


def dsv41_rms_norm_bf16(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Shared 0-ULP BF16 RMSNorm helper (SM100 CuTe on supported widths, exact FP32 fallback)."""
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states)
    if hidden_states.is_cuda:
        from invariant_kernel.kernels.common.rms_norm import (
            SM100_RMS_NORM_WIDTHS,
            sm100_rms_norm_forward,
        )

        if int(hidden_states.shape[-1]) in SM100_RMS_NORM_WIDTHS:
            w = weight if weight.is_contiguous() else weight.contiguous()
            return sm100_rms_norm_forward(
                hidden_states,
                w,
                float(eps),
                zero_centered=False,
                use_rsqrt=True,
                use_gemma_sum=True,
            )
    xf = hidden_states.to(torch.float32)
    rstd = torch.rsqrt((xf * xf).mean(dim=-1, keepdim=True) + float(eps))
    return (xf * rstd * weight.to(torch.float32)).to(torch.bfloat16)


def _fp8_linear_fixed(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    *,
    use_ue8m0: bool,
) -> torch.Tensor:
    out_shape = (*x.shape[:-1], int(w_fp8.shape[0]))
    if x.numel() == 0:
        return x.new_empty(out_shape, dtype=torch.bfloat16)
    x_2d = x.reshape(-1, int(x.shape[-1]))
    if x_2d.is_cuda:
        from invariant_kernel.kernels.common.arch import is_sm100
        from invariant_kernel.kernels.common.fp8.linear import (
            sm100_fp8_linear_eligible,
            sm100_fp8_linear_forward,
        )

        if not (
            is_sm100(x_2d.device)
            and use_ue8m0
            and sm100_fp8_linear_eligible(int(w_fp8.shape[1]), int(w_fp8.shape[0]))
        ):
            raise RuntimeError(
                "DeepSeek-V4.1 CUDA FP8 linear requires SM100, use_ue8m0=True, and "
                f"128/64-aligned shapes; got shape={tuple(w_fp8.shape)}, "
                f"use_ue8m0={use_ue8m0}, device={x_2d.device}"
            )
        x_c = (
            x_2d
            if (x_2d.dtype is torch.bfloat16 and x_2d.is_contiguous())
            else x_2d.to(torch.bfloat16).contiguous()
        )
        return sm100_fp8_linear_forward(
            x_c, w_fp8, w_scale, use_ue8m0=True
        ).view(out_shape)
    w_bf16 = _dequant_deepgemm_fp8_cpu(w_fp8, w_scale)
    return bf16_linear_fixed(x_2d, w_bf16).view(out_shape)


def _apply_clamped_swiglu(
    gate: torch.Tensor,
    up: torch.Tensor,
    swiglu_limit: float,
) -> torch.Tensor:
    g = gate.to(torch.float32)
    u = up.to(torch.float32)
    if swiglu_limit > 0.0:
        g = torch.clamp(g, max=swiglu_limit)
        u = torch.clamp(u, min=-swiglu_limit, max=swiglu_limit)
    return (F.silu(g) * u).to(torch.bfloat16)


# ---------------------------------------------------------------------------
# Fixed-Address 0-ULP Linear (supports 32x32 FP8 ckpt + live BF16 RL refit)
# ---------------------------------------------------------------------------


def _dsv41_bf16_linear_impl(
    x: torch.Tensor,
    weight: torch.Tensor,
    virtual_tree_leaves: int,
) -> torch.Tensor:
    leaves = int(virtual_tree_leaves)
    if leaves > 1:
        out_features = int(weight.shape[1])
        leaf_in = int(weight.shape[2])
        out_shape = (*x.shape[:-1], out_features)
        if x.numel() == 0:
            return x.new_empty(out_shape, dtype=torch.bfloat16)
        x_3d = x.reshape(-1, leaves, leaf_in)
        partials = [
            bf16_linear_fixed(x_3d[:, leaf, :].contiguous(), weight[leaf])
            for leaf in range(leaves)
        ]
        return canonical_bf16_binary_tree_reduce_local(
            torch.stack(partials, dim=0)
        ).view(out_shape)
    return bf16_linear_fixed(x, weight)


def _dsv41_bf16_linear_fake(
    x: torch.Tensor,
    weight: torch.Tensor,
    virtual_tree_leaves: int,
) -> torch.Tensor:
    out_features = weight.shape[1] if int(virtual_tree_leaves) > 1 else weight.shape[0]
    return x.new_empty((*x.shape[:-1], out_features), dtype=torch.bfloat16)


def _dsv41_fp8_linear_impl(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool,
    virtual_tree_leaves: int,
) -> torch.Tensor:
    leaves = int(virtual_tree_leaves)
    if leaves > 1:
        out_features = int(w_fp8.shape[1])
        leaf_in = int(w_fp8.shape[2])
        out_shape = (*x.shape[:-1], out_features)
        if x.numel() == 0:
            return x.new_empty(out_shape, dtype=torch.bfloat16)
        x_3d = x.reshape(-1, leaves, leaf_in)
        partials = [
            _fp8_linear_fixed(
                x_3d[:, leaf, :].contiguous(),
                w_fp8[leaf],
                w_scale[leaf],
                use_ue8m0=bool(use_ue8m0),
            )
            for leaf in range(leaves)
        ]
        return canonical_bf16_binary_tree_reduce_local(
            torch.stack(partials, dim=0)
        ).view(out_shape)
    return _fp8_linear_fixed(x, w_fp8, w_scale, use_ue8m0=bool(use_ue8m0))


def _dsv41_fp8_linear_fake(
    x: torch.Tensor,
    w_fp8: torch.Tensor,
    w_scale: torch.Tensor,
    use_ue8m0: bool,
    virtual_tree_leaves: int,
) -> torch.Tensor:
    del w_scale, use_ue8m0
    out_features = w_fp8.shape[1] if int(virtual_tree_leaves) > 1 else w_fp8.shape[0]
    return x.new_empty((*x.shape[:-1], out_features), dtype=torch.bfloat16)


def _dsv41_rms_norm_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del weight, eps
    return torch.empty_like(hidden_states)


def deepseek_v41_invariant_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    """Inductor-opaque 0-ULP BF16 RMSNorm (shared across attention & decoder layers)."""
    if _use_custom_op(hidden_states):
        return torch.ops.vllm.deepseek_v41_invariant_rms_norm(
            hidden_states, weight, float(eps)
        )
    return dsv41_rms_norm_bf16(hidden_states, weight, float(eps))


class DeepseekV41InvariantLinear(nn.Module):
    """Fixed-address 0-ULP BF16 or ``128x128`` UE8M0 FP8 W8A8 linear projection.

    Supports:
    * Replicated (``tp_mode="replicated"``), ColumnParallel (``tp_mode="col"``),
      or RowParallel (``tp_mode="row"``) sharding.
    * Official checkpoint ``32x32`` UE8M0 FP8 ``(weight, scale)`` streaming pairs
      arriving in any order (dequantized losslessly to BF16, sliced along TP dim,
      and written in-place into fixed BF16 or ``128x128`` UE8M0 FP8 buffers).
    * VeRL live BF16 publication refit updating the exact same fixed GPU addresses.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        fp8_w8a8: bool = False,
        fp8_use_ue8m0: bool = True,
        tp_mode: str = "replicated",
        tp_rank: int = 0,
        tp_size: int = 1,
        virtual_tree_leaves: int = 1,
    ) -> None:
        super().__init__()
        self.global_in_features = int(in_features)
        self.global_out_features = int(out_features)
        self.tp_mode = str(tp_mode)
        self.tp_size = max(1, int(tp_size))
        self.tp_rank = int(tp_rank) if self.tp_size > 1 else 0

        if self.tp_mode == "col":
            if self.global_out_features % self.tp_size != 0:
                raise ValueError(
                    f"ColumnParallel out_features={self.global_out_features} not divisible by tp_size={self.tp_size}"
                )
            self.in_features = self.global_in_features
            self.out_features = self.global_out_features // self.tp_size
        elif self.tp_mode == "row":
            if self.global_in_features % self.tp_size != 0:
                raise ValueError(
                    f"RowParallel in_features={self.global_in_features} not divisible by tp_size={self.tp_size}"
                )
            self.in_features = self.global_in_features // self.tp_size
            self.out_features = self.global_out_features
        elif self.tp_mode == "replicated":
            self.in_features = self.global_in_features
            self.out_features = self.global_out_features
        else:
            raise ValueError(f"Unsupported tp_mode={tp_mode!r}")

        req_leaves = int(virtual_tree_leaves)
        if req_leaves not in (1, 2, 4, 8):
            raise ValueError(f"virtual_tree_leaves must be in (1, 2, 4, 8), got {req_leaves}")
        if self.tp_mode == "row" and req_leaves > 1 and (self.in_features % req_leaves) == 0:
            self.virtual_tree_leaves = req_leaves
        else:
            self.virtual_tree_leaves = 1
        self._leaf_in_features = self.in_features // self.virtual_tree_leaves

        self._logical_shape = (self.out_features, self.in_features)
        self._shape: tuple[int, ...] = (
            (self.virtual_tree_leaves, self.out_features, self._leaf_in_features)
            if self.virtual_tree_leaves > 1
            else (self.out_features, self.in_features)
        )
        # Only enable FP8 W8A8 if local leaf shape satisfies 128-block DeepGEMM alignment.
        self._fp8_w8a8 = bool(
            fp8_w8a8
            and (self._leaf_in_features % 128 == 0)
            and (self.out_features >= 64)
            and (self.out_features % 64 == 0)
        )
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._fp8_loaded = False
        self._pending: dict[str, torch.Tensor] = {}

        if self._fp8_w8a8:
            dev = torch.empty((), dtype=torch.bfloat16).device
            self._w_fp8, self._w_scale = alloc_fp8_weight_buffers(
                self._shape, device=dev, use_ue8m0=self._fp8_use_ue8m0
            )
            register_discardable_weight_attrs(self, ("_w_fp8", "_w_scale"))
            self.weight = None
        else:
            self.weight = nn.Parameter(
                torch.empty(self._shape, dtype=torch.bfloat16),
                requires_grad=False,
            )
            self._w_fp8 = None
            self._w_scale = None

    def _apply(self, fn, recurse: bool = True):
        super()._apply(fn, recurse=recurse)
        if self._fp8_w8a8:
            move_fp8_buffers(
                self,
                (("_w_fp8", "_w_scale", self._shape),),
                fn,
                use_ue8m0=self._fp8_use_ue8m0,
                loaded=self._fp8_loaded,
            )
        return self

    def _slice_tp(self, tensor: torch.Tensor) -> torch.Tensor:
        if self.tp_size <= 1 or self.tp_mode == "replicated":
            return tensor
        if self.tp_mode == "col" and int(tensor.shape[0]) == self.global_out_features:
            s = self.tp_rank * self.out_features
            return tensor[s : s + self.out_features, :]
        if self.tp_mode == "row" and int(tensor.shape[1]) == self.global_in_features:
            s = self.tp_rank * self.in_features
            return tensor[:, s : s + self.in_features]
        return tensor

    @torch.no_grad()
    def _commit_bf16(self, bf16_local: torch.Tensor) -> None:
        if tuple(bf16_local.shape) != self._logical_shape:
            raise ValueError(
                f"DeepseekV41InvariantLinear shape mismatch: expected {self._logical_shape}, "
                f"got {tuple(bf16_local.shape)}"
            )
        if self.virtual_tree_leaves > 1:
            packed = (
                bf16_local.reshape(
                    self.out_features, self.virtual_tree_leaves, self._leaf_in_features
                )
                .permute(1, 0, 2)
                .contiguous()
            )
        else:
            packed = bf16_local
        if self._fp8_w8a8:
            assert self._w_fp8 is not None and self._w_scale is not None
            if self._w_fp8.is_meta:
                return
            w_q, w_s = quantize_for_fp8_dst(
                packed, self._w_fp8, use_ue8m0=self._fp8_use_ue8m0
            )
            copy_fp8_slice(self._w_fp8, self._w_scale, w_q, w_s)
            self._fp8_loaded = True
        else:
            assert self.weight is not None
            if not self.weight.is_meta:
                self.weight.data.copy_(
                    packed.to(device=self.weight.device, dtype=torch.bfloat16)
                )

    @torch.no_grad()
    def _maybe_flush_fp8(self) -> bool:
        if "weight" not in self._pending or "scale" not in self._pending:
            return False
        w_fp8 = self._pending.pop("weight")
        w_scale = self._pending.pop("scale")
        dst = self._w_fp8 if self._fp8_w8a8 else self.weight
        dst_dev = None if (dst is None or dst.is_meta) else dst.device
        bf16_full = dequantize_fp8_32x32_to_bf16(w_fp8, w_scale, device=dst_dev)
        del w_fp8, w_scale
        self._commit_bf16(self._slice_tp(bf16_full))
        return True

    @torch.no_grad()
    def load_tensor(self, leaf: str, tensor: torch.Tensor) -> None:
        """Load ``'weight'`` (BF16/FP32/FP8) or ``'scale'`` (``32x32`` UE8M0)."""
        if leaf == "weight":
            if tensor.dtype is torch.float8_e4m3fn:
                self._pending["weight"] = tensor.contiguous()
                self._maybe_flush_fp8()
            else:
                self._pending.clear()
                self._commit_bf16(self._slice_tp(tensor.to(torch.bfloat16)))
        elif leaf in ("scale", "weight_scale", "weight_scale_inv"):
            self._pending["scale"] = tensor.contiguous()
            self._maybe_flush_fp8()
        else:
            raise KeyError(f"Unexpected linear parameter leaf {leaf!r}")

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        if self._pending:
            missing = sorted(self._pending.keys())
            self._pending.clear()
            raise RuntimeError(f"Incomplete FP8 linear pair remaining: {missing}")
        if self._fp8_w8a8 and not self._fp8_loaded:
            assert self._w_fp8 is not None and self._w_scale is not None
            init_dummy_fp8_buffers(self._w_fp8, self._w_scale)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self._fp8_w8a8:
            assert self._w_fp8 is not None and self._w_scale is not None
            if _use_custom_op(x):
                return torch.ops.vllm.deepseek_v41_invariant_fp8_linear(
                    x,
                    self._w_fp8,
                    self._w_scale,
                    self._fp8_use_ue8m0,
                    self.virtual_tree_leaves,
                )
            return _dsv41_fp8_linear_impl(
                x,
                self._w_fp8,
                self._w_scale,
                self._fp8_use_ue8m0,
                self.virtual_tree_leaves,
            )
        assert self.weight is not None
        if _use_custom_op(x):
            return torch.ops.vllm.deepseek_v41_invariant_bf16_linear(
                x, self.weight, self.virtual_tree_leaves
            )
        return _dsv41_bf16_linear_impl(x, self.weight, self.virtual_tree_leaves)


# ---------------------------------------------------------------------------
# Opaque MoE Custom Ops (Inductor-opaque under VLLM_COMPILE mode=3)
# ---------------------------------------------------------------------------


def _run_dsv41_router(
    x_2d: torch.Tensor,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    router_bias_vl: torch.Tensor,
    input_ids: torch.Tensor | None,
    *,
    top_k: int,
    route_scale: float,
    gate_temp: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Exact DeepSeek-V4.1 ``noaux_tc_for_vl`` FP32 sqrt-softplus router."""
    image_mask: torch.Tensor | None = None
    if input_ids is not None:
        image_mask = input_ids.reshape(-1) == IMAGE_SENTINEL_BASE_ID

    try:
        from invariant_kernel.kernels.deepseek_v41.router_rope import (
            dsv41_topk_router,
        )

        _, topk_weights, topk_ids = dsv41_topk_router(
            x_2d,
            router_weight,
            bias=router_bias,
            bias_vl=router_bias_vl,
            image_mask=image_mask,
            top_k=int(top_k),
            norm_topk_prob=True,
            routed_scaling_factor=float(route_scale),
            gate_temp=float(gate_temp),
        )
        return topk_weights, topk_ids
    except (ImportError, ModuleNotFoundError):
        pass

    logits = bf16_linear_f32out(x_2d, router_weight)
    if float(gate_temp) != 1.0:
        logits = logits / float(gate_temp)
    scores = F.softplus(logits).sqrt()
    eff_bias = router_bias.to(device=scores.device, dtype=torch.float32)
    if image_mask is not None:
        b_vl = router_bias_vl.to(device=scores.device, dtype=torch.float32)
        eff_bias = torch.where(
            image_mask.to(device=scores.device).unsqueeze(-1), b_vl, eff_bias
        )
    # Deterministic lower-expert-ID tie-break matching official topk semantics.
    _, topk_ids = torch.topk(scores + eff_bias, k=int(top_k), dim=-1, largest=True, sorted=True)
    weights = scores.gather(-1, topk_ids)
    if int(top_k) > 1:
        weights = weights / (weights.sum(dim=-1, keepdim=True) + 1e-20)
    weights = weights * float(route_scale)
    return weights.to(torch.float32), topk_ids.to(torch.int32)


def _combine_slot_outputs_canonical(
    slot_outputs: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor,
    *,
    expert_offset: int,
    num_local_experts: int,
    num_total_experts: int,
    ep_size: int,
) -> torch.Tensor:
    """Combine unweighted ``[T, K, H]`` BF16 outputs with post-``w2`` FP32 ``topk_weights`` in 8-leaf EP tree order."""
    t_len, top_k, hidden = (
        int(slot_outputs.shape[0]),
        int(slot_outputs.shape[1]),
        int(slot_outputs.shape[2]),
    )
    if t_len == 0:
        return slot_outputs.new_empty((0, hidden), dtype=torch.bfloat16)

    can_virtual_tree = (
        top_k == 6
        and int(num_total_experts) >= 8
        and (int(num_total_experts) % 8) == 0
        and int(ep_size) in (1, 2, 4)
    )
    local_leaves = (8 // int(ep_size)) if can_virtual_tree else 0

    if slot_outputs.is_cuda and top_k == 6 and local_leaves in (2, 4, 8):
        y_rows = slot_outputs.reshape(t_len * 6, hidden)
        from invariant_kernel.kernels.deepseek_v41.ep_tree import (
            dsv41_combine_k6_ep_tree,
        )

        return dsv41_combine_k6_ep_tree(
            y_rows,
            None,
            topk_ids,
            topk_weights,
            num_experts=int(num_local_experts),
            ep_tree_leaves=local_leaves,
            expert_offset=int(expert_offset),
        )

    ids_i64 = topk_ids.to(torch.int64)
    local_mask = (ids_i64 >= int(expert_offset)) & (
        ids_i64 < int(expert_offset) + int(num_local_experts)
    )
    weighted_f32 = torch.where(
        local_mask.unsqueeze(-1),
        slot_outputs.to(torch.float32)
        * topk_weights.to(device=slot_outputs.device, dtype=torch.float32).unsqueeze(-1),
        torch.zeros((t_len, top_k, hidden), dtype=torch.float32, device=slot_outputs.device),
    )

    def _reduce_slots_fp32_to_bf16(masked_slots: torch.Tensor) -> torch.Tensor:
        if top_k == 6:
            s0 = masked_slots[:, 0, :]
            s1 = masked_slots[:, 1, :]
            s2 = masked_slots[:, 2, :]
            s3 = masked_slots[:, 3, :]
            s4 = masked_slots[:, 4, :]
            s5 = masked_slots[:, 5, :]
            acc = ((s0 + s1) + (s2 + s3)) + (s4 + s5)
        else:
            acc = torch.zeros((t_len, hidden), dtype=torch.float32, device=slot_outputs.device)
            for k_idx in range(top_k):
                acc = acc + masked_slots[:, k_idx, :]
        out_bf16 = torch.where(acc == 0.0, torch.zeros_like(acc), acc).to(torch.bfloat16)
        return out_bf16

    if can_virtual_tree:
        experts_per_leaf = int(num_total_experts) // 8
        leaf_tensors: list[torch.Tensor] = []
        zeros_slots = torch.zeros_like(weighted_f32)
        for leaf in range(local_leaves):
            lo = int(expert_offset) + leaf * experts_per_leaf
            hi = lo + experts_per_leaf
            mask = (ids_i64 >= lo) & (ids_i64 < hi)
            leaf_slots = torch.where(mask.unsqueeze(-1), weighted_f32, zeros_slots)
            leaf_tensors.append(_reduce_slots_fp32_to_bf16(leaf_slots))
        return canonical_bf16_binary_tree_reduce_local(torch.stack(leaf_tensors, dim=0))

    return _reduce_slots_fp32_to_bf16(weighted_f32)


def _routed_experts_bf16_exact(
    x_2d: torch.Tensor,
    w13: torch.Tensor,
    w2: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    swiglu_limit: float,
    expert_offset: int,
    num_total_experts: int = 0,
    ep_size: int = 1,
) -> torch.Tensor:
    """Exact BF16 routed experts with ``swiglu_limit=10.0``, post-``w2`` FP32 weighting & 8-leaf EP tree."""
    t_len, hidden = int(x_2d.shape[0]), int(x_2d.shape[1])
    local_e = int(w13.shape[0])
    inter = int(w2.shape[2])
    top_k = int(topk_ids.shape[1])
    resolved_total_e = int(num_total_experts) if int(num_total_experts) > 0 else local_e * int(ep_size)

    slot_outputs = torch.zeros((t_len, top_k, hidden), dtype=torch.bfloat16, device=x_2d.device)
    local_ids = topk_ids.to(torch.int64) - int(expert_offset)
    capturing = bool(x_2d.is_cuda and torch.cuda.is_current_stream_capturing())
    if capturing:
        # Static-shape CUDA-Graph-safe path (zero dynamic torch.where; 0-ULP identical to eager).
        for local_idx in range(local_e):
            eq_mask = local_ids == local_idx  # [T, K]
            gate_up = bf16_linear_fixed(x_2d, w13[local_idx])
            act = _apply_clamped_swiglu(gate_up[:, :inter], gate_up[:, inter:], float(swiglu_limit))
            out_all = bf16_linear_fixed(act, w2[local_idx])
            slot_outputs = torch.where(
                eq_mask.unsqueeze(-1), out_all.unsqueeze(1), slot_outputs
            )
    else:
        for local_idx in range(local_e):
            tok_idx, slot_idx = torch.where(local_ids == local_idx)
            if tok_idx.numel() == 0:
                continue
            x_sel = x_2d[tok_idx]
            gate_up = bf16_linear_fixed(x_sel, w13[local_idx])
            gate, up = gate_up[:, :inter], gate_up[:, inter:]
            act = _apply_clamped_swiglu(gate, up, float(swiglu_limit))
            out_sel = bf16_linear_fixed(act, w2[local_idx])
            slot_outputs[tok_idx, slot_idx] = out_sel

    return _combine_slot_outputs_canonical(
        slot_outputs,
        topk_ids,
        topk_weights,
        expert_offset=int(expert_offset),
        num_local_experts=local_e,
        num_total_experts=resolved_total_e,
        ep_size=int(ep_size),
    )


def _routed_experts_fp8_exact(
    x_2d: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    use_ue8m0: bool,
    swiglu_limit: float,
    expert_offset: int,
    num_total_experts: int,
    ep_size: int = 1,
) -> torch.Tensor:
    if x_2d.is_cuda:
        from invariant_kernel.kernels.common.arch import is_sm100
        from invariant_kernel.kernels.common.fp8.moe import (
            sm100_fp8_swiglu_moe_forward,
        )

        if not (is_sm100(x_2d.device) and use_ue8m0):
            raise RuntimeError(
                "DeepSeek-V4.1 CUDA FP8 MoE requires SM100 and use_ue8m0=True; "
                f"got device={x_2d.device}, use_ue8m0={use_ue8m0}"
            )

        # Replay canonical 8-leaf EP binary tree locally when ep_size < 8 so
        # EP=1 == EP=2 == EP=4 == EP=8 at exact 0-ULP.
        local_tree_leaves = 0
        if (
            int(topk_ids.shape[1]) == 6
            and int(num_total_experts) >= 8
            and (int(num_total_experts) % 8) == 0
            and int(ep_size) in (1, 2, 4)
        ):
            local_tree_leaves = 8 // int(ep_size)

        return sm100_fp8_swiglu_moe_forward(
            x_2d,
            w13_fp8,
            w13_scale,
            w2_fp8,
            w2_scale,
            topk_weights,
            topk_ids,
            use_ue8m0=True,
            expert_offset=int(expert_offset),
            ep_tree_leaves=local_tree_leaves,
            num_total_experts=int(num_total_experts),
            swiglu_limit=float(swiglu_limit),
        )

    w13_bf16 = _dequant_deepgemm_fp8_cpu(w13_fp8, w13_scale)
    w2_bf16 = _dequant_deepgemm_fp8_cpu(w2_fp8, w2_scale)
    return _routed_experts_bf16_exact(
        x_2d,
        w13_bf16,
        w2_bf16,
        topk_weights,
        topk_ids,
        swiglu_limit=swiglu_limit,
        expert_offset=expert_offset,
        num_total_experts=num_total_experts,
        ep_size=ep_size,
    )


def _dsv41_bf16_moe_impl(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor | None,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    router_bias_vl: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_w13: torch.Tensor | None,
    shared_w2: torch.Tensor | None,
    top_k: int,
    route_scale: float,
    gate_temp: float,
    swiglu_limit: float,
    expert_offset: int,
    num_total_experts: int,
    ep_size: int,
) -> torch.Tensor:
    resolved_total_e = (
        int(num_total_experts)
        if int(num_total_experts) > 0
        else int(gate_up_weight.shape[0]) * int(ep_size)
    )
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states)

    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    topk_weights, topk_ids = _run_dsv41_router(
        x_2d,
        router_weight,
        router_bias,
        router_bias_vl,
        input_ids,
        top_k=int(top_k),
        route_scale=float(route_scale),
        gate_temp=float(gate_temp),
    )
    routed_out = _routed_experts_bf16_exact(
        x_2d,
        gate_up_weight,
        down_weight,
        topk_weights,
        topk_ids,
        swiglu_limit=float(swiglu_limit),
        expert_offset=int(expert_offset),
        num_total_experts=resolved_total_e,
        ep_size=int(ep_size),
    )
    if x_2d.is_cuda and int(ep_size) > 1:
        routed_out = model_ep_all_reduce_symm(
            routed_out, int(ep_size), model_label="DeepSeek-V4.1"
        )

    if shared_w13 is not None and shared_w2 is not None:
        inter = int(shared_w2.shape[1])
        sh_gu = bf16_linear_fixed(x_2d, shared_w13)
        sh_act = _apply_clamped_swiglu(sh_gu[:, :inter], sh_gu[:, inter:], float(swiglu_limit))
        shared_out = bf16_linear_fixed(sh_act, shared_w2)
        routed_out = (routed_out + shared_out).to(torch.bfloat16)

    return routed_out.view(hidden_states.shape)


def _dsv41_bf16_moe_fake(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor | None,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    router_bias_vl: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    shared_w13: torch.Tensor | None,
    shared_w2: torch.Tensor | None,
    top_k: int,
    route_scale: float,
    gate_temp: float,
    swiglu_limit: float,
    expert_offset: int,
    num_total_experts: int,
    ep_size: int,
) -> torch.Tensor:
    del (
        input_ids,
        router_weight,
        router_bias,
        router_bias_vl,
        gate_up_weight,
        down_weight,
        shared_w13,
        shared_w2,
        top_k,
        route_scale,
        gate_temp,
        swiglu_limit,
        expert_offset,
        num_total_experts,
        ep_size,
    )
    return torch.empty_like(hidden_states)


def _dsv41_fp8_moe_impl(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor | None,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    router_bias_vl: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_w13_fp8: torch.Tensor | None,
    shared_w13_scale: torch.Tensor | None,
    shared_w2_fp8: torch.Tensor | None,
    shared_w2_scale: torch.Tensor | None,
    use_ue8m0: bool,
    top_k: int,
    route_scale: float,
    gate_temp: float,
    swiglu_limit: float,
    expert_offset: int,
    num_total_experts: int,
    ep_size: int,
) -> torch.Tensor:
    if hidden_states.numel() == 0:
        return torch.empty_like(hidden_states)

    x_2d = hidden_states.reshape(-1, int(hidden_states.shape[-1]))
    if not x_2d.is_contiguous():
        x_2d = x_2d.contiguous()

    topk_weights, topk_ids = _run_dsv41_router(
        x_2d,
        router_weight,
        router_bias,
        router_bias_vl,
        input_ids,
        top_k=int(top_k),
        route_scale=float(route_scale),
        gate_temp=float(gate_temp),
    )
    routed_out = _routed_experts_fp8_exact(
        x_2d,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        topk_weights,
        topk_ids,
        use_ue8m0=bool(use_ue8m0),
        swiglu_limit=float(swiglu_limit),
        expert_offset=int(expert_offset),
        num_total_experts=int(num_total_experts),
        ep_size=int(ep_size),
    )
    if x_2d.is_cuda and int(ep_size) > 1:
        routed_out = model_ep_all_reduce_symm(
            routed_out, int(ep_size), model_label="DeepSeek-V4.1"
        )

    if (
        shared_w13_fp8 is not None
        and shared_w13_scale is not None
        and shared_w2_fp8 is not None
        and shared_w2_scale is not None
    ):
        sh_gu = _fp8_linear_fixed(x_2d, shared_w13_fp8, shared_w13_scale, use_ue8m0=bool(use_ue8m0))
        if x_2d.is_cuda:
            from invariant_kernel.kernels.common.arch import is_sm100
            from invariant_kernel.kernels.common.fp8.linear import (
                sm100_fp8_linear_eligible,
                sm100_fp8_linear_forward_prequant,
            )
            from invariant_kernel.kernels.common.fp8.shared_expert import (
                fp8_shared_silu_mul_quant_packed_ue8m0,
            )

            if not (
                is_sm100(x_2d.device)
                and use_ue8m0
                and sm100_fp8_linear_eligible(
                    int(shared_w2_fp8.shape[1]), int(shared_w2_fp8.shape[0])
                )
            ):
                raise RuntimeError(
                    "DeepSeek-V4.1 CUDA FP8 shared expert requires SM100, use_ue8m0=True, "
                    f"and 128/64-aligned w2; got shape={tuple(shared_w2_fp8.shape)}, "
                    f"use_ue8m0={use_ue8m0}, device={x_2d.device}"
                )
            sh_q, sh_s = fp8_shared_silu_mul_quant_packed_ue8m0(
                sh_gu, swiglu_limit=float(swiglu_limit)
            )
            shared_out = sm100_fp8_linear_forward_prequant(
                sh_q, sh_s, shared_w2_fp8, shared_w2_scale
            )
        else:
            inter = int(shared_w2_fp8.shape[1])
            sh_act = _apply_clamped_swiglu(sh_gu[:, :inter], sh_gu[:, inter:], float(swiglu_limit))
            shared_out = _fp8_linear_fixed(
                sh_act, shared_w2_fp8, shared_w2_scale, use_ue8m0=bool(use_ue8m0)
            )
        routed_out = (routed_out + shared_out).to(torch.bfloat16)

    return routed_out.view(hidden_states.shape)


def _dsv41_fp8_moe_fake(
    hidden_states: torch.Tensor,
    input_ids: torch.Tensor | None,
    router_weight: torch.Tensor,
    router_bias: torch.Tensor,
    router_bias_vl: torch.Tensor,
    w13_fp8: torch.Tensor,
    w13_scale: torch.Tensor,
    w2_fp8: torch.Tensor,
    w2_scale: torch.Tensor,
    shared_w13_fp8: torch.Tensor | None,
    shared_w13_scale: torch.Tensor | None,
    shared_w2_fp8: torch.Tensor | None,
    shared_w2_scale: torch.Tensor | None,
    use_ue8m0: bool,
    top_k: int,
    route_scale: float,
    gate_temp: float,
    swiglu_limit: float,
    expert_offset: int,
    num_total_experts: int,
    ep_size: int,
) -> torch.Tensor:
    del (
        input_ids,
        router_weight,
        router_bias,
        router_bias_vl,
        w13_fp8,
        w13_scale,
        w2_fp8,
        w2_scale,
        shared_w13_fp8,
        shared_w13_scale,
        shared_w2_fp8,
        shared_w2_scale,
        use_ue8m0,
        top_k,
        route_scale,
        gate_temp,
        swiglu_limit,
        expert_offset,
        num_total_experts,
        ep_size,
    )
    return torch.empty_like(hidden_states)


def _register_moe_custom_ops() -> None:
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_rms_norm"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_rms_norm",
            op_func=dsv41_rms_norm_bf16,
            fake_impl=_dsv41_rms_norm_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_bf16_linear"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_bf16_linear",
            op_func=_dsv41_bf16_linear_impl,
            fake_impl=_dsv41_bf16_linear_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_fp8_linear"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_fp8_linear",
            op_func=_dsv41_fp8_linear_impl,
            fake_impl=_dsv41_fp8_linear_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_bf16_moe"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_bf16_moe",
            op_func=_dsv41_bf16_moe_impl,
            fake_impl=_dsv41_bf16_moe_fake,
        )
    if not hasattr(torch.ops.vllm, "deepseek_v41_invariant_fp8_moe"):
        direct_register_custom_op(
            op_name="deepseek_v41_invariant_fp8_moe",
            op_func=_dsv41_fp8_moe_impl,
            fake_impl=_dsv41_fp8_moe_fake,
        )


_register_moe_custom_ops()


# ---------------------------------------------------------------------------
# DeepSeek-V4.1 Router, Routed Experts, Shared Expert & Complete MoE Modules
# ---------------------------------------------------------------------------


class DeepseekV41InvariantRouter(nn.Module):
    """0-ULP ``noaux_tc_for_vl`` MoE router (BF16 weight, FP32 ``bias`` & ``bias_vl``)."""

    def __init__(
        self,
        hidden_size: int,
        num_experts: int,
        *,
        top_k: int = 6,
        route_scale: float = 1.5,
        gate_temp: float = 1.0,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.num_experts = int(num_experts)
        self.top_k = int(top_k)
        self.route_scale = float(route_scale)
        self.gate_temp = float(gate_temp)

        self.weight = nn.Parameter(
            torch.empty((self.num_experts, self.hidden_size), dtype=torch.bfloat16),
            requires_grad=False,
        )
        self.bias = nn.Parameter(
            torch.zeros((self.num_experts,), dtype=torch.float32),
            requires_grad=False,
        )
        self.bias_vl = nn.Parameter(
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
            elif name in ("bias_vl", "e_score_correction_bias_vl"):
                if not self.bias_vl.is_meta:
                    self.bias_vl.data.copy_(
                        tensor.to(device=self.bias_vl.device, dtype=torch.float32)
                    )
                loaded.add("bias_vl")
            else:
                raise KeyError(f"Unexpected DeepSeek-V4.1 router weight {name!r}")
        return loaded


class DeepseekV41InvariantRoutedExperts(nn.Module):
    """0-ULP DeepSeek-V4.1 routed experts (``E=384, I=2304, swiglu_limit=10.0``).

    Handles:
    1. Official HF checkpoint ``1x32`` UE8M0 MXFP4 per-expert streaming keys
       (``{e}.w1.weight``/``.scale``, ``{e}.w3.weight``/``.scale``,
       ``{e}.w2.weight``/``.scale``) arriving in any order, dropping non-local
       experts immediately and writing in-place into fixed GPU addresses.
    2. Official/VeRL per-expert or stacked 3D BF16 weights (``gate_up_proj``,
       ``down_proj``, ``{e}.{w1,w2,w3,gate_proj,up_proj,down_proj}.weight``),
       re-quantizing in-place into the exact same CUDA-Graph-safe fixed addresses.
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

        self._w13_shape = (self.local_experts, 2 * self.intermediate_size, self.hidden_size)
        self._w2_shape = (self.local_experts, self.hidden_size, self.intermediate_size)
        self._fp8_w8a8 = bool(
            fp8_w8a8
            and (self.hidden_size % 128 == 0)
            and (self.intermediate_size % 128 == 0)
        )
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._fp8_loaded = False
        self._pending_pairs: dict[tuple[int, str], dict[str, torch.Tensor]] = {}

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

    def _apply(self, fn, recurse: bool = True):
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
    def _commit_expert_2d(self, local_idx: int, proj: str, bf16_2d: torch.Tensor) -> str:
        if proj in ("w2", "down_proj"):
            expected = (self.hidden_size, self.intermediate_size)
            if tuple(bf16_2d.shape) != expected:
                raise ValueError(
                    f"Expert {local_idx + self.expert_offset} w2 shape mismatch: "
                    f"expected {expected}, got {tuple(bf16_2d.shape)}"
                )
            if self._fp8_w8a8:
                assert self._w2_fp8 is not None and self._w2_scale is not None
                if self._w2_fp8.is_meta:
                    return "down_proj"
                w_q, w_s = quantize_for_fp8_dst(
                    bf16_2d, self._w2_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                copy_fp8_slice(
                    self._w2_fp8, self._w2_scale, w_q, w_s, expert_idx=local_idx
                )
                self._fp8_loaded = True
            else:
                assert self.down_proj is not None
                if not self.down_proj.is_meta:
                    self.down_proj.data[local_idx].copy_(
                        bf16_2d.to(device=self.down_proj.device, dtype=torch.bfloat16)
                    )
            return "down_proj"

        if proj == "gate_up_proj":
            expected = (2 * self.intermediate_size, self.hidden_size)
            row_start = 0
        elif proj in ("w1", "gate_proj"):
            expected = (self.intermediate_size, self.hidden_size)
            row_start = 0
        elif proj in ("w3", "up_proj"):
            expected = (self.intermediate_size, self.hidden_size)
            row_start = self.intermediate_size
        else:
            raise KeyError(f"Unexpected expert projection {proj!r}")

        if tuple(bf16_2d.shape) != expected:
            raise ValueError(
                f"Expert {local_idx + self.expert_offset} {proj} shape mismatch: "
                f"expected {expected}, got {tuple(bf16_2d.shape)}"
            )
        if self._fp8_w8a8:
            assert self._w13_fp8 is not None and self._w13_scale is not None
            if self._w13_fp8.is_meta:
                return "gate_up_proj"
            w_q, w_s = quantize_for_fp8_dst(
                bf16_2d, self._w13_fp8, use_ue8m0=self._fp8_use_ue8m0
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
                n = int(bf16_2d.shape[0])
                self.gate_up_proj.data[local_idx, row_start : row_start + n, :].copy_(
                    bf16_2d.to(device=self.gate_up_proj.device, dtype=torch.bfloat16)
                )
        return "gate_up_proj"

    @torch.no_grad()
    def _commit_stacked_3d(self, which: str, bf16_3d: torch.Tensor) -> None:
        if which == "w13":
            if tuple(bf16_3d.shape) != self._w13_shape:
                raise ValueError(
                    f"Stacked w13 shape mismatch: expected {self._w13_shape}, got {tuple(bf16_3d.shape)}"
                )
            if self._fp8_w8a8:
                assert self._w13_fp8 is not None and self._w13_scale is not None
                if self._w13_fp8.is_meta:
                    return
                w_q, w_s = quantize_for_fp8_dst(
                    bf16_3d, self._w13_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                copy_fp8_slice(self._w13_fp8, self._w13_scale, w_q, w_s)
                self._fp8_loaded = True
            else:
                assert self.gate_up_proj is not None
                if not self.gate_up_proj.is_meta:
                    self.gate_up_proj.data.copy_(
                        bf16_3d.to(device=self.gate_up_proj.device, dtype=torch.bfloat16)
                    )
        else:
            if tuple(bf16_3d.shape) != self._w2_shape:
                raise ValueError(
                    f"Stacked w2 shape mismatch: expected {self._w2_shape}, got {tuple(bf16_3d.shape)}"
                )
            if self._fp8_w8a8:
                assert self._w2_fp8 is not None and self._w2_scale is not None
                if self._w2_fp8.is_meta:
                    return
                w_q, w_s = quantize_for_fp8_dst(
                    bf16_3d, self._w2_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                copy_fp8_slice(self._w2_fp8, self._w2_scale, w_q, w_s)
                self._fp8_loaded = True
            else:
                assert self.down_proj is not None
                if not self.down_proj.is_meta:
                    self.down_proj.data.copy_(
                        bf16_3d.to(device=self.down_proj.device, dtype=torch.bfloat16)
                    )

    @torch.no_grad()
    def _maybe_flush_expert_pair(self, key: tuple[int, str]) -> str | None:
        pair = self._pending_pairs.get(key)
        if pair is None or "weight" not in pair or "scale" not in pair:
            return None
        self._pending_pairs.pop(key)
        local_idx, proj = key
        w_t = pair["weight"]
        s_t = pair["scale"]
        dst = self._w13_fp8 if self._fp8_w8a8 else self.gate_up_proj
        dst_dev = None if (dst is None or dst.is_meta) else dst.device
        if w_t.dtype in (torch.int8, torch.uint8):
            bf16_2d = dequantize_mxfp4_1x32_to_bf16(w_t, s_t, device=dst_dev)
        elif w_t.dtype is torch.float8_e4m3fn:
            bf16_2d = dequantize_fp8_32x32_to_bf16(w_t, s_t, device=dst_dev)
        else:
            raise ValueError(f"Unsupported quantized expert weight dtype {w_t.dtype}")
        del w_t, s_t
        return self._commit_expert_2d(local_idx, proj, bf16_2d)

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name in ("gate_up_proj", "w13_weight"):
                self._commit_stacked_3d("w13", self._slice_ep(tensor).to(torch.bfloat16))
                loaded.add("gate_up_proj")
                continue
            if name in ("down_proj", "w2_weight"):
                self._commit_stacked_3d("w2", self._slice_ep(tensor).to(torch.bfloat16))
                loaded.add("down_proj")
                continue

            parts = name.split(".")
            if len(parts) in (2, 3) and parts[0].isdigit():
                global_e = int(parts[0])
                proj = parts[1]
                leaf = parts[2] if len(parts) == 3 else "weight"
                if global_e < 0 or global_e >= self.num_global_experts:
                    raise IndexError(
                        f"DeepSeek-V4.1 expert index {global_e} out of [0, {self.num_global_experts})"
                    )
                local_e = global_e - self.expert_offset
                if local_e < 0 or local_e >= self.local_experts:
                    # Non-local expert on this EP rank: skip without storing.
                    loaded.add("down_proj" if proj in ("w2", "down_proj") else "gate_up_proj")
                    continue

                if leaf == "weight":
                    if tensor.dtype in (torch.int8, torch.uint8, torch.float8_e4m3fn):
                        pair = self._pending_pairs.setdefault((local_e, proj), {})
                        pair["weight"] = tensor.contiguous()
                        res = self._maybe_flush_expert_pair((local_e, proj))
                        loaded.add(
                            res or ("down_proj" if proj in ("w2", "down_proj") else "gate_up_proj")
                        )
                    else:
                        self._pending_pairs.pop((local_e, proj), None)
                        loaded.add(self._commit_expert_2d(local_e, proj, tensor.to(torch.bfloat16)))
                elif leaf in ("scale", "weight_scale", "weight_scale_inv"):
                    pair = self._pending_pairs.setdefault((local_e, proj), {})
                    pair["scale"] = tensor.contiguous()
                    res = self._maybe_flush_expert_pair((local_e, proj))
                    loaded.add(
                        res or ("down_proj" if proj in ("w2", "down_proj") else "gate_up_proj")
                    )
                else:
                    raise KeyError(f"Unexpected DeepSeek-V4.1 expert parameter {name!r}")
            else:
                raise KeyError(f"Unexpected DeepSeek-V4.1 experts weight {name!r}")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        if self._pending_pairs:
            sample = sorted(self._pending_pairs.keys())[:4]
            self._pending_pairs.clear()
            raise RuntimeError(
                f"Incomplete DeepSeek-V4.1 quantized expert weight/scale pair(s): {sample}"
            )
        if self._fp8_w8a8 and not self._fp8_loaded:
            assert self._w13_fp8 is not None and self._w13_scale is not None
            assert self._w2_fp8 is not None and self._w2_scale is not None
            init_dummy_fp8_buffers(self._w13_fp8, self._w13_scale)
            init_dummy_fp8_buffers(self._w2_fp8, self._w2_scale)


class DeepseekV41InvariantSharedExpert(nn.Module):
    """Replicated 0-ULP shared expert (``I=2304, H=5120, swiglu_limit=10.0``).

    Replicated across TP ranks because both ``I=2304`` (``18 * 128``) and
    ``H=5120`` (``40 * 128``) are exact multiples of ``128``, preserving exact
    ``0-ULP`` parity across ``TP={1,2,4,8}`` and VeOmni FSDP training while
    eliminating 40 TP AllReduces per step.
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        *,
        fp8_w8a8: bool = True,
        fp8_use_ue8m0: bool = True,
    ) -> None:
        super().__init__()
        self.hidden_size = int(hidden_size)
        self.intermediate_size = int(intermediate_size)
        self._w13_shape = (2 * self.intermediate_size, self.hidden_size)
        self._w2_shape = (self.hidden_size, self.intermediate_size)
        self._fp8_w8a8 = bool(
            fp8_w8a8
            and (self.hidden_size % 128 == 0)
            and (self.intermediate_size % 128 == 0)
        )
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)
        self._fp8_loaded = False
        self._pending: dict[str, dict[str, torch.Tensor]] = {}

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

    def _apply(self, fn, recurse: bool = True):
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

    @torch.no_grad()
    def _commit_proj(self, proj: str, bf16_2d: torch.Tensor) -> str:
        if proj in ("w2", "down_proj"):
            if tuple(bf16_2d.shape) != self._w2_shape:
                raise ValueError(
                    f"Shared expert w2 shape mismatch: expected {self._w2_shape}, got {tuple(bf16_2d.shape)}"
                )
            if self._fp8_w8a8:
                assert self._w2_fp8 is not None and self._w2_scale is not None
                if self._w2_fp8.is_meta:
                    return "down_proj"
                w_q, w_s = quantize_for_fp8_dst(
                    bf16_2d, self._w2_fp8, use_ue8m0=self._fp8_use_ue8m0
                )
                copy_fp8_slice(self._w2_fp8, self._w2_scale, w_q, w_s)
                self._fp8_loaded = True
            else:
                assert self.down_proj is not None
                if not self.down_proj.is_meta:
                    self.down_proj.data.copy_(
                        bf16_2d.to(device=self.down_proj.device, dtype=torch.bfloat16)
                    )
            return "down_proj"

        if proj == "gate_up_proj":
            expected = self._w13_shape
            row_start = 0
        elif proj in ("w1", "gate_proj"):
            expected = (self.intermediate_size, self.hidden_size)
            row_start = 0
        elif proj in ("w3", "up_proj"):
            expected = (self.intermediate_size, self.hidden_size)
            row_start = self.intermediate_size
        else:
            raise KeyError(f"Unexpected shared expert proj {proj!r}")

        if tuple(bf16_2d.shape) != expected:
            raise ValueError(
                f"Shared expert {proj} shape mismatch: expected {expected}, got {tuple(bf16_2d.shape)}"
            )
        if self._fp8_w8a8:
            assert self._w13_fp8 is not None and self._w13_scale is not None
            if self._w13_fp8.is_meta:
                return "gate_up_proj"
            w_q, w_s = quantize_for_fp8_dst(
                bf16_2d, self._w13_fp8, use_ue8m0=self._fp8_use_ue8m0
            )
            copy_fp8_slice(
                self._w13_fp8, self._w13_scale, w_q, w_s, row_start=row_start
            )
            self._fp8_loaded = True
        else:
            assert self.gate_up_proj is not None
            if not self.gate_up_proj.is_meta:
                n = int(bf16_2d.shape[0])
                self.gate_up_proj.data[row_start : row_start + n, :].copy_(
                    bf16_2d.to(device=self.gate_up_proj.device, dtype=torch.bfloat16)
                )
        return "gate_up_proj"

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            parts = name.split(".")
            proj = parts[0]
            leaf = parts[1] if len(parts) > 1 else "weight"
            if proj not in ("w1", "w2", "w3", "gate_proj", "up_proj", "down_proj", "gate_up_proj"):
                raise KeyError(f"Unexpected DeepSeek-V4.1 shared_experts weight {name!r}")
            dst = self._w13_fp8 if self._fp8_w8a8 else self.gate_up_proj
            dst_dev = None if (dst is None or dst.is_meta) else dst.device
            if leaf == "weight":
                if tensor.dtype is torch.float8_e4m3fn:
                    pair = self._pending.setdefault(proj, {})
                    pair["weight"] = tensor.contiguous()
                    if "scale" in pair:
                        bf16_2d = dequantize_fp8_32x32_to_bf16(
                            pair["weight"], pair["scale"], device=dst_dev
                        )
                        self._pending.pop(proj)
                        loaded.add(self._commit_proj(proj, bf16_2d))
                    else:
                        loaded.add("down_proj" if proj in ("w2", "down_proj") else "gate_up_proj")
                else:
                    self._pending.pop(proj, None)
                    loaded.add(self._commit_proj(proj, tensor.to(torch.bfloat16)))
            elif leaf in ("scale", "weight_scale", "weight_scale_inv"):
                pair = self._pending.setdefault(proj, {})
                pair["scale"] = tensor.contiguous()
                if "weight" in pair:
                    bf16_2d = dequantize_fp8_32x32_to_bf16(
                        pair["weight"], pair["scale"], device=dst_dev
                    )
                    self._pending.pop(proj)
                    loaded.add(self._commit_proj(proj, bf16_2d))
                else:
                    loaded.add("down_proj" if proj in ("w2", "down_proj") else "gate_up_proj")
            else:
                raise KeyError(f"Unexpected DeepSeek-V4.1 shared_experts leaf {name!r}")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        if self._pending:
            missing = sorted(self._pending.keys())
            self._pending.clear()
            raise RuntimeError(
                f"Incomplete DeepSeek-V4.1 shared_experts FP8 pair(s): {missing}"
            )
        if self._fp8_w8a8 and not self._fp8_loaded:
            assert self._w13_fp8 is not None and self._w13_scale is not None
            assert self._w2_fp8 is not None and self._w2_scale is not None
            init_dummy_fp8_buffers(self._w13_fp8, self._w13_scale)
            init_dummy_fp8_buffers(self._w2_fp8, self._w2_scale)


class DeepseekV41InvariantMoE(nn.Module):
    """Complete 0-ULP DeepSeek-V4.1 MoE layer (router + routed experts + shared expert)."""

    def __init__(
        self,
        spec: DeepseekV41ModelSpec,
        *,
        fp8_w8a8: bool = True,
        fp8_use_ue8m0: bool = True,
        tp_rank: int = 0,
        tp_size: int = 1,
    ) -> None:
        super().__init__()
        self.hidden_size = int(spec.hidden_size)
        self.num_experts = int(spec.n_routed_experts)
        self.top_k = int(spec.num_experts_per_tok)
        self.intermediate_size = int(spec.moe_intermediate_size)
        self.n_shared_experts = int(spec.n_shared_experts)
        self.route_scale = float(spec.routed_scaling_factor)
        self.gate_temp = float(spec.gate_temp)
        self.swiglu_limit = float(spec.swiglu_limit or DEEPSEEK_V41_SWIGLU_LIMIT)
        self.ep_size = max(1, int(tp_size))
        self.ep_rank = int(tp_rank) if self.ep_size > 1 else 0
        self._fp8_w8a8 = bool(
            fp8_w8a8
            and (self.hidden_size % 128 == 0)
            and (self.intermediate_size % 128 == 0)
        )
        self._fp8_use_ue8m0 = bool(fp8_use_ue8m0)

        self.gate = DeepseekV41InvariantRouter(
            self.hidden_size,
            self.num_experts,
            top_k=self.top_k,
            route_scale=self.route_scale,
            gate_temp=self.gate_temp,
        )
        self.experts = DeepseekV41InvariantRoutedExperts(
            self.num_experts,
            self.hidden_size,
            self.intermediate_size,
            fp8_w8a8=self._fp8_w8a8,
            fp8_use_ue8m0=self._fp8_use_ue8m0,
            ep_rank=self.ep_rank,
            ep_size=self.ep_size,
        )
        self.shared_experts: DeepseekV41InvariantSharedExpert | None = (
            DeepseekV41InvariantSharedExpert(
                self.hidden_size,
                self.intermediate_size * self.n_shared_experts,
                fp8_w8a8=self._fp8_w8a8,
                fp8_use_ue8m0=self._fp8_use_ue8m0,
            )
            if self.n_shared_experts > 0
            else None
        )

    @torch.no_grad()
    def load_weights(self, weights: Iterable[tuple[str, torch.Tensor]]) -> set[str]:
        loaded: set[str] = set()
        for name, tensor in weights:
            if name.startswith("gate."):
                sub = name[len("gate.") :]
                for k in self.gate.load_weights([(sub, tensor)]):
                    loaded.add(f"gate.{k}")
            elif name.startswith("experts."):
                sub = name[len("experts.") :]
                for k in self.experts.load_weights([(sub, tensor)]):
                    loaded.add(f"experts.{k}")
            elif name.startswith("shared_experts."):
                if self.shared_experts is not None:
                    sub = name[len("shared_experts.") :]
                    for k in self.shared_experts.load_weights([(sub, tensor)]):
                        loaded.add(f"shared_experts.{k}")
            else:
                raise KeyError(f"Unexpected DeepSeek-V4.1 MoE weight {name!r}")
        return loaded

    @torch.no_grad()
    def refresh_runtime_buffers(self) -> None:
        self.experts.refresh_runtime_buffers()
        if self.shared_experts is not None:
            self.shared_experts.refresh_runtime_buffers()

    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if self._fp8_w8a8:
            assert (
                self.experts._w13_fp8 is not None
                and self.experts._w13_scale is not None
                and self.experts._w2_fp8 is not None
                and self.experts._w2_scale is not None
            )
            args = (
                hidden_states,
                input_ids,
                self.gate.weight,
                self.gate.bias,
                self.gate.bias_vl,
                self.experts._w13_fp8,
                self.experts._w13_scale,
                self.experts._w2_fp8,
                self.experts._w2_scale,
                None if self.shared_experts is None else self.shared_experts._w13_fp8,
                None if self.shared_experts is None else self.shared_experts._w13_scale,
                None if self.shared_experts is None else self.shared_experts._w2_fp8,
                None if self.shared_experts is None else self.shared_experts._w2_scale,
                self._fp8_use_ue8m0,
                self.top_k,
                self.route_scale,
                self.gate_temp,
                self.swiglu_limit,
                self.experts.expert_offset,
                self.num_experts,
                self.ep_size,
            )
            if _use_custom_op(hidden_states):
                return torch.ops.vllm.deepseek_v41_invariant_fp8_moe(*args)
            return _dsv41_fp8_moe_impl(*args)

        assert self.experts.gate_up_proj is not None and self.experts.down_proj is not None
        args_bf16 = (
            hidden_states,
            input_ids,
            self.gate.weight,
            self.gate.bias,
            self.gate.bias_vl,
            self.experts.gate_up_proj,
            self.experts.down_proj,
            None if self.shared_experts is None else self.shared_experts.gate_up_proj,
            None if self.shared_experts is None else self.shared_experts.down_proj,
            self.top_k,
            self.route_scale,
            self.gate_temp,
            self.swiglu_limit,
            self.experts.expert_offset,
            self.num_experts,
            self.ep_size,
        )
        if _use_custom_op(hidden_states):
            return torch.ops.vllm.deepseek_v41_invariant_bf16_moe(*args_bf16)
        return _dsv41_bf16_moe_impl(*args_bf16)


__all__ = [
    "DeepseekV41InvariantLinear",
    "DeepseekV41InvariantMoE",
    "DeepseekV41InvariantRoutedExperts",
    "DeepseekV41InvariantRouter",
    "DeepseekV41InvariantSharedExpert",
    "bf16_linear_f32out",
    "bf16_linear_fixed",
    "deepseek_v41_invariant_rms_norm",
    "dequantize_fp8_32x32_to_bf16",
    "dequantize_mxfp4_1x32_to_bf16",
    "dsv41_rms_norm_bf16",
]
