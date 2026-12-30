# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Stateful checkpoint-compatible `torch.nn.Module` wrappers over `invariant_kernel.ops`."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from invariant_kernel.ops.gdn import causal_conv1d
from invariant_kernel.ops.linear import (
    bf16_linear,
    fp8_linear,
    fp8_quantize_weight_128x128,
    tp_row_parallel_linear,
)
from invariant_kernel.ops.logprob import chunked_selected_lm_head
from invariant_kernel.ops.moe import (
    ep_all2all_swiglu_moe,
    fp8_prepare_moe_weights,
    fp8_swiglu_moe,
    swiglu_moe,
)
from invariant_kernel.ops.norm import (
    SM100_RMS_NORM_WIDTHS,
    fused_add_rms_norm,
    rms_norm,
)

if TYPE_CHECKING:
    from torch.distributed import ProcessGroup


def _validate_param_dtype(dtype: torch.dtype | None, cls_name: str) -> torch.dtype | None:
    if dtype not in (None, torch.bfloat16, torch.float32):
        raise ValueError(
            f"{cls_name} requires dtype in (None, torch.bfloat16, torch.float32), got {dtype!r}"
        )
    if dtype is None and torch.get_default_dtype() not in (torch.bfloat16, torch.float32):
        return torch.bfloat16
    return dtype


class InvariantRMSNorm(nn.Module):
    """Checkpoint-compatible SM100 `0-ULP` RMSNorm (+ optional fused residual add).

    Preserves standard ``self.weight`` parameter naming for zero-renaming ``load_state_dict()``.

    Args:
        hidden_size: Feature dimension ``D`` (must be in ``SM100_RMS_NORM_WIDTHS``).
        eps: Numerical stability epsilon (default ``1e-6``).
        zero_centered: Scale by ``(1.0 + weight)`` (initialized to zeros) when ``True``, or
            ``weight`` (initialized to ones) when ``False``.
        elementwise_affine: Allocate learnable ``self.weight [hidden_size]`` when ``True``.
        dtype: Parameter dtype (default ``torch.bfloat16``).
        device: Parameter device.
    """

    def __init__(
        self,
        hidden_size: int,
        eps: float = 1e-6,
        *,
        zero_centered: bool = False,
        elementwise_affine: bool = True,
        dtype: torch.dtype | None = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        eff_dtype = _validate_param_dtype(dtype, "InvariantRMSNorm")
        width = int(hidden_size)
        if width not in SM100_RMS_NORM_WIDTHS:
            raise ValueError(
                f"InvariantRMSNorm hidden_size={width} is unsupported; "
                f"expected one of SM100_RMS_NORM_WIDTHS={SM100_RMS_NORM_WIDTHS}"
            )
        self.hidden_size = width
        self.eps = float(eps)
        self.zero_centered = bool(zero_centered)
        self.elementwise_affine = bool(elementwise_affine)
        if self.elementwise_affine:
            self.weight = nn.Parameter(
                torch.empty((width,), dtype=eff_dtype, device=device)
            )
        else:
            self.register_parameter("weight", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        if self.weight is not None:
            if self.zero_centered:
                nn.init.zeros_(self.weight)
            else:
                nn.init.ones_(self.weight)

    def forward(
        self,
        x: torch.Tensor,
        residual: torch.Tensor | None = None,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        if residual is None:
            return rms_norm(
                x,
                self.weight,
                self.eps,
                zero_centered=self.zero_centered,
            )
        return fused_add_rms_norm(
            x,
            residual,
            self.weight,
            self.eps,
            zero_centered=self.zero_centered,
        )

    def extra_repr(self) -> str:
        return (
            f"{self.hidden_size}, eps={self.eps}, "
            f"zero_centered={self.zero_centered}, elementwise_affine={self.elementwise_affine}"
        )


class InvariantLinear(nn.Module):
    """Drop-in SM100 `0-ULP` batch-invariant BF16 replacement for ``torch.nn.Linear``.

    Keeps identical ``self.weight [out_features, in_features]`` and ``self.bias [out_features]``
    parameter names for 100% ``state_dict()`` compatibility.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        bias: bool = False,
        *,
        dtype: torch.dtype | None = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        eff_dtype = _validate_param_dtype(dtype, "InvariantLinear")
        if int(in_features) <= 0 or int(out_features) <= 0:
            raise ValueError(
                f"InvariantLinear requires positive in_features and out_features, "
                f"got ({in_features}, {out_features})"
            )
        self.in_features = int(in_features)
        self.out_features = int(out_features)
        self.weight = nn.Parameter(
            torch.empty((self.out_features, self.in_features), dtype=eff_dtype, device=device)
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty((self.out_features,), dtype=eff_dtype, device=device)
            )
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return bf16_linear(x, self.weight, self.bias)

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}"
        )


class InvariantTPRowParallelLinear(nn.Module):
    """Topology-invariant BF16 linear within SM90 (TP=1/2) or SM100 (TP=1/2/4/8).

    Stores the local shard ``self.weight [out_features, in_features_local]`` and reduces across
    ``group`` via a fixed ``num_leaves``-leaf BF16 binary tree (NCCL gather on SM90,
    ``SymmetricMemory`` NVLink P2P with NCCL fallback on SM100).
    """

    def __init__(
        self,
        in_features_local: int,
        out_features: int,
        *,
        group: ProcessGroup | None = None,
        num_leaves: int = 8,
        tp_size: int | None = None,
        chunk_rows: int | None = None,
        bias: bool = False,
        dtype: torch.dtype | None = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        eff_dtype = _validate_param_dtype(dtype, "InvariantTPRowParallelLinear")
        if int(in_features_local) <= 0 or int(out_features) <= 0:
            raise ValueError(
                f"InvariantTPRowParallelLinear requires positive dimensions, "
                f"got ({in_features_local}, {out_features})"
            )
        if int(num_leaves) not in (2, 4, 8):
            raise ValueError(f"num_leaves must be in (2, 4, 8), got {num_leaves}")
        self.in_features_local = int(in_features_local)
        self.out_features = int(out_features)
        self.group = group
        self.num_leaves = int(num_leaves)
        self.tp_size = tp_size
        self.chunk_rows = chunk_rows
        self.weight = nn.Parameter(
            torch.empty((self.out_features, self.in_features_local), dtype=eff_dtype, device=device)
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty((self.out_features,), dtype=eff_dtype, device=device)
            )
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features_local)
            nn.init.uniform_(self.bias, -bound, bound)

    def forward(self, x_local: torch.Tensor) -> torch.Tensor:
        out = tp_row_parallel_linear(
            x_local,
            self.weight,
            group=self.group,
            num_leaves=self.num_leaves,
            tp_size=self.tp_size,
            chunk_rows=self.chunk_rows,
        )
        if self.bias is not None:
            bias_bf16 = self.bias if self.bias.dtype is out.dtype else self.bias.to(out.dtype)
            out = out + bias_bf16
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features_local={self.in_features_local}, out_features={self.out_features}, "
            f"num_leaves={self.num_leaves}, bias={self.bias is not None}"
        )


class InvariantFP8Linear(nn.Module):
    """SM100 `0-ULP` FP8 W8A8 linear (`1x128` act + `128x128` weight UE8M0) with BF16 STE autograd.

    Stores unquantized ``self.weight [out_features, in_features]`` for standard optimizer updates
    and ``state_dict()`` compatibility. When ``cache_quantized_weight_in_eval=True``, ``eval()``
    inference lazily caches the ``(w_fp8, w_scale)`` pair (outside ``state_dict()``) keyed on
    ``(weight.data_ptr(), weight._version, weight.device)``, automatically invalidating on
    ``optimizer.step()``, ``with torch.no_grad(): weight.copy_(...)``, ``train()``, ``.to()``, or
    ``load_state_dict()``. Out-of-autograd ``weight.data.copy_(...)`` or raw-pointer collective
    mutations bypass ``Parameter._version`` and must call :meth:`invalidate_fp8_cache`.

    Requires ``in_features % 128 == 0`` and ``out_features >= 64, out_features % 64 == 0``.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        *,
        bias: bool = False,
        cache_quantized_weight_in_eval: bool = True,
        dtype: torch.dtype | None = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        eff_dtype = _validate_param_dtype(dtype, "InvariantFP8Linear")
        k = int(in_features)
        n = int(out_features)
        if k <= 0 or (k % 128) != 0 or n < 64 or (n % 64) != 0:
            raise ValueError(
                f"InvariantFP8Linear requires in_features % 128 == 0 and "
                f"out_features >= 64, out_features % 64 == 0; got ({k}, {n})"
            )
        self.in_features = k
        self.out_features = n
        self.cache_quantized_weight_in_eval = bool(cache_quantized_weight_in_eval)
        self.weight = nn.Parameter(
            torch.empty((self.out_features, self.in_features), dtype=eff_dtype, device=device)
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty((self.out_features,), dtype=eff_dtype, device=device)
            )
        else:
            self.register_parameter("bias", None)
        self._eval_fp8_cache: tuple[int, int, torch.device, tuple[torch.Tensor, torch.Tensor]] | None = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.invalidate_fp8_cache()
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.in_features)
            nn.init.uniform_(self.bias, -bound, bound)

    def invalidate_fp8_cache(self) -> None:
        """Clear any cached eval-mode ``(w_fp8, w_scale)`` weight pair."""
        self._eval_fp8_cache = None

    def train(self, mode: bool = True) -> InvariantFP8Linear:
        if mode:
            self.invalidate_fp8_cache()
        return super().train(mode)

    def _apply(self, fn: Any, recurse: bool = True) -> InvariantFP8Linear:
        self.invalidate_fp8_cache()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self.invalidate_fp8_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        can_use_eval_cache = (
            not self.training
            and self.cache_quantized_weight_in_eval
            and not (torch.is_grad_enabled() and (x.requires_grad or self.weight.requires_grad))
        )
        if can_use_eval_cache:
            key = (self.weight.data_ptr(), int(self.weight._version), self.weight.device)
            if self._eval_fp8_cache is None or self._eval_fp8_cache[:3] != key:
                q_pair = fp8_quantize_weight_128x128(self.weight.detach())
                self._eval_fp8_cache = (*key, q_pair)
            out = fp8_linear(x, self._eval_fp8_cache[3])
        else:
            out = fp8_linear(x, self.weight)
        if self.bias is not None:
            bias_bf16 = self.bias if self.bias.dtype is out.dtype else self.bias.to(out.dtype)
            out = out + bias_bf16
        return out

    def extra_repr(self) -> str:
        return (
            f"in_features={self.in_features}, out_features={self.out_features}, "
            f"bias={self.bias is not None}, "
            f"cache_quantized_weight_in_eval={self.cache_quantized_weight_in_eval}"
        )


class InvariantCausalConv1d(nn.Module):
    """Checkpoint-compatible SM100 `0-ULP` depthwise causal 1D convolution.

    Stores ``self.weight`` with standard depthwise ``nn.Conv1d`` shape ``[channels, 1, kernel_size]``
    (and seamlessly accepts ``[channels, kernel_size]`` in ``load_state_dict()``).
    """

    def __init__(
        self,
        channels: int,
        kernel_size: int = 4,
        bias: bool = False,
        *,
        activation: str | None = "silu",
        dtype: torch.dtype | None = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        eff_dtype = _validate_param_dtype(dtype, "InvariantCausalConv1d")
        if int(channels) <= 0 or int(kernel_size) <= 0:
            raise ValueError(
                f"InvariantCausalConv1d requires positive channels and kernel_size, "
                f"got ({channels}, {kernel_size})"
            )
        if activation not in (None, "silu", "swish"):
            raise ValueError(f"Unsupported activation {activation!r}; expected None, 'silu', or 'swish'")
        self.channels = int(channels)
        self.kernel_size = int(kernel_size)
        self.activation = activation
        self.weight = nn.Parameter(
            torch.empty((self.channels, 1, self.kernel_size), dtype=eff_dtype, device=device)
        )
        if bias:
            self.bias = nn.Parameter(
                torch.empty((self.channels,), dtype=eff_dtype, device=device)
            )
        else:
            self.register_parameter("bias", None)
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.kaiming_uniform_(self.weight, a=math.sqrt(5))
        if self.bias is not None:
            bound = 1.0 / math.sqrt(self.kernel_size)
            nn.init.uniform_(self.bias, -bound, bound)

    def _load_from_state_dict(
        self,
        state_dict: dict[str, Any],
        prefix: str,
        *args: Any,
        **kwargs: Any,
    ) -> None:
        w_key = prefix + "weight"
        w_val = state_dict.get(w_key)
        if isinstance(w_val, torch.Tensor) and w_val.shape == (self.channels, self.kernel_size):
            state_dict[w_key] = w_val.unsqueeze(1)
        super()._load_from_state_dict(state_dict, prefix, *args, **kwargs)

    def forward(
        self,
        x: torch.Tensor,
        *,
        cu_seqlens: torch.Tensor | None = None,
        initial_state: torch.Tensor | None = None,
        return_final_state: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        return causal_conv1d(
            x,
            self.weight,
            self.bias,
            cu_seqlens=cu_seqlens,
            initial_state=initial_state,
            activation=self.activation,
            return_final_state=return_final_state,
        )

    def extra_repr(self) -> str:
        return (
            f"channels={self.channels}, kernel_size={self.kernel_size}, "
            f"bias={self.bias is not None}, activation={self.activation!r}"
        )


class InvariantSwiGLUMoE(nn.Module):
    """SM100 `0-ULP` routed SwiGLU MoE module supporting BF16, FP8 W8A8, and SymmetricMemory EP.

    Owns ``self.w13_weight [num_local_experts, 2 * intermediate_size, hidden_size]`` (`[gate; up]`)
    and ``self.w2_weight [num_local_experts, hidden_size, intermediate_size]`` (`down`).
    When ``fp8_w8a8=True`` and ``cache_quantized_weight_in_eval=True``, ``eval()`` inference
    caches quantized FP8 weights keyed on ``Parameter._version`` (automatically invalidated by
    ``optimizer.step()``, ``with torch.no_grad(): p.copy_(...)``, ``train()``, ``.to()``, and
    ``load_state_dict()``; out-of-autograd ``.data`` or raw-pointer NCCL mutations must call
    :meth:`invalidate_fp8_cache`).
    """

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_local_experts: int,
        *,
        fp8_w8a8: bool = False,
        ep_group: ProcessGroup | None = None,
        expert_offset: int = 0,
        cache_quantized_weight_in_eval: bool = True,
        use_symm_p2p: bool = True,
        dtype: torch.dtype | None = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        cls_name = type(self).__name__
        eff_dtype = _validate_param_dtype(dtype, cls_name)
        h_dim = int(hidden_size)
        i_dim = int(intermediate_size)
        e_loc = int(num_local_experts)
        if h_dim <= 0 or i_dim <= 0 or e_loc <= 0:
            raise ValueError(
                f"{cls_name} requires positive (hidden_size, intermediate_size, num_local_experts), "
                f"got ({h_dim}, {i_dim}, {e_loc})"
            )
        if ep_group is not None and int(expert_offset) != 0:
            raise ValueError(
                f"{cls_name} derives rank-local expert offsets automatically from ep_group and "
                f"requires expert_offset == 0 when ep_group is provided, got expert_offset={expert_offset}"
            )
        if fp8_w8a8 and ((h_dim % 128) != 0 or (i_dim % 128) != 0 or e_loc > 512):
            raise ValueError(
                f"FP8 W8A8 {cls_name} requires hidden_size % 128 == 0, "
                f"intermediate_size % 128 == 0, and num_local_experts <= 512; "
                f"got ({h_dim}, {i_dim}, {e_loc})"
            )
        self.hidden_size = h_dim
        self.intermediate_size = i_dim
        self.num_local_experts = e_loc
        self.fp8_w8a8 = bool(fp8_w8a8)
        self.ep_group = ep_group
        self.expert_offset = int(expert_offset)
        self.cache_quantized_weight_in_eval = bool(cache_quantized_weight_in_eval)
        self.use_symm_p2p = bool(use_symm_p2p)

        self.w13_weight = nn.Parameter(
            torch.empty((e_loc, 2 * i_dim, h_dim), dtype=eff_dtype, device=device)
        )
        self.w2_weight = nn.Parameter(
            torch.empty((e_loc, h_dim, i_dim), dtype=eff_dtype, device=device)
        )
        self._eval_fp8_cache: (
            tuple[
                int,
                int,
                int,
                int,
                torch.device,
                tuple[tuple[torch.Tensor, torch.Tensor], tuple[torch.Tensor, torch.Tensor]],
            ]
            | None
        ) = None
        self.reset_parameters()

    def reset_parameters(self) -> None:
        self.invalidate_fp8_cache()
        nn.init.normal_(self.w13_weight, mean=0.0, std=1.0 / math.sqrt(self.hidden_size))
        nn.init.normal_(self.w2_weight, mean=0.0, std=1.0 / math.sqrt(self.intermediate_size))

    def invalidate_fp8_cache(self) -> None:
        """Clear any cached eval-mode FP8 expert weight tuples."""
        self._eval_fp8_cache = None

    def train(self, mode: bool = True) -> InvariantSwiGLUMoE:
        if mode:
            self.invalidate_fp8_cache()
        return super().train(mode)

    def _apply(self, fn: Any, recurse: bool = True) -> InvariantSwiGLUMoE:
        self.invalidate_fp8_cache()
        return super()._apply(fn, recurse=recurse)

    def _load_from_state_dict(self, *args: Any, **kwargs: Any) -> None:
        self.invalidate_fp8_cache()
        super()._load_from_state_dict(*args, **kwargs)

    def forward(
        self,
        hidden_states: torch.Tensor,
        topk_weights: torch.Tensor,
        topk_ids: torch.Tensor,
    ) -> torch.Tensor:
        if self.ep_group is not None:
            return ep_all2all_swiglu_moe(
                hidden_states,
                self.w13_weight,
                self.w2_weight,
                topk_weights,
                topk_ids,
                ep_group=self.ep_group,
                fp8_w8a8=self.fp8_w8a8,
                use_symm_p2p=self.use_symm_p2p,
            )
        if self.fp8_w8a8:
            can_use_eval_cache = (
                not self.training
                and self.cache_quantized_weight_in_eval
                and not (
                    torch.is_grad_enabled()
                    and (
                        hidden_states.requires_grad
                        or topk_weights.requires_grad
                        or self.w13_weight.requires_grad
                        or self.w2_weight.requires_grad
                    )
                )
            )
            if can_use_eval_cache:
                key = (
                    self.w13_weight.data_ptr(),
                    int(self.w13_weight._version),
                    self.w2_weight.data_ptr(),
                    int(self.w2_weight._version),
                    self.w13_weight.device,
                )
                if self._eval_fp8_cache is None or self._eval_fp8_cache[:5] != key:
                    prepared = fp8_prepare_moe_weights(
                        self.w13_weight.detach(), self.w2_weight.detach()
                    )
                    self._eval_fp8_cache = (*key, prepared)
                w13_pair, w2_pair = self._eval_fp8_cache[5]
                return fp8_swiglu_moe(
                    hidden_states,
                    w13_pair,
                    w2_pair,
                    topk_weights,
                    topk_ids,
                    expert_offset=self.expert_offset,
                )
            return fp8_swiglu_moe(
                hidden_states,
                self.w13_weight,
                self.w2_weight,
                topk_weights,
                topk_ids,
                expert_offset=self.expert_offset,
            )
        return swiglu_moe(
            hidden_states,
            self.w13_weight,
            self.w2_weight,
            topk_weights,
            topk_ids,
            expert_offset=self.expert_offset,
        )

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, intermediate_size={self.intermediate_size}, "
            f"num_local_experts={self.num_local_experts}, fp8_w8a8={self.fp8_w8a8}"
        )


class InvariantFP8SwiGLUMoE(InvariantSwiGLUMoE):
    """Convenience SM100 `0-ULP` FP8 W8A8 routed SwiGLU MoE (`fp8_w8a8=True`)."""

    def __init__(
        self,
        hidden_size: int,
        intermediate_size: int,
        num_local_experts: int,
        *,
        ep_group: ProcessGroup | None = None,
        expert_offset: int = 0,
        cache_quantized_weight_in_eval: bool = True,
        use_symm_p2p: bool = True,
        dtype: torch.dtype | None = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        _validate_param_dtype(dtype, "InvariantFP8SwiGLUMoE")
        super().__init__(
            hidden_size=hidden_size,
            intermediate_size=intermediate_size,
            num_local_experts=num_local_experts,
            fp8_w8a8=True,
            ep_group=ep_group,
            expert_offset=expert_offset,
            cache_quantized_weight_in_eval=cache_quantized_weight_in_eval,
            use_symm_p2p=use_symm_p2p,
            dtype=dtype,
            device=device,
        )


class InvariantChunkedLMHead(nn.Module):
    """Checkpoint-compatible SM100 `0-ULP` bounded-memory chunked LM head.

    Stores ``self.weight [vocab_size, hidden_size]`` matching standard ``lm_head.weight`` keys.
    - When ``labels`` is provided, streams ``chunk_size`` row chunks to compute ``0-ULP`` FP32
      selected log-probabilities without ever materializing full ``[T, V]`` logits. Ignore
      sentinels ``-1`` and ``-100`` emit ``-inf`` in forward (use ``torch.where(labels >= 0,
      logp, 0.0)`` rather than ``logp * mask`` to avoid ``-inf * 0.0 == NaN``) and receive exact
      zero gradients in backward (as do ``vocabulary_mask``-masked target labels). Optional
      ``temperatures`` must be strictly positive (``temperatures > 0``).
    - ``calculate_entropy`` / ``calculate_sum_pi_squared`` also return each row's FP32 entropy
      and ``sum(p^2)`` from the same exp-sum pass, as ``(log_probs[, entropy][, sum_pi_squared])``;
      the selected log-probabilities keep their bits.
    - When ``labels`` is ``None``, returns full ``0-ULP`` BF16 logits via :func:`bf16_linear`.
    """

    def __init__(
        self,
        hidden_size: int,
        vocab_size: int,
        *,
        chunk_size: int = 1024,
        dtype: torch.dtype | None = torch.bfloat16,
        device: torch.device | str | None = None,
    ) -> None:
        super().__init__()
        eff_dtype = _validate_param_dtype(dtype, "InvariantChunkedLMHead")
        if int(hidden_size) <= 0 or int(vocab_size) <= 0 or int(chunk_size) <= 0:
            raise ValueError(
                f"InvariantChunkedLMHead requires positive hidden_size, vocab_size, and chunk_size, "
                f"got ({hidden_size}, {vocab_size}, {chunk_size})"
            )
        self.hidden_size = int(hidden_size)
        self.vocab_size = int(vocab_size)
        self.chunk_size = int(chunk_size)
        self.weight = nn.Parameter(
            torch.empty((self.vocab_size, self.hidden_size), dtype=eff_dtype, device=device)
        )
        self.reset_parameters()

    def reset_parameters(self) -> None:
        nn.init.normal_(self.weight, mean=0.0, std=0.02)

    def forward(
        self,
        hidden_states: torch.Tensor,
        labels: torch.Tensor | None = None,
        *,
        temperatures: torch.Tensor | None = None,
        vocabulary_mask: torch.Tensor | None = None,
        chunk_size: int | None = None,
        calculate_entropy: bool = False,
        calculate_sum_pi_squared: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, ...]:
        if labels is None:
            if temperatures is not None or vocabulary_mask is not None:
                raise ValueError(
                    "temperatures and vocabulary_mask require labels to compute selected log-probabilities"
                )
            if calculate_entropy or calculate_sum_pi_squared:
                raise ValueError(
                    "calculate_entropy and calculate_sum_pi_squared require labels: the metrics "
                    "are computed by the selected log-probability pass"
                )
            return bf16_linear(hidden_states, self.weight)
        eff_chunk = self.chunk_size if chunk_size is None else int(chunk_size)
        return chunked_selected_lm_head(
            hidden_states,
            self.weight,
            labels,
            temperatures=temperatures,
            vocabulary_mask=vocabulary_mask,
            chunk_size=eff_chunk,
            calculate_entropy=calculate_entropy,
            calculate_sum_pi_squared=calculate_sum_pi_squared,
        )

    def extra_repr(self) -> str:
        return (
            f"hidden_size={self.hidden_size}, vocab_size={self.vocab_size}, "
            f"chunk_size={self.chunk_size}"
        )


__all__ = [
    "InvariantCausalConv1d",
    "InvariantChunkedLMHead",
    "InvariantFP8Linear",
    "InvariantFP8SwiGLUMoE",
    "InvariantLinear",
    "InvariantRMSNorm",
    "InvariantSwiGLUMoE",
    "InvariantTPRowParallelLinear",
]
