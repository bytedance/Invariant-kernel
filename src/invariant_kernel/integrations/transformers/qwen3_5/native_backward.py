# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Q35 native FLA convolution/gated-norm VJPs, invariant forwards retained.

Backward follows the verified FLA native primal, including its BF16 conv
preactivation and FP32 gated-norm intermediates. It does not claim the old
eager reference VJP's rounding. Official Parameter storage is unchanged.
"""
from __future__ import annotations

import torch

from invariant_kernel.kernels.gdn.batch_invariant import pin_fla_conv_autotune_configs
from invariant_kernel.kernels.gdn.fla_backward import get_fla_auxiliary_backward
from invariant_kernel.kernels.gdn.ops import _GdnNativeConvAutograd, gdn_native_conv


def native_conv_vjp(dy, x, weight, bias, cu_seqlens, activation):
    if activation not in (None, "silu", "swish"):
        raise ValueError(f"unsupported convolution activation {activation!r}")
    from invariant_kernel.kernels.gdn.causal_conv1d_sm100 import sm100_causal_conv1d_bwd

    fused = sm100_causal_conv1d_bwd(
        dy, x, weight, bias, cu_seqlens=cu_seqlens, activation=activation,
    )
    if fused is not None:
        return fused
    native = get_fla_auxiliary_backward("conv")
    pin_fla_conv_autotune_configs(native, device=x.device)
    wire_weight = weight.to(x.dtype).contiguous()
    wire_bias = bias.to(x.dtype).contiguous() if bias is not None else None
    dx, dw, db, _, _ = native.causal_conv1d_bwd(
        x=x.contiguous().unsqueeze(0), dy=dy.contiguous().unsqueeze(0), dht=None,
        weight=wire_weight, bias=wire_bias, activation=activation,
        cu_seqlens=cu_seqlens.contiguous(),
    )
    return dx.squeeze(0), dw.to(weight.dtype), db.to(bias.dtype) if bias is not None else None


class _NativeConvBackward(_GdnNativeConvAutograd):
    # Inherit the existing qualified vLLM convolution forward and its exact
    # per-invocation saved tensor contract. Only the derivative route changes.
    @staticmethod
    def backward(ctx, dy):
        x, weight, bias, cu = ctx.saved_tensors
        return (*native_conv_vjp(dy, x, weight, bias, cu, ctx.activation), None, None)


def gdn_native_conv_fla_backward(x, weight, bias, *, cu_seqlens, activation="silu"):
    if torch.is_grad_enabled() and any(t.requires_grad for t in (x, weight, bias) if t is not None):
        return _NativeConvBackward.apply(x, weight, bias, cu_seqlens, activation)
    return gdn_native_conv(x, weight, bias, cu_seqlens=cu_seqlens, activation=activation)


def gated_norm_statistics(native, x, gate, weight, eps, *, activation: str = "swish"):
    # The pinned Triton autotuner key is the six semantic values below followed
    # by x/g/y/weight/rstd dtypes in the upstream launch's argument order. Read
    # that exact cache entry, never the mutable last-used ``best_config``.
    # A cold key, unfamiliar provider or other dtype/width keeps the upstream
    # path, which also performs its normal tuning. Warm calls use its schedule.
    tuner = getattr(getattr(native, "layer_norm_gated_fwd_kernel", None), "fn", None)
    keys = ["D", "NB", "IS_RMS_NORM", "STORE_RESIDUAL_OUT", "HAS_RESIDUAL", "HAS_WEIGHT"]
    if (x.is_cuda and x.dtype == torch.bfloat16 and x.shape[1] == 128
            and getattr(tuner, "keys", None) == keys):
        key = (128, (x.shape[0] + 65535) // 65536, True, False, False, True,
               str(x.dtype), str(gate.dtype), str(x.dtype), str(weight.dtype), str(torch.float32))
        config = tuner.cache.get(key)
        if (config is not None and set(config.kwargs) == {"BT"}
                and config.kwargs["BT"] in (16, 32, 64) and config.num_warps in (4, 8, 16)):
            from invariant_kernel.kernels.gdn.gated_norm_stats import native_gated_rms_rstd

            return None, native_gated_rms_rstd(
                x, eps, block_rows=config.kwargs["BT"], num_warps=config.num_warps)
    _, mean, rstd, _ = native.layer_norm_gated_fwd(
        x=x, g=gate, weight=weight, bias=None, activation=activation, eps=eps, is_rms_norm=True,
    )
    return mean, rstd


def _native_gated_norm_statistics(native, x, gate, weight, eps):
    return gated_norm_statistics(native, x, gate, weight, eps, activation="swish")


def gated_norm_vjp(x, gate, weight, grad_output, eps, needs, *, activation: str = "swish"):
    from invariant_kernel.kernels.gdn.gated_norm_stats import sm100_gdn_gated_rms_norm_backward

    fused = sm100_gdn_gated_rms_norm_backward(
        x, gate, weight, grad_output, eps, activation=activation, needs=needs,
    )
    if fused is not None:
        return fused
    native = get_fla_auxiliary_backward("gated_norm")
    shape = x.shape
    xx = x.reshape(-1, shape[-1]).contiguous()
    gg = gate.reshape_as(xx).contiguous()
    ww = weight.to(x.dtype).contiguous()
    # The upstream reciprocal standard deviation belongs to its own primal.
    # Reuse its selected reduction layout; do not feed invariant-forward state
    # into a backward with different reduction/cast semantics.
    mean, rstd = gated_norm_statistics(native, xx, gg, ww, eps, activation=activation)
    dx, dg, dw, _, _ = native.layer_norm_gated_bwd(
        dy=grad_output.reshape_as(xx).contiguous(), x=xx, g=gg,
        weight=ww, bias=None, activation=activation, eps=eps,
        mean=mean, rstd=rstd, is_rms_norm=True, x_dtype=x.dtype,
    )
    return tuple(g.reshape_as(t).to(t.dtype) if need else None
                 for g, t, need in zip((dx, dg, dw), (x, gate, weight), needs, strict=True))


def native_gated_norm_vjp(x, gate, weight, grad_output, eps, needs):
    return gated_norm_vjp(x, gate, weight, grad_output, eps, needs, activation="swish")
