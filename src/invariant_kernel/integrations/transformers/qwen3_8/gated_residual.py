# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 Gated Residual arithmetic adapter for HF/FSDP.

Replaces grouped RMSNorm, the three child Linear projections, and on SM100
fuses the intra-GR SiLU/4, 4-stream sigmoid gate-mix, injection-scale glue,
cross-sublayer residual-injection + next-sublayer grouped RMSNorm (Fusion 1),
full-TMA 2-CTA up+gate epilogue on no-grad passes (Fusion 2), merged
down+inject 336-column projection, and CuTe SM100 backward kernels (Fusion 3)
while preserving exact 0-ULP forward and backward parity with rollout and
official Parameters.
"""

from __future__ import annotations

from types import MethodType

import torch

from invariant_kernel.kernels.common.arch import is_sm100
from invariant_kernel.kernels.qwen38.gr.fused_ops import (
    _gr_inject_combine_bwd_kernel,
    _gr_inject_combine_fwd_kernel,
    _qwen38_gr_grouped_rms_norm_bwd_add_5x512,
    gr_grouped_rms_norm_bwd_add_res_sm100,
    gr_inject_combine_bwd_sm100,
    gr_inject_combine_fwd,
    gr_inject_combine_norm_fwd,
)
from invariant_kernel.kernels.qwen38.gr.gated_residual import (
    QWEN38_GR_HC_COUNT,
    QWEN38_GR_HIDDEN_SIZE,
    QWEN38_GR_HYPER_HIDDEN_SIZE,
    QWEN38_GR_LINEAR_PROVIDER,
    QWEN38_GR_RMS_NORM_PROVIDER,
)
from invariant_kernel.kernels.qwen38.spec import (
    ALL_QWEN4_SPECS,
    QWEN38_FLASH_NEXT_SPEC,
    Qwen4ModelSpec,
    resolve_qwen4_spec,
    resolve_qwen4_spec_from_dims,
)


_GR_CLASS = "Qwen4ExpTextGatedResidual"
_GR_GLUE_PROVIDER = "sm100_fused_gr_glue_v1"
_GR_BACKWARD_PROVIDER = "sm100_fused_gr_vjps"
_MERGED_DOWN_INJ_MIN_ROWS = 512
_ALLOWED_GR_HIDDEN_PAIRS: frozenset[tuple[int, int]] = frozenset(
    (s.gr.hc_count, s.gr.hidden_size) for s in ALL_QWEN4_SPECS
)
_ZERO_PAD_12_BY_DEV: dict[tuple[int, int, int], torch.Tensor] = {}


def _as_bf16_contig(tensor: torch.Tensor, device: torch.device) -> torch.Tensor:
    if tensor.device == device and tensor.dtype is torch.bfloat16 and tensor.is_contiguous():
        return tensor
    return tensor.to(device=device, dtype=torch.bfloat16).contiguous()


def _zero_pad_12(
    device: torch.device,
    hyper_hidden_size: int = QWEN38_GR_HYPER_HIDDEN_SIZE,
    pad_rows: int = 12,
) -> torch.Tensor:
    idx = device.index if device.index is not None else torch.cuda.current_device()
    key = (idx, int(pad_rows), int(hyper_hidden_size))
    buf = _ZERO_PAD_12_BY_DEV.get(key)
    if buf is None or buf.device != device:
        buf = torch.zeros(
            (int(pad_rows), int(hyper_hidden_size)),
            device=device,
            dtype=torch.bfloat16,
        )
        _ZERO_PAD_12_BY_DEV[key] = buf
    return buf


class _Qwen38GrInjectCombine(torch.autograd.Function):
    """0-ULP fused GR residual injection ``hyper_input + (block * inj_w).flatten(-2)``."""

    @staticmethod
    def forward(
        ctx,
        hyper_input: torch.Tensor,
        block_output: torch.Tensor,
        injection_weights: torch.Tensor,
    ) -> torch.Tensor:
        b_c = block_output if block_output.stride(-1) == 1 else block_output.contiguous()
        w_c = injection_weights if injection_weights.stride(-1) == 1 else injection_weights.contiguous()
        ctx.save_for_backward(b_c, w_c)
        return gr_inject_combine_fwd(hyper_input, b_c, w_c)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        need_hyper, need_block, need_weights = ctx.needs_input_grad
        b_c, w_c = ctx.saved_tensors
        d_hyper = grad_output if need_hyper else None
        d_block, d_weights = gr_inject_combine_bwd_sm100(
            grad_output,
            b_c,
            w_c,
            need_db=need_block,
            need_dw=need_weights,
        )
        return d_hyper, d_block, d_weights


def qwen38_gr_inject_combine(
    hyper_input: torch.Tensor,
    block_output: torch.Tensor,
    injection_weights: torch.Tensor,
) -> torch.Tensor:
    """0-ULP fused GR residual injection with single-pass backward on SM100 CUDA BF16."""
    hc = int(injection_weights.shape[-1])
    hidden = int(block_output.shape[-1])
    if (
        hyper_input.is_cuda
        and hyper_input.dtype is torch.bfloat16
        and block_output.dtype is torch.bfloat16
        and injection_weights.dtype is torch.bfloat16
        and (hc, hidden) in _ALLOWED_GR_HIDDEN_PAIRS
        and hyper_input.shape[-1] == hc * hidden
        and hyper_input.shape[:-1] == block_output.shape[:-1] == injection_weights.shape[:-1]
        and is_sm100(hyper_input.device)
    ):
        if torch.is_grad_enabled() and (
            hyper_input.requires_grad
            or block_output.requires_grad
            or injection_weights.requires_grad
        ):
            return _Qwen38GrInjectCombine.apply(hyper_input, block_output, injection_weights)
        return gr_inject_combine_fwd(hyper_input, block_output, injection_weights)
    injection = block_output.unsqueeze(-2) * injection_weights.unsqueeze(-1)
    return hyper_input + injection.flatten(-2)


def _gr_forward_kernels_nograd(
    x_contig: torch.Tensor,
    w_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None,
    eps: float,
    *,
    store_rstd: bool,
    precomputed_normed: torch.Tensor | None = None,
    precomputed_rstd: torch.Tensor | None = None,
    need_gate_logits: bool = True,
):
    from invariant_kernel.kernels.qwen38.gr.fused_up_gate import (
        gr_up_gate_forward,
        gr_up_gate_forward_with_logits,
    )
    from invariant_kernel.kernels.qwen38.gr.gated_residual import (
        _GROUP_NORM_BLOCK_SIZE,
        _qwen38_gr_grouped_rms_norm_kernel,
        qwen38_gr_linear_forward,
    )
    from invariant_kernel.kernels.qwen38.gr.glue import (
        inject_scale,
        silu,
        silu_and_inject_scale_from_merged,
    )

    dev = x_contig.device
    hyper = int(x_contig.shape[-1])
    hc = int(w_inject.shape[0]) if w_inject is not None else QWEN38_GR_HC_COUNT
    hidden = hyper // hc
    low_rank = int(w_down.shape[0])
    x_2d = x_contig.view(-1, hyper)
    rows = x_2d.shape[0]
    if rows == 0:
        normed_2d = (
            precomputed_normed
            if precomputed_normed is not None
            else torch.empty_like(x_2d)
        )
        rstd = (
            precomputed_rstd
            if precomputed_rstd is not None
            else (
                torch.empty((0, hc), device=dev, dtype=torch.float32)
                if store_rstd
                else None
            )
        )
        down_logits = torch.empty((0, low_rank), device=dev, dtype=torch.bfloat16)
        lora = down_logits
        gate_logits = (
            torch.empty((0, hyper), device=dev, dtype=torch.bfloat16)
            if need_gate_logits
            else None
        )
        mixed_2d = torch.empty((0, hidden), device=dev, dtype=torch.bfloat16)
        inj_logits = (
            torch.empty((0, hc), device=dev, dtype=torch.bfloat16)
            if w_inject is not None
            else None
        )
        inj_weights = inj_logits
        return normed_2d, rstd, down_logits, lora, gate_logits, mixed_2d, inj_logits, inj_weights

    if precomputed_normed is not None:
        normed_2d = precomputed_normed
        rstd = precomputed_rstd if store_rstd else None
    else:
        w_norm_b = _as_bf16_contig(w_norm.reshape(hyper), dev)
        normed_2d = torch.empty_like(x_2d)
        rstd_buf = (
            torch.empty((rows, hc), device=dev, dtype=torch.float32)
            if store_rstd
            else normed_2d
        )
        norm_block_size = 2048 if hidden <= 2048 else _GROUP_NORM_BLOCK_SIZE
        with torch.cuda.device(dev):
            _qwen38_gr_grouped_rms_norm_kernel[(rows * hc,)](
                x_2d,
                w_norm_b,
                normed_2d,
                rstd_buf,
                x_2d.stride(0),
                normed_2d.stride(0),
                EPS=float(eps),
                DIM=hyper,
                NUM_GROUPS=hc,
                BLOCK_SIZE=norm_block_size,
                STORE_RSTD=store_rstd,
            )
        rstd = rstd_buf if store_rstd else None

    w_down_b = _as_bf16_contig(w_down, dev)
    w_up_b = _as_bf16_contig(w_up, dev)

    if w_inject is not None and rows >= _MERGED_DOWN_INJ_MIN_ROWS:
        w_inj_b = _as_bf16_contig(w_inject, dev)
        merged_width = ((low_rank + hc + 15) // 16) * 16
        pad_rows = merged_width - low_rank - hc
        w_merged = torch.cat((w_down_b, w_inj_b, _zero_pad_12(dev, hyper, pad_rows)), dim=0)
        merged_logits = qwen38_gr_linear_forward(normed_2d, w_merged)
        lora, inj_weights = silu_and_inject_scale_from_merged(merged_logits)
        down_logits = merged_logits[:, :low_rank]
        inj_logits = merged_logits[:, low_rank : low_rank + hc]
    else:
        down_logits = qwen38_gr_linear_forward(normed_2d, w_down_b)
        lora = silu(down_logits)
        if w_inject is not None:
            w_inj_b = _as_bf16_contig(w_inject, dev)
            inj_logits = qwen38_gr_linear_forward(normed_2d, w_inj_b)
            inj_weights = inject_scale(inj_logits)
        else:
            inj_logits = None
            inj_weights = None

    if need_gate_logits:
        mixed_2d, gate_logits = gr_up_gate_forward_with_logits(lora, w_up_b, normed_2d)
    else:
        gate_logits = None
        mixed_2d = gr_up_gate_forward(lora, w_up_b, normed_2d)

    return normed_2d, rstd, down_logits, lora, gate_logits, mixed_2d, inj_logits, inj_weights


def _gr_block_backward_core(
    *,
    x_contig: torch.Tensor,
    normed_2d: torch.Tensor,
    rstd: torch.Tensor,
    down_logits: torch.Tensor,
    lora: torch.Tensor,
    gate_logits: torch.Tensor,
    inj_logits: torch.Tensor | None,
    w_norm: torch.Tensor,
    w_down: torch.Tensor,
    w_up: torch.Tensor,
    w_inject: torch.Tensor | None,
    eps: float,
    has_inject: bool,
    grad_mixed: torch.Tensor | None,
    grad_hyper_res: torch.Tensor | None,
    grad_inj_w: torch.Tensor | None,
    need_x: bool,
    need_wn: bool,
    need_wd: bool,
    need_wu: bool,
    need_wi: bool,
):
    from invariant_kernel.kernels.qwen38.gr.gate_pdl import gr_gate_pdl_backward
    from invariant_kernel.kernels.qwen38.gr.glue import (
        inject_scale_backward,
        silu_backward,
    )

    rows = normed_2d.shape[0]
    if rows == 0:
        return (
            torch.zeros_like(x_contig) if need_x else None,
            torch.zeros_like(w_norm) if need_wn else None,
            torch.zeros_like(w_down) if need_wd else None,
            torch.zeros_like(w_up) if need_wu else None,
            torch.zeros_like(w_inject) if (has_inject and need_wi) else None,
        )

    dev = x_contig.device
    hyper = int(normed_2d.shape[-1])
    low_rank = int(w_down.shape[0])
    hc = int(w_inject.shape[0]) if w_inject is not None else QWEN38_GR_HC_COUNT
    need_dn = need_x or need_wn
    need_dg = need_dn or need_wu or need_wd
    dn = None
    d_w_up = None
    d_w_down = None
    d_w_inject = None

    if grad_mixed is not None and (need_dn or need_dg):
        dn, d_gate_logits = gr_gate_pdl_backward(
            normed_2d,
            gate_logits,
            grad_mixed,
            need_dn=need_dn,
            need_dg=need_dg,
        )
        if d_gate_logits is not None:
            d_gate_2d = d_gate_logits.view(rows, hyper)
            if need_wu:
                d_w_up = torch.mm(d_gate_2d.t(), lora).to(w_up.dtype)
            if need_dn or need_wd:
                w_up_b = _as_bf16_contig(w_up, dev)
                d_lora = torch.mm(d_gate_2d, w_up_b)
                del d_gate_logits, d_gate_2d
                d_down_logits = silu_backward(down_logits, d_lora).view(rows, low_rank)
                del d_lora
                if need_wd:
                    d_w_down = torch.mm(d_down_logits.t(), normed_2d).to(w_down.dtype)
                if need_dn:
                    w_down_b = _as_bf16_contig(w_down, dev)
                    if dn is not None:
                        torch.addmm(dn, d_down_logits, w_down_b, out=dn)
                    else:
                        dn = torch.mm(d_down_logits, w_down_b)
                del d_down_logits
            else:
                del d_gate_logits, d_gate_2d

    fused_d_inj = None
    fused_w_inj = None
    if has_inject and grad_inj_w is not None and (need_dn or need_wi):
        d_inj_logits = inject_scale_backward(inj_logits, grad_inj_w).view(
            rows, hc
        )
        if need_wi:
            d_w_inject = torch.mm(d_inj_logits.t(), normed_2d).to(w_inject.dtype)
        if need_dn:
            w_inj_b = _as_bf16_contig(w_inject, dev)
            if dn is not None:
                fused_d_inj = d_inj_logits
                fused_w_inj = w_inj_b
            else:
                dn = torch.mm(d_inj_logits, w_inj_b)
        del d_inj_logits

    dx = None
    d_w_norm = None
    if dn is not None and (need_x or need_wn):
        dx, d_w_norm = gr_grouped_rms_norm_bwd_add_res_sm100(
            x_contig,
            dn,
            w_norm,
            eps,
            needs_input_grad=need_x,
            needs_weight_grad=need_wn,
            rstd=rstd,
            grad_residual=grad_hyper_res,
            d_inj_logits=fused_d_inj,
            w_inject=fused_w_inj,
        )
        del dn, fused_d_inj, fused_w_inj
    elif need_x and grad_hyper_res is not None:
        dx = grad_hyper_res

    return dx, d_w_norm, d_w_down, d_w_up, d_w_inject


class _Qwen38GatedResidualBlock(torch.autograd.Function):
    """Unified GR block autograd eliminating all 3x `[B, S, 10240]` backward grad adds."""

    @staticmethod
    def forward(
        ctx,
        hyper_input: torch.Tensor,
        w_norm: torch.Tensor,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        w_inject: torch.Tensor | None,
        eps: float,
    ):
        ctx.set_materialize_grads(False)
        x_contig = hyper_input if hyper_input.is_contiguous() else hyper_input.contiguous()
        normed_2d, rstd, down_logits, lora, gate_logits, mixed_2d, inj_logits, inj_weights = (
            _gr_forward_kernels_nograd(
                x_contig,
                w_norm,
                w_down,
                w_up,
                w_inject,
                eps,
                store_rstd=True,
                need_gate_logits=True,
            )
        )
        ctx.save_for_backward(
            x_contig,
            normed_2d,
            rstd,
            down_logits,
            lora,
            gate_logits,
            inj_logits,
            w_norm,
            w_down,
            w_up,
            w_inject,
        )
        ctx.eps = float(eps)
        ctx.has_inject = w_inject is not None
        hc = int(w_inject.shape[0]) if w_inject is not None else QWEN38_GR_HC_COUNT
        hidden = int(hyper_input.shape[-1]) // hc
        mixed_out = mixed_2d.view(*hyper_input.shape[:-1], hidden)
        if w_inject is None:
            return mixed_out
        return (
            mixed_out,
            hyper_input.view_as(hyper_input),
            inj_weights.view(*hyper_input.shape[:-1], hc),
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        (
            x_contig,
            normed_2d,
            rstd,
            down_logits,
            lora,
            gate_logits,
            inj_logits,
            w_norm,
            w_down,
            w_up,
            w_inject,
        ) = ctx.saved_tensors
        need_x, need_wn, need_wd, need_wu, need_wi = ctx.needs_input_grad[:5]

        if ctx.has_inject:
            grad_mixed, grad_hyper_res, grad_inj_w = grad_outputs
        else:
            (grad_mixed,) = grad_outputs
            grad_hyper_res = None
            grad_inj_w = None

        dx, d_w_norm, d_w_down, d_w_up, d_w_inject = _gr_block_backward_core(
            x_contig=x_contig,
            normed_2d=normed_2d,
            rstd=rstd,
            down_logits=down_logits,
            lora=lora,
            gate_logits=gate_logits,
            inj_logits=inj_logits,
            w_norm=w_norm,
            w_down=w_down,
            w_up=w_up,
            w_inject=w_inject,
            eps=ctx.eps,
            has_inject=ctx.has_inject,
            grad_mixed=grad_mixed,
            grad_hyper_res=grad_hyper_res,
            grad_inj_w=grad_inj_w,
            need_x=need_x,
            need_wn=need_wn,
            need_wd=need_wd,
            need_wu=need_wu,
            need_wi=need_wi,
        )
        return dx, d_w_norm, d_w_down, d_w_up, d_w_inject, None


class _Qwen38GrInjectCombineAndBlock(torch.autograd.Function):
    """Cross-sublayer Fusion 1 + Fusion 3 autograd: inject_combine + next GR block.

    Forward eliminates one full ``[M, 10240]`` BF16 HBM read (1.68 GB at M=81,920)
    by computing ``(hyper_out, normed_out, rstd)`` in a single pass. Backward
    PDL-chains SM100 CuTe ``GrRmsBwd4CtaSm100`` directly into
    ``GrInjectCombineBwdSm100`` with 0-ULP gradient parity.
    """

    @staticmethod
    def forward(
        ctx,
        prev_hyper_input: torch.Tensor,
        prev_block_output: torch.Tensor,
        prev_injection_weights: torch.Tensor,
        w_norm: torch.Tensor,
        w_down: torch.Tensor,
        w_up: torch.Tensor,
        w_inject: torch.Tensor | None,
        eps: float,
    ):
        ctx.set_materialize_grads(False)
        b_c = prev_block_output if prev_block_output.stride(-1) == 1 else prev_block_output.contiguous()
        iw_c = (
            prev_injection_weights
            if prev_injection_weights.stride(-1) == 1
            else prev_injection_weights.contiguous()
        )
        hyper_out, normed_2d, rstd = gr_inject_combine_norm_fwd(
            prev_hyper_input,
            b_c,
            iw_c,
            w_norm,
            eps,
            store_rstd=True,
        )
        normed_2d, rstd, down_logits, lora, gate_logits, mixed_2d, inj_logits, inj_weights = (
            _gr_forward_kernels_nograd(
                hyper_out,
                w_norm,
                w_down,
                w_up,
                w_inject,
                eps,
                store_rstd=True,
                precomputed_normed=normed_2d,
                precomputed_rstd=rstd,
                need_gate_logits=True,
            )
        )
        ctx.save_for_backward(
            b_c,
            iw_c,
            hyper_out,
            normed_2d,
            rstd,
            down_logits,
            lora,
            gate_logits,
            inj_logits,
            w_norm,
            w_down,
            w_up,
            w_inject,
        )
        ctx.eps = float(eps)
        ctx.has_inject = w_inject is not None
        hc = int(w_inject.shape[0]) if w_inject is not None else QWEN38_GR_HC_COUNT
        hidden = int(prev_hyper_input.shape[-1]) // hc
        mixed_out = mixed_2d.view(*prev_hyper_input.shape[:-1], hidden)
        if w_inject is None:
            return mixed_out
        return (
            mixed_out,
            hyper_out.view_as(hyper_out),
            inj_weights.view(*prev_hyper_input.shape[:-1], hc),
        )

    @staticmethod
    def backward(ctx, *grad_outputs):
        (
            prev_b_c,
            prev_iw_c,
            hyper_out,
            normed_2d,
            rstd,
            down_logits,
            lora,
            gate_logits,
            inj_logits,
            w_norm,
            w_down,
            w_up,
            w_inject,
        ) = ctx.saved_tensors
        (
            need_prev_hyper,
            need_prev_block,
            need_prev_iw,
            need_wn,
            need_wd,
            need_wu,
            need_wi,
        ) = ctx.needs_input_grad[:7]

        if ctx.has_inject:
            grad_mixed, grad_hyper_res, grad_inj_w = grad_outputs
        else:
            (grad_mixed,) = grad_outputs
            grad_hyper_res = None
            grad_inj_w = None

        need_mid = need_prev_hyper or need_prev_block or need_prev_iw
        d_hyper_out, d_w_norm, d_w_down, d_w_up, d_w_inject = _gr_block_backward_core(
            x_contig=hyper_out,
            normed_2d=normed_2d,
            rstd=rstd,
            down_logits=down_logits,
            lora=lora,
            gate_logits=gate_logits,
            inj_logits=inj_logits,
            w_norm=w_norm,
            w_down=w_down,
            w_up=w_up,
            w_inject=w_inject,
            eps=ctx.eps,
            has_inject=ctx.has_inject,
            grad_mixed=grad_mixed,
            grad_hyper_res=grad_hyper_res,
            grad_inj_w=grad_inj_w,
            need_x=need_mid,
            need_wn=need_wn,
            need_wd=need_wd,
            need_wu=need_wu,
            need_wi=need_wi,
        )
        d_prev_hyper = d_hyper_out if need_prev_hyper else None
        if d_hyper_out is not None and (need_prev_block or need_prev_iw):
            d_prev_block, d_prev_iw = gr_inject_combine_bwd_sm100(
                d_hyper_out,
                prev_b_c,
                prev_iw_c,
                need_db=need_prev_block,
                need_dw=need_prev_iw,
            )
        else:
            d_prev_block = None
            d_prev_iw = None
        return (
            d_prev_hyper,
            d_prev_block,
            d_prev_iw,
            d_w_norm,
            d_w_down,
            d_w_up,
            d_w_inject,
            None,
        )


def _has_module_hooks(module: torch.nn.Module) -> bool:
    return bool(
        getattr(module, "_forward_hooks", None)
        or getattr(module, "_forward_pre_hooks", None)
        or getattr(module, "_backward_hooks", None)
        or getattr(module, "_backward_pre_hooks", None)
    )


def _can_use_fused_gr_block(module: torch.nn.Module, hyper_input: torch.Tensor) -> bool:
    if (
        not hyper_input.is_cuda
        or hyper_input.dtype is not torch.bfloat16
        or not is_sm100(hyper_input.device)
    ):
        return False
    children = [module.hc_norm, module.input_mix_weight_down, module.input_mix_weight_up]
    if module.block_inject_weight is not None:
        children.append(module.block_inject_weight)
    return not any(_has_module_hooks(child) for child in children)


def qwen38_gr_inject_combine_and_block(
    hyper_input: torch.Tensor,
    block_output: torch.Tensor,
    injection_weights: torch.Tensor,
    next_gr_module: torch.nn.Module,
):
    """0-ULP cross-sublayer fused inject-combine + next Gated Residual module on SM100.

    Fuses ``qwen38_gr_inject_combine(hyper_input, block_output, injection_weights)``
    with ``next_gr_module(...)`` in a single pass over the ``[M, 10240]`` residual
    stream, while cleanly falling back when hooks, non-SM100 devices, non-BF16 dtypes,
    or unpatched GR modules are present.
    """
    hc = int(injection_weights.shape[-1])
    hidden = int(block_output.shape[-1])
    if (
        hyper_input.is_cuda
        and hyper_input.dtype is torch.bfloat16
        and block_output.dtype is torch.bfloat16
        and injection_weights.dtype is torch.bfloat16
        and (hc, hidden) in _ALLOWED_GR_HIDDEN_PAIRS
        and hyper_input.shape[-1] == hc * hidden
        and hyper_input.shape[:-1] == block_output.shape[:-1] == injection_weights.shape[:-1]
        and hasattr(next_gr_module, "_qwen38_gr_original_module_forward")
        and not _has_module_hooks(next_gr_module)
        and _can_use_fused_gr_block(next_gr_module, hyper_input)
    ):
        w_norm = next_gr_module.hc_norm.weight
        w_down = next_gr_module.input_mix_weight_down.weight
        w_up = next_gr_module.input_mix_weight_up.weight
        w_inject = (
            next_gr_module.block_inject_weight.weight
            if next_gr_module.block_inject_weight is not None
            else None
        )
        eps = float(next_gr_module.hc_norm.eps)
        needs_grad = torch.is_grad_enabled() and (
            hyper_input.requires_grad
            or block_output.requires_grad
            or injection_weights.requires_grad
            or w_norm.requires_grad
            or w_down.requires_grad
            or w_up.requires_grad
            or (w_inject is not None and w_inject.requires_grad)
        )
        if needs_grad:
            return _Qwen38GrInjectCombineAndBlock.apply(
                hyper_input,
                block_output,
                injection_weights,
                w_norm,
                w_down,
                w_up,
                w_inject,
                eps,
            )
        hyper_out, normed_2d, _ = gr_inject_combine_norm_fwd(
            hyper_input,
            block_output,
            injection_weights,
            w_norm,
            eps,
            store_rstd=False,
        )
        _, _, _, _, _, mixed_2d, _, next_inj_weights = _gr_forward_kernels_nograd(
            hyper_out,
            w_norm,
            w_down,
            w_up,
            w_inject,
            eps,
            store_rstd=False,
            precomputed_normed=normed_2d,
            precomputed_rstd=None,
            need_gate_logits=False,
        )
        mixed_out = mixed_2d.view(*hyper_input.shape[:-1], hidden)
        if w_inject is None:
            return mixed_out
        return (
            mixed_out,
            hyper_out,
            next_inj_weights.view(*hyper_input.shape[:-1], hc),
        )
    combined = qwen38_gr_inject_combine(hyper_input, block_output, injection_weights)
    return next_gr_module(combined)


class _Qwen38GrSiluDiv4(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x: torch.Tensor) -> torch.Tensor:
        from invariant_kernel.kernels.qwen38.gr.glue import silu

        x_contig = x if x.stride(-1) == 1 else x.contiguous()
        ctx.save_for_backward(x_contig)
        out_2d = silu(x_contig.view(-1, int(x.shape[-1])))
        return out_2d.view(x.shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return (None,)
        from invariant_kernel.kernels.qwen38.gr.glue import silu_backward

        (x,) = ctx.saved_tensors
        return (silu_backward(x, grad_output),)


class _Qwen38GrGateMix(torch.autograd.Function):
    @staticmethod
    def forward(ctx, normalized: torch.Tensor, gate_logits: torch.Tensor) -> torch.Tensor:
        from invariant_kernel.kernels.qwen38.gr.gate_pdl import gr_gate_pdl

        n_contig = normalized if normalized.stride(-1) == 1 else normalized.contiguous()
        g_contig = gate_logits if gate_logits.stride(-1) == 1 else gate_logits.contiguous()
        ctx.save_for_backward(n_contig, g_contig)
        hyper = int(normalized.shape[-1])
        hidden = hyper // QWEN38_GR_HC_COUNT
        out_2d = gr_gate_pdl(
            n_contig.view(-1, hyper),
            g_contig.view(-1, hyper),
        )
        return out_2d.view(*normalized.shape[:-1], hidden)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        from invariant_kernel.kernels.qwen38.gr.gate_pdl import gr_gate_pdl_backward

        normalized, gate_logits = ctx.saved_tensors
        return gr_gate_pdl_backward(
            normalized,
            gate_logits,
            grad_output,
            need_dn=ctx.needs_input_grad[0],
            need_dg=ctx.needs_input_grad[1],
        )


class _Qwen38GrInjectScale(torch.autograd.Function):
    @staticmethod
    def forward(ctx, logits: torch.Tensor) -> torch.Tensor:
        from invariant_kernel.kernels.qwen38.gr.glue import inject_scale

        x_contig = logits if logits.stride(-1) == 1 else logits.contiguous()
        ctx.save_for_backward(x_contig)
        return inject_scale(x_contig)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        if not ctx.needs_input_grad[0]:
            return (None,)
        from invariant_kernel.kernels.qwen38.gr.glue import inject_scale_backward

        (x,) = ctx.saved_tensors
        return (inject_scale_backward(x, grad_output),)


def _gr_norm_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    if not hidden_states.is_cuda:
        if self._qwen38_gr_allow_reference_on_cpu:
            return self._qwen38_gr_original_forward(hidden_states)
        raise RuntimeError(
            "Qwen3.8 invariant GR RMSNorm requires B200/SM100 CUDA; "
            "the CPU reference is test-only"
        )
    from invariant_kernel.kernels.qwen38.gr.gated_residual import (
        _Qwen38GroupedRmsNorm,
    )

    weight_on_dev = (
        self.weight
        if self.weight.device == hidden_states.device
        else self.weight.to(device=hidden_states.device)
    )
    return _Qwen38GroupedRmsNorm.apply(
        hidden_states,
        weight_on_dev,
        float(self.eps),
    )


def _gr_projection_forward(
    self: torch.nn.Module,
    hidden_states: torch.Tensor,
) -> torch.Tensor:
    if not hidden_states.is_cuda:
        if self._qwen38_gr_allow_reference_on_cpu:
            return self._qwen38_gr_original_forward(hidden_states)
        raise RuntimeError(
            "Qwen3.8 invariant GR projection requires B200/SM100 CUDA; "
            "the CPU reference is test-only"
        )

    from invariant_kernel.kernels.qwen38.gr.gated_residual import (
        qwen38_gr_linear_forward,
    )

    input_shape = hidden_states.shape
    input_2d = hidden_states.reshape(-1, input_shape[-1]).contiguous()
    wire_weight = _as_bf16_contig(self.weight, hidden_states.device)
    if hidden_states.dtype is not torch.bfloat16:
        raise RuntimeError("Qwen3.8 invariant GR requires BF16 hidden states")
    if input_2d.shape[0] == 0:
        return hidden_states.new_empty((*input_shape[:-1], wire_weight.shape[0]))
    output = qwen38_gr_linear_forward(input_2d, wire_weight)
    return output.view(*input_shape[:-1], output.shape[-1])


def _gr_module_forward(
    self: torch.nn.Module,
    hyper_input: torch.Tensor,
):
    if not is_sm100(hyper_input.device):
        return self._qwen38_gr_original_module_forward(hyper_input)
    hc = int(getattr(self, "hc_count", QWEN38_GR_HC_COUNT))
    hidden = int(getattr(self, "hidden_size", QWEN38_GR_HIDDEN_SIZE))
    expected_hyper = hc * hidden
    if hyper_input.shape[-1] != expected_hyper:
        raise ValueError(
            f"Expected {expected_hyper} hyper-connection features, got {hyper_input.shape[-1]}."
        )
    if _can_use_fused_gr_block(self, hyper_input):
        w_norm = self.hc_norm.weight
        w_down = self.input_mix_weight_down.weight
        w_up = self.input_mix_weight_up.weight
        w_inject = (
            self.block_inject_weight.weight
            if self.block_inject_weight is not None
            else None
        )
        eps = float(self.hc_norm.eps)
        needs_grad = torch.is_grad_enabled() and (
            hyper_input.requires_grad
            or w_norm.requires_grad
            or w_down.requires_grad
            or w_up.requires_grad
            or (w_inject is not None and w_inject.requires_grad)
        )
        if needs_grad:
            return _Qwen38GatedResidualBlock.apply(
                hyper_input, w_norm, w_down, w_up, w_inject, eps
            )
        x_contig = hyper_input if hyper_input.is_contiguous() else hyper_input.contiguous()
        _, _, _, _, _, mixed_2d, _, inj_weights = _gr_forward_kernels_nograd(
            x_contig,
            w_norm,
            w_down,
            w_up,
            w_inject,
            eps,
            store_rstd=False,
            need_gate_logits=False,
        )
        mixed_out = mixed_2d.view(*hyper_input.shape[:-1], hidden)
        if w_inject is None:
            return mixed_out
        return (
            mixed_out,
            hyper_input,
            inj_weights.view(*hyper_input.shape[:-1], hc),
        )
    hyper_input_normed = self.hc_norm(hyper_input)
    lora = _Qwen38GrSiluDiv4.apply(self.input_mix_weight_down(hyper_input_normed))
    mixed_input = _Qwen38GrGateMix.apply(
        hyper_input_normed, self.input_mix_weight_up(lora)
    )
    if self.block_inject_weight is None:
        return mixed_input
    injection_weights = _Qwen38GrInjectScale.apply(
        self.block_inject_weight(hyper_input_normed)
    )
    return mixed_input, hyper_input, injection_weights


def _assert_projection(
    module: torch.nn.Module,
    name: str,
    expected: tuple[int, int],
) -> None:
    weight = getattr(module, "weight", None)
    if not isinstance(weight, torch.Tensor) or tuple(weight.shape) != expected:
        observed = None if weight is None else tuple(weight.shape)
        raise RuntimeError(
            f"Qwen4 GR {name}.weight must have shape {expected}, "
            f"got {observed}"
        )
    if getattr(module, "bias", None) is not None:
        raise RuntimeError(f"Qwen4 GR {name} must be bias-free")


def _assert_qwen38_gr_instance(
    module: torch.nn.Module,
    *,
    spec: Qwen4ModelSpec | None = None,
) -> bool:
    try:
        gr_geom = (
            spec.gr
            if spec is not None
            else resolve_qwen4_spec_from_dims(int(module.hidden_size)).gr
        )
    except ValueError as exc:
        raise RuntimeError(f"unsupported Qwen4 GR geometry: {exc}") from exc
    if int(module.hc_count) != gr_geom.hc_count:
        raise RuntimeError(f"Qwen4 GR requires hc_count={gr_geom.hc_count}")
    if int(module.hidden_size) != gr_geom.hidden_size:
        raise RuntimeError(f"Qwen4 GR requires hidden_size={gr_geom.hidden_size}")
    hyper = gr_geom.hyper_hidden_size
    norm_weight = getattr(getattr(module, "hc_norm", None), "weight", None)
    if not isinstance(norm_weight, torch.Tensor) or tuple(norm_weight.shape) != (hyper,):
        observed = None if norm_weight is None else tuple(norm_weight.shape)
        raise RuntimeError(
            f"Qwen4 GR hc_norm.weight must have shape ({hyper},), "
            f"got {observed}"
        )
    if int(getattr(module.hc_norm, "group_size", -1)) != gr_geom.hidden_size:
        raise RuntimeError(f"Qwen4 GR hc_norm requires group_size={gr_geom.hidden_size}")
    if float(getattr(module.hc_norm, "eps", -1.0)) != 1e-6:
        raise RuntimeError("Qwen4 GR hc_norm requires eps=1e-6")
    _assert_projection(
        module.input_mix_weight_down,
        "input_mix_weight_down",
        (gr_geom.low_rank, hyper),
    )
    _assert_projection(
        module.input_mix_weight_up,
        "input_mix_weight_up",
        (hyper, gr_geom.low_rank),
    )
    injection = module.block_inject_weight
    if injection is not None:
        _assert_projection(
            injection,
            "block_inject_weight",
            (gr_geom.hc_count, hyper),
        )
    return injection is not None


def _resolve_gr_spec(
    model: torch.nn.Module,
    spec: Qwen4ModelSpec | None,
) -> Qwen4ModelSpec:
    if spec is not None:
        return spec
    try:
        return resolve_qwen4_spec(model)
    except ValueError:
        pass
    for module in model.modules():
        if module.__class__.__name__ == _GR_CLASS and hasattr(module, "hidden_size"):
            try:
                return resolve_qwen4_spec_from_dims(int(module.hidden_size))
            except ValueError:
                pass
    return QWEN38_FLASH_NEXT_SPEC


def _install_projection(
    linear: torch.nn.Module,
    *,
    name: str,
    allow_reference_on_cpu: bool,
) -> None:
    if not hasattr(linear, "_qwen38_gr_original_forward"):
        linear._qwen38_gr_original_forward = linear.forward
        linear.forward = MethodType(_gr_projection_forward, linear)
    linear._qwen38_gr_projection_name = name
    linear._qwen38_gr_allow_reference_on_cpu = bool(allow_reference_on_cpu)


def install_qwen38_gated_residual_hf_forward(
    model: torch.nn.Module,
    *,
    strict: bool = True,
    allow_reference_on_cpu: bool = False,
    spec: Qwen4ModelSpec | None = None,
) -> dict[str, int | str]:
    """Install invariant GR GEMMs, grouped RMSNorm, and fused SM100 GR glue."""

    resolved_spec = _resolve_gr_spec(model, spec)
    expected_modules = resolved_spec.expected_gr_norm_count
    expected_combine = resolved_spec.expected_gr_module_count
    expected_projections = expected_combine * 3 + 2

    modules = combine_modules = projections = 0
    for module in model.modules():
        if module.__class__.__name__ != _GR_CLASS:
            continue
        has_injection = _assert_qwen38_gr_instance(module, spec=resolved_spec)
        norm = module.hc_norm
        if not hasattr(norm, "_qwen38_gr_original_forward"):
            norm._qwen38_gr_original_forward = norm.forward
            norm.forward = MethodType(_gr_norm_forward, norm)
        norm._qwen38_gr_allow_reference_on_cpu = bool(
            allow_reference_on_cpu
        )
        targets = [
            ("input_mix_weight_down", module.input_mix_weight_down),
            ("input_mix_weight_up", module.input_mix_weight_up),
        ]
        if has_injection:
            targets.append(("block_inject_weight", module.block_inject_weight))
            combine_modules += 1
        for name, linear in targets:
            _install_projection(
                linear,
                name=name,
                allow_reference_on_cpu=allow_reference_on_cpu,
            )
            projections += 1
        if not hasattr(module, "_qwen38_gr_original_module_forward"):
            module._qwen38_gr_original_module_forward = module.forward
            module.forward = MethodType(_gr_module_forward, module)
        module._qwen38_gr_glue_provider = _GR_GLUE_PROVIDER
        modules += 1

    if strict and (
        modules != expected_modules
        or combine_modules != expected_combine
        or projections != expected_projections
    ):
        raise RuntimeError(
            f"{resolved_spec.display_name} expected {expected_modules} GR modules / "
            f"{expected_combine} combine modules / {expected_projections} projections, "
            f"found {modules} / {combine_modules} / {projections}"
        )
    return {
        "gated_residual_modules": modules,
        "combine_modules": combine_modules,
        "projections": projections,
        "norm_provider": QWEN38_GR_RMS_NORM_PROVIDER,
        "linear_provider": QWEN38_GR_LINEAR_PROVIDER,
        "glue_provider": _GR_GLUE_PROVIDER,
        "backward_provider": _GR_BACKWARD_PROVIDER,
        "admission": "naked_hf_only",
    }


__all__ = [
    "_gr_inject_combine_bwd_kernel",
    "_gr_inject_combine_fwd_kernel",
    "_qwen38_gr_grouped_rms_norm_bwd_add_5x512",
    "install_qwen38_gated_residual_hf_forward",
    "qwen38_gr_inject_combine",
    "qwen38_gr_inject_combine_and_block",
]
