# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Qwen3.8 Gated Residual invariant projection and 4-stream RMSNorm arithmetic.

Long-K down/injection projections use the fixed S10 CuTe family (explicit PDL
split-10 at small/medium M, 2-CTA CLC virtual split-10 at large M). Short-K up
projection ``(10240, 320)`` dispatches on SM100 through calibrated ``_sm100_linear_core``
(0-ULP bitwise identical to ``BLOCK_K=64`` sequential FP32 MMA accumulation).
Grouped 4-stream zero-centered RMSNorm uses 64-bit pointer offsets up to 256K+
tokens and a fused single-pass SM100 Triton backward with partial weight-grad
reduction (eliminating multi-GiB eager FP32 materializations across 100 sites).
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl
from triton.language.extra.cuda import libdevice

from ...common.arch import is_sm100, is_sm103, sm_count as _arch_sm_count
from ..linear_configs import (
    QWEN38_LINEAR_CONFIG_CANDIDATE,
    qwen38_linear_config,
)
from ..spec import ALL_QWEN4_SPECS, QWEN38_FLASH_NEXT_SPEC, QWEN4_35B_A3B_SPEC


QWEN38_GR_HC_COUNT = QWEN38_FLASH_NEXT_SPEC.gr.hc_count
QWEN38_GR_HIDDEN_SIZE = QWEN38_FLASH_NEXT_SPEC.gr.hidden_size
QWEN38_GR_HYPER_HIDDEN_SIZE = QWEN38_FLASH_NEXT_SPEC.gr.hyper_hidden_size
QWEN38_GR_LOW_RANK = QWEN38_FLASH_NEXT_SPEC.gr.low_rank
QWEN38_GR_LINEAR_PROVIDER = (
    "qwen38_gr_cute_s10_virtual_v1_up_"
    + QWEN38_LINEAR_CONFIG_CANDIDATE
)
QWEN38_GR_RMS_NORM_PROVIDER = (
    "vllm_e126687_grouped_gemma_rmsnorm_hc4"
)

QWEN38_GR_LINEAR_SHAPES = dict(QWEN38_FLASH_NEXT_SPEC.gr.linear_shapes)
QWEN4_35B_GR_LINEAR_SHAPES = dict(QWEN4_35B_A3B_SPEC.gr.linear_shapes)
QWEN4_FAMILY_GR_LINEAR_SHAPES = {
    **QWEN38_GR_LINEAR_SHAPES,
    **QWEN4_35B_GR_LINEAR_SHAPES,
}
_SUPPORTED_GR_HIDDEN_SIZES: frozenset[int] = frozenset(
    s.gr.hidden_size for s in ALL_QWEN4_SPECS
)
_SUPPORTED_GR_HYPER_SIZES: frozenset[int] = frozenset(
    s.gr.hyper_hidden_size for s in ALL_QWEN4_SPECS
)
_SUPPORTED_GR_LOW_RANKS: frozenset[int] = frozenset(
    s.gr.low_rank for s in ALL_QWEN4_SPECS
)

_GROUP_NORM_BLOCK_SIZE = 4096
_GR_UP_EXTRA_SPECS: dict[str, object] | None = None


@triton.jit
def _qwen38_gr_grouped_rms_norm_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    rstd_ptr,
    stride_input,
    stride_output,
    EPS: tl.constexpr,
    DIM: tl.constexpr,
    NUM_GROUPS: tl.constexpr,
    BLOCK_SIZE: tl.constexpr,
    STORE_RSTD: tl.constexpr = False,
) -> None:
    group_size: tl.constexpr = DIM // NUM_GROUPS
    pid = tl.program_id(0).to(tl.int64)
    group_id = pid % NUM_GROUPS
    row = pid // NUM_GROUPS
    offsets_in_group = tl.arange(0, BLOCK_SIZE)
    mask = offsets_in_group < group_size
    offsets = group_id * group_size + offsets_in_group
    s_in = stride_input.to(tl.int64)
    s_out = stride_output.to(tl.int64)

    values = tl.load(
        input_ptr + row * s_in + offsets,
        mask=mask,
        other=0.0,
    ).to(tl.float32)
    weight = tl.load(weight_ptr + offsets, mask=mask, other=0.0)
    reciprocal_rms = tl.rsqrt(
        tl.sum(values * values) / group_size + EPS
    )
    if STORE_RSTD:
        tl.store(rstd_ptr + pid, reciprocal_rms)
    normalized = values * reciprocal_rms
    # Preserve vLLM's grouped Gemma RMSNorm expression and its FMA lowering.
    normalized += normalized * weight.to(tl.float32)
    tl.store(
        output_ptr + row * s_out + offsets,
        normalized,
        mask=mask,
    )


@triton.jit(do_not_specialize=["M"])
def _qwen38_gr_grouped_rms_norm_bwd_5x512(
    X,
    G,
    W,
    RSTD,
    DX,
    PARTIAL,
    M,
    EPS,
    x_row_stride,
    g_row_stride,
    HAS_RSTD: tl.constexpr,
    NEED_DX: tl.constexpr,
    NEED_DW: tl.constexpr,
    USE_PDL: tl.constexpr,
    CHUNKS: tl.constexpr = 5,
) -> None:
    """Unmasked CHUNKSx512 (4x512=2048 or 5x512=2560) 4-stream grouped RMSNorm backward."""
    HIDDEN: tl.constexpr = CHUNKS * 512
    HYPER: tl.constexpr = HIDDEN * 4
    pid = tl.program_id(0).to(tl.int64)
    stream_id = tl.program_id(1).to(tl.int64)
    num_ctas = tl.num_programs(0).to(tl.int64)
    cols = tl.arange(0, 512)
    s_base = stream_id * HIDDEN
    x_rs = x_row_stride.to(tl.int64)
    g_rs = g_row_stride.to(tl.int64)
    dx_rs = tl.full((), HYPER, tl.int64)

    if NEED_DX:
        w0 = 1.0 + tl.load(W + s_base + cols, eviction_policy="evict_last").to(tl.float32)
        w1 = 1.0 + tl.load(W + s_base + 512 + cols, eviction_policy="evict_last").to(tl.float32)
        w2 = 1.0 + tl.load(W + s_base + 1024 + cols, eviction_policy="evict_last").to(tl.float32)
        w3 = 1.0 + tl.load(W + s_base + 1536 + cols, eviction_policy="evict_last").to(tl.float32)
        if CHUNKS == 5:
            w4 = 1.0 + tl.load(W + s_base + 2048 + cols, eviction_policy="evict_last").to(tl.float32)
    if NEED_DW:
        dw0 = tl.zeros((512,), dtype=tl.float32)
        dw1 = tl.zeros((512,), dtype=tl.float32)
        dw2 = tl.zeros((512,), dtype=tl.float32)
        dw3 = tl.zeros((512,), dtype=tl.float32)
        if CHUNKS == 5:
            dw4 = tl.zeros((512,), dtype=tl.float32)

    inv_d = 1.0 / HIDDEN
    for m_row in range(pid, M, num_ctas):
        row64 = m_row.to(tl.int64)
        xb = X + row64 * x_rs + s_base
        gb = G + row64 * g_rs + s_base
        x0 = tl.load(xb + cols).to(tl.float32)
        x1 = tl.load(xb + 512 + cols).to(tl.float32)
        x2 = tl.load(xb + 1024 + cols).to(tl.float32)
        x3 = tl.load(xb + 1536 + cols).to(tl.float32)
        if CHUNKS == 5:
            x4 = tl.load(xb + 2048 + cols).to(tl.float32)
        g0 = tl.load(gb + cols).to(tl.float32)
        g1 = tl.load(gb + 512 + cols).to(tl.float32)
        g2 = tl.load(gb + 1024 + cols).to(tl.float32)
        g3 = tl.load(gb + 1536 + cols).to(tl.float32)
        if CHUNKS == 5:
            g4 = tl.load(gb + 2048 + cols).to(tl.float32)
        if HAS_RSTD:
            r = tl.load(RSTD + row64 * 4 + stream_id).to(tl.float32)
        else:
            ss_vec = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3
            if CHUNKS == 5:
                ss_vec = ss_vec + x4 * x4
            ss = tl.sum(ss_vec, axis=0)
            r = libdevice.rsqrt(ss * inv_d + EPS)
        if NEED_DW:
            dw0 += g0 * (x0 * r)
            dw1 += g1 * (x1 * r)
            dw2 += g2 * (x2 * r)
            dw3 += g3 * (x3 * r)
            if CHUNKS == 5:
                dw4 += g4 * (x4 * r)
        if NEED_DX:
            u0 = g0 * w0
            u1 = g1 * w1
            u2 = g2 * w2
            u3 = g3 * w3
            ux_vec = u0 * x0 + u1 * x1 + u2 * x2 + u3 * x3
            if CHUNKS == 5:
                u4 = g4 * w4
                ux_vec = ux_vec + u4 * x4
            proj = tl.sum(ux_vec, axis=0) * inv_d
            r2 = r * r
            dxb = DX + row64 * dx_rs + s_base
            tl.store(dxb + cols, r * (u0 - (x0 * r2) * proj))
            tl.store(dxb + 512 + cols, r * (u1 - (x1 * r2) * proj))
            tl.store(dxb + 1024 + cols, r * (u2 - (x2 * r2) * proj))
            tl.store(dxb + 1536 + cols, r * (u3 - (x3 * r2) * proj))
            if CHUNKS == 5:
                tl.store(dxb + 2048 + cols, r * (u4 - (x4 * r2) * proj))

    if NEED_DW:
        part_base = (stream_id * num_ctas + pid) * HIDDEN
        tl.store(PARTIAL + part_base + cols, dw0)
        tl.store(PARTIAL + part_base + 512 + cols, dw1)
        tl.store(PARTIAL + part_base + 1024 + cols, dw2)
        tl.store(PARTIAL + part_base + 1536 + cols, dw3)
        if CHUNKS == 5:
            tl.store(PARTIAL + part_base + 2048 + cols, dw4)
        if USE_PDL:
            tl.extra.cuda.gdc_launch_dependents()


@triton.jit(do_not_specialize=["GROUPS"])
def _qwen38_gr_grouped_rms_norm_reduce_dw(
    PARTIAL,
    DW,
    GROUPS,
    GROUP_SIZE: tl.constexpr,
    BLOCK_G: tl.constexpr,
    BLOCK_C: tl.constexpr,
    USE_PDL: tl.constexpr = False,
) -> None:
    cols = tl.program_id(0) * BLOCK_C + tl.arange(0, BLOCK_C)
    stream_id = tl.program_id(1).to(tl.int64)
    acc = tl.zeros((BLOCK_C,), dtype=tl.float32)
    base_part = stream_id * GROUPS
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    for g0 in range(0, GROUPS, BLOCK_G):
        g = (g0 + tl.arange(0, BLOCK_G)).to(tl.int64)
        mask = g[:, None] < GROUPS
        acc += tl.sum(
            tl.load(
                PARTIAL + (base_part + g[:, None]) * GROUP_SIZE + cols[None, :],
                mask=mask,
                other=0.0,
            ).to(tl.float32),
            axis=0,
        )
    tl.store(DW + stream_id * GROUP_SIZE + cols, acc.to(DW.dtype.element_ty))


def _select_gr_bwd_groups(
    rows: int,
    sm_count: int,
    *,
    need_dw: bool,
    large_m_num: int = 1,
    large_m_den: int = 1,
) -> int:
    """Wave-aligned per-stream CTA count for 4-stream grid (groups, 4) on 148-SM B200 / 152-SM GB300."""
    # Scale to wave-aligned >1x SM (e.g. 1.5x for H=10240) starting at M >= 4096.
    if rows >= 4096:
        return max(1, min(rows, (sm_count * large_m_num) // large_m_den))
    if not need_dw or rows >= 512:
        return max(1, min(rows, sm_count))
    return max(1, min(rows, max(1, sm_count // 4)))


def _run_sm100_grouped_rms_norm_backward(
    hidden_states: torch.Tensor,
    grad_output: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
    *,
    needs_input_grad: bool,
    needs_weight_grad: bool,
    rstd: torch.Tensor | None = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    if is_sm100(hidden_states.device):
        from .fused_ops import gr_grouped_rms_norm_bwd_fast_sm100

        res = gr_grouped_rms_norm_bwd_fast_sm100(
            hidden_states,
            grad_output,
            weight,
            eps,
            needs_input_grad=needs_input_grad,
            needs_weight_grad=needs_weight_grad,
            rstd=rstd,
            grad_residual=None,
        )
        if res is not None:
            return res
    if rstd is not None and needs_input_grad and needs_weight_grad and is_sm100(hidden_states.device):
        from .fused_ops import gr_grouped_rms_norm_bwd_add_res_sm100

        return gr_grouped_rms_norm_bwd_add_res_sm100(
            hidden_states,
            grad_output,
            weight,
            eps,
            needs_input_grad=True,
            needs_weight_grad=True,
            rstd=rstd,
            grad_residual=None,
            d_inj_logits=None,
            w_inject=None,
        )
    need_dx = bool(needs_input_grad)
    need_dw = bool(needs_weight_grad)
    if not need_dx and not need_dw:
        return None, None
    orig_shape = hidden_states.shape
    hyper = int(hidden_states.shape[-1])
    if hyper not in _SUPPORTED_GR_HYPER_SIZES:
        raise RuntimeError(
            f"Qwen3.8/Qwen4 GR grouped RMSNorm backward requires width in {sorted(_SUPPORTED_GR_HYPER_SIZES)}, got {hyper}"
        )
    hidden = hyper // QWEN38_GR_HC_COUNT
    chunks = hidden // 512
    rows = hidden_states.numel() // hyper
    if rows == 0:
        dx = torch.empty_like(hidden_states) if need_dx else None
        dw = torch.zeros_like(weight) if need_dw else None
        return dx, dw

    x2 = hidden_states.reshape(rows, hyper)
    if x2.stride(1) != 1:
        x2 = x2.contiguous()
    g2 = grad_output.reshape(rows, hyper)
    if g2.stride(1) != 1:
        g2 = g2.contiguous()
    w_flat = weight.reshape(hyper)
    if w_flat.dtype != torch.bfloat16 or not w_flat.is_contiguous():
        w_flat = w_flat.to(torch.bfloat16).contiguous()

    dx = torch.empty(orig_shape, device=hidden_states.device, dtype=hidden_states.dtype) if need_dx else None
    dw = torch.empty_like(weight) if need_dw else None
    dx_ptr = x2 if dx is None else dx.view(rows, hyper)

    has_rstd = rstd is not None
    if has_rstd:
        rstd_2d = rstd.reshape(rows, QWEN38_GR_HC_COUNT)
        if not rstd_2d.is_contiguous():
            rstd_2d = rstd_2d.contiguous()
    else:
        rstd_2d = x2

    sm_count = _arch_sm_count(x2.device)
    max_groups = sm_count if need_dw else sm_count * 2
    groups = min(rows, max_groups)
    partial = (
        torch.empty((QWEN38_GR_HC_COUNT * groups, hidden), device=x2.device, dtype=torch.float32)
        if need_dw
        else dx_ptr
    )
    with torch.cuda.device(x2.device):
        _qwen38_gr_grouped_rms_norm_bwd_5x512[(groups, QWEN38_GR_HC_COUNT)](
            x2,
            g2,
            w_flat,
            rstd_2d,
            dx_ptr,
            partial,
            rows,
            float(eps),
            x2.stride(0),
            g2.stride(0),
            HAS_RSTD=has_rstd,
            NEED_DX=need_dx,
            NEED_DW=need_dw,
            USE_PDL=need_dw,
            CHUNKS=chunks,
            num_warps=4,
            enable_fp_fusion=False,
            launch_pdl=need_dw,
        )
        if need_dw:
            block_c = 128
            _qwen38_gr_grouped_rms_norm_reduce_dw[
                (hidden // block_c, QWEN38_GR_HC_COUNT)
            ](
                partial,
                dw.view(hyper),
                groups,
                GROUP_SIZE=hidden,
                BLOCK_G=64,
                BLOCK_C=block_c,
                USE_PDL=True,
                num_warps=4,
                enable_fp_fusion=False,
                launch_pdl=True,
            )
    return dx, dw


@triton.jit
def _compute_pid(tile_id, num_pid_in_group, num_pid_m, group_size_m):
    group_id = tile_id // num_pid_in_group
    first_pid_m = group_id * group_size_m
    active_group_m = min(num_pid_m - first_pid_m, group_size_m)
    pid_m = first_pid_m + (tile_id % active_group_m)
    pid_n = (tile_id % num_pid_in_group) // active_group_m
    return pid_m, pid_n


@triton.jit
def _qwen38_gr_persistent_matmul_kernel(
    input_ptr,
    weight_ptr,
    output_ptr,
    m,
    n,
    k,
    stride_input_m,
    stride_input_k,
    stride_weight_n,
    stride_weight_k,
    stride_output_m,
    stride_output_n,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    BLOCK_K: tl.constexpr,
    GROUP_M: tl.constexpr,
    NUM_SMS: tl.constexpr,
    INPUT_LARGE: tl.constexpr,
    WEIGHT_LARGE: tl.constexpr,
    OUTPUT_LARGE: tl.constexpr,
) -> None:
    start_pid = tl.program_id(0)
    num_pid_m = tl.cdiv(m, BLOCK_M)
    num_pid_n = tl.cdiv(n, BLOCK_N)
    k_tiles = tl.cdiv(k, BLOCK_K)
    num_tiles = num_pid_m * num_pid_n
    num_pid_in_group = GROUP_M * num_pid_n
    k_mask_offsets = tl.arange(0, BLOCK_K)

    store_tile = start_pid - NUM_SMS
    for tile_id in tl.range(start_pid, num_tiles, NUM_SMS, flatten=True):
        pid_m, pid_n = _compute_pid(
            tile_id, num_pid_in_group, num_pid_m, GROUP_M
        )
        input_rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        output_cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        if INPUT_LARGE:
            input_rows = input_rows.to(tl.int64)
        if WEIGHT_LARGE:
            output_cols = output_cols.to(tl.int64)
        input_rows = tl.where(input_rows < m, input_rows, 0)
        output_cols = tl.where(output_cols < n, output_cols, 0)
        input_rows = tl.max_contiguous(
            tl.multiple_of(input_rows, BLOCK_M), BLOCK_M
        )
        output_cols = tl.max_contiguous(
            tl.multiple_of(output_cols, BLOCK_N), BLOCK_N
        )

        accumulator = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for k_tile in range(k_tiles):
            if INPUT_LARGE or WEIGHT_LARGE:
                k_offsets = (
                    k_tile * BLOCK_K
                    + tl.arange(0, BLOCK_K).to(tl.int64)
                )
            else:
                k_offsets = k_tile * BLOCK_K + tl.arange(0, BLOCK_K)
            input_ptrs = input_ptr + (
                input_rows[:, None] * stride_input_m
                + k_offsets[None, :] * stride_input_k
            )
            weight_ptrs = weight_ptr + (
                k_offsets[:, None] * stride_weight_k
                + output_cols[None, :] * stride_weight_n
            )
            valid_k = k_mask_offsets < k - k_tile * BLOCK_K
            input_tile = tl.load(input_ptrs, mask=valid_k[None, :], other=0.0)
            weight_tile = tl.load(weight_ptrs, mask=valid_k[:, None], other=0.0)
            accumulator = tl.dot(input_tile, weight_tile, accumulator)

        store_tile += NUM_SMS
        store_pid_m, store_pid_n = _compute_pid(
            store_tile, num_pid_in_group, num_pid_m, GROUP_M
        )
        output_rows = store_pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
        output_columns = store_pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
        if OUTPUT_LARGE:
            output_rows = output_rows.to(tl.int64)
            output_columns = output_columns.to(tl.int64)
        output_ptrs = output_ptr + (
            output_rows[:, None] * stride_output_m
            + output_columns[None, :] * stride_output_n
        )
        output_mask = (output_rows[:, None] < m) & (
            output_columns[None, :] < n
        )
        tl.store(output_ptrs, accumulator, mask=output_mask)


def _validate_qwen38_gr_linear(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> tuple[int, int, int]:
    if hidden_states.ndim != 2 or weight.ndim != 2:
        raise RuntimeError("Qwen3.8 GR invariant Linear requires 2D tensors")
    if hidden_states.dtype is not torch.bfloat16 or weight.dtype is not torch.bfloat16:
        raise RuntimeError("Qwen3.8 GR invariant Linear requires BF16 tensors")
    if hidden_states.shape[1] != weight.shape[1]:
        raise RuntimeError("Qwen3.8 GR invariant Linear K dimensions differ")
    shape = tuple(map(int, weight.shape))
    if shape not in QWEN4_FAMILY_GR_LINEAR_SHAPES:
        raise RuntimeError(
            f"unsupported Qwen3.8 GR invariant Linear shape {shape}"
        )
    if not hidden_states.is_cuda or hidden_states.device != weight.device:
        raise RuntimeError(
            "Qwen3.8 GR invariant Linear requires one CUDA device"
        )
    from ...common.arch import is_sm100

    if not is_sm100(hidden_states.device):
        raise RuntimeError(
            "Qwen3.8 GR invariant Linear supports only B200/SM100"
        )
    if not hidden_states.is_contiguous() or not weight.is_contiguous():
        raise RuntimeError(
            "Qwen3.8 GR invariant Linear requires contiguous tensors"
        )
    m = int(hidden_states.shape[0])
    if m <= 0:
        raise RuntimeError("Qwen3.8 GR invariant Linear requires at least one row")
    return m, shape[0], shape[1]


def _validate_qwen38_gr_grouped_rms_norm(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> int:
    if hidden_states.ndim < 1 or int(hidden_states.shape[-1]) not in _SUPPORTED_GR_HYPER_SIZES:
        raise RuntimeError(
            "Qwen3.8 GR grouped RMSNorm requires width 8192 or 10240"
        )
    hyper = int(hidden_states.shape[-1])
    if tuple(weight.shape) != (hyper,):
        raise RuntimeError(
            f"Qwen3.8 GR grouped RMSNorm weight must have shape ({hyper},)"
        )
    if (
        hidden_states.dtype is not torch.bfloat16
        or weight.dtype is not torch.bfloat16
    ):
        raise RuntimeError(
            "Qwen3.8 GR grouped RMSNorm requires BF16 tensors"
        )
    if not hidden_states.is_cuda or hidden_states.device != weight.device:
        raise RuntimeError(
            "Qwen3.8 GR grouped RMSNorm requires one CUDA device"
        )
    from ...common.arch import is_sm100

    if not is_sm100(hidden_states.device):
        raise RuntimeError(
            "Qwen3.8 GR grouped RMSNorm supports only B200/SM100"
        )
    if not hidden_states.is_contiguous() or not weight.is_contiguous():
        raise RuntimeError(
            "Qwen3.8 GR grouped RMSNorm requires contiguous tensors"
        )
    return hyper


@torch.library.custom_op(
    "invariant_kernel::qwen38_gr_grouped_rms_norm",
    mutates_args=(),
    device_types="cuda",
)
def _qwen38_gr_grouped_rms_norm_op(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    hyper = _validate_qwen38_gr_grouped_rms_norm(hidden_states, weight)
    group_size = hyper // QWEN38_GR_HC_COUNT
    block_size = triton.next_power_of_2(group_size)
    input_2d = hidden_states.view(-1, hyper)
    output = torch.empty_like(input_2d)
    rows = input_2d.shape[0]
    if rows > 0:
        _qwen38_gr_grouped_rms_norm_kernel[(
            rows * QWEN38_GR_HC_COUNT,
        )](
            input_2d,
            weight,
            output,
            output,
            input_2d.stride(0),
            output.stride(0),
            EPS=eps,
            DIM=hyper,
            NUM_GROUPS=QWEN38_GR_HC_COUNT,
            BLOCK_SIZE=block_size,
            STORE_RSTD=False,
        )
    return output.view(hidden_states.shape)


@_qwen38_gr_grouped_rms_norm_op.register_fake
def _qwen38_gr_grouped_rms_norm_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float,
) -> torch.Tensor:
    del weight, eps
    return hidden_states.new_empty(hidden_states.shape)


def _qwen38_gr_grouped_rms_norm_setup_context(
    ctx,
    inputs,
    output,
) -> None:
    del output
    hidden_states, weight, eps = inputs
    ctx.save_for_backward(hidden_states, weight)
    ctx.eps = float(eps)


def _qwen38_gr_grouped_rms_norm_backward(ctx, grad_output):
    hidden_states, weight = ctx.saved_tensors
    grad_input, grad_weight = _run_sm100_grouped_rms_norm_backward(
        hidden_states,
        grad_output,
        weight,
        ctx.eps,
        needs_input_grad=ctx.needs_input_grad[0],
        needs_weight_grad=ctx.needs_input_grad[1],
    )
    return grad_input, grad_weight, None


torch.library.register_autograd(
    _qwen38_gr_grouped_rms_norm_op,
    _qwen38_gr_grouped_rms_norm_backward,
    setup_context=_qwen38_gr_grouped_rms_norm_setup_context,
)


class _Qwen38GroupedRmsNorm(torch.autograd.Function):
    """Explicit autograd Function wrapper for 4-stream grouped RMSNorm."""

    @staticmethod
    def forward(ctx, hidden_states: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
        hyper = int(hidden_states.shape[-1])
        if hyper not in _SUPPORTED_GR_HYPER_SIZES:
            raise RuntimeError(
                "Qwen3.8 GR grouped RMSNorm requires width 8192 or 10240"
            )
        group_size = hyper // QWEN38_GR_HC_COUNT
        block_size = triton.next_power_of_2(group_size)
        w_flat = weight.reshape(hyper)
        w_bf16 = w_flat.to(torch.bfloat16).contiguous() if w_flat.dtype != torch.bfloat16 or not w_flat.is_contiguous() else w_flat
        x_contig = hidden_states if hidden_states.is_contiguous() else hidden_states.contiguous()
        _validate_qwen38_gr_grouped_rms_norm(x_contig, w_bf16)
        input_2d = x_contig.view(-1, hyper)
        rows = input_2d.shape[0]
        output = torch.empty_like(input_2d)
        rstd = torch.empty((rows, QWEN38_GR_HC_COUNT), device=input_2d.device, dtype=torch.float32)
        if rows > 0:
            _qwen38_gr_grouped_rms_norm_kernel[(rows * QWEN38_GR_HC_COUNT,)](
                input_2d,
                w_bf16,
                output,
                rstd,
                input_2d.stride(0),
                output.stride(0),
                EPS=float(eps),
                DIM=hyper,
                NUM_GROUPS=QWEN38_GR_HC_COUNT,
                BLOCK_SIZE=block_size,
                STORE_RSTD=True,
            )
        ctx.save_for_backward(x_contig, weight, rstd)
        ctx.eps = float(eps)
        return output.view(hidden_states.shape)

    @staticmethod
    def backward(ctx, grad_output: torch.Tensor):
        saved = ctx.saved_tensors
        hidden_states, weight = saved[0], saved[1]
        rstd = saved[2] if len(saved) > 2 else None
        dx, dw = _run_sm100_grouped_rms_norm_backward(
            hidden_states,
            grad_output,
            weight,
            ctx.eps,
            needs_input_grad=ctx.needs_input_grad[0],
            needs_weight_grad=ctx.needs_input_grad[1],
            rstd=rstd,
        )
        return dx, dw, None


def qwen38_gr_grouped_rms_norm_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Run vLLM-equivalent four-group Gemma RMSNorm on B200/SM100."""

    return _qwen38_gr_grouped_rms_norm_op(hidden_states, weight, eps)


def _gr_up_extra_specs() -> dict[str, object]:
    """Return GR-up-specific SM100 Lean-TMA small-M specs (0-ULP UMMA_K16, K=256 static 4-tile & K=320 static 5-tile)."""
    global _GR_UP_EXTRA_SPECS
    if _GR_UP_EXTRA_SPECS is None:
        from ...common.linear.sm100_core import LeanSpec

        specs: dict[str, object] = {}
        for k_tiles in (4, 5):
            suf = f"s{k_tiles}_e"
            kt = f"_k{k_tiles}_gr"
            specs[f"LT_sw_128x8_c11_k64_{suf}8_es2{kt}"] = LeanSpec(
                (128, 8, 64), (1, 1), swap_ab=True, ab_stage=k_tiles, early_pdl_tail=2,
                tma_store=True, epi_stage=2, epi_tile_n=8, static_k_tiles=k_tiles,
            )
            specs[f"LT_sw_128x16_c11_k64_{suf}16_es2{kt}"] = LeanSpec(
                (128, 16, 64), (1, 1), swap_ab=True, ab_stage=k_tiles, early_pdl_tail=2,
                tma_store=True, epi_stage=2, epi_tile_n=16, static_k_tiles=k_tiles,
            )
            specs[f"LT_64x144_c11_k64_{suf}48_es3{kt}"] = LeanSpec(
                (64, 144, 64), (1, 1), swap_ab=False, ab_stage=k_tiles, early_pdl_tail=2,
                tma_store=True, epi_stage=3, epi_tile_n=48, static_k_tiles=k_tiles,
            )
            specs[f"LT_64x80_c11_k64_{suf}16_es5{kt}"] = LeanSpec(
                (64, 80, 64), (1, 1), swap_ab=False, ab_stage=k_tiles, early_pdl_tail=2,
                tma_store=True, epi_stage=5, epi_tile_n=16, static_k_tiles=k_tiles,
            )
            specs[f"LT_128x80_c11_k64_{suf}16_es5{kt}"] = LeanSpec(
                (128, 80, 64), (1, 1), swap_ab=False, ab_stage=k_tiles, early_pdl_tail=2,
                tma_store=True, epi_stage=5, epi_tile_n=16, static_k_tiles=k_tiles,
            )
            specs[f"LT_256x144_c21_k64_{suf}48_es3{kt}"] = LeanSpec(
                (256, 144, 64), (2, 1), swap_ab=False, ab_stage=k_tiles, early_pdl_tail=2,
                tma_store=True, epi_stage=3, epi_tile_n=48, static_k_tiles=k_tiles,
            )
            specs[f"LT_128x144_c11_k64_{suf}48_es3{kt}"] = LeanSpec(
                (128, 144, 64), (1, 1), swap_ab=False, ab_stage=k_tiles, early_pdl_tail=2,
                tma_store=True, epi_stage=3, epi_tile_n=48, static_k_tiles=k_tiles,
            )
        _GR_UP_EXTRA_SPECS = specs
    return _GR_UP_EXTRA_SPECS


def _ensure_gr_up_spec_registered(spec_key: str, device: torch.device) -> None:
    """Lazily compile (via AOT cache) and register GR-up custom specs in ``sm100_core``."""
    from ...common.linear import sm100_core

    if spec_key in sm100_core._COMPILED_RUNNERS:
        return
    if spec_key in sm100_core._LEAN_SPECS or spec_key in sm100_core._QUACK_SPECS:
        return
    spec = _gr_up_extra_specs().get(spec_key)
    if spec is None:
        return
    with sm100_core._RUNNER_COMPILE_LOCK:
        if spec_key in sm100_core._COMPILED_RUNNERS:
            return
        torch.cuda.set_device(device)
        if isinstance(spec, sm100_core.LeanSpec):
            runner = sm100_core._compile_lean_runner(spec)
        else:
            runner = sm100_core._compile_quack_runner(spec)
        sm100_core._COMPILED_RUNNERS[spec_key] = runner


def _select_sm100_gr_up_spec(m: int, k: int = QWEN38_GR_LOW_RANK) -> str:
    """Select 0-ULP SM100 CuTe/QuACK spec for GR up projection ``(8192, 256)`` or ``(10240, 320)``."""
    k_tiles = k // 64
    if k_tiles not in (4, 5):
        raise ValueError(f"Unsupported GR up low_rank K={k}; expected 256 or 320")
    suf = f"s{k_tiles}_e"
    kt = f"_k{k_tiles}_gr"
    if m <= 8:
        return f"LT_sw_128x8_c11_k64_{suf}8_es2{kt}"
    if m <= 16:
        return f"LT_sw_128x16_c11_k64_{suf}16_es2{kt}"
    if m <= 48:
        return f"LT_64x144_c11_k64_{suf}48_es3{kt}"
    if m <= 64:
        return f"LT_64x80_c11_k64_{suf}16_es5{kt}"
    if m <= 128:
        return f"LT_128x80_c11_k64_{suf}16_es5{kt}"
    if m <= 224:
        return f"LT_256x144_c21_k64_{suf}48_es3{kt}"
    if m <= 256:
        return f"LT_128x144_c11_k64_{suf}48_es3{kt}"
    if m <= 384:
        return f"LT_256x144_c21_k64_{suf}48_es3{kt}"
    if m <= 1536:
        return "Q_256x192_c21_clc_z4M"
    if m <= 2560:
        return "Q_256x192_c21_clc_z4M_wLast"
    if m <= 12288:
        return "Q_sw_256x256_c21_clc_z4N"
    return "Q_256x256_c21_clc_z1M"


@torch.library.custom_op(
    "invariant_kernel::qwen38_gr_linear",
    mutates_args=(),
    device_types="cuda",
)
def _qwen38_gr_linear_op(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    m, n, k = _validate_qwen38_gr_linear(hidden_states, weight)
    output = torch.empty_strided(
        (m, n), (max(n, 8), 1), dtype=torch.bfloat16, device=hidden_states.device
    )
    if k in _SUPPORTED_GR_HYPER_SIZES:
        from .virtual import gr_gemm

        gr_gemm(hidden_states.detach(), weight.detach(), output)
        return output
    if is_sm100(hidden_states.device):
        from ...common.linear.sm100_core import run_sm100_spec_into
        from ..linear import _load_deep_gemm

        spec = _select_sm100_gr_up_spec(m, k)
        _ensure_gr_up_spec_registered(spec, hidden_states.device)
        run_sm100_spec_into(
            hidden_states.detach(),
            weight.detach(),
            output,
            spec=spec,
            load_deep_gemm_fn=_load_deep_gemm,
        )
        return output
    num_sms = _arch_sm_count(hidden_states.device)
    config = qwen38_linear_config(m, n, k)
    grid = (
        min(
            num_sms,
            triton.cdiv(m, config["BLOCK_SIZE_M"])
            * triton.cdiv(n, config["BLOCK_SIZE_N"]),
        ),
    )
    _qwen38_gr_persistent_matmul_kernel[grid](
        hidden_states,
        weight,
        output,
        m,
        n,
        k,
        hidden_states.stride(0),
        hidden_states.stride(1),
        weight.stride(0),
        weight.stride(1),
        output.stride(0),
        output.stride(1),
        BLOCK_M=config["BLOCK_SIZE_M"],
        BLOCK_N=config["BLOCK_SIZE_N"],
        BLOCK_K=config["BLOCK_SIZE_K"],
        GROUP_M=config["GROUP_SIZE_M"],
        NUM_SMS=num_sms,
        INPUT_LARGE=hidden_states.numel() >= 2**31,
        WEIGHT_LARGE=weight.numel() >= 2**31,
        OUTPUT_LARGE=output.numel() >= 2**31,
        num_warps=config["num_warps"],
        num_stages=config["num_stages"],
    )
    return output


@_qwen38_gr_linear_op.register_fake
def _qwen38_gr_linear_fake(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    n = weight.shape[0]
    return torch.empty_strided(
        (hidden_states.shape[0], n), (max(n, 8), 1),
        dtype=hidden_states.dtype, device=hidden_states.device,
    )


def _qwen38_gr_linear_setup_context(ctx, inputs, output) -> None:
    del output
    hidden_states, weight = inputs
    ctx.save_for_backward(hidden_states, weight)


def _qwen38_gr_linear_backward(ctx, grad_output):
    hidden_states, weight = ctx.saved_tensors
    grad_input = grad_weight = None
    if ctx.needs_input_grad[0]:
        grad_input = torch.mm(grad_output, weight.to(grad_output.dtype))
    if ctx.needs_input_grad[1]:
        grad_weight = torch.mm(grad_output.transpose(0, 1), hidden_states).to(weight.dtype)
    return grad_input, grad_weight


torch.library.register_autograd(
    _qwen38_gr_linear_op,
    _qwen38_gr_linear_backward,
    setup_context=_qwen38_gr_linear_setup_context,
)


def qwen38_gr_linear_forward(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
) -> torch.Tensor:
    """Run shared rollout/F GR arithmetic with native ATen linear VJPs."""

    return _qwen38_gr_linear_op(hidden_states, weight)


__all__ = [
    "QWEN38_GR_HC_COUNT",
    "QWEN38_GR_HIDDEN_SIZE",
    "QWEN38_GR_HYPER_HIDDEN_SIZE",
    "QWEN38_GR_LINEAR_PROVIDER",
    "QWEN38_GR_LINEAR_SHAPES",
    "QWEN38_GR_LOW_RANK",
    "QWEN38_GR_RMS_NORM_PROVIDER",
    "QWEN4_35B_GR_LINEAR_SHAPES",
    "QWEN4_FAMILY_GR_LINEAR_SHAPES",
    "_Qwen38GroupedRmsNorm",
    "qwen38_gr_grouped_rms_norm_forward",
    "qwen38_gr_linear_forward",
]
