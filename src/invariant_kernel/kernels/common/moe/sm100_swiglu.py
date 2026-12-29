# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Shared SwiGLU SM100 MoE forward primitives for Qwen3.5 and Qwen3.8.

Reuses the Gemma 4 SM100 architecture (small-M deterministic Triton fused W13/W2
+ large-M deterministic bitmatrix sort and QuACK SM100 grouped GEMM with
bitwise-identical SwiGLU math and deterministic slot-ordered FP32 combine)
without altering Gemma 4's GeGLU modules.
"""

from __future__ import annotations
from ..arch import DEFAULT_BLACKWELL_SM_COUNT, is_sm100, sm_count as _arch_sm_count

import math
from dataclasses import dataclass

import torch
import triton
import triton.language as tl

from ..triton_ptx_math import (
    tl_ex2_ftz,
    tl_ex2_noftz,
    tl_fma_rn,
    tl_rcp_approx,
    tl_rcp_approx_ftz,
    tl_tanh_approx,
)

from .sm100_cute_small_m import (
    sm100_cute_small_m_routed,
    supports_cute_small_m,
)
from .triton_sort import (
    _fast_wsum_k8_kernel,
    _sm100_sort_v2_scan_cu,
    _wcomb_k8_1d_kernel,
    _wcomb_k8_b512_ef_kernel,
    fused_moe_w2_fast_kernel,
    gemma4_fwd_padded_starts_kernel,
    gemma4_fwd_sort_scan_experts_kernel,
    sm100_cast_expert_weights_bf16,
    sm100_fwd_sort_hist_kernel,
    sm100_fwd_sort_scatter_and_pad_kernel,
    sm100_sort_v2_hist_kernel,
    sm100_sort_v2_scatter_kernel,
    write_zeros_to_output,
)

try:
    import quack.gemm_config as _quack_gc
    import quack.gemm_interface as _quack_gi
    from quack.autotuner import AutotuneConfig as _QuackAutotuneConfig
    from quack.gemm_config import GemmConfig as _QuackGemmConfig

    _HAS_QUACK_SM100 = True
except Exception:
    _quack_gc = None
    _quack_gi = None
    _QuackAutotuneConfig = None
    _QuackGemmConfig = None
    _HAS_QUACK_SM100 = False


@dataclass(frozen=True)
class SM100SwiGLUMoEGeometry:
    """Geometry and calibrated SM100 crossover for a SwiGLU MoE expert block."""

    hidden: int
    intermediate: int
    local_experts: int
    top_k: int
    quack_cutoff: int


QWEN35_SM100_MOE = SM100SwiGLUMoEGeometry(
    hidden=2048,
    intermediate=512,
    local_experts=256,
    top_k=8,
    quack_cutoff=2048,
)
QWEN38_LOCAL_SM100_MOE = SM100SwiGLUMoEGeometry(
    hidden=2560,
    intermediate=640,
    local_experts=128,
    top_k=10,
    quack_cutoff=384,
)
QWEN38_COMPLETE_SM100_MOE = SM100SwiGLUMoEGeometry(
    hidden=2560,
    intermediate=640,
    local_experts=512,
    top_k=10,
    quack_cutoff=2048,
)
INKLING2_LOCAL_SM100_MOE = SM100SwiGLUMoEGeometry(
    hidden=4608,
    intermediate=2304,
    local_experts=48,
    top_k=8,
    quack_cutoff=256,
)
INKLING2_SM100_MOE = SM100SwiGLUMoEGeometry(
    hidden=4608,
    intermediate=2304,
    local_experts=384,
    top_k=8,
    quack_cutoff=1024,
)

def _patch_quack_sm100() -> None:
    """Exclude incompatible (tile_m=128, cluster_m=2) configs from QuACK SM100."""
    if not _HAS_QUACK_SM100 or _quack_gc is None:
        return
    orig_get = _quack_gc._get_sm100_configs
    if not getattr(orig_get, "_sm100_moe_filtered", False):

        def _filtered(epilogue=None):
            return [
                cfg
                for cfg in orig_get(epilogue)
                if not (cfg.tile_m == 128 and cfg.cluster_m == 2)
            ]

        _filtered._sm100_moe_filtered = True  # type: ignore[attr-defined]
        _quack_gc._get_sm100_configs = _filtered
        if _quack_gi is not None and hasattr(_quack_gi, "gemm_tuned"):
            _quack_gi.gemm_tuned.configs = [
                _QuackAutotuneConfig(config=c) for c in _quack_gc.get_all_configs()
            ]
        try:
            import quack.gemm_runtime.autotune as _quack_rt_at

            for tuner in getattr(_quack_rt_at, "_MOD_TUNERS", {}).values():
                tuner.configs = [
                    cfg
                    for cfg in tuner.configs
                    if not (
                        cfg.kwargs["config"].device_capacity == 10
                        and cfg.kwargs["config"].tile_m == 128
                        and cfg.kwargs["config"].cluster_m == 2
                    )
                ]
        except Exception:
            pass


# ---------------------------------------------------------------------------
# Scalar-exact QuACK SwiGLU / GeGLU activations & Triton small-M GEMMs
# ---------------------------------------------------------------------------

W13_ACTIVATION_SWIGLU = 0
W13_ACTIVATION_GEGLU = 1
W13_ACTIVATION_SITU = 2

INKLING2_GATE_SOFTCAP = 4.0
INKLING2_UP_SOFTCAP = 25.0


def _validate_optional_softcap(value: float | None, *, name: str) -> float:
    if value is None:
        return 0.0
    if isinstance(value, bool):
        raise ValueError(f"{name} must be a non-negative finite float or None, got {value!r}")
    out = float(value)
    if not math.isfinite(out) or out < 0.0:
        raise ValueError(f"{name} must be a non-negative finite float or None, got {value!r}")
    return out


def _resolve_w13_activation(
    activation: int | str = W13_ACTIVATION_SWIGLU,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> tuple[int, float, float]:
    """Normalize ``(activation, gate_softcap, up_softcap)`` into ``(act_id, gate_cap, up_cap)``."""
    if isinstance(activation, bool):
        raise ValueError(f"unsupported MoE activation: {activation!r}")
    if isinstance(activation, str):
        key = activation.lower()
        if key == "swiglu":
            act_id = W13_ACTIVATION_SWIGLU
        elif key == "geglu":
            act_id = W13_ACTIVATION_GEGLU
        elif key == "situ":
            act_id = W13_ACTIVATION_SITU
        else:
            raise ValueError(f"unsupported MoE activation: {activation!r}")
    elif activation in (W13_ACTIVATION_SWIGLU, W13_ACTIVATION_GEGLU, W13_ACTIVATION_SITU):
        act_id = int(activation)
    else:
        raise ValueError(f"unsupported MoE activation: {activation!r}")

    gc = _validate_optional_softcap(gate_softcap, name="gate_softcap")
    uc = _validate_optional_softcap(up_softcap, name="up_softcap")
    if act_id == W13_ACTIVATION_SITU:
        if gate_softcap is None and up_softcap is None:
            return W13_ACTIVATION_SITU, INKLING2_GATE_SOFTCAP, INKLING2_UP_SOFTCAP
        if gc <= 0.0 and uc <= 0.0:
            raise ValueError("SiTU activation requires positive gate_softcap and/or up_softcap")
        return W13_ACTIVATION_SITU, gc, uc
    if gc > 0.0 or uc > 0.0:
        if act_id != W13_ACTIVATION_SWIGLU:
            raise ValueError(
                f"softcaps are only supported for SwiGLU/SiTU activations, got activation={activation!r}"
            )
        return W13_ACTIVATION_SITU, gc, uc
    return act_id, 0.0, 0.0


@triton.jit
def _swiglu_quack_exact_bf16(acc_gate, acc_up, compute_type: tl.constexpr):
    """Bitwise-exact QuACK SM100 ``silu(gate) * up`` rounded once to BF16."""
    neg_log2_e = -1.4426950408889634
    neg_x = acc_gate * neg_log2_e
    exp_neg_x = tl_ex2_ftz(neg_x)
    sig = tl_rcp_approx_ftz(exp_neg_x + 1.0)
    return ((acc_gate * sig) * acc_up).to(compute_type)


@triton.jit
def _geglu_quack_exact_bf16(acc_gate, acc_up, compute_type: tl.constexpr):
    """Bitwise-exact Quack SM100 gelu_tanh_approx(gate) * up rounded once to compute_type."""
    c1 = 0.7978845834732056
    c2 = 0.035677406936883926
    g2 = acc_gate * acc_gate
    scaled = tl_fma_rn(g2, c2, c1)
    z = acc_gate * scaled
    t = tl_tanh_approx(z)
    x_tz = tl_fma_rn(t, acc_gate, acc_gate)
    return ((0.5 * x_tz) * acc_up).to(compute_type)


@triton.jit
def _situ_quack_exact_bf16(
    acc_gate,
    acc_up,
    compute_type: tl.constexpr,
    GATE_SOFTCAP: tl.constexpr = 4.0,
    UP_SOFTCAP: tl.constexpr = 25.0,
):
    """Exact 0-ULP SiTU ``(gc*tanh(g/gc) * sigmoid(raw_g)) * (uc*tanh(u/uc))`` in BF16.

    Rounds ``(acc_gate, acc_up)`` to BF16 before activation so small-M fused
    Triton, large-M QuACK W13 + Triton epilogue, FP8 DeepGEMM, and FP8 CuTe
    small-M share the exact same per-instruction PTX sequence.
    """
    g = acc_gate.to(tl.bfloat16).to(tl.float32)
    u = acc_up.to(tl.bfloat16).to(tl.float32)
    neg_log2_e = -1.4426950408889634
    neg_x = g * neg_log2_e
    exp_neg_x = tl_ex2_noftz(neg_x)
    sig = tl_rcp_approx(exp_neg_x + 1.0)
    if GATE_SOFTCAP > 0.0:
        g_scaled = tl.div_rn(g, GATE_SOFTCAP)
        tg = tl_tanh_approx(g_scaled)
        g_cap = GATE_SOFTCAP * tg
    else:
        g_cap = g
    if UP_SOFTCAP > 0.0:
        u_scaled = tl.div_rn(u, UP_SOFTCAP)
        tu = tl_tanh_approx(u_scaled)
        u_cap = UP_SOFTCAP * tu
    else:
        u_cap = u
    return ((g_cap * sig) * u_cap).to(compute_type)


@triton.jit(do_not_specialize=["num_rows"])
def _situ_interleaved_bf16_kernel(
    fc1_ptr,
    postact_ptr,
    num_rows,
    INTER: tl.constexpr,
    BLOCK_I: tl.constexpr,
    GATE_SOFTCAP: tl.constexpr = 4.0,
    UP_SOFTCAP: tl.constexpr = 25.0,
):
    """Apply exact BF16 SiTU over QuACK ``concat_layout=('B',)`` interleaved ``[M, 2*INTER]``."""
    row = tl.program_id(0).to(tl.int64)
    n_rows_i64 = num_rows + tl.zeros((), dtype=tl.int64)
    if row >= n_rows_i64:
        return
    col = tl.program_id(1).to(tl.int64) * BLOCK_I + tl.arange(0, BLOCK_I).to(tl.int64)
    mask = col < INTER
    pairs = tl.load(
        fc1_ptr.to(tl.pointer_type(tl.uint32)) + row * INTER + col,
        mask=mask,
        other=0,
    )
    gate = (pairs << 16).to(tl.float32, bitcast=True)
    up = (pairs & 0xFFFF0000).to(tl.float32, bitcast=True)
    out = _situ_quack_exact_bf16(gate, up, tl.bfloat16, GATE_SOFTCAP, UP_SOFTCAP)
    tl.store(postact_ptr + row * INTER + col, out, mask=mask)


@triton.jit
def _w13_gated_even_tile(
    pid,
    num_pid_m,
    a_ptr,
    b_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    num_valid_tokens,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    ACTIVATION: tl.constexpr = 0,
    GATE_SOFTCAP: tl.constexpr = 0.0,
    UP_SOFTCAP: tl.constexpr = 0.0,
):
    num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
    num_pid_in_group: tl.constexpr = GROUP_SIZE_M * num_pid_n
    group_id = pid // num_pid_in_group
    first_pid_m = group_id * GROUP_SIZE_M
    group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
    pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
    pid_n = (pid % num_pid_in_group) // group_size_m

    offs = tl.arange(0, BLOCK_SIZE_M)
    offs_token = tl.load(sorted_token_ids_ptr + pid_m * BLOCK_SIZE_M + offs).to(tl.int64)
    token_mask = offs_token < num_valid_tokens
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64)
    if off_experts < 0 or off_experts >= NUM_EXPERTS:
        write_zeros_to_output(
            c_ptr, stride_cm, stride_cn, pid_n, N, offs_token, token_mask,
            BLOCK_SIZE_M, BLOCK_SIZE_N, compute_type,
        )
        return

    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    offs_bn = offs_cn
    offs_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
    a_ptrs = a_ptr + (
        offs_token[:, None] // top_k * stride_am + offs_k[None, :] * stride_ak
    )
    b_ptrs_gate = (
        b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    )
    b_ptrs_up = b_ptrs_gate + N * stride_bn

    acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_SIZE_K):
        a = tl.load(a_ptrs, mask=token_mask[:, None], other=0.0)
        b_gate = tl.load(b_ptrs_gate)
        b_up = tl.load(b_ptrs_up)
        acc_gate += tl.dot(a, b_gate)
        acc_up += tl.dot(a, b_up)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs_gate += BLOCK_SIZE_K * stride_bk
        b_ptrs_up += BLOCK_SIZE_K * stride_bk

    if ACTIVATION == 0:
        out = _swiglu_quack_exact_bf16(acc_gate, acc_up, compute_type)
    elif ACTIVATION == 1:
        out = _geglu_quack_exact_bf16(acc_gate, acc_up, compute_type)
    else:
        out = _situ_quack_exact_bf16(acc_gate, acc_up, compute_type, GATE_SOFTCAP, UP_SOFTCAP)
    tl.store(
        c_ptr + stride_cm * offs_token[:, None] + stride_cn * offs_cn[None, :],
        out,
        mask=token_mask[:, None],
    )


@triton.jit(do_not_specialize=["EM", "num_valid_tokens"])
def fused_moe_w13_gated_fast_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    sorted_token_ids_ptr,
    expert_ids_ptr,
    num_tokens_post_padded_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    EM,
    num_valid_tokens,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    PERSISTENT: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    GROUP_SIZE_M: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    ACTIVATION: tl.constexpr = 0,
    GATE_SOFTCAP: tl.constexpr = 0.0,
    UP_SOFTCAP: tl.constexpr = 0.0,
):
    num_tokens_post_padded = tl.load(num_tokens_post_padded_ptr)
    if PERSISTENT:
        num_pid_m = tl.cdiv(num_tokens_post_padded, BLOCK_SIZE_M)
        num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
        total_tiles = num_pid_m * num_pid_n
        num_ctas = tl.num_programs(axis=0)
        for pid in range(tl.program_id(axis=0), total_tiles, num_ctas):
            _w13_gated_even_tile(
                pid, num_pid_m, a_ptr, b_ptr, c_ptr, sorted_token_ids_ptr, expert_ids_ptr,
                N, K, num_valid_tokens, stride_am, stride_ak, stride_be, stride_bk, stride_bn,
                stride_cm, stride_cn, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
                GROUP_SIZE_M, top_k, compute_type, NUM_EXPERTS, ACTIVATION,
                GATE_SOFTCAP, UP_SOFTCAP,
            )
    else:
        num_pid_m = tl.cdiv(EM, BLOCK_SIZE_M)
        pid = tl.program_id(axis=0)
        num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
        num_pid_in_group: tl.constexpr = GROUP_SIZE_M * num_pid_n
        group_id = pid // num_pid_in_group
        first_pid_m = group_id * GROUP_SIZE_M
        group_size_m = min(num_pid_m - first_pid_m, GROUP_SIZE_M)
        pid_m = first_pid_m + ((pid % num_pid_in_group) % group_size_m)
        if pid_m * BLOCK_SIZE_M >= num_tokens_post_padded:
            return
        _w13_gated_even_tile(
            pid, num_pid_m, a_ptr, b_ptr, c_ptr, sorted_token_ids_ptr, expert_ids_ptr,
            N, K, num_valid_tokens, stride_am, stride_ak, stride_be, stride_bk, stride_bn,
            stride_cm, stride_cn, BLOCK_SIZE_M, BLOCK_SIZE_N, BLOCK_SIZE_K,
            GROUP_SIZE_M, top_k, compute_type, NUM_EXPERTS, ACTIVATION,
            GATE_SOFTCAP, UP_SOFTCAP,
        )


@triton.jit(do_not_specialize=["num_valid_tokens"])
def _w13_swiglu_direct_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    expert_ids_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    num_valid_tokens,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    top_k: tl.constexpr,
    compute_type: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr = 0,
    ACTIVATION: tl.constexpr = 0,
    GATE_SOFTCAP: tl.constexpr = 0.0,
    UP_SOFTCAP: tl.constexpr = 0.0,
):
    """Single-slot direct W13+gated GEMM for tiny decode batches (no sort)."""
    num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
    pid = tl.program_id(0).to(tl.int64)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m >= num_valid_tokens:
        return
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64) - EXPERT_OFFSET
    if off_experts < 0 or off_experts >= NUM_EXPERTS:
        return
    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    row_mask = offs == 0
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    offs_bn = offs_cn
    offs_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
    tok = pid_m // top_k
    a_ptrs = a_ptr + (offs[:, None] * 0 + tok * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs_gate = (
        b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    )
    b_ptrs_up = b_ptrs_gate + N * stride_bn
    acc_gate = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    acc_up = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_SIZE_K):
        a = tl.load(a_ptrs, mask=row_mask[:, None], other=0.0)
        b_gate = tl.load(b_ptrs_gate)
        b_up = tl.load(b_ptrs_up)
        acc_gate += tl.dot(a, b_gate)
        acc_up += tl.dot(a, b_up)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs_gate += BLOCK_SIZE_K * stride_bk
        b_ptrs_up += BLOCK_SIZE_K * stride_bk
    if ACTIVATION == 0:
        out = _swiglu_quack_exact_bf16(acc_gate, acc_up, compute_type)
    elif ACTIVATION == 1:
        out = _geglu_quack_exact_bf16(acc_gate, acc_up, compute_type)
    else:
        out = _situ_quack_exact_bf16(acc_gate, acc_up, compute_type, GATE_SOFTCAP, UP_SOFTCAP)
    c_ptrs = c_ptr + (offs[:, None] * 0 + pid_m * stride_cm + offs_cn[None, :] * stride_cn)
    tl.store(c_ptrs, out, mask=row_mask[:, None])


@triton.jit(do_not_specialize=["num_valid_tokens"])
def _w2_direct_kernel(
    a_ptr,
    b_ptr,
    c_ptr,
    expert_ids_ptr,
    N: tl.constexpr,
    K: tl.constexpr,
    num_valid_tokens,
    stride_am: tl.constexpr,
    stride_ak: tl.constexpr,
    stride_be: tl.constexpr,
    stride_bk: tl.constexpr,
    stride_bn: tl.constexpr,
    stride_cm: tl.constexpr,
    stride_cn: tl.constexpr,
    BLOCK_SIZE_M: tl.constexpr,
    BLOCK_SIZE_N: tl.constexpr,
    BLOCK_SIZE_K: tl.constexpr,
    compute_type: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr = 0,
):
    """Single-slot direct W2 GEMM for tiny decode batches (no sort)."""
    num_pid_n: tl.constexpr = N // BLOCK_SIZE_N
    pid = tl.program_id(0).to(tl.int64)
    pid_m = pid // num_pid_n
    pid_n = pid % num_pid_n
    if pid_m >= num_valid_tokens:
        return
    off_experts = tl.load(expert_ids_ptr + pid_m).to(tl.int64) - EXPERT_OFFSET
    if off_experts < 0 or off_experts >= NUM_EXPERTS:
        return
    offs = tl.arange(0, BLOCK_SIZE_M).to(tl.int64)
    row_mask = offs == 0
    offs_cn = pid_n * BLOCK_SIZE_N + tl.arange(0, BLOCK_SIZE_N).to(tl.int64)
    offs_bn = offs_cn
    offs_k = tl.arange(0, BLOCK_SIZE_K).to(tl.int64)
    a_ptrs = a_ptr + (offs[:, None] * 0 + pid_m * stride_am + offs_k[None, :] * stride_ak)
    b_ptrs = b_ptr + off_experts * stride_be + (offs_k[:, None] * stride_bk + offs_bn[None, :] * stride_bn)
    acc = tl.zeros((BLOCK_SIZE_M, BLOCK_SIZE_N), dtype=tl.float32)
    for _ in range(0, K // BLOCK_SIZE_K):
        a = tl.load(a_ptrs, mask=row_mask[:, None], other=0.0)
        b = tl.load(b_ptrs)
        acc += tl.dot(a, b)
        a_ptrs += BLOCK_SIZE_K * stride_ak
        b_ptrs += BLOCK_SIZE_K * stride_bk
    c_ptrs = c_ptr + (offs[:, None] * 0 + pid_m * stride_cm + offs_cn[None, :] * stride_cn)
    tl.store(c_ptrs, acc.to(compute_type), mask=row_mask[:, None])


# ---------------------------------------------------------------------------
# Deterministic slot-ordered FP32 combine kernels (K=10; K=8 in triton_sort)
# ---------------------------------------------------------------------------


@triton.jit
def _wcomb_k10_1d_kernel(
    Sorted,
    Inverse,
    Weights,
    Output,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr = False,
):
    token = tl.program_id(0).to(tl.int64)
    inv_base = token * 10
    i0 = tl.load(Inverse + inv_base + 0).to(tl.int64)
    i1 = tl.load(Inverse + inv_base + 1).to(tl.int64)
    i2 = tl.load(Inverse + inv_base + 2).to(tl.int64)
    i3 = tl.load(Inverse + inv_base + 3).to(tl.int64)
    i4 = tl.load(Inverse + inv_base + 4).to(tl.int64)
    i5 = tl.load(Inverse + inv_base + 5).to(tl.int64)
    i6 = tl.load(Inverse + inv_base + 6).to(tl.int64)
    i7 = tl.load(Inverse + inv_base + 7).to(tl.int64)
    i8 = tl.load(Inverse + inv_base + 8).to(tl.int64)
    i9 = tl.load(Inverse + inv_base + 9).to(tl.int64)
    w0 = tl.load(Weights + inv_base + 0).to(tl.float32)
    w1 = tl.load(Weights + inv_base + 1).to(tl.float32)
    w2 = tl.load(Weights + inv_base + 2).to(tl.float32)
    w3 = tl.load(Weights + inv_base + 3).to(tl.float32)
    w4 = tl.load(Weights + inv_base + 4).to(tl.float32)
    w5 = tl.load(Weights + inv_base + 5).to(tl.float32)
    w6 = tl.load(Weights + inv_base + 6).to(tl.float32)
    w7 = tl.load(Weights + inv_base + 7).to(tl.float32)
    w8 = tl.load(Weights + inv_base + 8).to(tl.float32)
    w9 = tl.load(Weights + inv_base + 9).to(tl.float32)
    z0 = tl.zeros_like(i0)
    r0 = tl.where(i0 >= 0, i0, z0) * H
    r1 = tl.where(i1 >= 0, i1, z0) * H
    r2 = tl.where(i2 >= 0, i2, z0) * H
    r3 = tl.where(i3 >= 0, i3, z0) * H
    r4 = tl.where(i4 >= 0, i4, z0) * H
    r5 = tl.where(i5 >= 0, i5, z0) * H
    r6 = tl.where(i6 >= 0, i6, z0) * H
    r7 = tl.where(i7 >= 0, i7, z0) * H
    r8 = tl.where(i8 >= 0, i8, z0) * H
    r9 = tl.where(i9 >= 0, i9, z0) * H
    for h_tile in tl.static_range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        if UNMASKED_H:
            v0 = tl.load(Sorted + r0 + col64, mask=(i0 >= 0), other=0.0).to(tl.float32) * w0
            v4 = tl.load(Sorted + r4 + col64, mask=(i4 >= 0), other=0.0).to(tl.float32) * w4
            v1 = tl.load(Sorted + r1 + col64, mask=(i1 >= 0), other=0.0).to(tl.float32) * w1
            v5 = tl.load(Sorted + r5 + col64, mask=(i5 >= 0), other=0.0).to(tl.float32) * w5
            v2 = tl.load(Sorted + r2 + col64, mask=(i2 >= 0), other=0.0).to(tl.float32) * w2
            v6 = tl.load(Sorted + r6 + col64, mask=(i6 >= 0), other=0.0).to(tl.float32) * w6
            v3 = tl.load(Sorted + r3 + col64, mask=(i3 >= 0), other=0.0).to(tl.float32) * w3
            v7 = tl.load(Sorted + r7 + col64, mask=(i7 >= 0), other=0.0).to(tl.float32) * w7
            v8 = tl.load(Sorted + r8 + col64, mask=(i8 >= 0), other=0.0).to(tl.float32) * w8
            v9 = tl.load(Sorted + r9 + col64, mask=(i9 >= 0), other=0.0).to(tl.float32) * w9
        else:
            mask = col < H
            v0 = tl.load(Sorted + r0 + col64, mask=mask & (i0 >= 0), other=0.0).to(tl.float32) * w0
            v4 = tl.load(Sorted + r4 + col64, mask=mask & (i4 >= 0), other=0.0).to(tl.float32) * w4
            v1 = tl.load(Sorted + r1 + col64, mask=mask & (i1 >= 0), other=0.0).to(tl.float32) * w1
            v5 = tl.load(Sorted + r5 + col64, mask=mask & (i5 >= 0), other=0.0).to(tl.float32) * w5
            v2 = tl.load(Sorted + r2 + col64, mask=mask & (i2 >= 0), other=0.0).to(tl.float32) * w2
            v6 = tl.load(Sorted + r6 + col64, mask=mask & (i6 >= 0), other=0.0).to(tl.float32) * w6
            v3 = tl.load(Sorted + r3 + col64, mask=mask & (i3 >= 0), other=0.0).to(tl.float32) * w3
            v7 = tl.load(Sorted + r7 + col64, mask=mask & (i7 >= 0), other=0.0).to(tl.float32) * w7
            v8 = tl.load(Sorted + r8 + col64, mask=mask & (i8 >= 0), other=0.0).to(tl.float32) * w8
            v9 = tl.load(Sorted + r9 + col64, mask=mask & (i9 >= 0), other=0.0).to(tl.float32) * w9
        total = (((v0 + v4) + (v1 + v5)) + ((v2 + v6) + (v3 + v7))) + (v8 + v9)
        total = tl.where(total == 0, 0.0, total)
        if UNMASKED_H:
            tl.store(Output + token * H + col64, total.to(Output.dtype.element_ty))
        else:
            tl.store(Output + token * H + col64, total.to(Output.dtype.element_ty), mask=mask)


@triton.jit
def _fast_wsum_k10_kernel(
    X, W, Ids, Y, H: tl.constexpr, NUM_EXPERTS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr, BLOCK_H: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)
    mask = col < H
    base = row * (10 * H) + col
    wbase = row * 10
    e0 = tl.load(Ids + wbase + 0) - EXPERT_OFFSET
    e4 = tl.load(Ids + wbase + 4) - EXPERT_OFFSET
    e1 = tl.load(Ids + wbase + 1) - EXPERT_OFFSET
    e5 = tl.load(Ids + wbase + 5) - EXPERT_OFFSET
    e2 = tl.load(Ids + wbase + 2) - EXPERT_OFFSET
    e6 = tl.load(Ids + wbase + 6) - EXPERT_OFFSET
    e3 = tl.load(Ids + wbase + 3) - EXPERT_OFFSET
    e7 = tl.load(Ids + wbase + 7) - EXPERT_OFFSET
    e8 = tl.load(Ids + wbase + 8) - EXPERT_OFFSET
    e9 = tl.load(Ids + wbase + 9) - EXPERT_OFFSET
    w0 = tl.load(W + wbase + 0).to(tl.float32)
    w4 = tl.load(W + wbase + 4).to(tl.float32)
    w1 = tl.load(W + wbase + 1).to(tl.float32)
    w5 = tl.load(W + wbase + 5).to(tl.float32)
    w2 = tl.load(W + wbase + 2).to(tl.float32)
    w6 = tl.load(W + wbase + 6).to(tl.float32)
    w3 = tl.load(W + wbase + 3).to(tl.float32)
    w7 = tl.load(W + wbase + 7).to(tl.float32)
    w8 = tl.load(W + wbase + 8).to(tl.float32)
    w9 = tl.load(W + wbase + 9).to(tl.float32)
    v0 = tl.load(X + base, mask=mask & (e0 >= 0) & (e0 < NUM_EXPERTS), other=0.0).to(tl.float32) * w0
    v4 = tl.load(X + base + 4 * H, mask=mask & (e4 >= 0) & (e4 < NUM_EXPERTS), other=0.0).to(tl.float32) * w4
    v1 = tl.load(X + base + H, mask=mask & (e1 >= 0) & (e1 < NUM_EXPERTS), other=0.0).to(tl.float32) * w1
    v5 = tl.load(X + base + 5 * H, mask=mask & (e5 >= 0) & (e5 < NUM_EXPERTS), other=0.0).to(tl.float32) * w5
    v2 = tl.load(X + base + 2 * H, mask=mask & (e2 >= 0) & (e2 < NUM_EXPERTS), other=0.0).to(tl.float32) * w2
    v6 = tl.load(X + base + 6 * H, mask=mask & (e6 >= 0) & (e6 < NUM_EXPERTS), other=0.0).to(tl.float32) * w6
    v3 = tl.load(X + base + 3 * H, mask=mask & (e3 >= 0) & (e3 < NUM_EXPERTS), other=0.0).to(tl.float32) * w3
    v7 = tl.load(X + base + 7 * H, mask=mask & (e7 >= 0) & (e7 < NUM_EXPERTS), other=0.0).to(tl.float32) * w7
    v8 = tl.load(X + base + 8 * H, mask=mask & (e8 >= 0) & (e8 < NUM_EXPERTS), other=0.0).to(tl.float32) * w8
    v9 = tl.load(X + base + 9 * H, mask=mask & (e9 >= 0) & (e9 < NUM_EXPERTS), other=0.0).to(tl.float32) * w9
    total = (((v0 + v4) + (v1 + v5)) + ((v2 + v6) + (v3 + v7))) + (v8 + v9)
    total = tl.where(total == 0, 0.0, total)
    tl.store(Y + row * H + col, total.to(Y.dtype.element_ty), mask=mask)


@triton.jit
def _fast_wsum_k10_1d_kernel(
    X, W, Ids, Y, H: tl.constexpr, NUM_EXPERTS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr, BLOCK_H: tl.constexpr,
    USE_PDL: tl.constexpr = False,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    wbase = row * 10
    e0 = tl.load(Ids + wbase + 0) - EXPERT_OFFSET
    e4 = tl.load(Ids + wbase + 4) - EXPERT_OFFSET
    e1 = tl.load(Ids + wbase + 1) - EXPERT_OFFSET
    e5 = tl.load(Ids + wbase + 5) - EXPERT_OFFSET
    e2 = tl.load(Ids + wbase + 2) - EXPERT_OFFSET
    e6 = tl.load(Ids + wbase + 6) - EXPERT_OFFSET
    e3 = tl.load(Ids + wbase + 3) - EXPERT_OFFSET
    e7 = tl.load(Ids + wbase + 7) - EXPERT_OFFSET
    e8 = tl.load(Ids + wbase + 8) - EXPERT_OFFSET
    e9 = tl.load(Ids + wbase + 9) - EXPERT_OFFSET
    w0 = tl.load(W + wbase + 0).to(tl.float32)
    w4 = tl.load(W + wbase + 4).to(tl.float32)
    w1 = tl.load(W + wbase + 1).to(tl.float32)
    w5 = tl.load(W + wbase + 5).to(tl.float32)
    w2 = tl.load(W + wbase + 2).to(tl.float32)
    w6 = tl.load(W + wbase + 6).to(tl.float32)
    w3 = tl.load(W + wbase + 3).to(tl.float32)
    w7 = tl.load(W + wbase + 7).to(tl.float32)
    w8 = tl.load(W + wbase + 8).to(tl.float32)
    w9 = tl.load(W + wbase + 9).to(tl.float32)
    m0 = (e0 >= 0) & (e0 < NUM_EXPERTS)
    m4 = (e4 >= 0) & (e4 < NUM_EXPERTS)
    m1 = (e1 >= 0) & (e1 < NUM_EXPERTS)
    m5 = (e5 >= 0) & (e5 < NUM_EXPERTS)
    m2 = (e2 >= 0) & (e2 < NUM_EXPERTS)
    m6 = (e6 >= 0) & (e6 < NUM_EXPERTS)
    m3 = (e3 >= 0) & (e3 < NUM_EXPERTS)
    m7 = (e7 >= 0) & (e7 < NUM_EXPERTS)
    m8 = (e8 >= 0) & (e8 < NUM_EXPERTS)
    m9 = (e9 >= 0) & (e9 < NUM_EXPERTS)
    row_base = row * (10 * H)
    for h_tile in tl.static_range(H // BLOCK_H):
        col = (h_tile * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
        base = row_base + col
        v0 = tl.load(X + base, mask=m0, other=0.0).to(tl.float32) * w0
        v4 = tl.load(X + base + 4 * H, mask=m4, other=0.0).to(tl.float32) * w4
        v1 = tl.load(X + base + H, mask=m1, other=0.0).to(tl.float32) * w1
        v5 = tl.load(X + base + 5 * H, mask=m5, other=0.0).to(tl.float32) * w5
        v2 = tl.load(X + base + 2 * H, mask=m2, other=0.0).to(tl.float32) * w2
        v6 = tl.load(X + base + 6 * H, mask=m6, other=0.0).to(tl.float32) * w6
        v3 = tl.load(X + base + 3 * H, mask=m3, other=0.0).to(tl.float32) * w3
        v7 = tl.load(X + base + 7 * H, mask=m7, other=0.0).to(tl.float32) * w7
        v8 = tl.load(X + base + 8 * H, mask=m8, other=0.0).to(tl.float32) * w8
        v9 = tl.load(X + base + 9 * H, mask=m9, other=0.0).to(tl.float32) * w9
        total = (((v0 + v4) + (v1 + v5)) + ((v2 + v6) + (v3 + v7))) + (v8 + v9)
        total = tl.where(total == 0, 0.0, total)
        tl.store(Y + row * H + col, total.to(Y.dtype.element_ty))


@triton.jit
def _ep4_k10_compact_reduce(
    x0, x4, x1, x5, x2, x6, x3, x7, x8, x9,
    w0, w4, w1, w5, w2, w6, w3, w7, w8, w9,
    o0, o4, o1, o5, o2, o6, o3, o7, o8, o9,
    same_04, same_15, same_26, same_37, same_89, a_own, b_own,
    Shared4, row_off, mask, M, H: tl.constexpr, BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr, UNMASKED_H: tl.constexpr,
):
    """Exact 0-ULP 4-leaf EP4 reduction tree via scalar owner branching (zero q0..q3 spills)."""
    zeros = tl.zeros((BLOCK_H,), dtype=tl.float32)
    s0 = zeros
    s1 = zeros
    s2 = zeros
    s3 = zeros

    v0 = x0.to(tl.float32) * w0
    v4 = x4.to(tl.float32) * w4
    if same_04:
        p = v0 + v4
        if o0 == 0:
            s0 = p
        elif o0 == 1:
            s1 = p
        elif o0 == 2:
            s2 = p
        else:
            s3 = p
    else:
        if o0 == 0:
            s0 = v0
        elif o0 == 1:
            s1 = v0
        elif o0 == 2:
            s2 = v0
        elif o0 == 3:
            s3 = v0
        if o4 == 0:
            s0 = v4
        elif o4 == 1:
            s1 = v4
        elif o4 == 2:
            s2 = v4
        elif o4 == 3:
            s3 = v4

    v1 = x1.to(tl.float32) * w1
    v5 = x5.to(tl.float32) * w5
    if same_15:
        p = v1 + v5
        if o1 == 0:
            s0 = s0 + p
        elif o1 == 1:
            s1 = s1 + p
        elif o1 == 2:
            s2 = s2 + p
        else:
            s3 = s3 + p
    else:
        if o1 == 0:
            s0 = s0 + v1
        elif o1 == 1:
            s1 = s1 + v1
        elif o1 == 2:
            s2 = s2 + v1
        elif o1 == 3:
            s3 = s3 + v1
        if o5 == 0:
            s0 = s0 + v5
        elif o5 == 1:
            s1 = s1 + v5
        elif o5 == 2:
            s2 = s2 + v5
        elif o5 == 3:
            s3 = s3 + v5

    v2 = x2.to(tl.float32) * w2
    v6 = x6.to(tl.float32) * w6
    a_val = v2 + v6 if same_26 else v2
    b_val = v6

    v3 = x3.to(tl.float32) * w3
    v7 = x7.to(tl.float32) * w7
    if same_37:
        p = v3 + v7
        if o3 == a_own:
            a_val = a_val + p
        elif o3 == b_own:
            b_val = b_val + p
        elif o3 == 0:
            s0 = s0 + p
        elif o3 == 1:
            s1 = s1 + p
        elif o3 == 2:
            s2 = s2 + p
        else:
            s3 = s3 + p
    else:
        if o3 >= 0:
            if o3 == a_own:
                a_val = a_val + v3
            elif o3 == b_own:
                b_val = b_val + v3
            elif o3 == 0:
                s0 = s0 + v3
            elif o3 == 1:
                s1 = s1 + v3
            elif o3 == 2:
                s2 = s2 + v3
            else:
                s3 = s3 + v3
        if o7 >= 0:
            if o7 == a_own:
                a_val = a_val + v7
            elif o7 == b_own:
                b_val = b_val + v7
            elif o7 == 0:
                s0 = s0 + v7
            elif o7 == 1:
                s1 = s1 + v7
            elif o7 == 2:
                s2 = s2 + v7
            else:
                s3 = s3 + v7

    if a_own == 0:
        s0 = s0 + a_val
    elif a_own == 1:
        s1 = s1 + a_val
    elif a_own == 2:
        s2 = s2 + a_val
    elif a_own == 3:
        s3 = s3 + a_val
    if b_own == 0:
        s0 = s0 + b_val
    elif b_own == 1:
        s1 = s1 + b_val
    elif b_own == 2:
        s2 = s2 + b_val
    elif b_own == 3:
        s3 = s3 + b_val

    v8 = x8.to(tl.float32) * w8
    v9 = x9.to(tl.float32) * w9
    if same_89:
        p = v8 + v9
        if o8 == 0:
            s0 = s0 + p
        elif o8 == 1:
            s1 = s1 + p
        elif o8 == 2:
            s2 = s2 + p
        else:
            s3 = s3 + p
    else:
        if o8 == 0:
            s0 = s0 + v8
        elif o8 == 1:
            s1 = s1 + v8
        elif o8 == 2:
            s2 = s2 + v8
        elif o8 == 3:
            s3 = s3 + v8
        if o9 == 0:
            s0 = s0 + v9
        elif o9 == 1:
            s1 = s1 + v9
        elif o9 == 2:
            s2 = s2 + v9
        elif o9 == 3:
            s3 = s3 + v9

    l0 = tl.where(s0 == 0, 0.0, s0).to(tl.bfloat16)
    l1 = tl.where(s1 == 0, 0.0, s1).to(tl.bfloat16)
    l2 = tl.where(s2 == 0, 0.0, s2).to(tl.bfloat16)
    l3 = tl.where(s3 == 0, 0.0, s3).to(tl.bfloat16)

    if HAS_SHARED:
        plane = tl.full((), M, tl.int64) * H
        if UNMASKED_H:
            sh0 = tl.load(Shared4 + row_off).to(tl.float32)
            sh1 = tl.load(Shared4 + plane + row_off).to(tl.float32)
            sh2 = tl.load(Shared4 + 2 * plane + row_off).to(tl.float32)
            sh3 = tl.load(Shared4 + 3 * plane + row_off).to(tl.float32)
        else:
            sh0 = tl.load(Shared4 + row_off, mask=mask, other=0.0).to(tl.float32)
            sh1 = tl.load(Shared4 + plane + row_off, mask=mask, other=0.0).to(tl.float32)
            sh2 = tl.load(Shared4 + 2 * plane + row_off, mask=mask, other=0.0).to(tl.float32)
            sh3 = tl.load(Shared4 + 3 * plane + row_off, mask=mask, other=0.0).to(tl.float32)
        l0 = (l0.to(tl.float32) + sh0).to(tl.bfloat16)
        l1 = (l1.to(tl.float32) + sh1).to(tl.bfloat16)
        l2 = (l2.to(tl.float32) + sh2).to(tl.bfloat16)
        l3 = (l3.to(tl.float32) + sh3).to(tl.bfloat16)

    p01 = (l0.to(tl.float32) + l1.to(tl.float32)).to(tl.bfloat16)
    p23 = (l2.to(tl.float32) + l3.to(tl.float32)).to(tl.bfloat16)
    return (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _ep8_k10_compact_reduce(
    x0, x4, x1, x5, x2, x6, x3, x7, x8, x9,
    w0, w4, w1, w5, w2, w6, w3, w7, w8, w9,
    o0, o4, o1, o5, o2, o6, o3, o7, o8, o9,
    same_04, same_15, same_26, same_37, same_89, a_own, b_own,
    SharedLeaves, row_off, mask, M, H: tl.constexpr, BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr, UNMASKED_H: tl.constexpr,
):
    """Exact 0-ULP 8-leaf EP8 3-level reduction tree via scalar owner branching."""
    zeros = tl.zeros((BLOCK_H,), dtype=tl.float32)
    s0 = zeros
    s1 = zeros
    s2 = zeros
    s3 = zeros
    s4 = zeros
    s5 = zeros
    s6 = zeros
    s7 = zeros

    v0 = x0.to(tl.float32) * w0
    v4 = x4.to(tl.float32) * w4
    if same_04:
        p = v0 + v4
        if o0 == 0:
            s0 = p
        elif o0 == 1:
            s1 = p
        elif o0 == 2:
            s2 = p
        elif o0 == 3:
            s3 = p
        elif o0 == 4:
            s4 = p
        elif o0 == 5:
            s5 = p
        elif o0 == 6:
            s6 = p
        else:
            s7 = p
    else:
        if o0 == 0:
            s0 = v0
        elif o0 == 1:
            s1 = v0
        elif o0 == 2:
            s2 = v0
        elif o0 == 3:
            s3 = v0
        elif o0 == 4:
            s4 = v0
        elif o0 == 5:
            s5 = v0
        elif o0 == 6:
            s6 = v0
        elif o0 == 7:
            s7 = v0
        if o4 == 0:
            s0 = v4
        elif o4 == 1:
            s1 = v4
        elif o4 == 2:
            s2 = v4
        elif o4 == 3:
            s3 = v4
        elif o4 == 4:
            s4 = v4
        elif o4 == 5:
            s5 = v4
        elif o4 == 6:
            s6 = v4
        elif o4 == 7:
            s7 = v4

    v1 = x1.to(tl.float32) * w1
    v5 = x5.to(tl.float32) * w5
    if same_15:
        p = v1 + v5
        if o1 == 0:
            s0 = s0 + p
        elif o1 == 1:
            s1 = s1 + p
        elif o1 == 2:
            s2 = s2 + p
        elif o1 == 3:
            s3 = s3 + p
        elif o1 == 4:
            s4 = s4 + p
        elif o1 == 5:
            s5 = s5 + p
        elif o1 == 6:
            s6 = s6 + p
        else:
            s7 = s7 + p
    else:
        if o1 == 0:
            s0 = s0 + v1
        elif o1 == 1:
            s1 = s1 + v1
        elif o1 == 2:
            s2 = s2 + v1
        elif o1 == 3:
            s3 = s3 + v1
        elif o1 == 4:
            s4 = s4 + v1
        elif o1 == 5:
            s5 = s5 + v1
        elif o1 == 6:
            s6 = s6 + v1
        elif o1 == 7:
            s7 = s7 + v1
        if o5 == 0:
            s0 = s0 + v5
        elif o5 == 1:
            s1 = s1 + v5
        elif o5 == 2:
            s2 = s2 + v5
        elif o5 == 3:
            s3 = s3 + v5
        elif o5 == 4:
            s4 = s4 + v5
        elif o5 == 5:
            s5 = s5 + v5
        elif o5 == 6:
            s6 = s6 + v5
        elif o5 == 7:
            s7 = s7 + v5

    v2 = x2.to(tl.float32) * w2
    v6 = x6.to(tl.float32) * w6
    a_val = v2 + v6 if same_26 else v2
    b_val = v6

    v3 = x3.to(tl.float32) * w3
    v7 = x7.to(tl.float32) * w7
    if same_37:
        p = v3 + v7
        if o3 == a_own:
            a_val = a_val + p
        elif o3 == b_own:
            b_val = b_val + p
        elif o3 == 0:
            s0 = s0 + p
        elif o3 == 1:
            s1 = s1 + p
        elif o3 == 2:
            s2 = s2 + p
        elif o3 == 3:
            s3 = s3 + p
        elif o3 == 4:
            s4 = s4 + p
        elif o3 == 5:
            s5 = s5 + p
        elif o3 == 6:
            s6 = s6 + p
        else:
            s7 = s7 + p
    else:
        if o3 >= 0:
            if o3 == a_own:
                a_val = a_val + v3
            elif o3 == b_own:
                b_val = b_val + v3
            elif o3 == 0:
                s0 = s0 + v3
            elif o3 == 1:
                s1 = s1 + v3
            elif o3 == 2:
                s2 = s2 + v3
            elif o3 == 3:
                s3 = s3 + v3
            elif o3 == 4:
                s4 = s4 + v3
            elif o3 == 5:
                s5 = s5 + v3
            elif o3 == 6:
                s6 = s6 + v3
            else:
                s7 = s7 + v3
        if o7 >= 0:
            if o7 == a_own:
                a_val = a_val + v7
            elif o7 == b_own:
                b_val = b_val + v7
            elif o7 == 0:
                s0 = s0 + v7
            elif o7 == 1:
                s1 = s1 + v7
            elif o7 == 2:
                s2 = s2 + v7
            elif o7 == 3:
                s3 = s3 + v7
            elif o7 == 4:
                s4 = s4 + v7
            elif o7 == 5:
                s5 = s5 + v7
            elif o7 == 6:
                s6 = s6 + v7
            else:
                s7 = s7 + v7

    if a_own == 0:
        s0 = s0 + a_val
    elif a_own == 1:
        s1 = s1 + a_val
    elif a_own == 2:
        s2 = s2 + a_val
    elif a_own == 3:
        s3 = s3 + a_val
    elif a_own == 4:
        s4 = s4 + a_val
    elif a_own == 5:
        s5 = s5 + a_val
    elif a_own == 6:
        s6 = s6 + a_val
    elif a_own == 7:
        s7 = s7 + a_val
    if b_own == 0:
        s0 = s0 + b_val
    elif b_own == 1:
        s1 = s1 + b_val
    elif b_own == 2:
        s2 = s2 + b_val
    elif b_own == 3:
        s3 = s3 + b_val
    elif b_own == 4:
        s4 = s4 + b_val
    elif b_own == 5:
        s5 = s5 + b_val
    elif b_own == 6:
        s6 = s6 + b_val
    elif b_own == 7:
        s7 = s7 + b_val

    v8 = x8.to(tl.float32) * w8
    v9 = x9.to(tl.float32) * w9
    if same_89:
        p = v8 + v9
        if o8 == 0:
            s0 = s0 + p
        elif o8 == 1:
            s1 = s1 + p
        elif o8 == 2:
            s2 = s2 + p
        elif o8 == 3:
            s3 = s3 + p
        elif o8 == 4:
            s4 = s4 + p
        elif o8 == 5:
            s5 = s5 + p
        elif o8 == 6:
            s6 = s6 + p
        else:
            s7 = s7 + p
    else:
        if o8 == 0:
            s0 = s0 + v8
        elif o8 == 1:
            s1 = s1 + v8
        elif o8 == 2:
            s2 = s2 + v8
        elif o8 == 3:
            s3 = s3 + v8
        elif o8 == 4:
            s4 = s4 + v8
        elif o8 == 5:
            s5 = s5 + v8
        elif o8 == 6:
            s6 = s6 + v8
        elif o8 == 7:
            s7 = s7 + v8
        if o9 == 0:
            s0 = s0 + v9
        elif o9 == 1:
            s1 = s1 + v9
        elif o9 == 2:
            s2 = s2 + v9
        elif o9 == 3:
            s3 = s3 + v9
        elif o9 == 4:
            s4 = s4 + v9
        elif o9 == 5:
            s5 = s5 + v9
        elif o9 == 6:
            s6 = s6 + v9
        elif o9 == 7:
            s7 = s7 + v9

    plane = tl.full((), M, tl.int64) * H

    l0 = tl.where(s0 == 0, 0.0, s0).to(tl.bfloat16)
    l1 = tl.where(s1 == 0, 0.0, s1).to(tl.bfloat16)
    if HAS_SHARED:
        if UNMASKED_H:
            sh0 = tl.load(SharedLeaves + row_off).to(tl.float32)
            sh1 = tl.load(SharedLeaves + plane + row_off).to(tl.float32)
        else:
            sh0 = tl.load(SharedLeaves + row_off, mask=mask, other=0.0).to(tl.float32)
            sh1 = tl.load(SharedLeaves + plane + row_off, mask=mask, other=0.0).to(tl.float32)
        l0 = (l0.to(tl.float32) + sh0).to(tl.bfloat16)
        l1 = (l1.to(tl.float32) + sh1).to(tl.bfloat16)
    p01 = (l0.to(tl.float32) + l1.to(tl.float32)).to(tl.bfloat16)

    l2 = tl.where(s2 == 0, 0.0, s2).to(tl.bfloat16)
    l3 = tl.where(s3 == 0, 0.0, s3).to(tl.bfloat16)
    if HAS_SHARED:
        if UNMASKED_H:
            sh2 = tl.load(SharedLeaves + 2 * plane + row_off).to(tl.float32)
            sh3 = tl.load(SharedLeaves + 3 * plane + row_off).to(tl.float32)
        else:
            sh2 = tl.load(SharedLeaves + 2 * plane + row_off, mask=mask, other=0.0).to(tl.float32)
            sh3 = tl.load(SharedLeaves + 3 * plane + row_off, mask=mask, other=0.0).to(tl.float32)
        l2 = (l2.to(tl.float32) + sh2).to(tl.bfloat16)
        l3 = (l3.to(tl.float32) + sh3).to(tl.bfloat16)
    p23 = (l2.to(tl.float32) + l3.to(tl.float32)).to(tl.bfloat16)
    q03 = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)

    l4 = tl.where(s4 == 0, 0.0, s4).to(tl.bfloat16)
    l5 = tl.where(s5 == 0, 0.0, s5).to(tl.bfloat16)
    if HAS_SHARED:
        if UNMASKED_H:
            sh4 = tl.load(SharedLeaves + 4 * plane + row_off).to(tl.float32)
            sh5 = tl.load(SharedLeaves + 5 * plane + row_off).to(tl.float32)
        else:
            sh4 = tl.load(SharedLeaves + 4 * plane + row_off, mask=mask, other=0.0).to(tl.float32)
            sh5 = tl.load(SharedLeaves + 5 * plane + row_off, mask=mask, other=0.0).to(tl.float32)
        l4 = (l4.to(tl.float32) + sh4).to(tl.bfloat16)
        l5 = (l5.to(tl.float32) + sh5).to(tl.bfloat16)
    p45 = (l4.to(tl.float32) + l5.to(tl.float32)).to(tl.bfloat16)

    l6 = tl.where(s6 == 0, 0.0, s6).to(tl.bfloat16)
    l7 = tl.where(s7 == 0, 0.0, s7).to(tl.bfloat16)
    if HAS_SHARED:
        if UNMASKED_H:
            sh6 = tl.load(SharedLeaves + 6 * plane + row_off).to(tl.float32)
            sh7 = tl.load(SharedLeaves + 7 * plane + row_off).to(tl.float32)
        else:
            sh6 = tl.load(SharedLeaves + 6 * plane + row_off, mask=mask, other=0.0).to(tl.float32)
            sh7 = tl.load(SharedLeaves + 7 * plane + row_off, mask=mask, other=0.0).to(tl.float32)
        l6 = (l6.to(tl.float32) + sh6).to(tl.bfloat16)
        l7 = (l7.to(tl.float32) + sh7).to(tl.bfloat16)
    p67 = (l6.to(tl.float32) + l7.to(tl.float32)).to(tl.bfloat16)
    q47 = (p45.to(tl.float32) + p67.to(tl.float32)).to(tl.bfloat16)

    return (q03.to(tl.float32) + q47.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _ep_tree_k10_compact_reduce(
    x0, x4, x1, x5, x2, x6, x3, x7, x8, x9,
    w0, w4, w1, w5, w2, w6, w3, w7, w8, w9,
    o0, o4, o1, o5, o2, o6, o3, o7, o8, o9,
    same_04, same_15, same_26, same_37, same_89, a_own, b_own,
    SharedLeaves, row_off, mask, M, H: tl.constexpr, BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr, UNMASKED_H: tl.constexpr,
    VIRTUAL_EP: tl.constexpr = 4,
):
    if VIRTUAL_EP == 4:
        return _ep4_k10_compact_reduce(
            x0, x4, x1, x5, x2, x6, x3, x7, x8, x9,
            w0, w4, w1, w5, w2, w6, w3, w7, w8, w9,
            o0, o4, o1, o5, o2, o6, o3, o7, o8, o9,
            same_04, same_15, same_26, same_37, same_89, a_own, b_own,
            SharedLeaves, row_off, mask, M, H, BLOCK_H, HAS_SHARED, UNMASKED_H,
        )
    return _ep8_k10_compact_reduce(
        x0, x4, x1, x5, x2, x6, x3, x7, x8, x9,
        w0, w4, w1, w5, w2, w6, w3, w7, w8, w9,
        o0, o4, o1, o5, o2, o6, o3, o7, o8, o9,
        same_04, same_15, same_26, same_37, same_89, a_own, b_own,
        SharedLeaves, row_off, mask, M, H, BLOCK_H, HAS_SHARED, UNMASKED_H,
    )


@triton.jit
def _ep_leaf_bucket(eid, in_range, EXPERTS_PER_LEAF: tl.constexpr):
    if EXPERTS_PER_LEAF == 128:
        return tl.where(in_range, eid >> 7, -1)
    if EXPERTS_PER_LEAF == 64:
        return tl.where(in_range, eid >> 6, -1)
    return tl.where(in_range, eid // EXPERTS_PER_LEAF, -1)


@triton.jit(do_not_specialize=["num_tokens"])
def _wcomb_k8_ep_tree_kernel(
    y_ptr,
    inv_perm_ptr,
    ids_ptr,
    w_ptr,
    out_ptr,
    num_tokens,
    H: tl.constexpr,
    E_TOTAL: tl.constexpr,
    VIRTUAL_EP: tl.constexpr,
    HAS_INV_PERM: tl.constexpr,
    BLOCK_H: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    EXPERT_OFFSET: tl.constexpr = 0,
):
    """Exact K=8 routed MoE virtual-EP leaf combine matching SM100 FP8 CuTe + SymmP2P.

    Within each virtual EP leaf ``r in 0..VIRTUAL_EP-1`` (experts
    ``[EXPERT_OFFSET + r*E_per_leaf, EXPERT_OFFSET + (r+1)*E_per_leaf)``),
    accumulates slots in the exact left-associative pairwise order of
    ``kernels/common/fp8/moe.py``:
        ``(((s0 + s4) + (s1 + s5)) + (s2 + s6)) + (s3 + s7)``
    with ``enable_fp_fusion=False`` (strict IEEE-754 ``mul_rn`` / ``add_rn``),
    normalizes ``-0.0 -> +0.0``, rounds each leaf to BF16, and reduces leaves in
    canonical SymmP2P binary-tree order.
    """
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    tok = tl.program_id(0).to(tl.int64)
    if tok >= num_tokens:
        return
    h_blk = tl.program_id(1).to(tl.int64)
    col = h_blk * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    h_mask = col < H

    base = tok * 8
    e0 = tl.load(ids_ptr + base + 0)
    e1 = tl.load(ids_ptr + base + 1)
    e2 = tl.load(ids_ptr + base + 2)
    e3 = tl.load(ids_ptr + base + 3)
    e4 = tl.load(ids_ptr + base + 4)
    e5 = tl.load(ids_ptr + base + 5)
    e6 = tl.load(ids_ptr + base + 6)
    e7 = tl.load(ids_ptr + base + 7)
    if EXPERT_OFFSET != 0:
        e0 = e0 - EXPERT_OFFSET
        e1 = e1 - EXPERT_OFFSET
        e2 = e2 - EXPERT_OFFSET
        e3 = e3 - EXPERT_OFFSET
        e4 = e4 - EXPERT_OFFSET
        e5 = e5 - EXPERT_OFFSET
        e6 = e6 - EXPERT_OFFSET
        e7 = e7 - EXPERT_OFFSET

    v0 = (e0 >= 0) & (e0 < E_TOTAL)
    v1 = (e1 >= 0) & (e1 < E_TOTAL)
    v2 = (e2 >= 0) & (e2 < E_TOTAL)
    v3 = (e3 >= 0) & (e3 < E_TOTAL)
    v4 = (e4 >= 0) & (e4 < E_TOTAL)
    v5 = (e5 >= 0) & (e5 < E_TOTAL)
    v6 = (e6 >= 0) & (e6 < E_TOTAL)
    v7 = (e7 >= 0) & (e7 < E_TOTAL)

    if HAS_INV_PERM:
        r0 = tl.load(inv_perm_ptr + base + 0).to(tl.int64)
        r1 = tl.load(inv_perm_ptr + base + 1).to(tl.int64)
        r2 = tl.load(inv_perm_ptr + base + 2).to(tl.int64)
        r3 = tl.load(inv_perm_ptr + base + 3).to(tl.int64)
        r4 = tl.load(inv_perm_ptr + base + 4).to(tl.int64)
        r5 = tl.load(inv_perm_ptr + base + 5).to(tl.int64)
        r6 = tl.load(inv_perm_ptr + base + 6).to(tl.int64)
        r7 = tl.load(inv_perm_ptr + base + 7).to(tl.int64)
        v0 = v0 & (r0 >= 0)
        v1 = v1 & (r1 >= 0)
        v2 = v2 & (r2 >= 0)
        v3 = v3 & (r3 >= 0)
        v4 = v4 & (r4 >= 0)
        v5 = v5 & (r5 >= 0)
        v6 = v6 & (r6 >= 0)
        v7 = v7 & (r7 >= 0)
        r0 = tl.where(v0, r0, 0)
        r1 = tl.where(v1, r1, 0)
        r2 = tl.where(v2, r2, 0)
        r3 = tl.where(v3, r3, 0)
        r4 = tl.where(v4, r4, 0)
        r5 = tl.where(v5, r5, 0)
        r6 = tl.where(v6, r6, 0)
        r7 = tl.where(v7, r7, 0)
    else:
        r0 = base + 0
        r1 = base + 1
        r2 = base + 2
        r3 = base + 3
        r4 = base + 4
        r5 = base + 5
        r6 = base + 6
        r7 = base + 7

    e_per_leaf: tl.constexpr = E_TOTAL // VIRTUAL_EP
    l0 = _ep_leaf_bucket(e0, v0, e_per_leaf)
    l1 = _ep_leaf_bucket(e1, v1, e_per_leaf)
    l2 = _ep_leaf_bucket(e2, v2, e_per_leaf)
    l3 = _ep_leaf_bucket(e3, v3, e_per_leaf)
    l4 = _ep_leaf_bucket(e4, v4, e_per_leaf)
    l5 = _ep_leaf_bucket(e5, v5, e_per_leaf)
    l6 = _ep_leaf_bucket(e6, v6, e_per_leaf)
    l7 = _ep_leaf_bucket(e7, v7, e_per_leaf)

    w0 = tl.where(v0, tl.load(w_ptr + base + 0).to(tl.float32), 0.0)
    w1 = tl.where(v1, tl.load(w_ptr + base + 1).to(tl.float32), 0.0)
    w2 = tl.where(v2, tl.load(w_ptr + base + 2).to(tl.float32), 0.0)
    w3 = tl.where(v3, tl.load(w_ptr + base + 3).to(tl.float32), 0.0)
    w4 = tl.where(v4, tl.load(w_ptr + base + 4).to(tl.float32), 0.0)
    w5 = tl.where(v5, tl.load(w_ptr + base + 5).to(tl.float32), 0.0)
    w6 = tl.where(v6, tl.load(w_ptr + base + 6).to(tl.float32), 0.0)
    w7 = tl.where(v7, tl.load(w_ptr + base + 7).to(tl.float32), 0.0)

    x0 = tl.load(y_ptr + r0 * H + col, mask=h_mask & v0, other=0.0).to(tl.float32)
    x1 = tl.load(y_ptr + r1 * H + col, mask=h_mask & v1, other=0.0).to(tl.float32)
    x2 = tl.load(y_ptr + r2 * H + col, mask=h_mask & v2, other=0.0).to(tl.float32)
    x3 = tl.load(y_ptr + r3 * H + col, mask=h_mask & v3, other=0.0).to(tl.float32)
    x4 = tl.load(y_ptr + r4 * H + col, mask=h_mask & v4, other=0.0).to(tl.float32)
    x5 = tl.load(y_ptr + r5 * H + col, mask=h_mask & v5, other=0.0).to(tl.float32)
    x6 = tl.load(y_ptr + r6 * H + col, mask=h_mask & v6, other=0.0).to(tl.float32)
    x7 = tl.load(y_ptr + r7 * H + col, mask=h_mask & v7, other=0.0).to(tl.float32)

    p0 = x0 * w0
    p1 = x1 * w1
    p2 = x2 * w2
    p3 = x3 * w3
    p4 = x4 * w4
    p5 = x5 * w5
    p6 = x6 * w6
    p7 = x7 * w7

    z = tl.zeros((BLOCK_H,), dtype=tl.float32)

    # Leaf 0
    t = tl.where(l0 == 0, p0, z) + tl.where(l4 == 0, p4, z)
    t = t + (tl.where(l1 == 0, p1, z) + tl.where(l5 == 0, p5, z))
    t = t + (tl.where(l2 == 0, p2, z) + tl.where(l6 == 0, p6, z))
    t = t + (tl.where(l3 == 0, p3, z) + tl.where(l7 == 0, p7, z))
    b0 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

    # Leaf 1
    t = tl.where(l0 == 1, p0, z) + tl.where(l4 == 1, p4, z)
    t = t + (tl.where(l1 == 1, p1, z) + tl.where(l5 == 1, p5, z))
    t = t + (tl.where(l2 == 1, p2, z) + tl.where(l6 == 1, p6, z))
    t = t + (tl.where(l3 == 1, p3, z) + tl.where(l7 == 1, p7, z))
    b1 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

    res = (b0 + b1).to(tl.bfloat16)

    if VIRTUAL_EP >= 4:
        # Leaf 2
        t = tl.where(l0 == 2, p0, z) + tl.where(l4 == 2, p4, z)
        t = t + (tl.where(l1 == 2, p1, z) + tl.where(l5 == 2, p5, z))
        t = t + (tl.where(l2 == 2, p2, z) + tl.where(l6 == 2, p6, z))
        t = t + (tl.where(l3 == 2, p3, z) + tl.where(l7 == 2, p7, z))
        b2 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        # Leaf 3
        t = tl.where(l0 == 3, p0, z) + tl.where(l4 == 3, p4, z)
        t = t + (tl.where(l1 == 3, p1, z) + tl.where(l5 == 3, p5, z))
        t = t + (tl.where(l2 == 3, p2, z) + tl.where(l6 == 3, p6, z))
        t = t + (tl.where(l3 == 3, p3, z) + tl.where(l7 == 3, p7, z))
        b3 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        res = (res + (b2 + b3).to(tl.bfloat16)).to(tl.bfloat16)

    if VIRTUAL_EP == 8:
        # Leaf 4
        t = tl.where(l0 == 4, p0, z) + tl.where(l4 == 4, p4, z)
        t = t + (tl.where(l1 == 4, p1, z) + tl.where(l5 == 4, p5, z))
        t = t + (tl.where(l2 == 4, p2, z) + tl.where(l6 == 4, p6, z))
        t = t + (tl.where(l3 == 4, p3, z) + tl.where(l7 == 4, p7, z))
        b4 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        # Leaf 5
        t = tl.where(l0 == 5, p0, z) + tl.where(l4 == 5, p4, z)
        t = t + (tl.where(l1 == 5, p1, z) + tl.where(l5 == 5, p5, z))
        t = t + (tl.where(l2 == 5, p2, z) + tl.where(l6 == 5, p6, z))
        t = t + (tl.where(l3 == 5, p3, z) + tl.where(l7 == 5, p7, z))
        b5 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        # Leaf 6
        t = tl.where(l0 == 6, p0, z) + tl.where(l4 == 6, p4, z)
        t = t + (tl.where(l1 == 6, p1, z) + tl.where(l5 == 6, p5, z))
        t = t + (tl.where(l2 == 6, p2, z) + tl.where(l6 == 6, p6, z))
        t = t + (tl.where(l3 == 6, p3, z) + tl.where(l7 == 6, p7, z))
        b6 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        # Leaf 7
        t = tl.where(l0 == 7, p0, z) + tl.where(l4 == 7, p4, z)
        t = t + (tl.where(l1 == 7, p1, z) + tl.where(l5 == 7, p5, z))
        t = t + (tl.where(l2 == 7, p2, z) + tl.where(l6 == 7, p6, z))
        t = t + (tl.where(l3 == 7, p3, z) + tl.where(l7 == 7, p7, z))
        b7 = tl.where(t == 0.0, 0.0, t).to(tl.bfloat16)

        hi = ((b4 + b5).to(tl.bfloat16) + (b6 + b7).to(tl.bfloat16)).to(tl.bfloat16)
        res = (res + hi).to(tl.bfloat16)

    tl.store(out_ptr + tok * H + col, res.to(out_ptr.dtype.element_ty), mask=h_mask)


@triton.jit(do_not_specialize=["M"])
def _wcomb_k10_ep_tree_1d_kernel(
    Sorted,
    Inverse,
    Ids,
    Weights,
    SharedLeaves,
    Output,
    M,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    UNMASKED_H: tl.constexpr = False,
    NUM_EXPERTS: tl.constexpr = 512,
    VIRTUAL_EP: tl.constexpr = 4,
):
    token = tl.program_id(0).to(tl.int64)
    inv_base = token * 10
    i0 = tl.load(Inverse + inv_base + 0).to(tl.int64)
    i4 = tl.load(Inverse + inv_base + 4).to(tl.int64)
    i1 = tl.load(Inverse + inv_base + 1).to(tl.int64)
    i5 = tl.load(Inverse + inv_base + 5).to(tl.int64)
    i2 = tl.load(Inverse + inv_base + 2).to(tl.int64)
    i6 = tl.load(Inverse + inv_base + 6).to(tl.int64)
    i3 = tl.load(Inverse + inv_base + 3).to(tl.int64)
    i7 = tl.load(Inverse + inv_base + 7).to(tl.int64)
    i8 = tl.load(Inverse + inv_base + 8).to(tl.int64)
    i9 = tl.load(Inverse + inv_base + 9).to(tl.int64)

    e0 = tl.load(Ids + inv_base + 0)
    e4 = tl.load(Ids + inv_base + 4)
    e1 = tl.load(Ids + inv_base + 1)
    e5 = tl.load(Ids + inv_base + 5)
    e2 = tl.load(Ids + inv_base + 2)
    e6 = tl.load(Ids + inv_base + 6)
    e3 = tl.load(Ids + inv_base + 3)
    e7 = tl.load(Ids + inv_base + 7)
    e8 = tl.load(Ids + inv_base + 8)
    e9 = tl.load(Ids + inv_base + 9)

    experts_per_leaf = NUM_EXPERTS // VIRTUAL_EP
    o0 = _ep_leaf_bucket(e0, (e0 >= 0) & (e0 < NUM_EXPERTS) & (i0 >= 0), experts_per_leaf)
    o4 = _ep_leaf_bucket(e4, (e4 >= 0) & (e4 < NUM_EXPERTS) & (i4 >= 0), experts_per_leaf)
    o1 = _ep_leaf_bucket(e1, (e1 >= 0) & (e1 < NUM_EXPERTS) & (i1 >= 0), experts_per_leaf)
    o5 = _ep_leaf_bucket(e5, (e5 >= 0) & (e5 < NUM_EXPERTS) & (i5 >= 0), experts_per_leaf)
    o2 = _ep_leaf_bucket(e2, (e2 >= 0) & (e2 < NUM_EXPERTS) & (i2 >= 0), experts_per_leaf)
    o6 = _ep_leaf_bucket(e6, (e6 >= 0) & (e6 < NUM_EXPERTS) & (i6 >= 0), experts_per_leaf)
    o3 = _ep_leaf_bucket(e3, (e3 >= 0) & (e3 < NUM_EXPERTS) & (i3 >= 0), experts_per_leaf)
    o7 = _ep_leaf_bucket(e7, (e7 >= 0) & (e7 < NUM_EXPERTS) & (i7 >= 0), experts_per_leaf)
    o8 = _ep_leaf_bucket(e8, (e8 >= 0) & (e8 < NUM_EXPERTS) & (i8 >= 0), experts_per_leaf)
    o9 = _ep_leaf_bucket(e9, (e9 >= 0) & (e9 < NUM_EXPERTS) & (i9 >= 0), experts_per_leaf)

    w0 = tl.load(Weights + inv_base + 0).to(tl.float32)
    w4 = tl.load(Weights + inv_base + 4).to(tl.float32)
    w1 = tl.load(Weights + inv_base + 1).to(tl.float32)
    w5 = tl.load(Weights + inv_base + 5).to(tl.float32)
    w2 = tl.load(Weights + inv_base + 2).to(tl.float32)
    w6 = tl.load(Weights + inv_base + 6).to(tl.float32)
    w3 = tl.load(Weights + inv_base + 3).to(tl.float32)
    w7 = tl.load(Weights + inv_base + 7).to(tl.float32)
    w8 = tl.load(Weights + inv_base + 8).to(tl.float32)
    w9 = tl.load(Weights + inv_base + 9).to(tl.float32)

    z0 = tl.zeros_like(i0)
    r0_off = tl.where(o0 >= 0, i0, z0) * H
    r4_off = tl.where(o4 >= 0, i4, z0) * H
    r1_off = tl.where(o1 >= 0, i1, z0) * H
    r5_off = tl.where(o5 >= 0, i5, z0) * H
    r2_off = tl.where(o2 >= 0, i2, z0) * H
    r6_off = tl.where(o6 >= 0, i6, z0) * H
    r3_off = tl.where(o3 >= 0, i3, z0) * H
    r7_off = tl.where(o7 >= 0, i7, z0) * H
    r8_off = tl.where(o8 >= 0, i8, z0) * H
    r9_off = tl.where(o9 >= 0, i9, z0) * H

    same_04 = (o0 == o4) & (o0 >= 0)
    same_15 = (o1 == o5) & (o1 >= 0)
    same_26 = (o2 == o6) & (o2 >= 0)
    same_37 = (o3 == o7) & (o3 >= 0)
    same_89 = (o8 == o9) & (o8 >= 0)
    a_own = o2
    b_own = tl.where(same_26, -1, o6)

    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        row_off = token * H + col64
        mask = col < H
        if UNMASKED_H:
            x0 = tl.load(Sorted + r0_off + col64, mask=o0 >= 0, other=0.0)
            x4 = tl.load(Sorted + r4_off + col64, mask=o4 >= 0, other=0.0)
            x1 = tl.load(Sorted + r1_off + col64, mask=o1 >= 0, other=0.0)
            x5 = tl.load(Sorted + r5_off + col64, mask=o5 >= 0, other=0.0)
            x2 = tl.load(Sorted + r2_off + col64, mask=o2 >= 0, other=0.0)
            x6 = tl.load(Sorted + r6_off + col64, mask=o6 >= 0, other=0.0)
            x3 = tl.load(Sorted + r3_off + col64, mask=o3 >= 0, other=0.0)
            x7 = tl.load(Sorted + r7_off + col64, mask=o7 >= 0, other=0.0)
            x8 = tl.load(Sorted + r8_off + col64, mask=o8 >= 0, other=0.0)
            x9 = tl.load(Sorted + r9_off + col64, mask=o9 >= 0, other=0.0)
        else:
            x0 = tl.load(Sorted + r0_off + col64, mask=mask & (o0 >= 0), other=0.0)
            x4 = tl.load(Sorted + r4_off + col64, mask=mask & (o4 >= 0), other=0.0)
            x1 = tl.load(Sorted + r1_off + col64, mask=mask & (o1 >= 0), other=0.0)
            x5 = tl.load(Sorted + r5_off + col64, mask=mask & (o5 >= 0), other=0.0)
            x2 = tl.load(Sorted + r2_off + col64, mask=mask & (o2 >= 0), other=0.0)
            x6 = tl.load(Sorted + r6_off + col64, mask=mask & (o6 >= 0), other=0.0)
            x3 = tl.load(Sorted + r3_off + col64, mask=mask & (o3 >= 0), other=0.0)
            x7 = tl.load(Sorted + r7_off + col64, mask=mask & (o7 >= 0), other=0.0)
            x8 = tl.load(Sorted + r8_off + col64, mask=mask & (o8 >= 0), other=0.0)
            x9 = tl.load(Sorted + r9_off + col64, mask=mask & (o9 >= 0), other=0.0)
        res = _ep_tree_k10_compact_reduce(
            x0, x4, x1, x5, x2, x6, x3, x7, x8, x9,
            w0, w4, w1, w5, w2, w6, w3, w7, w8, w9,
            o0, o4, o1, o5, o2, o6, o3, o7, o8, o9,
            same_04, same_15, same_26, same_37, same_89, a_own, b_own,
            SharedLeaves, row_off, mask, M, H, BLOCK_H, HAS_SHARED, UNMASKED_H,
            VIRTUAL_EP=VIRTUAL_EP,
        )
        if UNMASKED_H:
            tl.store(Output + row_off, res.to(Output.dtype.element_ty))
        else:
            tl.store(Output + row_off, res.to(Output.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M"])
def _fast_wsum_k10_ep_tree_compact_1d_kernel(
    X,
    W,
    Ids,
    SharedLeaves,
    Y,
    M,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    UNMASKED_H: tl.constexpr = False,
    USE_PDL: tl.constexpr = False,
    NUM_EXPERTS: tl.constexpr = 512,
    VIRTUAL_EP: tl.constexpr = 4,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    wbase = row * 10
    e0 = tl.load(Ids + wbase + 0)
    e4 = tl.load(Ids + wbase + 4)
    e1 = tl.load(Ids + wbase + 1)
    e5 = tl.load(Ids + wbase + 5)
    e2 = tl.load(Ids + wbase + 2)
    e6 = tl.load(Ids + wbase + 6)
    e3 = tl.load(Ids + wbase + 3)
    e7 = tl.load(Ids + wbase + 7)
    e8 = tl.load(Ids + wbase + 8)
    e9 = tl.load(Ids + wbase + 9)
    experts_per_leaf = NUM_EXPERTS // VIRTUAL_EP
    o0 = _ep_leaf_bucket(e0, (e0 >= 0) & (e0 < NUM_EXPERTS), experts_per_leaf)
    o4 = _ep_leaf_bucket(e4, (e4 >= 0) & (e4 < NUM_EXPERTS), experts_per_leaf)
    o1 = _ep_leaf_bucket(e1, (e1 >= 0) & (e1 < NUM_EXPERTS), experts_per_leaf)
    o5 = _ep_leaf_bucket(e5, (e5 >= 0) & (e5 < NUM_EXPERTS), experts_per_leaf)
    o2 = _ep_leaf_bucket(e2, (e2 >= 0) & (e2 < NUM_EXPERTS), experts_per_leaf)
    o6 = _ep_leaf_bucket(e6, (e6 >= 0) & (e6 < NUM_EXPERTS), experts_per_leaf)
    o3 = _ep_leaf_bucket(e3, (e3 >= 0) & (e3 < NUM_EXPERTS), experts_per_leaf)
    o7 = _ep_leaf_bucket(e7, (e7 >= 0) & (e7 < NUM_EXPERTS), experts_per_leaf)
    o8 = _ep_leaf_bucket(e8, (e8 >= 0) & (e8 < NUM_EXPERTS), experts_per_leaf)
    o9 = _ep_leaf_bucket(e9, (e9 >= 0) & (e9 < NUM_EXPERTS), experts_per_leaf)
    w0 = tl.load(W + wbase + 0).to(tl.float32)
    w4 = tl.load(W + wbase + 4).to(tl.float32)
    w1 = tl.load(W + wbase + 1).to(tl.float32)
    w5 = tl.load(W + wbase + 5).to(tl.float32)
    w2 = tl.load(W + wbase + 2).to(tl.float32)
    w6 = tl.load(W + wbase + 6).to(tl.float32)
    w3 = tl.load(W + wbase + 3).to(tl.float32)
    w7 = tl.load(W + wbase + 7).to(tl.float32)
    w8 = tl.load(W + wbase + 8).to(tl.float32)
    w9 = tl.load(W + wbase + 9).to(tl.float32)

    same_04 = (o0 == o4) & (o0 >= 0)
    same_15 = (o1 == o5) & (o1 >= 0)
    same_26 = (o2 == o6) & (o2 >= 0)
    same_37 = (o3 == o7) & (o3 >= 0)
    same_89 = (o8 == o9) & (o8 >= 0)
    a_own = o2
    b_own = tl.where(same_26, -1, o6)
    row_base = row * (10 * H)

    for h_tile in range(triton.cdiv(H, BLOCK_H)):
        col = h_tile * BLOCK_H + tl.arange(0, BLOCK_H)
        col64 = col.to(tl.int64)
        base = row_base + col64
        row_off = row * H + col64
        mask = col < H
        if UNMASKED_H:
            x0 = tl.load(X + base, mask=o0 >= 0, other=0.0)
            x4 = tl.load(X + base + 4 * H, mask=o4 >= 0, other=0.0)
            x1 = tl.load(X + base + H, mask=o1 >= 0, other=0.0)
            x5 = tl.load(X + base + 5 * H, mask=o5 >= 0, other=0.0)
            x2 = tl.load(X + base + 2 * H, mask=o2 >= 0, other=0.0)
            x6 = tl.load(X + base + 6 * H, mask=o6 >= 0, other=0.0)
            x3 = tl.load(X + base + 3 * H, mask=o3 >= 0, other=0.0)
            x7 = tl.load(X + base + 7 * H, mask=o7 >= 0, other=0.0)
            x8 = tl.load(X + base + 8 * H, mask=o8 >= 0, other=0.0)
            x9 = tl.load(X + base + 9 * H, mask=o9 >= 0, other=0.0)
        else:
            x0 = tl.load(X + base, mask=mask & (o0 >= 0), other=0.0)
            x4 = tl.load(X + base + 4 * H, mask=mask & (o4 >= 0), other=0.0)
            x1 = tl.load(X + base + H, mask=mask & (o1 >= 0), other=0.0)
            x5 = tl.load(X + base + 5 * H, mask=mask & (o5 >= 0), other=0.0)
            x2 = tl.load(X + base + 2 * H, mask=mask & (o2 >= 0), other=0.0)
            x6 = tl.load(X + base + 6 * H, mask=mask & (o6 >= 0), other=0.0)
            x3 = tl.load(X + base + 3 * H, mask=mask & (o3 >= 0), other=0.0)
            x7 = tl.load(X + base + 7 * H, mask=mask & (o7 >= 0), other=0.0)
            x8 = tl.load(X + base + 8 * H, mask=mask & (o8 >= 0), other=0.0)
            x9 = tl.load(X + base + 9 * H, mask=mask & (o9 >= 0), other=0.0)
        res = _ep_tree_k10_compact_reduce(
            x0, x4, x1, x5, x2, x6, x3, x7, x8, x9,
            w0, w4, w1, w5, w2, w6, w3, w7, w8, w9,
            o0, o4, o1, o5, o2, o6, o3, o7, o8, o9,
            same_04, same_15, same_26, same_37, same_89, a_own, b_own,
            SharedLeaves, row_off, mask, M, H, BLOCK_H, HAS_SHARED, UNMASKED_H,
            VIRTUAL_EP=VIRTUAL_EP,
        )
        if UNMASKED_H:
            tl.store(Y + row_off, res.to(Y.dtype.element_ty))
        else:
            tl.store(Y + row_off, res.to(Y.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["M"])
def _fast_wsum_k10_ep_tree_kernel(
    X,
    W,
    Ids,
    SharedLeaves,
    Y,
    M,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_SHARED: tl.constexpr,
    USE_PDL: tl.constexpr = False,
    NUM_EXPERTS: tl.constexpr = 512,
    VIRTUAL_EP: tl.constexpr = 4,
):
    if USE_PDL:
        tl.extra.cuda.gdc_wait()
    row = tl.program_id(0).to(tl.int64)
    col = tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H).to(tl.int64)
    mask = col < H
    base = row * (10 * H) + col
    wbase = row * 10
    e0 = tl.load(Ids + wbase + 0)
    e4 = tl.load(Ids + wbase + 4)
    e1 = tl.load(Ids + wbase + 1)
    e5 = tl.load(Ids + wbase + 5)
    e2 = tl.load(Ids + wbase + 2)
    e6 = tl.load(Ids + wbase + 6)
    e3 = tl.load(Ids + wbase + 3)
    e7 = tl.load(Ids + wbase + 7)
    e8 = tl.load(Ids + wbase + 8)
    e9 = tl.load(Ids + wbase + 9)
    experts_per_leaf = NUM_EXPERTS // VIRTUAL_EP
    o0 = _ep_leaf_bucket(e0, (e0 >= 0) & (e0 < NUM_EXPERTS), experts_per_leaf)
    o4 = _ep_leaf_bucket(e4, (e4 >= 0) & (e4 < NUM_EXPERTS), experts_per_leaf)
    o1 = _ep_leaf_bucket(e1, (e1 >= 0) & (e1 < NUM_EXPERTS), experts_per_leaf)
    o5 = _ep_leaf_bucket(e5, (e5 >= 0) & (e5 < NUM_EXPERTS), experts_per_leaf)
    o2 = _ep_leaf_bucket(e2, (e2 >= 0) & (e2 < NUM_EXPERTS), experts_per_leaf)
    o6 = _ep_leaf_bucket(e6, (e6 >= 0) & (e6 < NUM_EXPERTS), experts_per_leaf)
    o3 = _ep_leaf_bucket(e3, (e3 >= 0) & (e3 < NUM_EXPERTS), experts_per_leaf)
    o7 = _ep_leaf_bucket(e7, (e7 >= 0) & (e7 < NUM_EXPERTS), experts_per_leaf)
    o8 = _ep_leaf_bucket(e8, (e8 >= 0) & (e8 < NUM_EXPERTS), experts_per_leaf)
    o9 = _ep_leaf_bucket(e9, (e9 >= 0) & (e9 < NUM_EXPERTS), experts_per_leaf)
    w0 = tl.load(W + wbase + 0).to(tl.float32)
    w4 = tl.load(W + wbase + 4).to(tl.float32)
    w1 = tl.load(W + wbase + 1).to(tl.float32)
    w5 = tl.load(W + wbase + 5).to(tl.float32)
    w2 = tl.load(W + wbase + 2).to(tl.float32)
    w6 = tl.load(W + wbase + 6).to(tl.float32)
    w3 = tl.load(W + wbase + 3).to(tl.float32)
    w7 = tl.load(W + wbase + 7).to(tl.float32)
    w8 = tl.load(W + wbase + 8).to(tl.float32)
    w9 = tl.load(W + wbase + 9).to(tl.float32)
    row_off = row * H + col

    if VIRTUAL_EP == 4:
        wy0 = tl.load(X + base, mask=mask & (o0 >= 0), other=0.0).to(tl.float32) * w0
        wy4 = tl.load(X + base + 4 * H, mask=mask & (o4 >= 0), other=0.0).to(tl.float32) * w4
        s0 = tl.where(o0 == 0, wy0, 0.0) + tl.where(o4 == 0, wy4, 0.0)
        s1 = tl.where(o0 == 1, wy0, 0.0) + tl.where(o4 == 1, wy4, 0.0)
        s2 = tl.where(o0 == 2, wy0, 0.0) + tl.where(o4 == 2, wy4, 0.0)
        s3 = tl.where(o0 == 3, wy0, 0.0) + tl.where(o4 == 3, wy4, 0.0)

        wy1 = tl.load(X + base + H, mask=mask & (o1 >= 0), other=0.0).to(tl.float32) * w1
        wy5 = tl.load(X + base + 5 * H, mask=mask & (o5 >= 0), other=0.0).to(tl.float32) * w5
        s0 = s0 + (tl.where(o1 == 0, wy1, 0.0) + tl.where(o5 == 0, wy5, 0.0))
        s1 = s1 + (tl.where(o1 == 1, wy1, 0.0) + tl.where(o5 == 1, wy5, 0.0))
        s2 = s2 + (tl.where(o1 == 2, wy1, 0.0) + tl.where(o5 == 2, wy5, 0.0))
        s3 = s3 + (tl.where(o1 == 3, wy1, 0.0) + tl.where(o5 == 3, wy5, 0.0))

        wy2 = tl.load(X + base + 2 * H, mask=mask & (o2 >= 0), other=0.0).to(tl.float32) * w2
        wy6 = tl.load(X + base + 6 * H, mask=mask & (o6 >= 0), other=0.0).to(tl.float32) * w6
        q0 = tl.where(o2 == 0, wy2, 0.0) + tl.where(o6 == 0, wy6, 0.0)
        q1 = tl.where(o2 == 1, wy2, 0.0) + tl.where(o6 == 1, wy6, 0.0)
        q2 = tl.where(o2 == 2, wy2, 0.0) + tl.where(o6 == 2, wy6, 0.0)
        q3 = tl.where(o2 == 3, wy2, 0.0) + tl.where(o6 == 3, wy6, 0.0)

        wy3 = tl.load(X + base + 3 * H, mask=mask & (o3 >= 0), other=0.0).to(tl.float32) * w3
        wy7 = tl.load(X + base + 7 * H, mask=mask & (o7 >= 0), other=0.0).to(tl.float32) * w7
        s0 = s0 + (q0 + (tl.where(o3 == 0, wy3, 0.0) + tl.where(o7 == 0, wy7, 0.0)))
        s1 = s1 + (q1 + (tl.where(o3 == 1, wy3, 0.0) + tl.where(o7 == 1, wy7, 0.0)))
        s2 = s2 + (q2 + (tl.where(o3 == 2, wy3, 0.0) + tl.where(o7 == 2, wy7, 0.0)))
        s3 = s3 + (q3 + (tl.where(o3 == 3, wy3, 0.0) + tl.where(o7 == 3, wy7, 0.0)))

        wy8 = tl.load(X + base + 8 * H, mask=mask & (o8 >= 0), other=0.0).to(tl.float32) * w8
        wy9 = tl.load(X + base + 9 * H, mask=mask & (o9 >= 0), other=0.0).to(tl.float32) * w9
        s0 = s0 + (tl.where(o8 == 0, wy8, 0.0) + tl.where(o9 == 0, wy9, 0.0))
        s1 = s1 + (tl.where(o8 == 1, wy8, 0.0) + tl.where(o9 == 1, wy9, 0.0))
        s2 = s2 + (tl.where(o8 == 2, wy8, 0.0) + tl.where(o9 == 2, wy9, 0.0))
        s3 = s3 + (tl.where(o8 == 3, wy8, 0.0) + tl.where(o9 == 3, wy9, 0.0))

        l0 = tl.where(s0 == 0, 0.0, s0).to(tl.bfloat16)
        l1 = tl.where(s1 == 0, 0.0, s1).to(tl.bfloat16)
        l2 = tl.where(s2 == 0, 0.0, s2).to(tl.bfloat16)
        l3 = tl.where(s3 == 0, 0.0, s3).to(tl.bfloat16)
        if HAS_SHARED:
            plane = tl.full((), M, tl.int64) * H
            sh0 = tl.load(SharedLeaves + row_off, mask=mask, other=0.0).to(tl.float32)
            sh1 = tl.load(SharedLeaves + plane + row_off, mask=mask, other=0.0).to(tl.float32)
            sh2 = tl.load(SharedLeaves + 2 * plane + row_off, mask=mask, other=0.0).to(tl.float32)
            sh3 = tl.load(SharedLeaves + 3 * plane + row_off, mask=mask, other=0.0).to(tl.float32)
            l0 = (l0.to(tl.float32) + sh0).to(tl.bfloat16)
            l1 = (l1.to(tl.float32) + sh1).to(tl.bfloat16)
            l2 = (l2.to(tl.float32) + sh2).to(tl.bfloat16)
            l3 = (l3.to(tl.float32) + sh3).to(tl.bfloat16)
        p01 = (l0.to(tl.float32) + l1.to(tl.float32)).to(tl.bfloat16)
        p23 = (l2.to(tl.float32) + l3.to(tl.float32)).to(tl.bfloat16)
        res = (p01.to(tl.float32) + p23.to(tl.float32)).to(tl.bfloat16)
    else:
        same_04 = (o0 == o4) & (o0 >= 0)
        same_15 = (o1 == o5) & (o1 >= 0)
        same_26 = (o2 == o6) & (o2 >= 0)
        same_37 = (o3 == o7) & (o3 >= 0)
        same_89 = (o8 == o9) & (o8 >= 0)
        a_own = o2
        b_own = tl.where(same_26, -1, o6)
        x0 = tl.load(X + base, mask=mask & (o0 >= 0), other=0.0)
        x4 = tl.load(X + base + 4 * H, mask=mask & (o4 >= 0), other=0.0)
        x1 = tl.load(X + base + H, mask=mask & (o1 >= 0), other=0.0)
        x5 = tl.load(X + base + 5 * H, mask=mask & (o5 >= 0), other=0.0)
        x2 = tl.load(X + base + 2 * H, mask=mask & (o2 >= 0), other=0.0)
        x6 = tl.load(X + base + 6 * H, mask=mask & (o6 >= 0), other=0.0)
        x3 = tl.load(X + base + 3 * H, mask=mask & (o3 >= 0), other=0.0)
        x7 = tl.load(X + base + 7 * H, mask=mask & (o7 >= 0), other=0.0)
        x8 = tl.load(X + base + 8 * H, mask=mask & (o8 >= 0), other=0.0)
        x9 = tl.load(X + base + 9 * H, mask=mask & (o9 >= 0), other=0.0)
        res = _ep8_k10_compact_reduce(
            x0, x4, x1, x5, x2, x6, x3, x7, x8, x9,
            w0, w4, w1, w5, w2, w6, w3, w7, w8, w9,
            o0, o4, o1, o5, o2, o6, o3, o7, o8, o9,
            same_04, same_15, same_26, same_37, same_89, a_own, b_own,
            SharedLeaves, row_off, mask, M, H, BLOCK_H, HAS_SHARED, False,
        )
    tl.store(Y + row_off, res.to(Y.dtype.element_ty), mask=mask)


# ---------------------------------------------------------------------------
# Calibrated SM100 QuACK configs & public entry points
# ---------------------------------------------------------------------------


def _quack_sm100_config(
    op: str,
    m: int,
    geom: SM100SwiGLUMoEGeometry,
    *,
    pregathered: bool = False,
):
    is_q38 = geom.hidden == 2560
    is_q38_complete = is_q38 and geom.local_experts >= 512
    if op == "w13":
        if pregathered:
            if is_q38_complete:
                if m <= 2048:
                    return _QuackGemmConfig(
                        tile_m=128, tile_n=128, pingpong=False, is_dynamic_persistent=True,
                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                        use_tma_gather=False,
                    )
                if m <= 24576:
                    return _QuackGemmConfig(
                        tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                        use_tma_gather=False,
                    )
                return _QuackGemmConfig(
                    tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                    use_tma_gather=False,
                )
            if is_q38:
                if m <= 1536:
                    return _QuackGemmConfig(
                        tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                        cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                        use_tma_gather=False,
                    )
                if m <= 4096:
                    return _QuackGemmConfig(
                        tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                        use_tma_gather=False,
                    )
                return _QuackGemmConfig(
                    tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                    use_tma_gather=False,
                )
            if m <= 3072:
                return _QuackGemmConfig(
                    tile_m=128, tile_n=128, pingpong=False, is_dynamic_persistent=False,
                    cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                    use_tma_gather=False,
                )
            if m <= 6144:
                return _QuackGemmConfig(
                    tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                    cluster_m=1, cluster_n=2, max_swizzle_size=8, device_capacity=10,
                    use_tma_gather=False,
                )
            return _QuackGemmConfig(
                tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                use_tma_gather=False,
            )
        if is_q38_complete:
            if m <= 6144:
                return _QuackGemmConfig(
                    tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                    cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                    use_tma_gather=True,
                )
            if m <= 12288:
                return _QuackGemmConfig(
                    tile_m=256, tile_n=512, pingpong=False, is_dynamic_persistent=True,
                    cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                    use_tma_gather=True,
                )
            if m <= 24576:
                return _QuackGemmConfig(
                    tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                    cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                    use_tma_gather=True,
                )
            return _QuackGemmConfig(
                tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                cluster_m=2, cluster_n=1, max_swizzle_size=8,
                device_capacity=10, use_tma_gather=True,
            )
        if is_q38:
            if m <= 6144:
                return _QuackGemmConfig(
                    tile_m=128, tile_n=256, pingpong=True, is_dynamic_persistent=True,
                    cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                    use_tma_gather=True,
                )
            if m <= 24576:
                return _QuackGemmConfig(
                    tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                    cluster_m=1, cluster_n=1, max_swizzle_size=8,
                    device_capacity=10, use_tma_gather=True,
                )
            return _QuackGemmConfig(
                tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                cluster_m=2, cluster_n=1, max_swizzle_size=8,
                device_capacity=10, use_tma_gather=True,
            )
        if m <= 4096:
            return _QuackGemmConfig(
                tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
                use_tma_gather=True,
            )
        if m <= 8192:
            return _QuackGemmConfig(
                tile_m=256, tile_n=512, pingpong=False, is_dynamic_persistent=True,
                cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10,
                use_tma_gather=True,
            )
        return _QuackGemmConfig(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
            cluster_m=2, cluster_n=1, max_swizzle_size=8,
            device_capacity=10, use_tma_gather=True,
        )
    if is_q38_complete:
        if m <= 2048:
            return _QuackGemmConfig(
                tile_m=128, tile_n=128, pingpong=False, is_dynamic_persistent=True,
                cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
            )
        if m <= 6144:
            return _QuackGemmConfig(
                tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                cluster_m=1, cluster_n=2, max_swizzle_size=8, device_capacity=10,
            )
        if m <= 24576:
            return _QuackGemmConfig(
                tile_m=128, tile_n=256, pingpong=False, is_dynamic_persistent=False,
                cluster_m=1, cluster_n=2, max_swizzle_size=8, device_capacity=10,
            )
        return _QuackGemmConfig(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
            cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
        )
    if is_q38:
        if m <= 4096:
            return _QuackGemmConfig(
                tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
                cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
            )
        if m <= 24576:
            return _QuackGemmConfig(
                tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=False,
                cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
            )
        return _QuackGemmConfig(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
            cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
        )
    if m <= 2048:
        return _QuackGemmConfig(
            tile_m=128, tile_n=128, pingpong=False, is_dynamic_persistent=True,
            cluster_m=1, cluster_n=1, max_swizzle_size=8, device_capacity=10,
        )
    if m <= 4096:
        return _QuackGemmConfig(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=False,
            cluster_m=2, cluster_n=1, max_swizzle_size=4, device_capacity=10,
        )
    if m <= 8192:
        return _QuackGemmConfig(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=False,
            cluster_m=2, cluster_n=1, max_swizzle_size=16, device_capacity=10,
        )
    if m <= 16384:
        return _QuackGemmConfig(
            tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=False,
            cluster_m=2, cluster_n=1, max_swizzle_size=4, device_capacity=10,
        )
    return _QuackGemmConfig(
        tile_m=256, tile_n=256, pingpong=False, is_dynamic_persistent=True,
        cluster_m=2, cluster_n=1, max_swizzle_size=8, device_capacity=10,
    )


def infer_geometry(w13: torch.Tensor, w2: torch.Tensor, top_k: int) -> SM100SwiGLUMoEGeometry:
    """Resolve geometry and calibrated cutoff from weight shapes and top_k."""
    local_experts = int(w13.shape[0])
    inter = int(w2.shape[2])
    hidden = int(w2.shape[1])
    if (local_experts, top_k, hidden, inter) == (256, 8, 2048, 512):
        return QWEN35_SM100_MOE
    if (local_experts, top_k, hidden, inter) == (128, 10, 2560, 640):
        return QWEN38_LOCAL_SM100_MOE
    if (local_experts, top_k, hidden, inter) == (512, 10, 2560, 640):
        return QWEN38_COMPLETE_SM100_MOE
    if (local_experts, top_k, hidden, inter) == (48, 8, 4608, 2304):
        return INKLING2_LOCAL_SM100_MOE
    if (local_experts, top_k, hidden, inter) == (384, 8, 4608, 2304):
        return INKLING2_SM100_MOE
    return SM100SwiGLUMoEGeometry(
        hidden=hidden,
        intermediate=inter,
        local_experts=local_experts,
        top_k=top_k,
        quack_cutoff=1024 if local_experts <= 128 else 2048,
    )


SUPPORTED_EP_TREE_LEAVES: tuple[int, ...] = (0, 2, 4, 8)


def _validate_ep_tree_leaves(ep_tree_leaves: int) -> int:
    if isinstance(ep_tree_leaves, bool) or ep_tree_leaves not in SUPPORTED_EP_TREE_LEAVES:
        raise ValueError(
            f"ep_tree_leaves must be in {SUPPORTED_EP_TREE_LEAVES}, got {ep_tree_leaves!r}"
        )
    return int(ep_tree_leaves)


def _ep_tree_1d_launch_cfg(m: int, hidden: int, block_h: int, ep_tree_leaves: int) -> tuple[int, int, bool]:
    if hidden % 256 == 0 and m >= 8192:
        return 256, (1 if ep_tree_leaves == 4 else 2), True
    if hidden % 512 == 0:
        return 512, (2 if ep_tree_leaves == 4 else 4), True
    ep_block_h = min(512, block_h)
    return ep_block_h, 4, (hidden % ep_block_h == 0)


def _validate_ep_tree_combine_args(
    ep_tree_leaves: int,
    shared_leaves: torch.Tensor | None,
    *,
    m: int,
    hidden: int,
    top_k: int,
    num_experts: int,
    expert_offset: int,
    device: torch.device,
    dtype: torch.dtype,
    require_cuda: bool = False,
    supported_top_k: tuple[int, ...] = (8, 10),
    allow_expert_offset: bool = False,
    allow_two_leaves_k8: bool = False,
) -> int:
    leaves = _validate_ep_tree_leaves(ep_tree_leaves)
    if shared_leaves is not None and leaves == 0:
        raise ValueError("shared_leaves requires ep_tree_leaves in (4, 8)")
    if leaves > 0:
        if top_k == 10 and leaves not in (4, 8):
            raise ValueError(f"top_k=10 ep_tree_leaves must be in (0, 4, 8), got {leaves!r}")
        if top_k == 8 and leaves not in ((2, 4, 8) if allow_two_leaves_k8 else (4, 8)):
            raise ValueError(f"top_k=8 ep_tree_leaves must be in (0, 4, 8), got {leaves!r}")
        if (
            top_k not in supported_top_k
            or (not allow_expert_offset and expert_offset != 0)
            or num_experts <= 0
            or num_experts % leaves != 0
        ):
            top_k_req = (
                f"top_k={supported_top_k[0]}"
                if len(supported_top_k) == 1
                else f"top_k in {supported_top_k}"
            )
            raise ValueError(
                f"ep_tree_leaves={leaves} combine requires {top_k_req}, expert_offset=0, "
                f"and num_experts divisible by {leaves}, got top_k={top_k}, "
                f"num_experts={num_experts}, expert_offset={expert_offset}"
            )
        if shared_leaves is not None and top_k != 10:
            raise ValueError("shared_leaves is only supported for top_k=10 ep_tree combine")
        if shared_leaves is not None and (
            shared_leaves.shape != (leaves, m, hidden)
            or shared_leaves.dtype != dtype
            or (require_cuda and not shared_leaves.is_cuda)
            or shared_leaves.device != device
            or not shared_leaves.is_contiguous()
        ):
            raise ValueError(
                f"shared_leaves must be a contiguous [{leaves}, M, H] tensor matching routed"
            )
    return leaves


def _resolve_ep_tree_leaves(
    geom: SM100SwiGLUMoEGeometry,
    expert_offset: int,
    ep_tree_leaves: int | None,
    shared_leaves: torch.Tensor | None,
    m: int,
    device: torch.device,
    dtype: torch.dtype,
) -> int:
    resolved = (
        (
            4
            if (
                geom.local_experts == 512
                and geom.top_k == 10
                and geom.hidden == 2560
                and expert_offset == 0
            )
            else 0
        )
        if ep_tree_leaves is None
        else _validate_ep_tree_leaves(ep_tree_leaves)
    )
    return _validate_ep_tree_combine_args(
        resolved,
        shared_leaves,
        m=m,
        hidden=geom.hidden,
        top_k=geom.top_k,
        num_experts=geom.local_experts,
        expert_offset=expert_offset,
        device=device,
        dtype=dtype,
        require_cuda=True,
        supported_top_k=(8, 10),
        allow_expert_offset=(geom.top_k == 8),
    )


_PREGATHER_MAX_X_BYTES = 96 * 1024 * 1024  # Pin X in B200 126 MiB L2 during sorted pre-gather.
_PREGATHER_EVICT_OUT_BYTES = 110 * 1024 * 1024  # Keep Out warm in L2 for W13 when <= 110 MiB.
_PREGATHER_Q35_MAX_OUT_BYTES = 136 * 1024 * 1024  # Q35 (H=2048, K=8): cap pre-gather at M<=4096 (Out<=128 MiB).


@triton.jit(do_not_specialize=["M"])
def _scatter_x_by_token_k8_kernel(
    X,
    Inverse,
    Out,
    M,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
):
    tok = tl.program_id(0).to(tl.int64)
    inv_base = tok * 8
    d0 = tl.load(Inverse + inv_base + 0).to(tl.int64)
    d1 = tl.load(Inverse + inv_base + 1).to(tl.int64)
    d2 = tl.load(Inverse + inv_base + 2).to(tl.int64)
    d3 = tl.load(Inverse + inv_base + 3).to(tl.int64)
    d4 = tl.load(Inverse + inv_base + 4).to(tl.int64)
    d5 = tl.load(Inverse + inv_base + 5).to(tl.int64)
    d6 = tl.load(Inverse + inv_base + 6).to(tl.int64)
    d7 = tl.load(Inverse + inv_base + 7).to(tl.int64)
    offs = tl.arange(0, BLOCK_H).to(tl.int64)
    xb = X + tok * H
    for h0 in tl.static_range(0, H, BLOCK_H):
        col = h0 + offs
        if UNMASKED_H:
            v = tl.load(xb + col, eviction_policy="evict_first")
            if d0 >= 0: tl.store(Out + d0 * H + col, v)
            if d1 >= 0: tl.store(Out + d1 * H + col, v)
            if d2 >= 0: tl.store(Out + d2 * H + col, v)
            if d3 >= 0: tl.store(Out + d3 * H + col, v)
            if d4 >= 0: tl.store(Out + d4 * H + col, v)
            if d5 >= 0: tl.store(Out + d5 * H + col, v)
            if d6 >= 0: tl.store(Out + d6 * H + col, v)
            if d7 >= 0: tl.store(Out + d7 * H + col, v)
        else:
            mk = col < H
            v = tl.load(xb + col, mask=mk, eviction_policy="evict_first")
            if d0 >= 0: tl.store(Out + d0 * H + col, v, mask=mk)
            if d1 >= 0: tl.store(Out + d1 * H + col, v, mask=mk)
            if d2 >= 0: tl.store(Out + d2 * H + col, v, mask=mk)
            if d3 >= 0: tl.store(Out + d3 * H + col, v, mask=mk)
            if d4 >= 0: tl.store(Out + d4 * H + col, v, mask=mk)
            if d5 >= 0: tl.store(Out + d5 * H + col, v, mask=mk)
            if d6 >= 0: tl.store(Out + d6 * H + col, v, mask=mk)
            if d7 >= 0: tl.store(Out + d7 * H + col, v, mask=mk)


@triton.jit(do_not_specialize=["M"])
def _gather_x_by_sorted_row_kernel(
    X,
    Rows,
    Cu,
    Out,
    M,
    H: tl.constexpr,
    E: tl.constexpr,
    BLOCK_H: tl.constexpr,
    UNMASKED_H: tl.constexpr,
    EVICT_OUT: tl.constexpr,
):
    r = tl.program_id(0).to(tl.int64)
    num_valid = tl.load(Cu + E).to(tl.int64)
    if r >= num_valid:
        return
    src = tl.load(Rows + r).to(tl.int64)
    valid = (src >= 0) & (src < M)
    safe_src = tl.where(valid, src, 0)
    offs = tl.arange(0, BLOCK_H).to(tl.int64)
    src_base = X + safe_src * H
    dst_base = Out + r * H
    for h0 in tl.static_range(0, H, BLOCK_H):
        col = h0 + offs
        if UNMASKED_H:
            val = tl.load(src_base + col, mask=valid, other=0.0, eviction_policy="evict_last")
            if EVICT_OUT:
                tl.store(dst_base + col, val, eviction_policy="evict_first")
            else:
                tl.store(dst_base + col, val)
        else:
            mask = col < H
            val = tl.load(src_base + col, mask=mask & valid, other=0.0, eviction_policy="evict_last")
            if EVICT_OUT:
                tl.store(dst_base + col, val, mask=mask, eviction_policy="evict_first")
            else:
                tl.store(dst_base + col, val, mask=mask)


@triton.jit(do_not_specialize=["num_rows"])
def _unsort_routed_rows_kernel(
    Sorted,
    Inverse,
    Out,
    num_rows,
    H: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    slot = tl.program_id(0).to(tl.int64)
    if slot >= num_rows:
        return
    col = (tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    mask = col < H
    src = tl.load(Inverse + slot).to(tl.int64)
    valid = src >= 0
    safe_src = tl.where(valid, src, 0)
    vals = tl.load(Sorted + safe_src * H + col, mask=mask & valid, other=0.0)
    tl.store(Out + slot * H + col, vals.to(Out.dtype.element_ty), mask=mask)


@triton.jit(do_not_specialize=["num_slots"])
def _mask_invalid_routed_rows_kernel(
    Ids,
    Routed,
    num_slots,
    H: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr,
    BLOCK_H: tl.constexpr,
):
    slot = tl.program_id(0).to(tl.int64)
    if slot >= num_slots:
        return
    eid = tl.load(Ids + slot) - EXPERT_OFFSET
    if (eid >= 0) and (eid < NUM_EXPERTS):
        return
    col = (tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    zeros = tl.zeros((BLOCK_H,), dtype=Routed.dtype.element_ty)
    tl.store(Routed + slot * H + col, zeros, mask=col < H)


@triton.jit
def _wcomb_generic_1d_kernel(
    Sorted,
    Inverse,
    Ids,
    Weights,
    Output,
    H: tl.constexpr,
    K: tl.constexpr,
    NUM_EXPERTS: tl.constexpr,
    EXPERT_OFFSET: tl.constexpr,
    BLOCK_H: tl.constexpr,
    HAS_INVERSE: tl.constexpr,
):
    token = tl.program_id(0).to(tl.int64)
    col = (tl.program_id(1) * BLOCK_H + tl.arange(0, BLOCK_H)).to(tl.int64)
    mask = col < H
    total = tl.zeros((BLOCK_H,), dtype=tl.float32)
    base_slot = token * K
    for k in tl.static_range(K):
        slot = base_slot + k
        if HAS_INVERSE:
            row = tl.load(Inverse + slot).to(tl.int64)
            valid = row >= 0
            safe_row = tl.where(valid, row, 0)
        else:
            eid = tl.load(Ids + slot) - EXPERT_OFFSET
            valid = (eid >= 0) & (eid < NUM_EXPERTS)
            safe_row = slot
        w = tl.load(Weights + slot).to(tl.float32)
        v = tl.load(Sorted + safe_row * H + col, mask=mask & valid, other=0.0).to(tl.float32) * w
        total += v
    total = tl.where(total == 0, 0.0, total)
    tl.store(Output + token * H + col, total.to(Output.dtype.element_ty), mask=mask)


def _triton_small_m_routed(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    geom: SM100SwiGLUMoEGeometry,
    *,
    expert_offset: int,
    activation: int = W13_ACTIVATION_SWIGLU,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
) -> tuple[torch.Tensor, bool]:
    m = int(hidden_states.shape[0])
    dev = hidden_states.device
    num_slots = m * geom.top_k

    if (
        activation == W13_ACTIVATION_SWIGLU
        and supports_cute_small_m(geom.hidden, geom.intermediate, geom.local_experts, dev)
    ):
        routed = sm100_cute_small_m_routed(
            hidden_states,
            gate_up_weight,
            down_weight,
            topk_ids,
            local_experts=geom.local_experts,
            top_k=geom.top_k,
            hidden=geom.hidden,
            intermediate=geom.intermediate,
            expert_offset=expert_offset,
        )
        return routed, True
    if (
        m <= 8
        and num_slots * 4 <= geom.local_experts
        and geom.intermediate % 64 == 0
        and geom.hidden % 64 == 0
    ):
        act = torch.empty((m, geom.top_k, geom.intermediate), dtype=torch.bfloat16, device=dev)
        act_kw = (
            {
                "ACTIVATION": activation,
                "GATE_SOFTCAP": gate_softcap,
                "UP_SOFTCAP": up_softcap,
            }
            if activation != W13_ACTIVATION_SWIGLU
            else {}
        )
        _w13_swiglu_direct_kernel[(num_slots * (geom.intermediate // 64),)](
            hidden_states, gate_up_weight, act, topk_ids.view(-1),
            geom.intermediate, geom.hidden, num_slots,
            hidden_states.stride(0), hidden_states.stride(1),
            gate_up_weight.stride(0), gate_up_weight.stride(2), gate_up_weight.stride(1),
            act.stride(1), act.stride(2),
            BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64,
            top_k=geom.top_k, compute_type=tl.bfloat16,
            NUM_EXPERTS=geom.local_experts, EXPERT_OFFSET=expert_offset,
            num_warps=4, num_stages=3, enable_fp_fusion=False,
            **act_kw,
        )
        routed = torch.empty((m, geom.top_k, geom.hidden), dtype=torch.bfloat16, device=dev)
        _w2_direct_kernel[(num_slots * (geom.hidden // 64),)](
            act.view(num_slots, geom.intermediate), down_weight, routed, topk_ids.view(-1),
            geom.hidden, geom.intermediate, num_slots,
            geom.intermediate, 1,
            down_weight.stride(0), down_weight.stride(2), down_weight.stride(1),
            routed.stride(1), routed.stride(2),
            BLOCK_SIZE_M=16, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64,
            compute_type=tl.bfloat16,
            NUM_EXPERTS=geom.local_experts, EXPERT_OFFSET=expert_offset,
            num_warps=4, num_stages=3, enable_fp_fusion=False,
        )
        del act
        return routed, False

    act = torch.empty((m, geom.top_k, geom.intermediate), dtype=torch.bfloat16, device=dev)
    bm = 64
    slots_per_block = (
        64 if num_slots <= 256
        else (128 if num_slots <= 2048 else (256 if num_slots <= 16384 else 512))
    )
    n_tiles = triton.cdiv(num_slots, slots_per_block)
    e_pow2 = max(2, triton.next_power_of_2(geom.local_experts))
    max_padded = num_slots + geom.local_experts * (bm - 1)
    sorted_token_ids = torch.empty((max_padded,), dtype=torch.int32, device=dev)
    expert_ids = torch.empty((triton.cdiv(max_padded, bm),), dtype=torch.int32, device=dev)
    partial_sum = torch.empty((geom.local_experts, n_tiles), dtype=torch.int32, device=dev)
    counts = torch.empty((geom.local_experts,), dtype=torch.int32, device=dev)
    padded_starts = torch.empty((geom.local_experts,), dtype=torch.int32, device=dev)
    num_tokens_post_padded = torch.empty((1,), dtype=torch.int32, device=dev)

    sm100_fwd_sort_hist_kernel[(n_tiles,)](
        topk_ids.view(-1), partial_sum, num_slots, n_tiles,
        SLOTS_PER_TILE=slots_per_block, E=geom.local_experts, E_POW2=e_pow2,
        EXPERT_OFFSET=expert_offset,
    )
    gemma4_fwd_sort_scan_experts_kernel[(geom.local_experts,)](
        partial_sum, counts, n_tiles,
        BLOCK_M=min(512, max(16, triton.next_power_of_2(n_tiles))),
    )
    gemma4_fwd_padded_starts_kernel[(1,)](
        counts, padded_starts, num_tokens_post_padded,
        NUM_EXPERTS=e_pow2, BLOCK_SIZE_M=bm, E_ACTUAL=geom.local_experts,
    )
    sm100_fwd_sort_scatter_and_pad_kernel[(max(n_tiles, geom.local_experts),)](
        topk_ids.view(-1), partial_sum, counts, padded_starts,
        sorted_token_ids, expert_ids, num_slots, n_tiles,
        E=geom.local_experts, SLOTS_PER_BLOCK=slots_per_block, BLOCK_SIZE_M=bm,
        EXPERT_OFFSET=expert_offset,
    )
    del partial_sum, counts, padded_starts
    persistent = (256 <= m < 1024) and geom.local_experts < 512
    group_m = 1 if (geom.local_experts >= 512 and m >= 512) else 8
    grid_w13 = (
        (8 * (_arch_sm_count(dev) or DEFAULT_BLACKWELL_SM_COUNT),) if persistent
        else (triton.cdiv(max_padded, bm) * (geom.intermediate // 64),)
    )
    softcap_kw = (
        {"GATE_SOFTCAP": gate_softcap, "UP_SOFTCAP": up_softcap}
        if activation == W13_ACTIVATION_SITU
        else {}
    )
    fused_moe_w13_gated_fast_kernel[grid_w13](
        hidden_states, gate_up_weight, act, sorted_token_ids, expert_ids,
        num_tokens_post_padded, geom.intermediate, geom.hidden, max_padded, num_slots,
        hidden_states.stride(0), hidden_states.stride(1),
        gate_up_weight.stride(0), gate_up_weight.stride(2), gate_up_weight.stride(1),
        act.stride(1), act.stride(2),
        PERSISTENT=persistent, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=64, BLOCK_SIZE_K=64,
        GROUP_SIZE_M=group_m, top_k=geom.top_k, compute_type=tl.bfloat16,
        NUM_EXPERTS=geom.local_experts, ACTIVATION=activation,
        num_warps=8 if m > 64 else 4, num_stages=3, enable_fp_fusion=False,
        **softcap_kw,
    )
    routed = torch.empty((m, geom.top_k, geom.hidden), dtype=torch.bfloat16, device=dev)
    grid_w2 = (triton.cdiv(max_padded, bm) * (geom.hidden // 128),)
    fused_moe_w2_fast_kernel[grid_w2](
        act.view(num_slots, geom.intermediate), down_weight, routed, topk_ids,
        sorted_token_ids, expert_ids, num_tokens_post_padded,
        geom.hidden, geom.intermediate, max_padded, num_slots,
        geom.intermediate, 1,
        down_weight.stride(0), down_weight.stride(2), down_weight.stride(1),
        routed.stride(1), routed.stride(2),
        PERSISTENT=False, BLOCK_SIZE_M=bm, BLOCK_SIZE_N=128, BLOCK_SIZE_K=64,
        GROUP_SIZE_M=group_m, compute_type=tl.bfloat16, MUL_ROUTED_WEIGHT=False,
        NUM_EXPERTS=geom.local_experts,
        num_warps=4, num_stages=3, enable_fp_fusion=False,
    )
    del sorted_token_ids, expert_ids, num_tokens_post_padded, act
    return routed, False


def sm100_swiglu_moe_combine_slots(
    routed: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    num_experts: int,
    *,
    expert_offset: int = 0,
    inverse: torch.Tensor | None = None,
    out: torch.Tensor | None = None,
    used_pdl: bool = False,
    ep_tree_leaves: int = 0,
    shared_leaves: torch.Tensor | None = None,
) -> torch.Tensor:
    """Combine per-slot BF16 expert outputs in canonical slot order (FP32 -> BF16)."""
    if topk_ids.ndim != 2 or topk_weights.shape != topk_ids.shape:
        raise ValueError("combine slots requires matching [M, K] route tensors")
    m, top_k = int(topk_ids.shape[0]), int(topk_ids.shape[1])
    hidden = int(routed.shape[-1])
    leaves = _validate_ep_tree_combine_args(
        ep_tree_leaves,
        shared_leaves,
        m=m,
        hidden=hidden,
        top_k=top_k,
        num_experts=num_experts,
        expert_offset=expert_offset,
        device=routed.device,
        dtype=routed.dtype,
        supported_top_k=(8, 10),
        allow_expert_offset=(top_k == 8),
        allow_two_leaves_k8=True,
    )
    out_buf = (
        torch.empty((m, hidden), dtype=routed.dtype, device=routed.device)
        if out is None else out
    )
    if m == 0:
        return out_buf
    block_h = min(1024, max(16, triton.next_power_of_2(hidden)))
    grid_sum = (m, triton.cdiv(hidden, block_h))
    if inverse is not None:
        if top_k == 8 and leaves > 0:
            routed_c = routed if routed.is_contiguous() else routed.contiguous()
            inv_c = inverse if inverse.is_contiguous() else inverse.contiguous()
            ids_c = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
            w_c = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
            k8_block_h = 512 if hidden >= 512 else min(256, max(16, triton.next_power_of_2(hidden)))
            k8_grid = (m, triton.cdiv(hidden, k8_block_h))
            off_kw = {"EXPERT_OFFSET": expert_offset} if expert_offset != 0 else {}
            with torch.cuda.device(routed_c.device):
                _wcomb_k8_ep_tree_kernel[k8_grid](
                    routed_c,
                    inv_c.view(-1),
                    ids_c.view(-1),
                    w_c.view(-1),
                    out_buf,
                    m,
                    H=hidden,
                    E_TOTAL=int(num_experts),
                    VIRTUAL_EP=leaves,
                    HAS_INV_PERM=True,
                    BLOCK_H=k8_block_h,
                    num_warps=4,
                    enable_fp_fusion=False,
                    **off_kw,
                )
        elif top_k == 8:
            _wcomb_k8_1d_kernel[(m,)](
                routed, inverse, topk_weights, out_buf,
                hidden, block_h, num_warps=4, enable_fp_fusion=False,
            )
        elif top_k == 10 and leaves > 0:
            ep_block_h, ep_warps, unmasked_h = _ep_tree_1d_launch_cfg(m, hidden, block_h, leaves)
            _wcomb_k10_ep_tree_1d_kernel[(m,)](
                routed, inverse, topk_ids, topk_weights,
                out_buf if shared_leaves is None else shared_leaves,
                out_buf, m, hidden, ep_block_h,
                HAS_SHARED=shared_leaves is not None,
                UNMASKED_H=unmasked_h,
                NUM_EXPERTS=num_experts,
                VIRTUAL_EP=leaves,
                num_warps=ep_warps, enable_fp_fusion=False,
            )
        elif top_k == 10:
            _wcomb_k10_1d_kernel[(m,)](
                routed, inverse, topk_weights, out_buf,
                hidden, block_h, num_warps=4, enable_fp_fusion=False,
            )
        else:
            _wcomb_generic_1d_kernel[grid_sum](
                routed, inverse, topk_ids, topk_weights, out_buf,
                hidden, top_k, num_experts, expert_offset, block_h,
                HAS_INVERSE=True, num_warps=4, enable_fp_fusion=False,
            )
        return out_buf
    pdl_kw = {"USE_PDL": True, "launch_pdl": True} if used_pdl else {}
    if top_k == 8 and leaves > 0:
        routed_c = routed if routed.is_contiguous() else routed.contiguous()
        ids_c = topk_ids if topk_ids.is_contiguous() else topk_ids.contiguous()
        w_c = topk_weights if topk_weights.is_contiguous() else topk_weights.contiguous()
        k8_block_h = 512 if hidden >= 512 else min(256, max(16, triton.next_power_of_2(hidden)))
        k8_grid = (m, triton.cdiv(hidden, k8_block_h))
        off_kw = {"EXPERT_OFFSET": expert_offset} if expert_offset != 0 else {}
        with torch.cuda.device(routed_c.device):
            _wcomb_k8_ep_tree_kernel[k8_grid](
                routed_c,
                ids_c.view(-1),
                ids_c.view(-1),
                w_c.view(-1),
                out_buf,
                m,
                H=hidden,
                E_TOTAL=int(num_experts),
                VIRTUAL_EP=leaves,
                HAS_INV_PERM=False,
                BLOCK_H=k8_block_h,
                num_warps=4,
                enable_fp_fusion=False,
                **off_kw,
                **pdl_kw,
            )
    elif top_k == 8:
        _fast_wsum_k8_kernel[grid_sum](
            routed, topk_weights, topk_ids, out_buf,
            hidden, num_experts, expert_offset, block_h,
            num_warps=4, enable_fp_fusion=False, **pdl_kw,
        )
    elif top_k == 10 and leaves > 0:
        if m >= 128 and hidden % 512 == 0:
            _fast_wsum_k10_ep_tree_compact_1d_kernel[(m,)](
                routed, topk_weights, topk_ids,
                out_buf if shared_leaves is None else shared_leaves,
                out_buf, m, hidden, 512,
                HAS_SHARED=shared_leaves is not None,
                UNMASKED_H=True,
                NUM_EXPERTS=num_experts,
                VIRTUAL_EP=leaves,
                num_warps=2 if leaves == 4 else 4,
                enable_fp_fusion=False, **pdl_kw,
            )
        else:
            tree_block_h = block_h if leaves == 4 else min(512, block_h)
            tree_grid = (m, triton.cdiv(hidden, tree_block_h))
            _fast_wsum_k10_ep_tree_kernel[tree_grid](
                routed, topk_weights, topk_ids,
                out_buf if shared_leaves is None else shared_leaves,
                out_buf, m, hidden, tree_block_h,
                HAS_SHARED=shared_leaves is not None,
                NUM_EXPERTS=num_experts,
                VIRTUAL_EP=leaves,
                num_warps=4, enable_fp_fusion=False, **pdl_kw,
            )
    elif top_k == 10:
        if m >= 1536 and hidden % 512 == 0:
            _fast_wsum_k10_1d_kernel[(m,)](
                routed, topk_weights, topk_ids, out_buf,
                hidden, num_experts, expert_offset, 512,
                num_warps=2, enable_fp_fusion=False, **pdl_kw,
            )
        else:
            _fast_wsum_k10_kernel[grid_sum](
                routed, topk_weights, topk_ids, out_buf,
                hidden, num_experts, expert_offset, block_h,
                num_warps=4, enable_fp_fusion=False, **pdl_kw,
            )
    else:
        _wcomb_generic_1d_kernel[grid_sum](
            routed, topk_ids, topk_ids, topk_weights, out_buf,
            hidden, top_k, num_experts, expert_offset, block_h,
            HAS_INVERSE=False, num_warps=4, enable_fp_fusion=False,
        )
    return out_buf


def _triton_small_m_forward(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    geom: SM100SwiGLUMoEGeometry,
    *,
    expert_offset: int,
    out: torch.Tensor | None,
    ep_tree_leaves: int = 0,
    shared_leaves: torch.Tensor | None = None,
    activation: int = W13_ACTIVATION_SWIGLU,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
) -> torch.Tensor:
    routed, used_pdl = _triton_small_m_routed(
        hidden_states, gate_up_weight, down_weight, topk_ids, geom,
        expert_offset=expert_offset,
        activation=activation,
        gate_softcap=gate_softcap,
        up_softcap=up_softcap,
    )
    out_buf = torch.empty_like(hidden_states) if out is None else out
    sm100_swiglu_moe_combine_slots(
        routed, topk_weights, topk_ids, geom.local_experts,
        expert_offset=expert_offset, out=out_buf, used_pdl=used_pdl,
        ep_tree_leaves=ep_tree_leaves, shared_leaves=shared_leaves,
    )
    del routed
    return out_buf


def _quack_sm100_sorted_outputs(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    geom: SM100SwiGLUMoEGeometry,
    *,
    expert_offset: int = 0,
    return_state: bool = False,
    activation: int = W13_ACTIVATION_SWIGLU,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
):
    m = int(hidden_states.shape[0])
    dev = hidden_states.device
    _patch_quack_sm100()
    k_pow2 = max(1, triton.next_power_of_2(geom.top_k))
    tpb = max(1, min(128, (64 if m <= 2048 else 128) // (1 if k_pow2 <= 8 else 2)))
    if k_pow2 == 16 and m > 2048:
        tpb = 64
    n_tiles = triton.cdiv(m, tpb)
    total_routes = m * geom.top_k
    e_bins = max(4, triton.next_power_of_2(geom.local_experts + 1))
    e_pow2 = max(2, triton.next_power_of_2(geom.local_experts))

    tile_counts = torch.empty((n_tiles, geom.local_experts), dtype=torch.int32, device=dev)
    cu = torch.empty((geom.local_experts + 1,), dtype=torch.int32, device=dev)
    rows = torch.empty((total_routes,), dtype=torch.int32, device=dev)
    inverse = torch.empty((total_routes,), dtype=torch.int32, device=dev)
    order = rows
    sorted_scores = (
        torch.empty((total_routes,), dtype=torch.float32, device=dev)
        if return_state else topk_weights
    )

    sm100_sort_v2_hist_kernel[(n_tiles,)](
        topk_ids, tile_counts, m, geom.local_experts, tpb,
        k_pow2, geom.top_k, e_bins, EXPERT_OFFSET=expert_offset,
    )
    _sm100_sort_v2_scan_cu(tile_counts, cu, n_tiles, geom.local_experts, e_pow2)
    sm100_sort_v2_scatter_kernel[(n_tiles,)](
        topk_ids, topk_weights, tile_counts, cu, order, rows, inverse, sorted_scores,
        m, geom.local_experts, k_pow2, geom.top_k, tpb,
        EXPERT_OFFSET=expert_offset, STORE_ORDER=False, STORE_SCORES=return_state,
    )
    del tile_counts

    is_situ = activation == W13_ACTIVATION_SITU
    fc1 = (
        torch.empty((total_routes, 2 * geom.intermediate), dtype=hidden_states.dtype, device=dev)
        if (return_state or is_situ) else None
    )
    postact = torch.empty((total_routes, geom.intermediate), dtype=hidden_states.dtype, device=dev)

    m_cfg = m if geom.top_k > 1 else max(1, m // 8)
    # Pre-gather X into the single [total_routes, H] buffer reused for W2 sorted_out
    # whenever X fits comfortably in B200's 126 MiB L2 cache: eliminates skewed
    # TMA-gather4 stalls in W13 at 0 extra peak HBM and strict 0-ULP bit-identity.
    # For Qwen3.5 (H=2048, K=8), cap at Out <= 136 MiB (M <= 4096) so M=8K/16K
    # (Out=256..512 MiB) keep native TMA-gather4 instead of paying an extra HBM round-trip.
    x_bytes = m * geom.hidden * hidden_states.element_size()
    out_bytes = total_routes * geom.hidden * hidden_states.element_size()
    use_pregather = (
        geom.top_k > 1
        and x_bytes <= _PREGATHER_MAX_X_BYTES
        and (geom.hidden == 2560 or out_bytes <= _PREGATHER_Q35_MAX_OUT_BYTES)
    )
    if use_pregather:
        sorted_out = torch.empty((total_routes, geom.hidden), dtype=hidden_states.dtype, device=dev)
        if geom.top_k == 8 and m <= 1024 and geom.hidden >= 1024:
            _scatter_x_by_token_k8_kernel[(m,)](
                hidden_states,
                inverse,
                sorted_out,
                m,
                H=geom.hidden,
                BLOCK_H=1024,
                UNMASKED_H=(geom.hidden % 1024 == 0),
                num_warps=4,
            )
        else:
            gh_block = 512 if geom.hidden >= 512 else max(16, triton.next_power_of_2(geom.hidden))
            evict_out = (total_routes * geom.hidden * hidden_states.element_size()) > _PREGATHER_EVICT_OUT_BYTES
            _gather_x_by_sorted_row_kernel[(total_routes,)](
                hidden_states,
                rows,
                cu,
                sorted_out,
                m,
                H=geom.hidden,
                E=geom.local_experts,
                BLOCK_H=gh_block,
                UNMASKED_H=(geom.hidden % gh_block == 0),
                EVICT_OUT=evict_out,
                num_warps=2,
            )
        w13_a = sorted_out
        w13_a_idx = None
    else:
        w13_a = hidden_states
        w13_a_idx = rows

    if is_situ:
        assert fc1 is not None
        _quack_gi.gemm_tuned.fn(
            w13_a, gate_up_weight.transpose(-2, -1), fc1,
            cu_seqlens_m=cu, A_idx=w13_a_idx, concat_layout=("B",),
            config=_quack_sm100_config("w13", m_cfg, geom, pregathered=use_pregather),
        )
        situ_bi = 512 if geom.intermediate >= 512 else max(16, triton.next_power_of_2(geom.intermediate))
        _situ_interleaved_bf16_kernel[(total_routes, triton.cdiv(geom.intermediate, situ_bi))](
            fc1,
            postact,
            total_routes,
            INTER=geom.intermediate,
            BLOCK_I=situ_bi,
            GATE_SOFTCAP=gate_softcap,
            UP_SOFTCAP=up_softcap,
            num_warps=4,
            enable_fp_fusion=False,
        )
        if not return_state:
            fc1 = None
        if not use_pregather:
            sorted_out = torch.empty((total_routes, geom.hidden), dtype=hidden_states.dtype, device=dev)
    else:
        quack_act = "geglu" if activation == W13_ACTIVATION_GEGLU else "swiglu"
        _quack_gi.gemm_act(
            w13_a, gate_up_weight.transpose(-2, -1),
            activation=quack_act, preact_out=fc1, postact_out=postact, store_preact=return_state,
            cu_seqlens_m=cu, A_idx=w13_a_idx, concat_layout=("B",),
            tuned=False, config=_quack_sm100_config("w13", m_cfg, geom, pregathered=use_pregather),
        )
        if not use_pregather:
            sorted_out = torch.empty((total_routes, geom.hidden), dtype=hidden_states.dtype, device=dev)
    _quack_gi.gemm_tuned.fn(
        postact, down_weight.transpose(-2, -1), sorted_out,
        cu_seqlens_m=cu, config=_quack_sm100_config("w2", m_cfg, geom),
    )
    del postact
    return sorted_out, cu, rows, order, inverse, sorted_scores, fc1


def _quack_sm100_forward_impl(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    geom: SM100SwiGLUMoEGeometry,
    *,
    expert_offset: int = 0,
    out: torch.Tensor | None = None,
    return_state: bool = False,
    ep_tree_leaves: int = 0,
    shared_leaves: torch.Tensor | None = None,
    activation: int = W13_ACTIVATION_SWIGLU,
    gate_softcap: float = 0.0,
    up_softcap: float = 0.0,
):
    m = int(hidden_states.shape[0])
    dev = hidden_states.device
    if not m:
        out_buf = torch.empty_like(hidden_states) if out is None else out
        if not return_state:
            return out_buf
        empty_i32 = torch.empty((0,), dtype=torch.int32, device=dev)
        return out_buf, [
            hidden_states, gate_up_weight, down_weight, topk_weights,
            torch.empty((0, 2 * geom.intermediate), dtype=hidden_states.dtype, device=dev),
            torch.zeros((geom.local_experts + 1,), dtype=torch.int32, device=dev),
            empty_i32,
            empty_i32,
            empty_i32,
            torch.empty((0,), dtype=torch.float32, device=dev),
            expert_offset,
        ]

    sorted_out, cu, rows, order, inverse, sorted_scores, fc1 = _quack_sm100_sorted_outputs(
        hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids, geom,
        expert_offset=expert_offset, return_state=return_state,
        activation=activation, gate_softcap=gate_softcap, up_softcap=up_softcap,
    )
    out_buf = torch.empty_like(hidden_states) if out is None else out

    block_h = min(1024, max(16, triton.next_power_of_2(geom.hidden)))
    if geom.top_k == 8 and ep_tree_leaves > 0:
        sm100_swiglu_moe_combine_slots(
            sorted_out, topk_weights, topk_ids, geom.local_experts,
            expert_offset=expert_offset, inverse=inverse, out=out_buf,
            ep_tree_leaves=ep_tree_leaves, shared_leaves=shared_leaves,
        )
    elif geom.top_k == 8:
        if geom.hidden % 512 == 0 and m >= 1536:
            _wcomb_k8_b512_ef_kernel[(m,)](
                sorted_out, inverse, topk_weights, out_buf,
                geom.hidden, 512, num_warps=2, enable_fp_fusion=False,
            )
        else:
            _wcomb_k8_1d_kernel[(m,)](
                sorted_out, inverse, topk_weights, out_buf,
                geom.hidden, block_h, num_warps=4, enable_fp_fusion=False,
            )
    elif geom.top_k == 10 and ep_tree_leaves > 0:
        ep_block_h, ep_warps, unmasked_h = _ep_tree_1d_launch_cfg(m, geom.hidden, block_h, ep_tree_leaves)
        _wcomb_k10_ep_tree_1d_kernel[(m,)](
            sorted_out, inverse, topk_ids, topk_weights,
            out_buf if shared_leaves is None else shared_leaves,
            out_buf, m, geom.hidden, ep_block_h,
            HAS_SHARED=shared_leaves is not None,
            UNMASKED_H=unmasked_h,
            NUM_EXPERTS=geom.local_experts,
            VIRTUAL_EP=ep_tree_leaves,
            num_warps=ep_warps, enable_fp_fusion=False,
        )
    elif geom.top_k == 10:
        if m >= 4096 and geom.hidden % 512 == 0:
            _wcomb_k10_1d_kernel[(m,)](
                sorted_out, inverse, topk_weights, out_buf,
                geom.hidden, 512, UNMASKED_H=True, num_warps=2, enable_fp_fusion=False,
            )
        else:
            _wcomb_k10_1d_kernel[(m,)](
                sorted_out, inverse, topk_weights, out_buf,
                geom.hidden, block_h, num_warps=4, enable_fp_fusion=False,
            )
    else:
        raise ValueError(f"SM100 SwiGLU MoE supports top_k in (8, 10), got {geom.top_k}")
    del sorted_out

    if not return_state:
        return out_buf
    state = [
        hidden_states, gate_up_weight, down_weight, topk_weights,
        fc1, cu, rows, order, inverse, sorted_scores, expert_offset,
    ]
    return out_buf, state


def _validate_swiglu_moe_inputs(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    topk_weights: torch.Tensor | None = None,
) -> tuple[SM100SwiGLUMoEGeometry, torch.Tensor]:
    if hidden_states.ndim != 2 or topk_ids.ndim != 2 or topk_ids.shape[0] != hidden_states.shape[0]:
        raise ValueError("SM100 SwiGLU MoE requires [M, H] hidden_states and matching [M, K] routes")
    if topk_weights is not None and topk_weights.shape != topk_ids.shape:
        raise ValueError("SM100 SwiGLU MoE requires [M, H] hidden_states and matching [M, K] routes")
    m, hidden = hidden_states.shape
    del m
    top_k = int(topk_ids.shape[1])
    geom = infer_geometry(gate_up_weight, down_weight, top_k)
    if (
        gate_up_weight.shape != (geom.local_experts, 2 * geom.intermediate, hidden)
        or down_weight.shape != (geom.local_experts, hidden, geom.intermediate)
        or hidden != geom.hidden
    ):
        raise ValueError("SM100 SwiGLU MoE canonical weight/hidden geometry mismatch")
    for tensor in (hidden_states, gate_up_weight, down_weight):
        if tensor.dtype != torch.bfloat16 or not tensor.is_cuda or not tensor.is_contiguous():
            raise ValueError("SM100 SwiGLU MoE requires contiguous CUDA BF16 hidden/weight tensors")
    if not topk_ids.is_cuda or not topk_ids.is_contiguous() or topk_ids.dtype not in (torch.int32, torch.int64):
        raise ValueError("SM100 SwiGLU MoE requires contiguous CUDA route tensors")
    if topk_weights is not None and (
        not topk_weights.is_cuda
        or not topk_weights.is_contiguous()
        or topk_weights.dtype not in (torch.float32, torch.bfloat16)
        or topk_weights.device != hidden_states.device
    ):
        raise ValueError("SM100 SwiGLU MoE requires contiguous CUDA route tensors")
    if topk_ids.device != hidden_states.device:
        raise ValueError("SM100 SwiGLU MoE requires contiguous CUDA route tensors")
    if not is_sm100(hidden_states.device):
        raise RuntimeError("SM100 SwiGLU MoE requires NVIDIA B200/SM100")
    if topk_ids.dtype != torch.int32:
        topk_ids = topk_ids.to(torch.int32)
    return geom, topk_ids


def sm100_swiglu_moe_forward_routed(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_offset: int = 0,
    out: torch.Tensor | None = None,
    mask_invalid: bool = True,
    activation: int | str = W13_ACTIVATION_SWIGLU,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> torch.Tensor:
    """Compute per-slot uncombined BF16 expert outputs ``[M, K, H]`` on SM100."""
    act_id, gate_cap, up_cap = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    geom, topk_ids = _validate_swiglu_moe_inputs(
        hidden_states, gate_up_weight, down_weight, topk_ids,
    )
    m = int(hidden_states.shape[0])
    dev = hidden_states.device
    if not m:
        return (
            torch.empty((0, geom.top_k, geom.hidden), dtype=hidden_states.dtype, device=dev)
            if out is None else out
        )
    slot_cutoff = geom.quack_cutoff if geom.top_k > 1 else max(2048, 64 * geom.local_experts)
    if m >= slot_cutoff and _HAS_QUACK_SM100:
        dummy_weights = torch.empty(topk_ids.shape, dtype=torch.float32, device=dev)
        sorted_out, _, _, _, inverse, _, _ = _quack_sm100_sorted_outputs(
            hidden_states, gate_up_weight, down_weight, dummy_weights, topk_ids, geom,
            expert_offset=expert_offset, return_state=False,
            activation=act_id, gate_softcap=gate_cap, up_softcap=up_cap,
        )
        out_buf = (
            torch.empty((m, geom.top_k, geom.hidden), dtype=hidden_states.dtype, device=dev)
            if out is None else out
        )
        total_slots = m * geom.top_k
        block_h = min(1024, max(16, triton.next_power_of_2(geom.hidden)))
        _unsort_routed_rows_kernel[(total_slots, triton.cdiv(geom.hidden, block_h))](
            sorted_out, inverse, out_buf.view(total_slots, geom.hidden),
            total_slots, geom.hidden, block_h, num_warps=4,
        )
        return out_buf

    routed, _ = _triton_small_m_routed(
        hidden_states, gate_up_weight, down_weight, topk_ids, geom,
        expert_offset=expert_offset,
        activation=act_id, gate_softcap=gate_cap, up_softcap=up_cap,
    )
    if mask_invalid:
        total_slots = m * geom.top_k
        block_h = min(1024, max(16, triton.next_power_of_2(geom.hidden)))
        _mask_invalid_routed_rows_kernel[(total_slots, triton.cdiv(geom.hidden, block_h))](
            topk_ids.view(-1), routed.view(total_slots, geom.hidden),
            total_slots, geom.hidden, geom.local_experts, expert_offset, block_h, num_warps=4,
        )
    if out is not None:
        out.copy_(routed)
        return out
    return routed


def sm100_swiglu_moe_forward(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_offset: int = 0,
    out: torch.Tensor | None = None,
    ep_tree_leaves: int | None = None,
    shared_leaves: torch.Tensor | None = None,
    activation: int | str = W13_ACTIVATION_SWIGLU,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
) -> torch.Tensor:
    """Execute 0-ULP batch-invariant SwiGLU/SiTU routed MoE forward on SM100.

    Uses small-M Triton fused W13/W2 below the calibrated ``quack_cutoff`` and
    QuACK SM100 grouped ``gemm_act``/``gemm_tuned`` above it, with identical
    scalar activation rounding and slot-ordered FP32/EP-tree combine across both.
    When ``ep_tree_leaves in {2, 4, 8}`` (defaulting to ``4`` for canonical
    Qwen3.8 ``512E/top-10`` with ``expert_offset == 0``), fuses the canonical
    BF16 binary reduction tree directly into the combine pass.
    """
    act_id, gate_cap, up_cap = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    geom, topk_ids = _validate_swiglu_moe_inputs(
        hidden_states, gate_up_weight, down_weight, topk_ids, topk_weights=topk_weights,
    )
    m = int(hidden_states.shape[0])
    leaves = _resolve_ep_tree_leaves(
        geom, expert_offset, ep_tree_leaves, shared_leaves, m,
        hidden_states.device, hidden_states.dtype,
    )
    if not m:
        return torch.empty_like(hidden_states) if out is None else out
    if m >= geom.quack_cutoff and _HAS_QUACK_SM100:
        return _quack_sm100_forward_impl(
            hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids,
            geom, expert_offset=expert_offset, out=out, return_state=False,
            ep_tree_leaves=leaves, shared_leaves=shared_leaves,
            activation=act_id, gate_softcap=gate_cap, up_softcap=up_cap,
        )
    return _triton_small_m_forward(
        hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids,
        geom, expert_offset=expert_offset, out=out,
        ep_tree_leaves=leaves, shared_leaves=shared_leaves,
        activation=act_id, gate_softcap=gate_cap, up_softcap=up_cap,
    )


def sm100_swiglu_moe_forward_with_state(
    hidden_states: torch.Tensor,
    gate_up_weight: torch.Tensor,
    down_weight: torch.Tensor,
    topk_weights: torch.Tensor,
    topk_ids: torch.Tensor,
    *,
    expert_offset: int = 0,
    ep_tree_leaves: int | None = None,
    shared_leaves: torch.Tensor | None = None,
    activation: int | str = W13_ACTIVATION_SWIGLU,
    gate_softcap: float | None = None,
    up_softcap: float | None = None,
):
    """Run QuACK SM100 SwiGLU/SiTU MoE forward saving preact/sort state for backward."""
    if not _HAS_QUACK_SM100:
        raise RuntimeError("SM100 forward_with_state requires QuACK SM100")
    act_id, gate_cap, up_cap = _resolve_w13_activation(activation, gate_softcap, up_softcap)
    geom, topk_ids = _validate_swiglu_moe_inputs(
        hidden_states, gate_up_weight, down_weight, topk_ids, topk_weights=topk_weights,
    )
    m = int(hidden_states.shape[0])
    leaves = _resolve_ep_tree_leaves(
        geom, expert_offset, ep_tree_leaves, shared_leaves, m,
        hidden_states.device, hidden_states.dtype,
    )
    return _quack_sm100_forward_impl(
        hidden_states, gate_up_weight, down_weight, topk_weights, topk_ids,
        geom, expert_offset=expert_offset, return_state=True,
        ep_tree_leaves=leaves, shared_leaves=shared_leaves,
        activation=act_id, gate_softcap=gate_cap, up_softcap=up_cap,
    )


__all__ = [
    "INKLING2_GATE_SOFTCAP",
    "INKLING2_LOCAL_SM100_MOE",
    "INKLING2_SM100_MOE",
    "INKLING2_UP_SOFTCAP",
    "QWEN35_SM100_MOE",
    "QWEN38_COMPLETE_SM100_MOE",
    "QWEN38_LOCAL_SM100_MOE",
    "SM100SwiGLUMoEGeometry",
    "SUPPORTED_EP_TREE_LEAVES",
    "W13_ACTIVATION_GEGLU",
    "W13_ACTIVATION_SITU",
    "W13_ACTIVATION_SWIGLU",
    "_patch_quack_sm100",
    "fused_moe_w13_gated_fast_kernel",
    "infer_geometry",
    "sm100_cast_expert_weights_bf16",
    "sm100_swiglu_moe_combine_slots",
    "sm100_swiglu_moe_forward",
    "sm100_swiglu_moe_forward_routed",
    "sm100_swiglu_moe_forward_with_state",
]
