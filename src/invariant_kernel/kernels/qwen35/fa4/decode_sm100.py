# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-26.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/qwen35/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""SM100 tcgen05 warp-specialized paged decode attention kernel (D=256, 16Q/2KV or 24Q/4KV)."""
from __future__ import annotations

import functools
from pathlib import Path
import torch
from cuda.bindings import driver as cuda

import cutlass
import cutlass.cute as cute

from ...common.arch import is_sm100, sm_count as _get_sm_count
from ...common.fa4.decode_sm100_base import DecodeSm100Base, compile_sm100_decode_kernel
from ...common.fa4.phase_host import (
    Sm100DecodeBase,
    allocate_sm100_decode_workspace,
    get_decode_dummies,
    is_sm100_decode_eligible_common,
    prepare_sm100_decode_views,
    select_decode_nc,
)
from ..attention_config import (
    QWEN35_ATTENTION_HEAD_GEOMETRIES,
    qwen35_attention_head_geometry,
    qwen35_attention_tensor_heads,
)


_SCALE_QK_LOG2 = 0.09016844005556021  # FP32((1 / 16) * log2(e))

_DUMMIES: dict[torch.device, dict[str, torch.Tensor]] = {}


class DecodeSm100(DecodeSm100Base):
    """SM100 warp-specialized tcgen05 decode kernel for D=256, KV_TILE=64."""

    def __init__(
        self, *, kv_heads: int, qheads_per_kvhead: int,
        variant: int = 0, region_size: int = 512, page_size: int = 64,
        k_stages: int = 2, p_stages: int = 3, sV_slots: int = 4, v_gran: int = 2,
        maxreg_w45: int = 0, evict_kv: bool = True, pdl_signal: bool = False,
        has_uk: bool = True, has_uq: bool = False, has_gate: bool = True,
        wg0_pre: bool = False, fold_prefix: bool = False, maxreg_wg0: int = 0,
    ):
        super().__init__(
            head_dim=256, kv_tile=64, scale_qk_log2=_SCALE_QK_LOG2, variant=variant,
            region_size=region_size, page_size=page_size, k_stages=k_stages, p_stages=p_stages,
            sV_slots=sV_slots, v_gran=v_gran, maxreg_w45=maxreg_w45, evict_kv=evict_kv,
            pdl_signal=pdl_signal, has_uk=has_uk, has_uq=has_uq, has_gate=has_gate,
            wg0_pre=wg0_pre, fold_prefix=fold_prefix, maxreg_wg0=maxreg_wg0,
            kv_heads=kv_heads, qheads_per_kvhead=qheads_per_kvhead,
        )

    @cute.jit
    def __call__(
        self, mQ: cute.Tensor, mK: cute.Tensor, mV: cute.Tensor, mGate: cute.Tensor,
        mOut: cute.Tensor, mLse: cute.Tensor, mP0: cute.Tensor, mL0: cute.Tensor,
        mTable: cute.Tensor, mUsedK: cute.Tensor, mUsedQ: cute.Tensor,
        B: cutlass.Int32, nc: cutlass.Int32, splits: cutlass.Int32,
        fold_k0: cutlass.Int32, capacity: cutlass.Int32, stream: cuda.CUstream,
    ):
        self._launch_decode(
            mQ, mK, mV, mGate, mOut, mLse, mP0, mL0, mTable, mUsedK, mUsedQ,
            B, nc, splits, fold_k0, capacity, stream,
        )


def _get_dummies(device: torch.device) -> dict[str, torch.Tensor]:
    return get_decode_dummies(
        _DUMMIES, device, head_dim=256, with_gate=True, skip_store_on_capture=False,
    )


@functools.lru_cache(maxsize=128)
def _compile_kernel(
    variant: int, region_size: int, page_size: int, k_stages: int, p_stages: int,
    sV_slots: int, v_gran: int, maxreg_w45: int, evict_kv: bool, pdl_signal: bool,
    has_uk: bool, has_uq: bool, has_gate: bool, wg0_pre: bool, fold_prefix: bool,
    device_index: int, maxreg_wg0: int = 0, *, kv_heads: int, qheads_per_kvhead: int,
):
    mod = DecodeSm100(
        variant=variant, region_size=region_size, page_size=page_size, k_stages=k_stages,
        p_stages=p_stages, sV_slots=sV_slots, v_gran=v_gran, maxreg_w45=maxreg_w45,
        evict_kv=evict_kv, pdl_signal=pdl_signal, has_uk=has_uk, has_uq=has_uq,
        has_gate=has_gate, wg0_pre=wg0_pre, fold_prefix=fold_prefix, maxreg_wg0=maxreg_wg0,
        kv_heads=kv_heads, qheads_per_kvhead=qheads_per_kvhead,
    )
    return compile_sm100_decode_kernel(
        mod=mod, head_dim=256, page_size=page_size, with_gate=True, capacity_sample=region_size,
        key_parts=("qwen35_decode_sm100", variant, region_size, page_size, k_stages, p_stages,
                   sV_slots, v_gran, maxreg_w45, evict_kv, pdl_signal, has_uk, has_uq,
                   has_gate, wg0_pre, fold_prefix, maxreg_wg0, kv_heads, qheads_per_kvhead),
        source_files=(Path(__file__),), device_index=device_index,
    )


def _plan_batch(batch: int, kv_heads: int) -> int:
    """Requests of two KV heads that occupy the device like ``batch`` requests of ``kv_heads``."""
    return batch * kv_heads // 2


def select_sm100_decode_plan(
    batch: int, capacity: int, splits: int, sm_count: int | None = None,
) -> tuple[int, int, int, int, int, int, int, bool, int, bool, bool]:
    """Return (variant, k_stages, p_stages, sV_slots, v_gran, maxreg_w45, nc, pdl, merge_mode, wg0_pre, evict_kv).

    ``batch`` counts requests of two KV heads, i.e. two CTAs per split; see ``_plan_batch``.
    """
    if sm_count is None:
        sm_count = _get_sm_count()
    if splits == 1:
        if 8 <= batch <= 32:
            return (0, 3, 3, 6, 2, 0, 1, False, 0, False, True)
        return (0, 2, 2, 4, 2, 0, 1, False, 0, False, True)

    if batch >= 48 and splits <= 16:
        k_stages = 3 if batch >= 200 else 2
        return (4, k_stages, 3, 6, 2, 0, 1, False, 0, False, True)

    nc = select_decode_nc(batch, splits, sm_count)
    if nc == 1:
        # Single-CTA online split reduction avoids writing [rows, splits, 256]
        # FP32 partials to HBM and launching a separate merge kernel.
        k_stages = 3 if batch >= 200 else 2
        return (4, k_stages, 3, 6, 2, 0, 1, False, 0, False, True)

    evict_kv = True
    wg0_pre = False
    if splits <= 4:
        return (3, 2, 2, 4, 2, 0, nc, True, 42 if batch <= 4 else 10, wg0_pre, evict_kv)
    if splits <= 16:
        if batch <= 4:
            return (3, 2, 2, 4, 2, 0, nc, True, 33, wg0_pre, evict_kv)
        return (3, 2, 3, 6, 2, 0, nc, True, 11, wg0_pre, evict_kv)
    if (
        splits >= 512
        and (batch * capacity) >= 2_097_152
        and splits // nc >= 28
        and batch * 2 * (nc * 3) <= 3 * sm_count
    ):
        # At >= 4 GiB KV working set with 512+ splits (e.g. B=8 KV=262K), 3-wave
        # split parallelism and disabling _EVICT_FIRST cut decode latency by ~17 us.
        return (3, 2, 3, 6, 2, 0, min(splits, nc * 3), True, 38, wg0_pre, False)
    return (3, 2, 3, 6, 2, 0, nc, True, 38, wg0_pre, evict_kv)


def select_sm100_decode_fold_k0(batch: int, capacity: int, splits: int, nc: int, variant: int) -> int:
    """Return CTA-0 contiguous prefix split count (0 or 2 <= k0 < splits) when beneficial."""
    if variant == 3 and nc == 2 and splits >= 32 and (batch * capacity) >= 1_048_576:
        return splits // 2
    return 0


def select_sm100_decode_maxreg_wg0(batch: int, splits: int, variant: int) -> int:
    """Return WG0 register cap increase (0 uses compiler default) for tuned decode cells."""
    return 176 if (variant == 4 and batch >= 48) else 0


def is_sm100_decode_eligible(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gate: torch.Tensor | None,
    output: torch.Tensor, page_table: torch.Tensor | None, region_size: int,
    tile_n: int, debug: bool, warp_merge: bool | None,
) -> bool:
    if warp_merge is False or tile_n != 64 or region_size < 64 or region_size % 64 != 0:
        return False
    return is_sm100_decode_eligible_common(
        q, k, v, output, page_table, head_dim=256, allowed_page_sizes=(64, 128),
        debug=debug, require_q_contiguous=True, gate=gate, is_sm100_fn=is_sm100,
        head_pairs=QWEN35_ATTENTION_HEAD_GEOMETRIES,
    )


class Sm100Decode(Sm100DecodeBase):
    """Host launcher for SM100 tcgen05 decode + PDL `--fmad=false` D=256 merge/gate."""

    _merge_error_prefix = "CUDA Qwen3.5 fast phase merge launch failed"

    def __init__(
        self, batch: int, capacity: int, region: int, page_size: int,
        has_uk: bool, has_uq: bool, has_gate: bool, device: torch.device,
        *, query_heads: int, kv_heads: int, plan_override: dict | None = None,
    ):
        from .decode import library

        torch.cuda.set_device(self._device_index(device))
        self.query_heads, self.kv_heads, per_kv = qwen35_attention_head_geometry(query_heads, kv_heads)
        plan_batch = _plan_batch(batch, kv_heads)
        self.region = region
        self.page_size = page_size
        splits = (capacity + region - 1) // region
        sm_count = _get_sm_count(device)
        (
            variant, k_stages, p_stages, sV_slots, v_gran, maxreg_w45,
            nc, pdl, merge_mode, wg0_pre, evict_kv,
        ) = select_sm100_decode_plan(plan_batch, capacity, splits, sm_count=sm_count)
        fold_k0 = select_sm100_decode_fold_k0(plan_batch, capacity, splits, nc, variant)
        maxreg_wg0 = select_sm100_decode_maxreg_wg0(plan_batch, splits, variant)
        if plan_override:
            variant = plan_override.get("variant", variant)
            k_stages = plan_override.get("k_stages", k_stages)
            p_stages = plan_override.get("p_stages", p_stages)
            sV_slots = plan_override.get("sV_slots", sV_slots)
            v_gran = plan_override.get("v_gran", v_gran)
            maxreg_w45 = plan_override.get("maxreg_w45", maxreg_w45)
            nc = plan_override.get("nc", nc)
            pdl = plan_override.get("pdl", pdl)
            merge_mode = plan_override.get("merge_mode", merge_mode)
            wg0_pre = plan_override.get("wg0_pre", wg0_pre)
            evict_kv = plan_override.get("evict_kv", evict_kv)
            fold_k0 = plan_override.get("fold_k0", fold_k0)
            maxreg_wg0 = plan_override.get("maxreg_wg0", maxreg_wg0)
        self._init_host_state(
            lib=library(), batch=batch, capacity=capacity, splits=splits, variant=variant,
            nc=nc, pdl=pdl, merge_mode=merge_mode, fold_k0=fold_k0, has_uk=has_uk,
            has_uq=has_uq, dummies=_get_dummies(device),
        )
        self._has_gate = has_gate
        # Offload output gate from single-CTA decode epilogues onto a PDL-overlapped
        # vectorized CUDA kernel so scalar mGate loads do not serialize decode waves.
        self._needs_gate_epilogue = (self.variant in (0, 4)) and has_gate
        self._launch_gate_raw = self._lib.launch_phase_output_gate_pdl
        self._gate_args = None
        kernel_pdl = self.pdl or self._needs_gate_epilogue
        kernel_has_gate = has_gate and not self._needs_gate_epilogue
        self._fn = _compile_kernel(
            self.variant, region, page_size, k_stages, p_stages, sV_slots, v_gran,
            maxreg_w45, evict_kv, kernel_pdl, has_uk, has_uq, kernel_has_gate, wg0_pre,
            self.fold_prefix, self._device_index(device), maxreg_wg0=maxreg_wg0,
            kv_heads=kv_heads, qheads_per_kvhead=per_kv,
        )

    def bind(
        self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gate: torch.Tensor | None,
        output: torch.Tensor, lse: torch.Tensor, page_table: torch.Tensor,
        seqused_q: torch.Tensor | None, seqused_k: torch.Tensor | None,
        p0: torch.Tensor | None = None, l0: torch.Tensor | None = None,
    ) -> None:
        # The kernel's grid and row strides are compiled for one head pair; another pair's
        # tensors would launch and store wrong rows.
        heads = qwen35_attention_tensor_heads(q, k)[:2]
        if heads != (self.query_heads, self.kv_heads):
            raise ValueError(
                f"Sm100Decode is planned for {self.query_heads}Q/{self.kv_heads}KV, "
                f"got {heads[0]}Q/{heads[1]}KV tensors"
            )
        b = self.batch
        tensor_args, p0_t, l0_t, ov, lv, gv = prepare_sm100_decode_views(
            q, k, v, output, lse, page_table, seqused_q, seqused_k,
            batch=b, head_dim=256, needs_workspace=self.needs_workspace,
            has_uk=self._has_uk, has_uq=self._has_uq, dummies=self._dummies,
            p0=p0, l0=l0, gate=gate, with_gate=True, has_gate=self._has_gate,
        )
        self._bound_args = (*tensor_args, b, self.nc, self.splits, self.fold_k0, self.capacity)
        self._device = q.device
        self._merge_args = (
            self.merge_mode, 0, int(self.pdl), p0_t.data_ptr(), l0_t.data_ptr(),
            0 if not self._has_gate else gv.data_ptr(), ov.data_ptr(), lv.data_ptr(),
            self.splits, b * self.query_heads, self.fold_k0,
        )
        self._gate_args = (
            (ov.data_ptr(), gv.data_ptr(), ov.data_ptr(), b * self.query_heads * 256, 1)
            if self._needs_gate_epilogue
            else None
        )

    def release_bindings(self) -> None:
        self._gate_args = None
        super().release_bindings()

    def run(self) -> None:
        super().run()
        if self._needs_gate_epilogue:
            stream = torch.cuda.current_stream(self._device).cuda_stream
            status = self._launch_gate_raw(*self._gate_args, stream)
            if status:
                raise RuntimeError(f"CUDA Qwen3.5 PDL output gate launch failed: {status}")


def run_sm100_decode(
    q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, gate: torch.Tensor | None,
    output: torch.Tensor, lse: torch.Tensor, page_table: torch.Tensor,
    seqused_k: torch.Tensor | None, *, capacity: int, region: int,
    workspace: torch.Tensor | None = None, seqused_q: torch.Tensor | None = None,
) -> None:
    """Stateless SM100 tcgen05 decode launch with zero per-shape plan cache or host sync.

    ``Q[B,1,Hq,256]`` and ``K/V[P,page,Hkv,256]`` for any admitted ``(Hq, Hkv)``.
    """
    from .decode import library

    b, page_size = q.shape[0], k.shape[1]
    query_heads, kv_heads, per_kv = qwen35_attention_tensor_heads(q, k)
    plan_batch = _plan_batch(b, kv_heads)
    splits = (capacity + region - 1) // region
    dev = q.device
    torch.cuda.set_device(dev)
    (
        variant, k_stages, p_stages, sV_slots, v_gran, maxreg_w45,
        nc, pdl, merge_mode, wg0_pre, evict_kv,
    ) = select_sm100_decode_plan(plan_batch, capacity, splits, sm_count=_get_sm_count(dev))
    fold_k0 = select_sm100_decode_fold_k0(plan_batch, capacity, splits, nc, variant)
    maxreg_wg0 = select_sm100_decode_maxreg_wg0(plan_batch, splits, variant)
    has_uk, has_uq, has_gate = seqused_k is not None, seqused_q is not None, gate is not None
    use_gate_epilogue = (variant in (0, 4)) and has_gate
    fn = _compile_kernel(
        variant, region, page_size, k_stages, p_stages, sV_slots, v_gran,
        maxreg_w45, evict_kv, pdl or use_gate_epilogue, has_uk, has_uq,
        has_gate and not use_gate_epilogue, wg0_pre,
        fold_k0 >= 2, Sm100Decode._device_index(dev), maxreg_wg0=maxreg_wg0,
        kv_heads=kv_heads, qheads_per_kvhead=per_kv,
    )
    p0_ws, l0_ws = (
        allocate_sm100_decode_workspace(workspace, rows=b * query_heads, splits=splits, head_dim=256, device=dev, validate=True)
        if variant == 3 else (None, None)
    )
    tensor_args, p0_t, l0_t, ov, lv, gv = prepare_sm100_decode_views(
        q, k, v, output, lse, page_table, seqused_q, seqused_k,
        batch=b, head_dim=256, needs_workspace=variant == 3, has_uk=has_uk, has_uq=has_uq,
        dummies=_get_dummies(dev), p0=p0_ws, l0=l0_ws, gate=gate, with_gate=True, has_gate=has_gate,
    )
    fn(*tensor_args, b, nc, splits, fold_k0, capacity)
    if variant == 3:
        stream = torch.cuda.current_stream(dev).cuda_stream
        status = library().launch_phase_merge_fast(
            merge_mode, 0, int(pdl), p0_t.data_ptr(), l0_t.data_ptr(),
            0 if not has_gate else gv.data_ptr(), ov.data_ptr(), lv.data_ptr(),
            splits, b * query_heads, fold_k0, stream,
        )
        if status:
            raise RuntimeError(f"CUDA Qwen3.5 fast phase merge launch failed: {status}")
    elif use_gate_epilogue:
        stream = torch.cuda.current_stream(dev).cuda_stream
        status = library().launch_phase_output_gate_pdl(
            ov.data_ptr(), gv.data_ptr(), ov.data_ptr(), b * query_heads * 256, 1, stream,
        )
        if status:
            raise RuntimeError(f"CUDA Qwen3.5 PDL output gate launch failed: {status}")
