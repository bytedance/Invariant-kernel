# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-21.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/common/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Shared persistent LPT and fixed-region tile schedulers for SM100 FA4 producers."""

from dataclasses import dataclass
from typing import Tuple

import cutlass
import cutlass.cute as cute
from cutlass import Int32, const_expr
from cutlass.cute import FastDivmodDivisor
from quack.cute_dsl_utils import ParamsBase

from flash_attn.cute.tile_scheduler import (
    SchedulerState,
    SchedulingMode,
    SingleTileLPTScheduler,
    TileSchedulerArguments,
    WorkTileInfo,
)


class PersistentLPTScheduler:
    """Persistent L2-swizzled LPT scheduler with zigzag wave balancing."""

    def __init__(self, params: SingleTileLPTScheduler.Params, wave: Int32, lane: Int32, grid_x: Int32, *, loc=None, ip=None):
        self.params = params
        self._wave = wave
        self._lane = lane
        self._grid_x = grid_x
        self._loc = loc
        self._ip = ip

    @staticmethod
    def to_underlying_arguments(args: TileSchedulerArguments, *, scheduling_mode: SchedulingMode = SchedulingMode.STATIC, loc=None, ip=None):
        assert scheduling_mode == SchedulingMode.STATIC
        return SingleTileLPTScheduler.Params.create(args, scheduling_mode=scheduling_mode, loc=loc, ip=ip)

    @staticmethod
    @cute.jit
    def create(params: SingleTileLPTScheduler.Params, ctx: SchedulerState | None = None, *, loc=None, ip=None) -> "PersistentLPTScheduler":
        return PersistentLPTScheduler(params, Int32(0), cute.arch.block_idx()[0], cute.arch.grid_dim()[0], loc=loc, ip=ip)

    @staticmethod
    def get_grid_shape(params: SingleTileLPTScheduler.Params, *, loc=None, ip=None) -> Tuple[Int32, Int32, Int32]:
        sm_count = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
        return (cutlass.min(sm_count, params.total_blocks), Int32(1), Int32(1))

    @cute.jit
    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        params = self.params
        mapped_lane = self._lane if (self._wave & 1) == 0 else (self._grid_x - 1 - self._lane)
        eff_idx = self._wave * self._grid_x + mapped_lane
        bidhb, l2_mod = divmod(eff_idx, params.l2_major_divmod)
        block, bidhb_residual = 0, 0
        if bidhb < params.num_hb_quotient:
            block, bidhb_residual = divmod(l2_mod, params.l2_minor_divmod)
        else:
            block, bidhb_residual = divmod(l2_mod, params.l2_minor_residual_divmod)
        bidhb_actual = bidhb * params.l2_minor + bidhb_residual
        batch_idx, head_idx = divmod(bidhb_actual, params.num_head_divmod)
        if const_expr(params.lpt):
            block = params.num_block - 1 - block
        is_valid = eff_idx < params.total_blocks
        return WorkTileInfo((Int32(block), Int32(head_idx), Int32(batch_idx), Int32(0)), is_valid)

    @cute.jit
    def initial_work_tile_info(self, *, loc=None, ip=None):
        return self.get_current_work(loc=loc, ip=ip)

    def prefetch_next_work(self, *, loc=None, ip=None):
        pass

    @cute.jit
    def advance_to_next_work(self, *, loc=None, ip=None):
        self._wave = self._wave + 1
        return self.get_current_work()

    def producer_tail(self, *, loc=None, ip=None):
        pass

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in [self.params, self._wave, self._lane, self._grid_x]:
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    def __new_from_mlir_values__(self, values):
        rebuilt = []
        for obj, n_items in zip([self.params, self._wave, self._lane, self._grid_x], self._values_pos):
            rebuilt.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return PersistentLPTScheduler(*rebuilt, loc=self._loc)


class Persistent2CtaLPTScheduler:
    """Persistent zigzag LPT scheduler for 2-CTA clusters (longest blocks first, heads grouped per block)."""

    @dataclass
    class Params(ParamsBase):
        num_block_cluster: Int32
        num_hb_divmod: FastDivmodDivisor
        num_head_divmod: FastDivmodDivisor
        total_blocks_cluster: Int32
        per_chunk: Int32
        stripe_m: Int32
        num_full_groups: Int32
        full_clusters_per_chunk: Int32
        stripe_divmod: FastDivmodDivisor
        stripe_hb_divmod: FastDivmodDivisor
        rem_m_divmod: FastDivmodDivisor
        cluster_shape_m: cutlass.Constexpr[int] = 2
        lpt: cutlass.Constexpr[bool] = True
        v_chunks: cutlass.Constexpr[int] = 1

        @staticmethod
        def create(
            args: TileSchedulerArguments,
            *,
            scheduling_mode: SchedulingMode = SchedulingMode.STATIC,
            v_chunks: int = 1,
            loc=None,
            ip=None,
        ) -> "Persistent2CtaLPTScheduler.Params":
            num_block_cluster = cute.ceil_div(args.num_block, cute.size(args.cluster_shape_mn))
            num_hb = args.num_head * args.num_batch
            per_chunk = num_block_cluster * num_hb
            total_blocks_cluster = per_chunk * v_chunks
            sm_count = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
            cluster_m = cute.size(args.cluster_shape_mn)
            stripe_m = max(1, sm_count // cluster_m)
            num_full_groups = num_block_cluster // stripe_m
            rem_m = num_block_cluster - num_full_groups * stripe_m
            full_clusters_per_chunk = num_full_groups * stripe_m * num_hb
            return Persistent2CtaLPTScheduler.Params(
                num_block_cluster,
                FastDivmodDivisor(num_hb),
                FastDivmodDivisor(args.num_head),
                total_blocks_cluster,
                per_chunk,
                Int32(stripe_m),
                num_full_groups,
                full_clusters_per_chunk,
                FastDivmodDivisor(stripe_m),
                FastDivmodDivisor(stripe_m * num_hb),
                FastDivmodDivisor(cutlass.max(rem_m, 1)),
                cluster_shape_m=args.cluster_shape_mn[0],
                lpt=args.lpt,
                v_chunks=v_chunks,
            )

    def __init__(self, params: Params, wave: Int32, lane: Int32, grid_clusters: Int32, *, loc=None, ip=None):
        self.params = params
        self._wave = wave
        self._lane = lane
        self._grid_clusters = grid_clusters
        self._loc = loc
        self._ip = ip

    @staticmethod
    def to_underlying_arguments(args: TileSchedulerArguments, *, scheduling_mode: SchedulingMode = SchedulingMode.STATIC, v_chunks: int = 1, loc=None, ip=None):
        assert scheduling_mode == SchedulingMode.STATIC
        return Persistent2CtaLPTScheduler.Params.create(args, scheduling_mode=scheduling_mode, v_chunks=v_chunks, loc=loc, ip=ip)

    @staticmethod
    @cute.jit
    def create(params: Params, ctx: SchedulerState | None = None, *, loc=None, ip=None) -> "Persistent2CtaLPTScheduler":
        return Persistent2CtaLPTScheduler(
            params, Int32(0), cute.arch.cluster_idx()[0], cute.arch.cluster_dim()[0], loc=loc, ip=ip
        )

    @staticmethod
    def get_grid_shape(params: Params, *, loc=None, ip=None) -> Tuple[Int32, Int32, Int32]:
        sm_count = cutlass.utils.HardwareInfo().get_device_multiprocessor_count()
        max_ctas = (sm_count // params.cluster_shape_m) * params.cluster_shape_m
        grid_x = cutlass.min(max_ctas, params.total_blocks_cluster * params.cluster_shape_m)
        return (grid_x, Int32(1), Int32(1))

    @cute.jit
    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        mapped_lane = self._lane if (self._wave & 1) == 0 else (self._grid_clusters - 1 - self._lane)
        eff_idx = self._wave * self._grid_clusters + mapped_lane
        if const_expr(self.params.v_chunks == 2):
            v_chunk = eff_idx & 1
            pair_idx = eff_idx >> 1
            block_idx, hn_idx = divmod(pair_idx, self.params.num_hb_divmod)
        else:
            v_chunk = Int32(0)
            c_idx = eff_idx
            block_idx, hn_idx = Int32(0), Int32(0)
            if c_idx < self.params.full_clusters_per_chunk:
                grp_idx, in_grp = divmod(c_idx, self.params.stripe_hb_divmod)
                hn_idx, local_b = divmod(in_grp, self.params.stripe_divmod)
                block_idx = grp_idx * self.params.stripe_m + local_b
            else:
                tail_idx = c_idx - self.params.full_clusters_per_chunk
                hn_idx, local_b = divmod(tail_idx, self.params.rem_m_divmod)
                block_idx = self.params.num_full_groups * self.params.stripe_m + local_b
        batch_idx, head_idx = divmod(hn_idx, self.params.num_head_divmod)
        if const_expr(self.params.lpt):
            block_idx = self.params.num_block_cluster - 1 - block_idx
        is_valid = eff_idx < self.params.total_blocks_cluster
        return WorkTileInfo((Int32(block_idx), Int32(head_idx), Int32(batch_idx), Int32(v_chunk)), is_valid)

    @cute.jit
    def initial_work_tile_info(self, *, loc=None, ip=None):
        return self.get_current_work(loc=loc, ip=ip)

    def prefetch_next_work(self, *, loc=None, ip=None):
        pass

    @cute.jit
    def advance_to_next_work(self, *, loc=None, ip=None):
        self._wave = self._wave + 1
        return self.get_current_work()

    def producer_tail(self, *, loc=None, ip=None):
        pass

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in [self.params, self._wave, self._lane, self._grid_clusters]:
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    def __new_from_mlir_values__(self, values):
        rebuilt = []
        for obj, n_items in zip([self.params, self._wave, self._lane, self._grid_clusters], self._values_pos):
            rebuilt.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        return Persistent2CtaLPTScheduler(*rebuilt, loc=self._loc)


class RegionTileScheduler:
    """Virtual split: one CTA visits its Q tile's regions in ascending order.

    Supports both single-tile and persistent base schedulers. Every warp role
    receives the same (m_block, head, batch, region) sequence and runs its
    per-work-tile body once per region.
    """

    def __init__(self, base, count_fn, m_block, head_idx, batch_idx, region, count, v_chunk,
                 *, loc=None, ip=None):
        self.base = base
        self.count_fn = count_fn
        self._m_block = m_block
        self._head_idx = head_idx
        self._batch_idx = batch_idx
        self._region = region
        self._count = count
        self._v_chunk = v_chunk
        self._loc = loc
        self._ip = ip

    @staticmethod
    def create(base, count_fn):
        zero = Int32(0)
        return RegionTileScheduler(base, count_fn, zero, zero, zero, zero, zero, zero)

    @cute.jit
    def get_current_work(self, *, loc=None, ip=None) -> WorkTileInfo:
        return WorkTileInfo(
            (self._m_block, self._head_idx, self._batch_idx, self._region),
            self._region < self._count,
        )

    @cute.jit
    def initial_work_tile_info(self, *, loc=None, ip=None):
        work = self.base.initial_work_tile_info()
        m_block, head_idx, batch_idx, v_chunk = work.tile_idx
        count = Int32(0)
        if work.is_valid_tile:
            count = self.count_fn(m_block, batch_idx)
        self._m_block, self._head_idx, self._batch_idx, self._v_chunk = m_block, head_idx, batch_idx, v_chunk
        self._region, self._count = Int32(0), count
        return self.get_current_work()

    def prefetch_next_work(self, *, loc=None, ip=None):
        pass

    @cute.jit
    def advance_to_next_work(self, *, loc=None, ip=None):
        next_region = self._region + 1
        if next_region < self._count:
            self._region = next_region
        else:
            work = self.base.advance_to_next_work()
            if work.is_valid_tile:
                m_block, head_idx, batch_idx, v_chunk = work.tile_idx
                self._m_block, self._head_idx, self._batch_idx, self._v_chunk = m_block, head_idx, batch_idx, v_chunk
                self._region = Int32(0)
                self._count = self.count_fn(m_block, batch_idx)
            else:
                self._region = next_region
        return self.get_current_work()

    def producer_tail(self, *, loc=None, ip=None):
        pass

    def _fields(self):
        return [self.base, self._m_block, self._head_idx, self._batch_idx,
                self._region, self._count, self._v_chunk]

    def __extract_mlir_values__(self):
        values, self._values_pos = [], []
        for obj in self._fields():
            obj_values = cutlass.extract_mlir_values(obj)
            values += obj_values
            self._values_pos.append(len(obj_values))
        return values

    def __new_from_mlir_values__(self, values):
        rebuilt = []
        for obj, n_items in zip(self._fields(), self._values_pos):
            rebuilt.append(cutlass.new_from_mlir_values(obj, values[:n_items]))
            values = values[n_items:]
        base, *rest = rebuilt
        return RegionTileScheduler(base, self.count_fn, *rest, loc=self._loc)
