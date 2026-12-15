# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/common/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Warp-role barriers for pinned CUTLASS DSL 4.6.2.

Role participants meet at distinct program counters. Legacy bar.sync implies
CTA-wide aligned control flow; keep the counts/order and express unaligned
barrier.cta.sync instead, following the repository's qualified MoE helper.
"""
import cutlass
import cutlass.cute as cute
from cutlass.cutlass_dsl import dsl_user_op
from cutlass._mlir.dialects import nvvm
from flash_attn.cute.pipeline import NamedBarrier


@dsl_user_op
def role_sync(barrier_id, number_of_threads, *, loc=None, ip=None):
    nvvm.barrier_cta_sync(
        cutlass.Int32(barrier_id).ir_value(loc=loc, ip=ip),
        thread_count=cutlass.Int32(number_of_threads).ir_value(loc=loc, ip=ip),
        aligned=False, loc=loc, ip=ip,
    )


class RoleBarrier(NamedBarrier):
    @dsl_user_op
    def arrive_and_wait(self, *, loc=None, ip=None):
        role_sync(self.barrier_id, self.num_threads, loc=loc, ip=ip)

    @dsl_user_op
    def arrive_and_wait_w_index(self, index, *, loc=None, ip=None):
        role_sync(self.barrier_id + index, self.num_threads, loc=loc, ip=ip)

    @dsl_user_op
    def arrive_w_index(self, index, *, loc=None, ip=None):
        cute.arch.barrier_arrive(barrier_id=self.barrier_id + index,
                                number_of_threads=self.num_threads,
                                aligned=False, loc=loc, ip=ip)
