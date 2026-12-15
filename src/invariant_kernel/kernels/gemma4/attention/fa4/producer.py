# Copyright (c) 2022, the respective contributors, as shown by the flash-attention AUTHORS file
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: BSD-3-Clause
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-11-24.
#
# Original file was released under the BSD 3-Clause License, with the full
# license text available at src/invariant_kernel/kernels/gemma4/attention/fa4/LICENSE.flash-attention.
#
# This modified file is released under the same license.

"""Gemma 4 SM100 FA4 fixed-region virtual-split producer (QK512 / PV256, KV32)."""

from typing import Optional

from ....common.fa4.producer import (
    DescaleTensors,
    FixedRegionForwardSm100Base,
)


class FixedRegionForwardSm100(FixedRegionForwardSm100Base):
    """Gemma 4 QK512/PV256/KV32 specialization of the shared SM100 FA4 producer."""

    _ALLOW_CROSS_REGION_QK = False
    _DEFAULT_PAGED_K_SINGLE_TILE = True
    _DEFAULT_SEPARATE_KV_SMEM = True

    def _validate_model_geometry(
        self,
        *,
        head_dim: int,
        head_dim_v: Optional[int],
        is_causal: bool,
        is_local: bool,
        is_split_kv: bool,
        use_2cta_instrs: bool,
        s_double_buffer: bool,
        n_block_size: int,
        qk_n_factor: int,
    ) -> None:
        assert head_dim == 512 and head_dim_v == 256
        assert is_split_kv and not is_local
        assert qk_n_factor == 1 or (
            use_2cta_instrs and s_double_buffer and n_block_size == 32 and head_dim == 512
        )


__all__ = ["DescaleTensors", "FixedRegionForwardSm100"]
