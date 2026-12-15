# Copyright contributors to the vLLM project
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: Apache-2.0
#
# This file has been modified by ByteDance Ltd. and/or its affiliates on 2026-09-21.
#
# Original file was released under the Apache License 2.0, with the full
# license text available at https://www.apache.org/licenses/LICENSE-2.0.
#
# This modified file is released under the same license.

# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
# SPDX-FileCopyrightText: Songlin Yang, Yu Zhang
#
# This file contains code copied from the flash-linear-attention project.
# The original source code was licensed under the MIT license and included
# the following copyright notice:
# Copyright (c) 2023-2025, Songlin Yang, Yu Zhang
from .fused_recurrent import fused_recurrent_gated_delta_rule
from .fused_sigmoid_gating import fused_sigmoid_gating_delta_rule_update

__all__ = [
    "fused_recurrent_gated_delta_rule",
    "fused_sigmoid_gating_delta_rule_update",
]
