# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma4 hooks for upstream veRL.

This module is intentionally importable as a veRL ``external_lib``. Importing it
applies the Gemma4 fully-sync compatibility patches needed before Ray workers
construct model, processor, and rollout components.
"""

from invariant_kernel.integrations.verl.gemma4.patches.orchestrator import (
    apply_gemma4_verl_patches,
)


apply_gemma4_verl_patches()


__all__ = ["apply_gemma4_verl_patches"]
