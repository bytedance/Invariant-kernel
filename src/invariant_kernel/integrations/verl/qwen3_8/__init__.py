# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.8-Next VeRL/FSDP runtime hooks.

Kept stdlib-only with zero eager imports so ``verl.qwen3_8.worker`` and
``verl.qwen3_8.rl_contract`` can load before CUDA/PyTorch initialization.
"""
