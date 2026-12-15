<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.8 QSA backward

This package ports the September 20 saved-context experiment. It preserves the
existing training forward arithmetic and adds an auxiliary natural-log LSE
store. The CuTe backward specializes NVIDIA cuDNN frontend DSA H16/M128 at the
revision in `provenance.json`; NVIDIA files retain their Apache-2.0 license.
Namespace changes and source hashes are recorded individually. No experiment
checkout or runtime source extraction is required by the package.

The ABI is BF16 Q/O/dO `[B,S,24,256]`, separate K/V `[B,S,2,256]`, FP32 LSE
`[B,S,24]`, unique causal request-local int32 routes `[B,S,2051]` with valid
prefix counts `[B,S]`. Empty routes use count zero. B/S must be positive.
The provider is restricted to B200/SM100. A temporary D576 carrier and padded
16-head groups adapt split QSA K/V to DSA; this is not a native D256-I/O kernel.
The specialization removes arithmetic on known-zero lanes. Single-token rows
use their analytic derivative. FP32 atomic dKV is not bitwise deterministic.
Only first-order gradients are supported.

Compiled code is cached by device, dtype and route width; activations, routes,
carriers and gradient workspace are invocation-owned. The HF/FSDP integration
owns save/recompute policy in
[`integrations/transformers/qwen3_8/qsa_config.py`](../../../../integrations/transformers/qwen3_8/qsa_config.py).
The launch defaults, memory tradeoffs, and qualification status are documented in
[Qwen3.8 implementation](../../../../../../docs/implementation/qwen38.md) and
[Qwen3.8 kernel benchmarks](../../../../../../docs/benchmarks/qwen38/kernel.md).
