<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# GR virtual split-K source and execution contract

This experimental kernel derives its device schedule from Quack 0.6.4,
revision `4709411169dcc3dc4e23f8f32f385eb4b6871d9d`,
[`quack/gemm_sm100.py`](https://github.com/Dao-AILab/quack/blob/4709411169dcc3dc4e23f8f32f385eb4b6871d9d/quack/gemm_sm100.py).
Quack is Apache-2.0 licensed; its license is retained as `LICENSE.quack`.
The initial kernel-method extraction is traceable in the local experiment's
`extraction.json`. Imported Quack helpers are unmodified. No installed provider
or environment package is patched by this module.

The mechanism reference is NVIDIA CUTLASS at
`f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`,
[`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py).
Its BSD-3-Clause notice is retained separately for the shared example ancestry.
The local matching source, rather than an unpinned current example, was read.
The implementation uses CUTLASS DSL 4.6.2 and the existing SM100 TMA/UMMA
pipeline primitives. No Gemma 4 provider consumes this kernel.

The borrowed mechanisms are asynchronous A/B TMA rings, descriptor prefetch,
warp-specialized UMMA, TMEM allocation and full/empty barriers, persistent
output-tile scheduling, and asynchronous epilogue stores. The new execution
schedule publishes one TMEM FP32 partial per K1024 region and folds the ten
partials in the epilogue warps' registers. It casts only the final prefix to
BF16. The A/B ring advances continuously across region boundaries.

The intended ABI is BF16 SM100, K10240, N4/320/336, dense row-major M>0;
output row strides must be 16-byte aligned. No new Parameters, packing,
autograd, compiler numerical policy or model dispatch is defined here.
Only explicit direct callers execute this candidate. The debug specialization
exports actual FP32 partials and prefixes; normal execution needs no global
partial workspace. Runtime correctness/performance reports remain scoped
kernel diagnostics until their corresponding boundary is qualified.


Implementation classification: the new work changes accumulator ownership and
transport while preserving the explicit S10 partial/prefix arithmetic. The
frozen direct arithmetic oracle is Quack SEPARATE with BM64/BN64/BK64/S10.
A/B memory transfer, the UMMA per-region loop and final output epilogue are
inherited; the kernel method owns the inter-region TMEM handoff and FP32 fold.

The policy uses explicit splitting below M1024 for merged/down and below M2048
for injection. Larger merged/down calls use 64x64, 128x64, 128x96, 128x176 across
M boundaries 1024, 2048, 4096 and 8192; injection uses 64x16. These are measured physical
choices within the same arithmetic family, with boundary±1 tests in the local
handoff. A changed policy requires new cross-route tests; these observations
are not a universal optimum or an operator/model qualification record.


The optional September 11 PDL path mechanically extracts the pinned Quack
`split_k_reduce.py` (SHA256 `98443049a761e80706cec5e8adfbe709fecfb198c29cfc4513bbc8e73b783895`)
into `reduce_pdl.py`, changing only namespace/cache identity and the launch,
wait, and trigger instructions. `explicit_pdl.py` consumes Quack's validated
GEMM plan and identical workspace, epilogue, and scheduler APIs. Its initial
warmup also resolves/runs the original plan; steady calls launch only one
producer and one reducer. The process policy freezes before first execution.
Virtual large-M arithmetic and all S10/BK64 reduction/cast boundaries are unchanged.
