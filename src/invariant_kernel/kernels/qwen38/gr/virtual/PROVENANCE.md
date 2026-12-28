<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# GR virtual split-K source and execution contract

## Upstream provenance and runtime environment

`VirtualGemmSm100` (`src/invariant_kernel/kernels/common/linear/virtual_sm100.py`,
re-exported by `sm100.py`) originally derived its SM100 device schedule from
QuACK 0.6.4, revision `4709411169dcc3dc4e23f8f32f385eb4b6871d9d`,
[`quack/gemm_sm100.py`](https://github.com/Dao-AILab/quack/blob/4709411169dcc3dc4e23f8f32f385eb4b6871d9d/quack/gemm_sm100.py).
QuACK is Apache-2.0 licensed; its license is retained as `LICENSE.quack`.
The SM100 TMA/UMMA pipeline ancestry also references NVIDIA CUTLASS at revision
`f3fde58372d33e9a5650ba7b80fc48b3b49d40c8`,
[`dense_gemm_persistent.py`](https://github.com/NVIDIA/cutlass/blob/f3fde58372d33e9a5650ba7b80fc48b3b49d40c8/examples/python/CuTeDSL/blackwell/dense_gemm_persistent.py),
whose BSD-3-Clause notice is retained as `LICENSE.nvidia`.

At runtime, this subpackage executes against the repository's pinned toolchain
(`CUTLASS DSL 4.8.0`, `QuACK 0.6.5` in `pyproject.toml` and
`provenance/sources.toml`), compiling C-ABI kernels via the local-NVMe CuTe AOT
cache (`load_or_compile_cute_aot`). No installed environment package is mutated
on disk.

## Live integration and ABI contract

`gr_gemm(x, weight, out)` is the production SM100 forward entry point for
Qwen4-family long-`K` Hyper-Connection Gated Residual (GR) projections,
dispatched by `qwen38_gr_linear_forward` (`invariant_kernel::qwen38_gr_linear`
in `src/invariant_kernel/kernels/qwen38/gr/gated_residual.py`) whenever `K` is
a supported `hyper_hidden_size` (`ALL_QWEN4_SPECS` in
`src/invariant_kernel/kernels/qwen38/spec.py`):

- **Qwen3.8-Flash-Next**: `K = 10240` (`split_k = 10`), `N in {4, 320, 336}`
  (`inject`, `down`, and rollout padded `merged_down_inject`).
- **Qwen4-35B-A3B**: `K = 8192` (`split_k = 8`), `N in {4, 256, 272}`
  (`inject`, `down`, and rollout padded `merged_down_inject`).

Both vLLM rollout (`src/invariant_kernel/integrations/vllm/qwen3_8/gr.py`) and
Hugging Face / VeOmni / VeRL training
(`src/invariant_kernel/integrations/transformers/qwen3_8/gated_residual.py`)
route through `qwen38_gr_linear_forward`, which owns output allocation and
backward VJP registration. No Gemma 4 or Qwen3.5 provider consumes this kernel.

The BF16 SM100 ABI requires 2D contiguous-`K`/`N` operands (`stride(1) == 1`)
with `M > 0` and 16-byte-aligned rows (`stride(0) % 8 == 0`,
`data_ptr() % 16 == 0`). `virtual_gemm(..., debug=...)` accepts an optional
contiguous FP32 `[2, split_k, M, N]` observer tensor for untimed partial/prefix
diagnostics; normal virtual execution allocates zero global partial workspace.

## Arithmetic contract and SM100 physical schedule

The inherited mechanisms are asynchronous A/B TMA rings, descriptor prefetch,
warp-specialized UMMA (`UMMA_K=16`), TMEM allocation and full/empty barriers,
persistent/CLC output-tile scheduling, and asynchronous epilogue stores.
The virtual split-K schedule publishes one TMEM FP32 partial per `K = 1024`
region (`split_k = K // 1024`), folds the `split_k` partials in ascending split
order (`0 .. split_k - 1`) in epilogue registers while the A/B ring advances
continuously across region boundaries, and casts only the completed FP32 sum to
BF16. Every physical branch below is `0-ULP` bitwise identical to the frozen
QuACK `SplitKMode.SEPARATE` (`BM64/BN64/BK64`, `split_k = K // 1024`) oracle:

- **Injection (`N = 4`)**:
  - `M < 2048` (`explicit_gemm_pdl`, `_PDL_ENABLED = True` by default):
    `M <= 128` runs the 4-warp AOT CuTe `_LeanSplitK10Sm100` (`64x8x128`,
    `ab_stage=8`, `early_pdl_tail=2`) into a reusable per-device FP32 scratch
    buffer followed by the 1-warp Triton `_tiny_reduce_s10_n4_pdl` reducer;
    `128 < M < 2048` launches QuACK's staged `SplitKMode.SEPARATE` producer
    (`128x16x64`) paired with `GrSplitKReducePDL`.
  - `M >= 2048` (`virtual_gemm`): persistent 1-CTA `64x16x64`.
- **Down (`N in {256, 320}`) and Merged Down+Inject (`N in {272, 336}`)**:
  - `M <= 384` (`explicit_gemm_pdl`, `_PDL_ENABLED = True` by default): runs
    4-warp AOT CuTe `_LeanSplitK10Sm100` into a reusable per-device FP32
    scratch buffer followed by `GrSplitKReducePDL`, selecting 1-CTA `64x64x64`
    (`M <= 4` and `64 < M <= 128`), 1-CTA `64x32x128` (`4 < M <= 64`), 2-CTA
    `256x64x64` (`128 < M <= 256`, `cluster=(2, 1)`), and 2-CTA `256x128x64`
    (`256 < M <= 384`, `cluster=(2, 1)`).
  - `M > 384` (`virtual_gemm`, with `large_tile_n = {256: 128, 272: 160, 320: 160, 336: 192}[N]`):
    selects 2-CTA non-persistent `128x32x128` (`384 < M <= 768`), 2-CTA
    non-persistent `128x64x128` (`768 < M <= 2048`), 4-CTA non-persistent
    `128 x large_tile_n x 64` (`2048 < M <= 6144`, `cluster=(2, 2)`), 4-CTA CLC
    persistent `256 x large_tile_n x 64` (`6144 < M <= 24576` for unpadded
    `N in {256, 320}`, `cluster=(2, 2)`), and 2-CTA CLC persistent
    `256 x large_tile_n x 64` (`AlongM`, `swizzle=1`, `cluster=(2, 1)`) for all
    larger `M`.

Cross-threshold and `+1` parity across all routes are verified in
`tests/kernels/test_qwen38_gated_residual_sm100.py`,
`tests/kernels/test_qwen4_35b_gr_moe.py`, and
`tests/contracts/test_plus1_eligibility_contracts.py`. Any change to tile or
threshold routing requires matching cross-route `0-ULP` tests.

## PDL split-K reducer provenance

`reduce_pdl.py` (`GrSplitKReducePDL`) is a mechanical extraction of pinned
QuACK `split_k_reduce.py` (SHA256
`98443049a761e80706cec5e8adfbe709fecfb198c29cfc4513bbc8e73b783895`), changing
only namespace/cache identity, CuTe AOT disk caching, and Programmatic
Dependent Launch (`use_pdl=True`, `griddepcontrol_wait`, and
`griddepcontrol_launch_dependents`) instructions. It preserves the deterministic
ascending split reduction and shared `apply_linear_epilogue` math (`0-ULP`
identical across all `split_k` and `BK64` reduction/cast boundaries).
