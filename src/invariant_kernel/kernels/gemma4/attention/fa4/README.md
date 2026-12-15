<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Gemma 4 global FA4 phase kernels

SM100/B200, BF16, Q[B,Q,16,512], independent K/V[...,2,512]. Q is already
scaled by its owning frontend; attention scale is 1. Contiguous and paged 32/64/128
KV, bottom-right causal visibility (causal-only text backbone).
The vLLM and HF/FSDP adapters select this family for global forward attention.
SWA, backward and cache writes remain separate providers.

`runtime.Attention` retains the Gemma FA4 plan ABI, and
`runtime.run_varlen_paged_virtual` provides the single-launch ragged varlen
(`cu_seqlens_q`) + paged KV virtual-split entry point for vLLM prefill.
`runtime.Config` defaults to `region_size=256`, `tile_n=32`, `pack_gqa=True`,
`warp_merge=True` (and supports `region_size in (256, 512)`). Q capacity 1
selects `decode_sm100.Sm100Decode` when eligible (falling back to the warp-MMA
split decode + ordered merge); larger Q selects the 2-CTA virtual split with no
partial workspace (`workspace_bytes` 0). `route="decode"` forces the decode at
any query capacity; it is the virtual split's bitwise reference. The explicit
split prefill producer is retired. The selected device arithmetic is the original
FA4 SoftmaxSm100 family, not the paused transposed SFU-only experiment.

Both phases use BF16 K16 product grouping, descending KV32 tiles, origin-zero
logical regions (R512 model default; explicit R256 reproduction), FP32 normalized
partials/LSE and the ascending ordered merge recurrence. The final output is BF16.
Keep one R across phases. The number of logical regions is ceil(KV capacity/R).

Virtual split: compiled purely causal (`is_causal=True, clip_causal=True,
mask_mod=None, has_aux_tensors=False`, `use_2cta_instrs=True`, `q_stage=1`,
`separate_kv_smem=True`, `dual_correction=True`, `sm_stats_ping_pong=True`,
`virtual_g_tmem_cols=0`, `regs=(120, 184, 24)`); a region in which a row sees no
key has LSE -inf and is skipped by the fold exactly as by the merge. Below
`capacity=65536` on contiguous/aligned non-debug prefill (`dual_v=True`), one
fused virtual launch computes both PV256 slices together; at
`capacity >= 65536` (and for ragged varlen / debug), two PV256 slice launches
execute with `is_persistent=False` (eliminating L2 head-flipping, optionally
overlapped across an auxiliary CUDA stream with `try/finally` event join and
`record_stream` when CTA count fits on the GPU and stream capture is inactive).
`qk_n_factor=2` (`k2v4` separate KV rings) is enabled on contiguous and
`page_size=32` KV (falling back to `qk_n_factor=1` with `k4v4` rings on
`page_size=64/128`), and S/P double buffering applies as in Qwen3.5; with KV32
the dropped-`o_acc` negative control is not observable (the PV is complete
before softmax finishes the next tile), so the barrier is kept on the Qwen3.5
evidence.
`tests/kernels/test_gemma4_fa4_virtual_split.py` compares both slices' partials,
partial LSE, merge prefixes, output and LSE with the decode across causal,
prefix, paged, R256, rescale and variable-Q cases.

Decode computes QK512 once per query/KVhead/region with K×Qᵀ m16n8k16, then
computes full PV512 through Vᵀ×Pᵀ (when `WarpDecode` fallback is used). Eight
GQA heads occupy N8. Two warps own QK rows, four own 128 output dimensions each.
Swizzled SMEM + cp.async + ldmatrix transport, 128 threads, 148 registers/thread,
75,520 B dynamic SMEM plus 1,024 B static, zero stack/spill in the measured
build. One producer writes both original PV256 partial slices and LSE copies,
then the existing two merges run. All empty slots are explicitly written,
removing the four scratch-fill launches for D. Virtual P/F uses 1 launch when
`dual_v=True` (`capacity < 65536`) or 2 launches (one per PV256 slice); warp D
uses 3 (or 1–2 with `Sm100Decode`). No query padding to 128 in D.

The CUDA binding compiles at plan time with the declared CUDA_HOME toolkit and
caches under `$XDG_CACHE_HOME/invariant_kernel/gemma4_fa4_phase` (or an explicit
`build_dir` argument). Cache keys contain source/flags, so immutable
compiler/runtime/binary receipts remain necessary for evidence.
No dependency installation or environment migration is performed.

For Q capacity 1 on SM100/B200 when eligible, `runtime.Attention` dispatches to
`decode_sm100.Sm100Decode`, while causal D=512 backward dispatches all sequence
lengths (using exact causal zero-padding to `max(256, ceil_128(N))` when needed)
to `bwd_sm100.gemma4_d512_backward_sm100`. See the
[attention contract](../../../../../../docs/implementation/attention.md) and
[Gemma 4 kernel benchmarks](../../../../../../docs/benchmarks/gemma4/kernel.md).
