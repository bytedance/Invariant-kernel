<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Failure modes and measurement traps

Read this before changing attention dispatch, workspace, graph capture, SWA, or profiling. These are recurring failure modes; verify each against the current candidate rather than treating it as presumed fact.

## Library names are not kernel identities

FlashInfer is an integration and dispatch layer; a FlashInfer prefill path may execute a
FlashAttention-family kernel or another backend/specialization. Likewise, “FA”, “native”, “Triton”,
or “cuBLASLt” is too coarse to rank performance or exactness. Identify the concrete dispatched
kernel, specialization, shapes, and integration boundary from source plus route counters or a trace.

Do not frame a comparison as “FlashInfer versus FlashAttention” when FlashInfer is dispatching that
FlashAttention kernel. Compare concrete calls such as the selected FA2/FA3/FA4/TRT specialization,
including planner, workspace, merge, and wrapper overhead where they belong to the operation.

## A proxy call is not the measured native winner

If profiling selects PyTorch/native for a shape, a separately exposed cuBLASLt or library wrapper is
not automatically the same tactic, launch policy, graph behavior, or latency. Never substitute a
proxy merely because it reaches the same vendor library. Qualify and profile the exact callable that
will be used at the production hook; otherwise keep the existing exact path or choose another fully
qualified Pareto point.

Global operator hooks make this especially important: redispatching to “native” may recurse through
the hook, while a bypass wrapper may select a different tactic. Treat shape-local native fallback as
an integration problem, not a naming problem.

## Model support is not the optimization task

When VeXact already loads the checkpoint and is batch/PD invariant, do not spend the task rebuilding
support or proving basic model availability. Inventory its real operator boundaries—such as separate
Q/K/V versus a fast engine's fused QKV—and reuse the fast engine's dispatch experience only after
translating shapes and call multiplicities to those boundaries.

## CUDA Graph can freeze the wrong topology

A short dummy capture can observe one split and omit the deterministic merge. Replaying that graph at 35k does not restore the missing reduction stage. When fixed splitting is configured, capture must retain producer plus merge even for a one-chunk dummy; verify short-capture-to-long-replay output and LSE bits.

FULL graph also freezes planner buffer capacity. A graph that fits BS1 may overflow at BS2 because capacity counts `(request, split)` work items. Use PIECEWISE for long context or dynamic SWA topology unless the exact production capacity has been proven.

## Same split size can still mean different arithmetic

Prefill and decode may differ in Q tile, split-internal traversal,
partial-state layout/dtype, merge tree, normalization, or store path. Keep a
specialization-changing Q-tile control to prove that preserving only the K
split is inadequate.

Log and assert the selected backend, dtype, page size, split tokens, Q chunk, `CTA_TILE_Q`, and merge state. Unsupported shapes should fail, not fall back to TRT, dynamic splitting, or a different prefill kernel.

## SWA changes the coordinate system

Decode splits are relative to each query's active window. Once sliding starts,
adjacent rows can have different origins, so a shared packed-Q origin changes
region boundaries. Test around both the window transition and split boundaries;
retain a qualified row-wise decode oracle for the sliding suffix.

## Workspace and tails change dispatch

The direct lab and integrated adapter can use different workspaces and prefill
microbatches. That changes bounded-workspace chunking and tail shapes. Prompt
length, GQA ratio, or a non-divisible microbatch can introduce short-Q tail
specializations that were absent from an even-sized test.

Run the bitwise matrix under both lab and production resource limits. Warm every production/tail shape to expose Triton or log-softmax JIT before measurement.

## Flat GEMM tactics are shape-specific kernel candidates

Do not classify a GEMM library as invariant or non-invariant globally. Route and qualify each `(K,N)` family. Small-M shapes that share bits can switch tactic at another M, and one random input can hide the change; use multiple seeds and target-row positions.

Split-K is not inherent to flat GEMM. A non-split implementation can accumulate K sequentially inside each independent output CTA and need no merge kernel. Conversely, a cuBLASLt/CuTe operator invocation can hide workspace partials plus a separate reduction kernel. Inspect tactic metadata and implementation/header semantics, then verify the actual launches only when ambiguity matters.

Output M/N tiling, cluster scheduling, persistence, swapping A/B, K tile, split boundaries, reduction
tree, and MMA choice are adjustable implementation parameters. Some change bits and some do not;
that is established empirically for the selected shape and path. Reprove the model-derived exactness
edges whenever they change. Model-visible dtype, cast/epilogue, routing, and combine semantics remain
part of the contract.

## M-indexed MoE tables can silently change arithmetic

A tuned table is dispatch logic, not merely a performance cache. Different M
buckets may select different K tiles, split policies, or MMA schedules, changing
K accumulation exactly where rollout decode, rollout prefill, and
training-forward token counts differ. Never enable a table wholesale without
recording and qualifying every selected tactic in the declared envelope.

Select and qualify candidates across representative decode, prefill, tail, and training M. The
selected paths may use different `BLOCK_K`, split-K, output tile, or stage/cluster policy when they
still produce the required exact outputs. Record all choices plus routing order, expert packing, and
combine order. `SPLIT_K=1` alone does not establish invariance.

## A decode-only optimum can penalize two prefill consumers

Training forward commonly shares the prefill arithmetic path. A configuration selected only for rollout decode can therefore regress both rollout TTFT and training throughput. Even with a 5k-token continuation, long decode does not make slow prefill irrelevant; decompose wall time by phase instead of inferring the bottleneck from TPOT.

Keep the decode-locked exact configuration as an oracle and Pareto endpoint, then search qualified
P/D/F kernel choices together and evaluate the alternatives in the actual verl critical path.

## vLLM E2E is not the final system boundary

vLLM E2E establishes engine plumbing, graph behavior, sampling, and rollout-side batch/PD exactness. It does not exercise the full verl scheduler, rollout-training transition, FSDP training forward, packing, gradient accumulation, communication overlap, multimodal handoff, or iteration memory pressure.

Do not freeze the production pin from kernel-lab or vLLM results alone. Preserve exact candidates and their component attribution, then re-profile them under the real verl workload and choose from the measured iteration-level Pareto frontier. Keep TTFT, TPOT, rollout wall time, training-forward time, and full iteration time separate; there is no universal scalar such as “1.5x slower” across those boundaries.

## Validation can be the OOM source

Returning logprobs for every prompt position can materialize a large FP32
`[tokens, vocabulary]` tensor. Estimate this allocation from the actual token
and vocabulary dimensions, and distinguish it from attention workspace, KV
cache, and model memory.

Prefer continuation-only or streaming selected-logprob validation. Until available, lower the KV-cache memory budget or shorten the validation continuation while preserving the boundary being checked; document the compromise.

## Timing the wrapper can reverse a ranking

Eager Python-wrapper CUDA events can include allocator, FFI, counter initialization, and other gaps differently across backends. Preallocation and CUDA Graph replay can reverse apparent rankings.

For split attention, measure the full call, not only the producer. Use:

- synchronized warmup at the actual shapes;
- recurring-buffer preallocation;
- CUDA Graph replay for stable end-to-end device timing;
- Nsight `cuda_gpu_kern_sum` within the intended NVTX range;
- stable clocks and interleaved contender order for close results.

Always report which boundary was timed. Kernel-lab latency cannot replace E2E TTFT/TPOT/throughput, and E2E timing alone cannot identify the kernel bottleneck.

## Cold start can masquerade as an E2E regression

Model import, checkpoint I/O, worker spawn, library JIT, and the first unseen M/config must stay
outside the timed region. A generic short warmup may not compile the prefill M, decode batch buckets,
tail M, or heuristic-selected launch configs used by the measured request.

Prefer loading the model once and switching qualified routes in the same worker when the integration
allows it. Otherwise exclude and report model-load time, prewarm the exact measured shapes, and avoid
repeated full-engine launches merely to test a shape-local operator. If a candidate is unexpectedly
many times slower than its device profile, first check in-timed JIT, route hits, wrapper/allocator
overhead, and tactic substitution before launching a longer workload.

## A weighted operator sum is not E2E

An H0/HW sum is valuable for selecting operator candidates, but it excludes scheduler behavior,
launch overlap, attention/GEMM interaction, sampling/logprobs, memory pressure, and training
critical-path effects. Label it `operator H0` or `operator Pareto`. Do not say “E2E profiled” until
the requested matched engine workload has actually completed, and do not say “full RL Pareto” until
the requested rollout and training consumers have been measured together.

## A scoped pass is not a universal proof

A measured unquantized MoE E2E case covers only its declared topology and
provider path. It does not prove fused or quantized experts, expert parallel,
FSDP packing, other `(K,N)` families, or cross-engine route identity. Preserve
explicit scope in every conclusion.

## Triton `divisible_by_16` stride specialization breaks `0-ULP` on padded views

When padding a non-16-aligned inner dimension (such as an unpadded vocabulary `V % 16 != 0`) into a
16/128-aligned buffer for Tensor Core GEMMs, slicing a view `x_pad[:, :V]` changes the outer stride
from non-multiple-of-16 to multiple-of-16. Triton's default `divisible_by_16` specialization can then
emit a different vector/reduction `BlockedEncoding` for `tl.sum` / `tl.max`, introducing `1-ULP`
drift between contiguous rollout logits and padded training logits. For any `0-ULP` reduction kernel
accepting strided views over a non-16-aligned dimension, disable stride specialization explicitly
(e.g., `do_not_specialize=[..., "logits_stride"]`) and verify `diff_bits == 0` across both
contiguous and padded-view inputs.

## Practical stop conditions

Stop and preserve evidence when:

- any required exactness field or hash disagrees;
- the selected specialization differs from the contract;
- graph replay omits or changes the merge path;
- workspace or planner capacity cannot run the target shape;
- a new JIT path appears inside measured inference;
- the profiler range excludes device tail work;
- the candidate only wins under an incomparable timing boundary.

Localize the first divergent boundary before attempting another optimization.
