---
name: integrate-invariant-operators
description: Integrate qualified invariant arithmetic into separate vLLM rollout and HF/FSDP training operators. Use for paged or contiguous frontends, packing/tile origins, multimodal ranges, packed Parameters, autograd/backward, FSDP state lifecycle, cache/workspace/graph plumbing, package provenance, and complete-operator qualification. Never use naked HF or rollout-only evidence to admit FSDP.
---

<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Integrate Invariant Operators

The model ledger, handoffs, plan/worklog and evidence index named below are roles the
consuming repository provides, not files this repository ships; see
[the suite overview](../README.md#what-the-consuming-repository-has-to-provide).

Own the engine-specific complete frontend between qualified device arithmetic and an official model.
Rollout and training may use different physical layouts and backward implementations; they must
preserve one logical forward contract and be admitted independently.

Read the repository instructions, declared scope/environment, and latest
candidate evidence when they exist. Read
[rollout-vs-fsdp-admission.md](references/rollout-vs-fsdp-admission.md) for every frontend task and
[operator-integration-pitfalls.md](references/operator-integration-pitfalls.md) when diagnosing
packing, runtime or performance problems. Read
[compiler-graph-and-performance.md](references/compiler-graph-and-performance.md) when integrating
opaque custom operators with Inductor/CUDA Graphs, diagnosing compilation-cache lifecycle, or
explaining a model-level performance gap. Keep immutable candidate identity, separate Gate 1/2/3
evidence, and raw-artifact verification consistent with
[qualification.md](../optimize-invariant-kernels/references/qualification.md) and
[`docs/testing.md`](../../../docs/testing.md).

## Declare the frontend

Create separate candidate IDs and evidence for:

- **vLLM rollout:** paged/blocked KV, cache writes, request/block metadata, scheduler workspace,
  CUDA Graph replay, sleep/wake and refreshed-weight consumption;
- **HF/FSDP training:** contiguous/padded/packed inputs, persistent Parameters installed before
  sharding, public/physical state names, all-gather/reshard, actor/ref, recompute, backward,
  optimizer and checkpoint round trip.

A shared kernel ABI, naked tensor test, bare HF pass, or vLLM pass cannot admit the other frontend.
Here F means the loss-bearing forward through the actual target FSDP wrapper, not unwrapped HF.

If device reduction arithmetic changes, return to `$optimize-invariant-kernels`. If the remaining
question is official-checkpoint semantics or full-model propagation, hand off to
`$integrate-invariant-model`.

## Freeze the complete-operator contract

Record logical inputs/outputs and visible state; physical layouts/strides/pages/segments; masks,
positions, routes and epilogue; selected provider and route assertion; workspace/cache lifecycle;
saved/recomputed tensors; backward oracle; graph behavior; timed boundary; and same-input untouched
default control.

For real input also freeze dataset/media identity, raw messages and system prompt, processor/chat
template, exact tokens/masks/positions, processed media tensors, modality ranges, packing offsets,
weight version and imported package provenance. Compare after each engine completes its owned
translation; forcing identical processor objects can double-expand media.

Make batch edges row-complete and orthogonal: save an independent B=1 oracle for every distinct B=n
item, compare every row in multiple orders, and vary content, shape and relevant engine state. B=n
decode-versus-prefill equality can be self-consistently wrong and does not substitute for either
B1-versus-Bn or rollout-versus-training.

Derive provider coverage from the instantiated execution graph. Text, vision blocks, projector,
modality merge, processor and affected mask routes need explicit `passed|failed|not_tested` state
and execution evidence. Frozen weights do not waive their forward path.

## Preserve engine-specific invariants

### Rollout

Exercise direct page/block-table loads, cache mutation, physical page relocation, changed-input
graph replay, capacity, sleep/wake and published-weight consumption. A repeated image UUID or media
cache may execute vision only once; prove per-sample vision with counters plus distinct/cache-disabled
inputs before claiming vision batching.

### HF/FSDP

Install persistent packed/tied Parameters and state hooks before FSDP inventories the module. Check
public checkpoint names, physical FSDP/DCP names, master/materialized/output/gradient dtypes, packed
slice gradients and post-step equality.

Exercise the declared padding and packing modes. Record both logical `cu_seqlens` and physical starts. When
canonical arithmetic resets at a tile origin, align each later segment and mask the padding; a
microbatch of two is still a packed token stream, not necessarily a dense batch dimension.

Run actor and reference construction, loss-bearing forward, activation-checkpoint recompute,
backward, optimizer step and checkpoint round trip. Test custom autograd with checkpoint/saved-tensor
hooks. Keep independent route evidence for actor, reference and recompute. Packed QKV and MoE require
their full backward/state mappings; rollout forward evidence does not cover them.

Give every operator-visible constant or derived tensor lifecycle ownership. Register checkpoint-free
identity scales/caches as non-persistent buffers when preservation is valid, or rebuild them from the
concrete config in the original construction dtype/order after `_apply` and the target sleep/wake
level. Never try to recover an FP32-derived value by upcasting an already rounded BF16 buffer.

Keep multimodal training input and packed-metadata plumbing strictly zero-host-sync across both
forward and `GradientCheckpointingLayer` Pass-2 recompute: stage large pageable `pixel_values`
through a single reusable pinned HtoD buffer with stream-event synchronization, cache CPU-FP32
2D-RoPE tables per canonical `cuda:<idx>` device inside `inference_mode(False)` + `no_grad()`, and
forward CPU-side `image_grids` / `packed_lengths` alongside GPU tensors (hoisting per-forward
segment plans into checkpointed layer kwargs rather than triggering `.tolist()`/`.item()` drains);
see [operator-integration-pitfalls.md](references/operator-integration-pitfalls.md#zero-host-sync-multimodal-input-and-metadata-plumbing).

### Complete operator families

- Attention includes output/LSE, page/segment mapping, full/SWA masks and multimodal visibility.
- MoE includes router, ordered top-k, packing, expert GEMMs, activation, weights, unpack and combine;
  save routes rather than rerunning a potentially different top-k in backward, and wire stateful
  forward-to-backward handoffs (`with_state` + `release_state=True`) across every model's autograd
  wrapper rather than stateless `W13` recomputation or repeated master-weight recasts.
- Packed projections include checkpoint/FSDP/optimizer names and tied/duplicated gradient policy.
  Verify direct 2-GEMM backward (no forward recompute) is enabled across *all* linear families in
  the model (attention, GDN, MoE shared/gate) and casts FP32 master weights via `weight.to(grad.dtype)`.
- Norm, RoPE, activation and selected logprob include every visible cast and reduction output;
  use shared cross-model VeRL/vLLM base installers (for chunked output, fused selected-logprob VJP,
  output-policy masking, and activation-independent gated-norm `rstd` stats) instead of copy-pasting
  per-model `verl/<model>/` modules that drift when one model is fixed. For end-to-end RL actor updates
  with token-separable PPO/GRPO losses (known `old_log_probs`, `advantages`, and normalization denominator
  before forward), folding the per-token policy-loss derivative into the chunked LM-head loop is a
  valid system-level fusion target (`4 -> 3` head GEMMs, eliminating backward logit recomputation).

Runtime provenance is part of the frontend. Pin immutable wheels against the repository's declared
runtime contract; verify distribution version, revision, imported path/hash, ABI symbols and a real route
hit. A modified checkout or equal public version label is not installed-package evidence.

## Compile around the arithmetic boundary

Treat a qualified invariant kernel as the minimum arithmetic boundary, not automatically as the
performance boundary. Use the mature engine's native fusion region as the first performance target;
preserve or reconstruct it where the arithmetic, layout and mutation contract permits, then qualify
and time the whole realized region. If an opaque leaf prevents an otherwise available prologue,
epilogue or intermediate-elision path, return that debt to the kernel/operator seam; CUDA Graph
capture of the extra launches does not close it.

Do not disable whole-model compilation merely because qualified arithmetic lives in a custom
kernel. Register that arithmetic as an opaque, compile-visible operator with explicit mutation and
alias semantics. Let the ordinary engine compiler own the surrounding model graph and let CUDA
Graph capture the resulting launch sequence. Inductor does not need to trace inside a custom kernel
to optimize operations on either side of it. It also cannot fuse through that opaque boundary or
reuse the kernel's registers, TMEM, shared-memory tiles or epilogue. Place opaque boundaries around
qualified heavyweight execution regions or unavoidable side effects, not mechanically around every
semantic leaf operator.

Use the untouched default model/compiler path as the first design reference for fusion-region
partitioning. Inspect its captured regions, heavyweight provider boundaries, fused glue and
materialized intermediates before defining a candidate boundary; preserve that mature partition
unless invariant arithmetic, layout/mutation ownership or measured evidence requires a change. The
default partition is a design prior and matched performance control, not an invariance oracle, and
its arithmetic lowering must not be copied when it violates the qualified contract.

Treat the kernel handoff's fusion capability as an input to region construction. Freeze the actual
producer/consumer neighborhood and realize only the family-specific hooks, built-in variants or
template lowerings that the provider declares; do not assume one universal fusion contract. An
opaque provider is acceptable when it already owns a sensible complete region. If an opaque leaf
forces otherwise avoidable launches or HBM materialization, preserve that as explicit integration
debt and return it to the kernel/operator boundary instead of trying to repair it in model Python.

The realized fusion region is an operator candidate and needs its own correctness and performance
evidence. When fusion claims only to eliminate launches or materialization while preserving visible
arithmetic, require byte equality between fused and deliberately separate execution of the same
provider at every output and mutated state, then run the full operator Gate 1 P-D-F and batching
matrix on the fused route. If fusion moves a cast, changes a reduction/expression, or otherwise
changes device arithmetic, return the candidate to `$optimize-invariant-kernels` rather than
admitting it as frontend-only work.

For a new integration, prefer a narrow evidence-backed blacklist for unsupported compiler nodes or
numerically unsafe lowerings. For an existing candidate, retain its selected compiler policy and
recorded exceptions; changing it is a separate candidate, not an automatic cleanup at model scope.
Do not assume an engine option named `custom_ops` is this blacklist: in vLLM it selects
opaque custom implementations versus traceable native implementations, and enabling all of them can
maximize fusion boundaries. Treat implementation selection, compiler policy, graph policy and
cache-key inputs as separate candidate state; verify the resolved worker configuration, compiled
execution regions and actual graph launches rather than trusting requested flags.

Separate cold compilation, first-request JIT, graph capture and steady replay. A cache fix is not
qualified until an independent fresh process directly loads the intended compiled ranges without
silently rebuilding them and reproduces the candidate's exact outputs. Keep same-provider
bare-versus-wrapped overhead distinct from candidate-versus-default total cost, and never compare
aggregate token rates across different context lengths, request concurrency or timing windows.
CUDA Graph can remove repeated host submission while leaving excessive kernel boundaries and HBM
materialization intact; whole-step replay is necessary evidence for decode, not proof that the
execution-region graph is efficient.

## Qualify progressively

Build this matrix from the declared consuming workload before running it. The import/ABI and tiny
B=1 cases below are smoke and mapping probes; they cannot promote an operator whose real envelope
includes different batch composition, ragged lengths, packing, phases, graph/cache routes or
training lifecycle.

1. Import/ABI and fail-closed route smoke.
2. Logical-to-physical mapping tests plus a negative control.
3. Gate 2 complete candidate prefill versus untouched default operator, requiring the frozen mean-
   absolute-difference and cosine-similarity thresholds at visible boundaries. Maxima at visible and
   exposed reduction/state boundaries are localization diagnostics only and never independently
   veto or admit Gate 2. For a fusion claimed to preserve visible arithmetic, also
   require fused-versus-separate byte equality with the same inherited provider and logical region.
4. Gate 1 byte equality across required P/D/F, every B1-to-Bn row/order edge, relocation, packing,
   tails and graph replay on every selected fused route.
5. Backward reference correctness and deterministic repeat where training is in scope.
6. Real FSDP lifecycle or real vLLM lifecycle, according to the declared frontend.
7. Gate 3 complete-op performance diagnostic. First measure wrapper increment with the same
   inherited provider and workload through bare/direct and wrapped paths, including helpers,
   metadata, side effects, cache writes, launch plumbing, save/recompute, backward and peak memory
   owned by the frontend. Where the provider exposes an honest fusion choice, also compare the same
   candidate region with that work fused versus deliberately materialized/separate, and retain
   internal launch, intermediate-traffic and fused-kernel resource evidence. Mark this comparison
   `not_supported` or `not_measured` rather than estimating it when no matched realization exists.
   Separately report candidate-versus-untouched-default end-to-end cost. The latter includes
   inherited kernel differences and cannot by itself diagnose wrapper or fusion overhead.
8. Integrated rollout/FSDP boundary replay using two independently admitted frontend candidates.

Stop on the first unexplained mismatch. Preserve the input packet and identify whether logical
inputs, dispatch, side-effect state or device arithmetic diverged. Do not use final loss or mean
error to hide a localized failure.

Gate 3 is primarily a pathology screen, not a correctness gate. Keep raw component ratios and any
predeclared reference lines, but do not synthesize an admission verdict from a generic ratio. A
known slower kernel is inherited kernel debt, not frontend overhead. If a same-provider bare path
cannot be executed honestly, mark wrapper increment and wrapper-pathology classification
`not_measured`; do not estimate them by subtracting unmatched runs.

## Handoff

Start with a consumer-facing summary in the existing model ledger: selected implementation and
parent/artifact links, settled conclusions with their conditions, known debt, and uncovered consumer
boundaries. Distinguish implementation reuse from formal admission; a partial lifecycle result must
not hide a valid arithmetic result or imply that model/system layers should retune the operator.
Follow the handoff and admission rules in
[the suite overview](../README.md#what-the-consuming-repository-has-to-provide) and
[rollout-vs-fsdp-admission.md](references/rollout-vs-fsdp-admission.md).

Promote one immutable `operator` candidate per engine frontend with kernel parent, checkpoint-derived
provider slot, source/package revision, route evidence, required edge states, both correctness gates,
lifecycle status, realized execution-region/fusion route, resource envelope, complete-op component
vector and artifacts. If both engines are required, promotion is conjunctive. Hand model-wide
qualification to `$integrate-invariant-model`; return here only after a higher-layer artifact
localizes a failure to this frontend.
