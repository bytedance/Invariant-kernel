<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Triton kernel development

Read this reference before creating or changing Triton kernel source. It turns
the invariance contract into an implementation workflow; it does not replace
the qualification ladder or model-specific acceptance criteria.

This file contains requirements for **writing an operator**. It is deliberately
separate from profiling or qualifying an existing operator. When the operator
is attention, also read
[attention-kernel-authoring.md](attention-kernel-authoring.md) for the FA2,
split-KV, routing, and search-space rules.

## 1. Write the kernel contract sheet before code

Start from concrete dispatched kernels, not backend names. Trace the current
rollout prefill, rollout decode, training forward, merge/helper, and adapter
calls. For every consumer record:

- tensor shapes, layouts, strides, dtype, scale, mask, and output/LSE contract;
- program identity and grid axes;
- Q/K/V or GEMM tiles, traversal order, accumulator/MMA dtype, and epilogue;
- split coordinates, partial-state layout/dtype, merge order, workspace, and
  launch sequence;
- selected specialization, graph mode, and dispatch condition.

Separate two categories explicitly:

1. **model contract**: semantics, visible casts, required outputs, comparison
   edges, routing, and masks;
2. **implementation search variables**: tiles, split size/count, program
   grouping, persistence, stages, warps, scheduling, and physical loaders.

Do not begin by copying one endpoint's kernel and forcing every consumer onto
its launch topology. First define the shared arithmetic units and which
physical execution varieties may compute them.

## 2. Design the source as arithmetic plus varieties

Prefer one shared arithmetic DAG with explicit varieties over three diverging
kernel copies. Typical boundaries are:

- arithmetic helpers: score, mask, online-softmax update, partial state, merge,
  normalization, and cast;
- loaders: contiguous, varlen, paged KV, quantized, or tensor-descriptor;
- schedulers: dense Q blocks, packed block tables, persistent work queues, and
  distributed split work;
- execution modes: fused/local accumulation versus workspace producer plus
  deterministic reducer;
- epilogues: output/LSE storage and optional fused consumer.

Use `@triton.jit` helpers when they make arithmetic identity reviewable across
outer kernels. Before authoring a new kernel variant, check whether it differs
from an existing kernel only by 1–2 compile-time `tl.constexpr` switches
(e.g., `HAS_W`, `HAS_BIAS`, `NEED_DW`) so stride/mask addressing stays a Single
Source of Truth (documenting architectural reasons when distinct layouts such as
fixed-`[M, topk]` vs variable-multiplicity EP stay separate). When replacing an
op, sweep all sibling call sites across models, EP/non-EP, FP8/BF16,
prefill/decode, and backward, and enforce uniform Fail-Fast input checks rather
than single-branch silent shape shims. Verify by generated launches or trace
symbols that the intended helper/specialization was selected; source similarity
alone is not evidence of identical arithmetic.

For a unified prefill/decode/training-forward family, "unified" means a shared
model-visible arithmetic contract and qualified comparison graph. It need not
mean one launch grid. Decode may distribute canonical split work while prefill
or training fuses the same work, provided partial formation, intermediate
rounding, merge operations/order, and final cast are proven identical.

## 3. Fix program identity and coordinate systems

Before writing pointer arithmetic, define in plain text what one program owns:

```text
program ids -> batch/request -> Q block/head group -> K split -> output tile
```

Then define every logical coordinate independently of physical packing:

- absolute query/key position;
- sequence- or window-relative position;
- packed-segment origin;
- physical KV page/block/slot;
- logical split index and left-aligned split boundary.

Batch position, packed-Q offset, page ID, scheduler work-item order, and launch
order must not leak into an invariant reduction coordinate. SWA is especially
sensitive: after the window shifts, adjacent queries may have different K
origins. Use per-query origins or a proven grouping rule; do not reuse a shared
Q-block origin merely because it is faster.

Use 64-bit pointer/base offsets whenever the product of any runtime dimension
and stride can exceed signed int32 at supported long-sequence shapes. Keep
logical indices in the narrowest safe type only after bounding them. On
indirect-index gather, scatter, routed-MoE, or paged kernels, guard loaded
indices with `tl.device_assert` for both lower (`>= 0`) and upper (`< N`)
bounds. Never pass a read-only input tensor into a writable output pointer slot
when an optional output/grad is `None` (pass a 1-element dummy buffer instead);
in `autograd.Function.backward`, use `grad_output.reshape(...)` (not `.view(...)`)
on upstream gradients and omit unused tensors from `ctx.save_for_backward`
rather than writing no-op `del <saved_tensor>` on unpacked saved tensors. Assert
shape, head ratio, stride/layout, alignment, page size, split policy, and
workspace capacity at the Python dispatch boundary.

## 4. Make floating-point operations auditable

Write down the exact dtype and order for every stage:

- input load and any scale/pre-scale;
- `tl.dot` operand and `input_precision` choices;
- accumulator initialization and update;
- exp versus exp2 domain and scale placement;
- partial output, max, sum/LSE, and merge state;
- normalization, bias/residual/activation, cast, and store.

Algebraic equivalence is not bitwise equivalence. Examples that require a new
exactness run include pre-scaling BF16 Q versus scaling FP32 scores, changing
`a*b+c` grouping, reciprocal-multiply versus division, exp versus exp2, and
casting a partial before versus after merge. Separate bit-exact (`0-ULP`)
outputs from reordered FP32 reductions (e.g., chunked `dw` accumulation — never
claim fixed `~1 ULP` bounds where cancellation is unbounded) and state active vs
fallback backends explicitly.

For online softmax, define behavior for an entirely masked tile or segment.
Avoid `-inf - -inf`, NaN propagation from masked/uninitialized V, and a zero
denominator. LSE must have one declared domain and schema across producer,
merge, backward, and validation.

Keep padded lanes and invalid Q rows neutral at every stage, not only at the
final store. An invalid row participating in `tl.dot`, max, sum, or merge can
change valid rows through shared vector reductions or generate NaNs.

## 5. Implement split-KV as a complete operator

Split attention work must define all of the following together:

- canonical split origin, size, count, tail, and empty-segment behavior;
- Q tile specialization used inside every split;
- within-split K/V tile traversal;
- partial max, sum/LSE, and unnormalized output accumulator;
- workspace shape, dtype, strides, alignment, and capacity;
- deterministic merge recurrence and segment order/tree;
- final normalization, cast, and store;
- CUDA Graph behavior for both one-split capture and many-split replay.

Matching only split size is insufficient. Never use floating-point atomics for
partial output/LSE unless their full ordering is fixed and replay-proven.

If one endpoint fuses multiple canonical splits locally while another emits
them to workspace, prove that:

1. both form the same partial bytes;
2. workspace store/load preserves the partial dtype exactly;
3. both execute the same merge operations in the same order;
4. output is normalized and cast at the same point.

A no-split path is a useful negative control or oracle endpoint, not a
production solution when decode requires KV parallelism. Conversely, a fast
split producer without its merge and workspace cost is not a performance
candidate.

## 6. Estimate resources before launch

For every proposed specialization, record a lightweight resource sheet:

- CTA tile and program count at decode, prefill, training, and tail shapes;
- live accumulator/partial elements and approximate register pressure;
- static/dynamic shared memory and architecture limit;
- workspace bytes as a formula and at target context/batch;
- producer, reducer, planner, and helper launch counts;
- expected waves/occupancy and whether the grid underfills the target accelerator;
- CUDA Graph capture capacity and recurring-buffer lifetime.

Do this for `64K`, `128K`, and, when in scope, `200K` before promoting a
long-sequence design. A kernel that is exact but requires unbounded
`Q x split x head x D` workspace is not feasible. A kernel that reduces
workspace by serializing decode KV may be feasible but not Pareto-competitive.

Treat register/shared-memory estimates as hypotheses until compiler/profiler
evidence confirms them. Record actual registers, shared memory, spills, launch
count, and achieved occupancy for serious candidates.

## 7. Use a disciplined edit-compile-debug loop

Borrow the repo kernel loop directly:

1. capture a fixed baseline;
2. locate one measured hotspot or arithmetic mismatch;
3. state
   `[Hypothesis] the problem is X; the cause is Y; the expected improvement is Z; the verification is W.`;
4. make the smallest change that executes that hypothesis;
5. rerun identical conditions;
6. save durable evidence in the repository-declared artifact location.

Before timing, progress through:

1. Python import/static dispatch and fail-closed tests;
2. compile every changed constexpr variety on the target SM;
3. tiny GPU smoke with a numerical reference and finite output/LSE checks;
4. exact oracle comparison and a deliberately divergent negative control;
5. boundary rows: tile/split/window/page/segment tails and empty work;
6. mixed batch, physical-layout relocation, graph capture/replay, and bounded
   workspace;
7. only then complete-operator timing and profiling.

On a compile or runtime failure, reduce to one specialization and one program
mapping without changing its arithmetic. Check, in order:

- actual tensor shape/stride/device and active CUDA stream;
- pointer-width overflow and out-of-range masked loads/stores;
- constexpr values, `tl.arange` power-of-two requirements, and dot shapes;
- shared-memory/register requirement and spill/local-memory evidence;
- all-masked rows, tail splits, and uninitialized workspace;
- selected route and whether a fallback/JIT specialization replaced it.

Use interpreter/debug facilities only when the involved Triton operations are
supported, and label interpreter-only evidence. A tiny debug shape that
selects a different specialization does not reproduce a production failure.

## 8. Measure and record the right boundary

Microbenchmarks may guide local hypotheses, but rank candidates using the
complete operator: producer, merge, workspace handling, and helpers. Keep
allocation and compilation outside the warmed timed region. For close or
cross-backend results, use recurring-buffer preallocation, CUDA Graph replay,
interleaved contenders, and Nsight kernel sums as required by the main skill.

Report absolute baseline/candidate values plus the defined ratio direction.
Record environment, dirty commit, shape, warmup/repeat, synchronization, graph
mode, workspace, launch topology, exactness result, and negative controls.

Do not call a Triton kernel production-usable from a compile pass, one short
shape, numerical tolerance, producer-only timing, or an isolated operator
weighted sum. Validate unit tests against independent pure-PyTorch oracles
(never production scatter/index helpers) using representative `(shape, layout)`
pairs while reusing real fallback routes in full-layer tests, and close
non-trivial kernels with measured E2E model/training step-time/MFU/loss ROI or
an explicit open stage gate (full checklist in
[`review-invariant-repo/SKILL.md`](../../review-invariant-repo/SKILL.md)).
Advance through the qualification and system boundaries named in the main skill.

## 9. Keep GPU experiments isolated

A workspace may hold its GPUs with a long-lived occupancy process. For
documentation, source inspection, and CPU-only edits, leave it alone. Before a
compile, correctness, memory, inference, training, or performance run that needs
clean GPU state, stop only that exact PID and verify it exited, then restart it
afterwards and verify the new PID. Follow whatever protocol the host defines;
this repository does not ship one.

Keep the procedure separate from dated evidence:

- reusable authoring rules, gate design, and report schemas belong in this
  skill and its references;
- measured timings, compiler resources, dirty state, commands, model-specific
  pins, and release conclusions belong in the repository's established
  repository-declared result, profile, or evidence-index location.
