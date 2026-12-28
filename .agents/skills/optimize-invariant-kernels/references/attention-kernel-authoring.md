<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Authoring an invariant attention kernel

Read this file only when writing or structurally changing an attention producer,
split-KV reducer, or unified rollout-prefill/decode/training-forward kernel
family. It supplements `triton-kernel-development.md`; it is not the procedure
for profiling or qualifying an already-written kernel.

## 1. Start from the arithmetic contract, not endpoint labels

Use FA2-style online softmax as the initial Triton-expressible design envelope:
a resident Q microtile scans ordered KV inner tiles, maintains max/sum/output
state, and optionally emits canonical split-KV partials for deterministic merge.
Warp-specialized, persistent, TMA, or multi-CTA execution are implementation
varieties only after the base arithmetic family exists.

For the same target query row and identical input bytes, the required P/D/F
comparison edges must execute a proven-equivalent floating-point DAG and produce
bitwise-identical output; exposed LSE must also be bitwise identical. Freeze or
re-prove all of these:

- logical KV region origin, size, tail, mask, and region order;
- KV inner-tile traversal and online-softmax update order;
- QK/PV operand precision, accumulator type, scale placement, exp/exp2 domain,
  intermediate casts, normalization, and final cast;
- partial-state schema and dtype, workspace store/load, merge recurrence, merge
  order/tree, and empty-region behavior;
- per-row Q/GQA physical mapping, dot fragment mapping, and invalid-lane rules.

Source similarity, identical parameter names, and algebraic equivalence are not
evidence of the same arithmetic contract. Conversely, different launch grids or
loaders need not violate it if the target row's arithmetic is proven identical.

Before using any candidate path as a P/D/F oracle, compare it with the untouched
baseline attention or an explicit model-derived reference on identical Q/K/V,
positions, scale, GQA mapping, and mask. Freeze boundary-specific output and
exposed-LSE metrics from baseline evidence before candidate tuning; do not
inherit numerical thresholds from another model, dtype, or accelerator. These
tolerances establish semantic sanity, not invariance. Required P/D/F and
batch/packing comparisons remain byte-equality gates after semantic sanity
passes. A kernel family whose P, D, and F variants are bitwise equal to each
other but miss the semantic gate is one consistently wrong implementation.

Do not use divisibility folklore such as "all multiples of 8 are invariant".
`tl.dot` legality and lowering depend on shape, dtype, target, Triton version,
warps, stages, and surrounding program. Treat TTIR/TTGIR/PTX/SASS similarity as
strong diagnostic evidence, never as a replacement for output-and-LSE bitwise
tests.

## 2. Separate constants, arithmetic families, and scheduling

Do not list model-fixed head dimensions, head counts, masks, dtype, scaling, or
required layouts as tunable hyperparameters. Record them in the contract sheet.

Classify actual choices into four layers:

1. **semantic variety**: causal/SWA semantics and contiguous, varlen, or paged
   loading. These are support obligations, not tuning axes.
2. **arithmetic family**: base Q microtile and fragment mapping, KV inner tile,
   logical KV region, online-softmax/PV recurrence, partial schema, and merge DAG.
3. **execution variety**: aggregation of independent Q microtiles, head
   factorization, warps, stages, and physical loader roles. If compilation or
   exactness shows that one changes the row DAG, promote it to a distinct
   arithmetic family.
4. **physical scheduler**: grid size, persistent CTA count, work queue, work-item
   order, queue priority, and the number of independent work items processed by
   one CTA. These may adapt to workload only when target-row exactness is stable.

This separation is mandatory in source and dispatch. Do not let active batch
size, another request's length, packed offset, physical page, or scheduler order
select a different arithmetic family for the target row.

## 3. Normalize tile vocabulary before comparing packages

Package names are not normalized. A vLLM `BLOCK_M` may flatten query tokens and
GQA heads for one KV head, while another kernel's `BLOCK_Q` may count sequence
rows for one Q head. Before borrowing a configuration, write down:

- useful query rows per KV head per CTA;
- independent Q microtiles aggregated by the CTA;
- Q heads and KV heads owned by the CTA;
- KV tokens consumed by one inner online-softmax update;
- canonical KV tokens represented by one partial state;
- exact dot fragment shape and per-row instruction mapping.

Only compare normalized quantities. Package routes provide seeds and resource
constraints; they neither establish a model optimum nor prove invariance.

## 4. Use a dependency graph, not a Cartesian autotune

Approximate the dominant producer state before implementing a specialization:

```text
score/softmax state  ~ useful Q rows * KV inner tile
output accumulator   ~ useful Q rows * head dimension
K/V staging          ~ KV inner tile * head dimension
decode producer CTAs ~ H_KV * ceil(effective KV length / logical region size)
workspace            ~ query work * logical regions * partial-state bytes
```

Prune in this order:

```text
per-row arithmetic family
  -> KV inner tile
  -> independent-Q aggregation
  -> compiled registers / shared memory / MMA family
  -> feasible warp and stage seeds
  -> logical region size from required decode waves
  -> physical scheduler
```

Consequences:

- KV inner tile is a small set of global arithmetic candidates. It changes
  online-softmax boundaries and cannot be tuned independently per P/D endpoint.
- Q aggregation is considered only inside a fixed KV arithmetic family. It can
  reuse K/V across independent rows, but grows output accumulators and score
  state. Decode should not pay for empty Q rows.
- Warp count is meaningful only for a fixed Q/KV shape. Lower registers per
  thread can still mean more registers per CTA because the CTA has more threads.
- Stage count is opened only when the compiled pipeline or profile exposes a
  load/compute stall. Start with the smallest package-supported adjacent values,
  not a broad stage sweep.
- Logical region size is derived from KV length, KV-head count, SM count,
  compiled resident CTAs, workspace, and merge cost. Test a resource-model
  center and at most neighboring power-of-two points before widening.

Record estimates as hypotheses. Serious candidates require compiler-reported
registers, spills, shared memory, actual resident CTA feasibility, launch count,
workspace, and graph capacity.

## 5. Build one arithmetic core with explicit varieties

Prefer a shared source decomposition over separate P/D/F copies:

```text
semantic variety
  -> per-request Q regime
  -> canonical work item (Q microtile, KV region, KV head)
  -> workload-aware physical scheduler
  -> deterministic per-row region merge
```

Keep the following helpers or review boundaries explicit:

- score, mask, online-softmax update, and PV update;
- canonical partial formation and deterministic merge;
- contiguous, varlen, and paged loaders;
- dense, packed, and persistent schedulers;
- local/fused versus workspace producer execution;
- output/LSE epilogue.

"Unified" means a shared model-visible arithmetic contract and qualified
comparison graph. It does not require one launch geometry. Prefill or training
may aggregate independent Q microtiles while decode distributes KV regions,
provided each target row forms the same canonical partials and executes the same
merge DAG.

## 6. Keep logical split-KV independent of physical parallelism

Logical region size, origin, tail, and mask are arithmetic. Define them from the
target row's visible KV coordinates, not from batch size or endpoint. P/D/F must
form the same logical partial states and merge them in the same fixed order.

Physical execution may vary:

- decode may assign regions to multiple CTAs to expose KV parallelism;
- long-Q paths may have one CTA process several independent canonical work items;
- a persistent scheduler may reorder completion of producer work;
- P and D queues may share a launch or SM-aware scheduler.

None of those may fuse logical regions into a different recurrence, change a
region boundary, or let producer completion order define merge order. A no-split
path is a negative control, not the production design when decode needs split-KV.
A producer-only benchmark is not an operator result.

For SWA, derive the active-window and split origin per query row. Neighboring Q
rows may have different visible K origins after the window begins sliding; do
not reuse a Q-block origin unless that grouping rule is proven correct.

## 7. Prune before writing the full family

Use this sequence for a new attention operator:

1. Trace concrete rollout-prefill, decode, training-forward, merge, loader, and
   dispatch paths. Fill the contract sheet from `triton-kernel-development.md`.
2. Materialize a semantic oracle and prove the smallest candidate computes the
   correct attention, including mask-sensitive rows. Only then choose a
   decode-locked row-wise invariance oracle and define canonical split partials
   plus merge.
3. Implement the smallest base Q microtile for each retained KV arithmetic
   family. Check row-wise Q, short-Q, long-Q, P/D/F target-row, tails, and masks.
4. Add one larger independent-Q aggregation inside the same KV family. Compare
   output and LSE bitwise and inspect lowering. If it changes the row arithmetic,
   classify it separately or reject it; do not automatically open larger tiles.
5. Compile only a few package/resource-derived warp-stage seeds. Delete illegal,
   spill-dominated, or occupancy-infeasible seeds before profiling.
6. Derive logical-region candidates from the final producer resources and
   required decode waves. Measure producer, reducer, helpers, and recurring
   workspace together.
7. Profile retained exact candidates across decode batch regimes, rollout
   prefill, and training forward. Preserve the component latency vector,
   workspace, graph capacity, and actual route evidence.
8. Delete an entire arithmetic family when it is dominated at every required
   P/D/F point. Only then consider warp specialization, TMA/tensor descriptors,
   dynamic persistent queues, or multi-CTA/cluster designs.

Use one conceptual implementation variable per experiment. Before editing,
record:

`[Hypothesis] the problem is X; the cause is Y; the expected improvement is Z; the verification is W.`

The first connected implementation may include producer, partial schema,
reducer, and dispatch pieces needed to execute one hypothesis, but attribute
correctness and timing to the complete operator.

## 8. Required controls for an invariant attention authoring run

At minimum include:

- a matched semantic comparison against untouched baseline attention or an
  explicit model-derived oracle before any candidate-to-candidate exactness
  claim;
- mask-sensitive controls for every supported semantic variety: a query that
  must see a future token inside an allowed multimodal/prefix span, a text query
  that must remain causal, separate spans that must not cross-attend, and SWA
  boundary rows where applicable; the deliberately wrong mask path must fail
  the semantic thresholds;
- output and LSE bitwise comparison for the target row;
- a deliberately arithmetic-changing Q/KV tile or merge control that the test
  must reject;
- fixed logical regions versus a batch-dependent split control;
- the same request with distractors that change batch composition, packed
  position, lengths, and physical KV pages;
- Q/KV tile boundaries, split boundaries, page tails, segment tails, and empty
  work;
- SWA start, shift, and region-boundary cases;
- short graph capture followed by maximum supported replay, proving both
  producer and reducer topology are present;
- intended-specialization evidence from route counters or trace symbols.

Run correctness before timing. Keep compilation, allocation, and one-time
planning outside the warmed timing boundary. For performance qualification,
follow the main skill rather than inventing a separate gate here.

## 9. Treat search seeds as evidence, not policy

Model traces, compiler reports, and prior experiments may justify a small
initial candidate set. Record their candidate ID, source revision, compiler,
accelerator, shapes, and raw artifact. Never turn dated tile, warp/stage, or
logical-region winners into skill defaults.

A Q aggregation proven exact inside one KV tile does not prove equivalence
across KV tiles, compiler versions, or MMA families. A package route does not
prove a final P/D/F Pareto point. Re-derive seeds from the current workload and
resource model and rerun the arithmetic and resource gates.
