<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Kernel qualification ladder

Use the smallest tier that can falsify the current hypothesis, then advance in
order. Derive concrete commands, shapes, thresholds, and artifact locations
from the consuming repository; this reference deliberately does not freeze a
model, accelerator, package revision, or local harness path.

Tiers 0–5 qualify device arithmetic and its resource/performance envelope.
Complete-operator, model, and RL work remains owned by the corresponding
integration skills.

## Tier 0: environment, provenance, and compile

- Confirm the intended accelerator and resource allocation.
- Record interpreter, framework, compiler, driver, kernel package, source, and
  build revisions.
- Compile or import every changed route and assert the intended specialization.
- Record dtype, shape/layout, split policy, tile identity, merge state, graph
  mode, and workspace contract.
- Warm every declared main and tail specialization before measuring it.

A compile or import pass is smoke evidence only. Before a long run, write a
scope matrix with one row per operator family and columns for kernel,
rollout/training operator, model, and system qualification. Mark out-of-scope
cells explicitly.

## Tier 1: arithmetic smoke and negative controls

Run the repository's smallest single-operator harness. Include a deliberately
arithmetic-changing control so the test demonstrates that it can reject a
wrong reduction, mask, route, or epilogue.

Every correctness artifact reports these gates independently:

1. **Gate 1 — candidate invariance:** byte equality across the required P/D/F,
   batch, relocation, packing, position, tail, and replay edges.
2. **Gate 2 — default fidelity:** candidate prefill versus the untouched
   default or a model-derived reference on identical logical inputs and one
   frozen physical history, using thresholds fixed before tuning.
3. **Gate 3 — performance/resources diagnostic:** intrinsic kernel-family
   candidate/comparator timing, workspace, memory, launch topology, and
   capacity at the same boundary. Generic slowdown reference lines are
   observations, not correctness or automatic admission thresholds.

For Gate 1 emit equal/total element counts and the first mismatch index and
bytes. For Gate 2 compute mean absolute difference and cosine similarity over
the complete declared comparison population and require both predeclared
thresholds to pass. Record the global maximum and its location/values plus
structured row/token/head maxima when applicable, but use those only to
localize error; a maximum is never an independent Gate 2 admission or veto
metric. A semantic negative control, non-finite result, or structural
mask/route/state violation remains a hard failure independently of numerical
maxima and aggregates.

## Tier 2: attention matrix

### Semantic fidelity

Compare identical Q/K/V bytes, positions, scale, head mapping, dtype, and mask.
Define the output and exposed-LSE metrics from pre-existing baseline evidence
for this exact boundary. Do not reuse thresholds from another model, dtype,
head shape, or qualification level.

Include high-signal semantic cases for every supported variety: causal
visibility, allowed prefix or modality ranges, isolation between ranges or
segments, and sliding-window boundaries. A deliberately wrong mask must fail.

### Exactness edges

Hold one target row fixed while varying:

- unrelated batch members and their order;
- target physical row, packed offset, and KV-page relocation;
- P versus D versus training-forward realization;
- Q/KV tile and canonical split boundaries;
- page, segment, and non-divisible microbatch tails;
- graph capture capacity and changed-input replay;
- sliding-window origin transitions when supported.

Compare output and LSE bytewise when LSE is visible. Dynamic splitting or a
specialization-changing tile is a useful negative control when the candidate
claims a fixed arithmetic family.

## Tier 3: GEMM and MoE matrix

Qualify each `(K,N)` projection family separately across every relevant `M`,
tail, and target-row position. Record the selected tactic, K tile, split-K,
cluster or persistence policy, accumulator, epilogue, and output cast. A
library name or `split_k=1` does not identify the arithmetic.

For MoE, check router logits, ordered top-k identities, packing, each expert
GEMM, activation, route weights, unpack, and fixed-order combine independently
before claiming complete-family equality. Include deliberate router-margin and
dispatch-table controls.

## Tier 4: resources, workspace, and graph replay

Measure compiler-reported registers, spills, shared/TMEM usage, resident-CTA
feasibility, workspace growth, launch count, and planner/graph capacity. Test
the longest and most ragged declared shapes rather than extrapolating from a
short smoke.

Capture a small legal input and replay changed inputs up to the declared
capacity. Assert that every required producer, deterministic reducer, and
helper remains in the graph. Capacity failure is a failed support envelope,
not a performance outlier.

## Tier 5: matched performance and frontier

Time the complete device-resident family, including deterministic reducers and
required device helpers. Keep allocation, JIT, Python metadata construction,
cache writes, and lifecycle work outside kernel timing but report those costs
at the operator boundary.

Use synchronized warmups, recurring-buffer preallocation, interleaved contender
order, stable clocks when available, and both graph replay and profiler kernel
sums for close results. Preserve raw sample vectors and an uncollapsed vector
by consumer/shape. A workload-weighted scalar may rank already-correct
candidates but cannot erase a component regression or establish a full-system
Pareto result.

Reference ratios are project policy, not skill defaults. Freeze them before
tuning and record their provenance. Treat them as diagnostic unless the
workload explicitly declares a hard feasibility ceiling. OOM, unsupported
graph/capacity, and an explicit ceiling remain blocking.

## Downstream handoff

Kernel qualification ends at Tier 5. Hand the immutable kernel candidate,
support envelope, route evidence, all gate artifacts, resource limits, and
component vector to `$integrate-invariant-operators`. Official-checkpoint work
belongs to `$integrate-invariant-model`; workload weighting and matched
iteration claims belong to end-to-end RL evaluation (see
[`docs/runbooks/new-model-onboarding.md`](../../../../docs/runbooks/new-model-onboarding.md)).

Store raw and interpreted artifacts in repository-declared locations. Never
turn a lower-level pass into an implied operator, model, or RL pass.
