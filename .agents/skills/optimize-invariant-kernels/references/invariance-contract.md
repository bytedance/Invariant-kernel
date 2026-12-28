<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Bitwise invariance contract

Use this reference to define what a candidate must preserve. The consuming
repository owns the concrete product scope, support envelope, implementation
state, and evidence locations.

## Priority and scope

The order is non-negotiable:

1. **Candidate invariance:** byte equality for every required candidate-versus-candidate P/D/F,
   batch, packing, position, tail, and replay comparison.
2. **Default fidelity:** candidate prefill stays within a frozen numerical envelope of untouched
   default/native prefill on identical logical inputs and one fixed physical shape/history. This is
   not a bitwise comparison.
3. **Performance and resources diagnostic:** intrinsic matched kernel-family
   candidate/comparator latency and resources, feasibility at the target
   context and batch regime, workspace, launches, graph capacity, and then
   separately attributed downstream operator/model performance.

These are fixed admission/reporting identities, not a mandate about which diagnostic must execute
first. Gate 2 may be run first to reject an obviously wrong formula cheaply, but it remains Gate 2.
No gate can compensate for another.

Freeze accelerator, compute capability, dtype, topology, framework/compiler,
graph mode, and workload envelope per candidate. Do not silently extend a
conclusion to another topology, quantization mode, parallelism strategy,
chunking/cache policy, or backend.

## Independent invariance axes

Test these as separate claims:

- **Batch invariance:** the target request is unchanged when unrelated requests alter batch size, packed-Q offset, physical row position, sequence-length composition, or KV page IDs.
- **Prefill-decode invariance:** the same token boundary is unchanged when computed as part of prefill versus the corresponding decode execution.
- **Training-forward invariance:** the same token boundary is unchanged between rollout execution and the loss-bearing training/FSDP forward, after excluding explicitly stochastic training behavior. This claim is about forward arithmetic; it does not require an invariant backward pass unless the task says so.
- **Routing invariance:** MoE expert identities and ordered routes remain unchanged where this is required. Small upstream differences can change top-k near a router margin.
- **Execution replay invariance:** captured CUDA Graph topology, planner capacity, and production replay select the same required arithmetic path.

Passing one axis does not imply another. In particular, equality across several
small decode-M buckets does not prove equality between decode and a long
prefill/training M bucket.

The canonical contract may have three consumers: rollout decode, rollout prefill, and training forward. Freeze the model-derived semantics and required exact outputs, not kernel configuration. Tile, cluster, split, merge implementation, and scheduling may differ by consumer after exact metamorphic tests prove every selected path. A configuration optimized solely for decode is a valid oracle/endpoint, not automatically the final pin; jointly search all consumers when balancing rollout TTFT, decode TPOT, and training throughput.

## Canonical reduction-tree virtualization

When available output-side parallelism changes across consumers, preserve the
logical reduction tree rather than forcing the same physical grid.

Define fixed ordered partials `P_r = produce_from_identity(region_r)` and
prefixes `G_{r+1} = merge(G_r, P_r)`. Two physical realizations are admissible:

- scarce output parallelism: expose `r` across CTAs, materialize `P_r`, then
  launch the deterministic reducer;
- abundant output parallelism: one CTA owns an output microtile, maintains both
  the current `P` and running `G`, and sequentially produces and merges the same
  canonical regions inside the CTA.

The second realization virtualizes an inter-CTA reduction tree inside one CTA;
it does not authorize a conventional one-pass accumulator across all inner
tiles. Every `P_r` must reset from identity and preserve the oracle's partial
dtype/layout/materialization bytes. Every `G_r` must use the same ordered merge
expression and epilogue. Registers, shared memory, TMEM, or global memory may
carry a logical edge only after byte equality proves the edge was preserved.

Treat reduction depth as a state-depth tax. Each nested floating-point
producer/merge boundary requires a distinct logical state while it is live. A
two-level split oracle needs current-partial and running-prefix state; adding a
cluster-level reduction generally adds a third state group, and a balanced tree
may need sibling states or a stack. Prefer the shallowest oracle tree that
provides enough scarce-regime parallelism. Cluster data movement or scheduling
does not add arithmetic depth unless it performs another floating-point merge.

Use this pattern for split-KV attention and, when the selected small-M oracle
uses deterministic split-K, for large-M GEMM or expert-local grouped GEMM. Do
not infer that a current library kernel uses split-K or is slow at long M
without dispatch/profile evidence. Treat each physical-route crossover as a
new exactness boundary.

Diagnostic qualification must compare every canonical `P_r`, every running
`G_r`, and the final visible result. Final-output equality alone is not enough.
Record the project-level derivation and measured attention instance in the
candidate's discoverable evidence artifacts.

## Attention arithmetic identity

For exact split-KV attention, preserve all of the following:

- logical split coordinate origin and left-aligned boundaries;
- token/page split size and tail handling;
- target-row operand mapping across Q packing and the selected `CTA_TILE_Q` specializations;
- split-internal K/V tile traversal and accumulation order;
- partial max, LSE, and output-state dtype and layout;
- deterministic merge tree and merge order;
- final normalization, cast, and store path;
- causal and SWA mask semantics for each query row.

Matching only split size is insufficient. A specialization-changing Q-tile
control can demonstrate that changing `CTA_TILE_Q` breaks exactness even when
the nominal K split remains the same.

For SWA, split coordinates are relative to each query's active window. Once the
window starts sliding, neighboring queries can have different K origins. A
shared multi-Q origin is not an exact substitute. Pack rows only when their
origin-sharing rule is proven; otherwise retain a qualified row-wise oracle.

Do not infer a current attention pin from this reference. Bind every split,
Q-tile, producer, and merge choice to the candidate record and route evidence.

## GEMM and MoE arithmetic identity

- Hold the target input row and weight bytes fixed.
- Compare the target row across every relevant `M` and at both first/last physical positions when packing may matter.
- Qualify each `(K,N)` family separately; a stable projection does not prove another projection.
- Treat batch-dependent reduction tiles, `BLOCK_K`, split-K, and heuristic backend switches as
  candidate variables that require cross-regime exactness tests; reject any dispatch whose selected
  paths violate the model-derived comparison graph. Avoid floating-point atomics unless their full
  ordering and replay behavior is proven exact.
- Preserve accumulator dtype, reduction order, epilogue order, output cast, and store semantics.
- For MoE, separately inspect router logits, top-k identities/order, expert packing, expert GEMMs, weighted combine, and final output when the task spans those boundaries.
- Treat M-indexed tuned MoE tables as kernel dispatch tables, not merely performance metadata. A
  table may change `BLOCK_K`, split-K, or scheduling across decode, prefill, or training M only after
  those entries pass the shared model-derived contract. Routing and combine semantics remain fixed
  by the model contract.

Static inspection is advisory. Dynamic byte equality at the true boundary is authoritative for the
candidate-invariance gate; the separately frozen candidate-prefill/default-prefill numerical gate
remains authoritative for semantic fidelity.

## Scalar MMA arithmetic and physical atoms

Define MMA equivalence at one logical output: `d = dot(A[m, :], B[:, n]) + c`.
Record its input conversion, product groups, treatment of C, intermediate precision, rounding and
ordered accumulator recurrence. A physical atom is one realization of that program. M/N extent,
operand layout, accumulator placement and instruction family may vary without changing its bytes.
Output independence concerns arithmetic dependencies; it does not imply dedicated circuitry or
identify the silicon's serial/parallel implementation.

Measured B200 examples establish that BF16-to-FP32 `mma.sync.m16n8k16` and `tcgen05` K16 can agree
bitwise, as can TF32-to-FP32 `mma.sync.m16n8k8` and `tcgen05` K8. Cross-M/N, operand-major and
transpose realizations can also agree. These are precedents for searching equivalent paths, not
blanket guarantees for other dtypes, conversions, modifiers, architectures or compiler routes.
Do not force large-prefill and small-decode kernels onto the same atom merely to obtain invariance.

Separate four quantities before classifying a K change:

- **Logical K:** the complete dot-product length and corresponding input pairs.
- **Staging K:** the amount transported or buffered per iteration; changing it can retain the
  identical issued MMA sequence and accumulator state.
- **Instruction K:** the reduction extent expressed by a PTX instruction.
- **Fused accumulation groups:** the actual products combined with C before each rounding or
  materialization boundary; inspect lowering rather than equating this with a source-level tile.

Same total K does not establish equivalence. A single TF32 K8 and two dependent K4 instructions
can differ because the latter exposes an additional intermediate result. Conversely, changing a
staging tile while retaining the same ordered groups can be exact. Preserving an atom alone also
does not preserve an outer split/merge tree or accumulator reset policy.

Do not model all MMA arithmetic as serial IEEE FP32 FMAs. Empirical unscaled B200 models describe
products and C aligned and truncated into a common fixed-point window, summed, then converted to
FP32. Paired K permutations *within one such group* can preserve every bit; moving products across
groups can change the window and recurrence. Floating-point non-associativity alone does not
prove that every within-instruction permutation must fail. The
[MMA-Sim instruction models](https://arxiv.org/html/2511.10909v2#S4.SS3) and
[B200 tcgen05 arithmetic model](https://github.com/sf-tensor/tcgen05/blob/master/tcgen05_model/MODEL.md)
are useful hypotheses; bind hardware evidence to the actual candidate rather than treating a
software model as a universal ISA contract.

For a proposed equivalence, consume compatible prior instruction evidence and test the uncovered
edges. Hold logical A/B/C bytes and conversion rules fixed, verify actual instructions/descriptors,
and compare raw FP32 accumulator bits before a lossy output cast. Compare corresponding accumulator
prefixes at common logical K boundaries, not just final outputs. Exercise nonzero C, cancellation,
exponent spread, relevant special values, row/column relocation and changed-input replay for the
selected paths. Record unmatched intermediate boundaries when group sizes differ. Use a known
arithmetic-changing grouping/order case as a negative control; an arbitrary M/N change or
within-group permutation is not automatically a negative control.

Instruction equivalence opens an optimization space; complete-kernel equality still includes
operand preparation, QK/PV, softmax reductions, probability casts, scaling, epilogues and ordered
partial merges as applicable. An instruction-level pass cannot admit any of those surrounding
operations or replace the model-derived P/D/F comparison graph. Keep dated experiment counts,
candidate pins and resource/performance results in artifacts, not in this general contract.

## Oracle rules

- Name the oracle explicitly in each experiment.
- The oracle must execute the arithmetic contract being preserved, not merely produce a numerically close answer.
- Untouched default/native prefill is the mandatory fixed-shape semantic anchor and a useful
  kernel-performance comparator when it exercises the declared boundary. It is not a batch/P-D
  exactness oracle unless a separate test proves that property.
- Use an independent model-derived oracle when needed to distinguish a candidate regression from a
  pre-existing default approximation; do not silently redefine default implementation quirks as
  model semantics.
- Explicit FP32 attention is a numerical sanity reference, not the bitwise invariant oracle.
- Do not change oracle code and candidate code in the same optimization step unless the task is specifically to repair the harness; if so, first preserve a regression that exposes the harness bug.

## Evidence standard

A qualification artifact must emit all three gates separately. Gate 2 records the untouched
default/native prefill, identical input/physical-shape conditions, metric definitions, thresholds
frozen before tuning, and measured deltas. Thresholds are boundary-specific; raw-attention output
and LSE tolerances do not define GEMM, MoE, hidden-state, logit, or model-level acceptance.
Gate 2 admission is the conjunction of the boundary's frozen upper threshold for mean absolute
difference and lower threshold for cosine similarity over the complete declared comparison
population. Report pointwise maxima and their locations for diagnosis, but never use a maximum as
an independent Gate 2 veto or pass.

Gate 1 candidate invariance requires emitted `bitwise_equal`/exactness fields and hashes to agree
for all required outputs. For attention, check output and LSE when exposed. For E2E, check target
token IDs and every selected-logprob bit; for PD, teacher-force and compare the same continuation
boundary.

Kernel Gate 3 records the matched candidate/comparator boundary, raw timing samples, dimensionless
slowdown/retention, diagnostic reference observations, workspace/memory, launch topology, and any
explicit feasibility failure. It does not emit a generic ratio-based admission verdict. Higher
layers hold this provider fixed for bare/direct-versus-wrapped integration-overhead measurements
and separately report their untouched-default end-to-end vector.

`max_abs`, `max_rel`, `atol`, `rtol`, perplexity, or loss similarity can localize a failure but cannot convert it into an invariance pass.

vLLM E2E proves rollout-engine plumbing within its measured envelope. It does not prove verl scheduling, rollout-to-training tensor handoff, FSDP forward, multimodal packing, communication overlap, or iteration-level performance. Preserve vLLM as the bring-up oracle and repeat the required comparison edges at the verl boundary.
