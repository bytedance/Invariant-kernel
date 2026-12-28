<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Kernel-to-RL workload and Pareto codesign

Read this when real RL work is used to rank kernel candidates, when a kernel change is expected to
move full-iteration performance, or when orchestration must generate a workload trace for bottom-up
optimization. This is a bidirectional codesign contract, not a full-RL launcher.

The orchestration skill owns experiment reconstruction, trace truth, lifecycle and the final system
claim. The kernel skill owns arithmetic candidates, kernel-boundary qualification and component
frontiers. Neither side may promote the other's missing evidence.

## 1. Orchestration produces a versioned workload envelope

Prefer evidence in this order:

1. exact completed-run config plus trace and per-step metrics;
2. current bounded run with route/shape instrumentation;
3. source-derived resolved config and scheduler behavior;
4. a declared hypothesis used only to prioritize probes.

Label every bucket or stage `observed`, `source_derived`, or `inferred`. Never silently replace a
requested workload with a convenient older trail.

The envelope identity contains:

- experiment/data/checkpoint IDs and step range;
- orchestration, rollout, training, shared-kernel and model revisions;
- GPU and TP/DP/PP/EP/FSDP topology, dtype and graph/compile mode;
- rollout scheduler, prefix cache, chunked prefill, max sequences/tokens and sleep policy;
- actor/ref microbatching, packing/remove-padding, checkpoint recompute, optimizer and reshard;
- prompt/response distributions at model-consumer boundaries, including multimodal expansion;
- trace collection method, synchronization tax and fields that remain inferred.

## 2. Inventory the actual iteration DAG

Record each consumer separately:

- vision/projector and language merge when instantiated;
- rollout prefill, decode, sampling/logprob and KV helpers;
- actor pre-update old-prob;
- reference forward;
- actor loss-bearing forward and every checkpoint recomputation;
- changed backward/optimizer kernels, if the candidate affects them;
- FSDP communication, weight publication, sleep/wake and allocator/graph lifecycle.

For each kernel-call bucket retain operator family/provider, P/D/F role, physical batch, query/KV or
M/N/K shape, head/expert/layout identity, sequence/segment offsets, tail/alignment, page/block/cache
policy, graph route, workspace, launch count and multiplicity. Preserve call ordering and overlap when
they affect the critical path.

Configured maxima are capacity gates, not workload weights. Decoded text length is not a multimodal
model prompt length. Microbatch one does not imply one sequence when packing/chunking changes the
physical stream. A scheduler average is not an exact per-replica call histogram.

## 3. Freeze hard correctness and feasibility gates

Only kernel candidates that pass their declared Gate 1, Gate 2, route, workspace and graph-capacity
requirements enter workload scoring. Never encode these as penalties that speed can offset.

Changing a bit-sensitive arithmetic choice creates a new candidate and reopens all affected exactness
edges. Physical P/D/F specializations may differ if each reproduces the shared model-derived contract.
An endpoint- or active-batch-dependent choice is illegal until its cross-route exactness is proven.

The target envelope also imposes feasibility at long/tail shapes: bounded workspace, compile/resource
fit, warmed specializations and changed-input graph replay. A fast point that cannot execute the
target envelope is dominated by infeasibility, not retained by a weighted average.

## 4. Build the kernel-level frontier

Measure the complete device-resident family for every bucket, including deterministic reducers and
device helpers. Keep frontend metadata, cache write, Python submission and lifecycle costs outside
kernel timing, but report them separately when an operator trace shows they dominate.

Retain an uncollapsed vector:

```text
K = [rollout_prefill, rollout_decode_buckets,
     actor_old_prob, reference_forward,
     actor_forward, checkpoint_recompute,
     changed_backward,
     workspace_by_tail, launches, graph_capacity]
```

Compute a workload-weighted estimate only after preserving `K`. Use trace-derived multiplicities and
critical-path overlap; do not charge cached prompts as full prefills or count work that is overlapped
as fully serial. Distinct attention/MoE/GEMM families keep separate frontiers before layer/call weights
are applied.

Report:

- candidate/default and old-invariant/candidate ratios per component;
- estimated absolute and relative stage/iteration delta;
- memory/workspace and graph-capacity deltas;
- buckets where the candidate regresses;
- sensitivity to uncertain/inferred multiplicities;
- structural gap between the best legal common contract and an explicitly illegal per-bucket
  latency envelope.

The illegal envelope is diagnostic: it reveals where codesign is valuable, but is never a candidate.

## 5. Return candidates to orchestration

The kernel handoff contains candidate and parent IDs, arithmetic contract, source/package revision,
support envelope, all gate artifacts, route evidence, measured bucket vector, workload-envelope ID,
estimated system delta and uncertainties.

Orchestration integrates only admitted kernel/operator/model parents, then measures:

```text
S = [rollout, old_prob, reference, actor_update,
     weight_publication, sleep_wake, communication,
     checkpoint_or_validation, total_iteration]
```

It also records peak and sleep-residual memory, failures/retries, two-iteration weight-version
correctness, reward/training health and trace-derived overlap. A matched full iteration—not `sum(K)`
—decides the system frontier.

## 6. Feed the result back

Compare estimated versus measured stage deltas. Attribute residuals to one of:

- workload envelope error: shapes, multiplicities, packing, cache or overlap differed;
- integration overhead: frontend, cache/workspace, launch, graph or package route;
- lifecycle interaction: memory pressure, reshard, publication, sleep/wake or communication;
- arithmetic candidate: selected device path or resources differed from qualification.

Update the versioned envelope only with observed evidence. A changed envelope may reprioritize legal
kernel candidates or add missing buckets; it does not retroactively alter prior qualification.
Repeat until no candidate dominates on matched system time/resources inside the declared workload
and support envelope, or until the remaining gap is explicitly outside kernel ownership.

## 7. Proofline Triage Before Kernel Investment

Before launching a tuning cycle on an individual op family, check its roofline ceiling and headroom
using `tools/proofline/fsdp_offload_roofline.py` (see
[`docs/runbooks/sm100-roofline-stopping-criteria.md`](../../../../docs/runbooks/sm100-roofline-stopping-criteria.md))
alongside its measured share of RL wall time:
- Treat ops already classified **`STOP / SOTA`** at hardware physics limits (e.g., NVLink RTT-bound
  tiny AllReduce) as closed unless shape distribution or communication volume changes.
- Redirect engineering effort to kernels or integration seams with both measurable Proofline headroom
  and significant end-to-end RL wall-time share.
