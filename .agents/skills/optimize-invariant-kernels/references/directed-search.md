<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Directed search under invariant correctness gates

Use this reference only for sustained kernel searches with multiple hypotheses or structural
candidate families. It adds memory and promotion rules to the ordinary optimization loop; it does
not change the arithmetic contract, qualification thresholds, repository ownership, or permission
to run expensive jobs.

## Freeze the search space without weakening the contract

Separate the immutable contract from the candidate genome before generating variants.

- Immutable: model semantics, visible casts and outputs, semantic-oracle inputs and thresholds,
  required P-D-F/batch comparison edges, resource ceilings, and negative controls.
- Searchable after requalification: arithmetic family, logical splits or `BLOCK_K`, Q aggregation,
  partial schema and reducer topology, output tiles, warps/stages, physical scheduler, loader,
  workspace strategy, and endpoint-specific dispatch.

Represent dependencies explicitly. For example, choose an attention KV arithmetic family before
searching Q aggregation and resources; choose a logical region before its physical scheduler. Do
not run a Cartesian autotune over variables whose legality or meaning depends on an upstream choice.

## Give every experiment a lineage

Record one durable candidate entry before or immediately after execution. Use an existing project
format when available; JSONL, JSON, or a small database are all acceptable. Include at least:

```text
candidate_id, parent_id, status, hypothesis, conceptual_change
source/package/compiler revisions, dirty-state identifier
support envelope and concrete route/specialization
semantic gate artifact and thresholds
bitwise edge matrix and negative controls
registers, shared memory, workspace, launch count, graph capacity
latency vector by rollout decode bucket, rollout prefill, training forward/recompute
timed boundary, raw artifact paths, causal summary, next branch
```

Do not use prose similarity as lineage. A parent is the concrete source/configuration and evidence
from which the one conceptual change was made. Record rejected and infeasible nodes so later work
does not repeat them. A correctness-failing node may inform a repair, but it never enters the
performance archive or downstream handoff; its descendant starts qualification again.

## Use lexicographic admission, then Pareto selection

Evaluate in this order and stop at the first unexplained failure:

1. intended route, compile/import, and negative-control validity;
2. candidate-prefill versus untouched/model semantic fidelity;
3. byte-exact required P-D-F and batch/packing edges;
4. bounded workspace, production-shape feasibility, and graph replay/capacity;
5. complete device-kernel-family performance.

The first four are hard admission gates. Never combine mismatch count, semantic error, OOM, route
fallback, or missing graph coverage with latency in a weighted score. Only admitted candidates may
be ranked for performance.

Keep a component vector rather than one scalar: representative decode buckets, rollout prefill,
reference/training forward, checkpoint recompute when applicable, workspace, launch count, and
graph capacity. A workload-weighted kernel estimate may rank experiments, but retain the original
vector and its configured or measured call histogram. It is not a complete-operator or full-RL
result.

## Preserve useful diversity with domain descriptors

Archive candidates by descriptors that correspond to distinct kernel mechanisms, not code length
or textual novelty. Depending on the family, useful descriptors include:

- attention KV arithmetic/tile, logical-region policy, Q aggregation, reducer topology, loader,
  direct-output versus workspace execution, and resource bucket;
- GEMM `BLOCK_K`/split-K/reduction scheme, MMA/accumulator family, output tile, persistence, and
  workspace bucket;
- MoE routing/packing class, grouped-GEMM arithmetic, activation/cast boundary, combine topology,
  and dispatch bucket.

Keep a non-dominated admitted candidate in a niche only when the niche could change a downstream
decision or provide a plausible structural stepping stone. Do not preserve arbitrary diversity that
only increases qualification cost.

## Stage expensive evaluation and handle stagnation

Use the smallest gate that can falsify the current hypothesis, and promote only survivors to long
context, profiling, operator, model, and full-RL runs. Planning, static inspection, and isolated
compilation may proceed independently, but serialize correctness/performance jobs on a single target accelerator
and isolate source variants so shared dirty state cannot mix lineages.

When several admitted children fail to improve the relevant component vector, summarize the common
bottleneck and reopen the nearest upstream structural decision. Do not respond to stagnation by
loosening correctness, widening every tuning dimension, or repeatedly sweeping warps/stages without
new profile evidence. Stop when the requested gate is met, the bounded search space is exhausted,
or the remaining gap has moved to the operator/model/system layer.

## Promote evidence across layers

A kernel promotion is an immutable handoff snapshot: candidate lineage, exact provider/ABI, support
envelope, route evidence, semantic and bitwise artifacts, resources, and component latency vector.
`$integrate-invariant-operators` consumes that snapshot and appends frontend evidence;
`$integrate-invariant-model` appends checkpoint and full-RL evidence. If a downstream result requires
changing device arithmetic, create a new kernel candidate and requalify it rather than editing the
meaning of a previously promoted record.
