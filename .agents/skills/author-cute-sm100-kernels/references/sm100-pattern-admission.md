<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# SM100 parallel-pattern admission

Each mechanism must address an observed or quantitatively modeled bottleneck and have a rejection
gate. Admit mechanisms one at a time after the first executable schedule.

## Pattern matrix

| mechanism | admit when | required accounting | common wrong choice | reject when |
|---|---|---|---|---|
| TMA | a large describable transfer can overlap useful work or reduce issue cost | map legality/alignment, bytes/stage, stages, barriers, issue time, remaining transform | tiny one-shot or immediately lane-transformed data | transfer is off critical path or setup/barriers offset it |
| TMEM | accumulator/live FP32 state constrains registers/SMEM, tile, or residency | columns/granularity, load/store count/width, lifetime aliasing, residency | free generic shared storage | movement dominates or no resource boundary changes |
| warp specialization | independent stages use different engines with steady work | role warps/registers, buffers, barriers, prologue/drain, rates | roles copied from FA on one serial chain | timeline remains serial or residency loss wins |
| producer/consumer | output feeds independent consumer work or overlaps a slow stage | mapping, P:C rate, per-consumer ready/release, buffers | global barrier for independently progressing consumers | full fused family does not beat full unfused family |
| persistent/CLC | repeated tiles, imbalance, launch/tail waves, or scheduler overhead are measured | CTA/cluster count, queue cost, fairness, tails, graph | “always persistent on Blackwell” | static grid is equal/faster |
| cluster + multicast | co-resident CTAs reuse the same source tile and traffic matters | shape/residency, mask, local SMEM/CTA, reuse, tails | one shared SMEM allocation or arbitrary messaging | no cross-CTA reuse or cluster costs erase savings |
| DSMEM | a peer CTA must consume produced bytes | ranks, addresses, bytes, remote latency, barriers, lifetime | generic faster global mailbox | recompute/local placement/multi-kernel is better |
| 2-CTA MMA | a supported tensor-core tile benefits from sharded operands/accumulators | MMA mode, paired launch, partition, TMEM/SMEM per rank, barriers, tails | parallelizing SIMT recurrence or doubling threads | no tensor-core resource boundary is relieved |
| PDL | dependent launches have legal overlap and measured launch bubbles | direction, visibility, launch order, graph, unsupported paths | calling PDL fusion or eliminated materialization | no recurring bubble is hidden |

## Admission sequence

1. Capture matched core and complete-family baselines with route evidence.
2. Name the bottleneck from a timeline/resource counter: compute, memory, issue, barrier, launch,
   underfilled grid, tail, or residency.
3. Fill the physical sheet and predict the changed term, with a numeric upper bound when possible.
4. Implement the smallest candidate without also changing arithmetic, tile family, scheduler, and
   epilogue.
5. Prove correctness and required exactness before ranking performance.
6. Measure core time, full recurring boundary, resources, workload regimes, and Graph replay.
7. Retain only if the predicted bottleneck moves and the required workload gains without an
   unaccepted exactness, resource, or tail regression.

## Evidence ladder

```text
same-revision public source/API example
  -> compiled intended instruction/launch topology
  -> tiny correctness and negative control
  -> registers/spills/SMEM/TMEM/residency
  -> Nsight Systems timeline and graph-node separation
  -> Nsight Compute evidence when available
  -> complete-family workload envelope and exactness gates
```

If counters are unavailable, preserve the limitation. Use events/Graph replay, Nsight Systems,
controlled ablations, and upper bounds; do not fabricate stall attribution.

## Review questions

- Does each mutable value have one writer and a stated last reader?
- Does each independently progressing consumer have readiness/release state?
- Do TMA expected bytes and barrier arrivals match transfers/participants?
- Can every thread/peer reach its CTA/cluster barrier?
- Is phase advanced once per generation by one owner?
- Are proxy fences present at TMA/TMEM/cluster visibility boundaries?
- Is the MMA/copy atom legal at the pinned revision?
- Are resources calculated per CTA, not just per thread?
- Does TMEM cross a real capacity/residency boundary, with movement counted?
- Does the grid fill SMs at real TP1 distributions and tails?
- Is P:C derived from measured service rates?
- Is comparison against the complete unfused family?
- Does Graph contain dead fills/helpers mistaken for core cost?
- Would a simpler CTA-local, multi-kernel, or Triton schedule solve it?

CuTe is justified by needed control, not GPU novelty.
