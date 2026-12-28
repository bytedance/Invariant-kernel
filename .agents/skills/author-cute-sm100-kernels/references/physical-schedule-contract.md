<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Physical schedule contract

Use this before selecting or changing a CuTe thread/warp/CTA topology. It makes ownership and
synchronization reviewable before syntax obscures the design.

## Compact CTA-local sheet

See [`sm100-roofline-stopping-criteria.md` §1.3 & §5.0](../../../../docs/runbooks/sm100-roofline-stopping-criteria.md#13-pre-coding-structural-checks-beyond-basic-roofline) for the B200 structural ceilings and 5-way calibration matrix.

```text
# Pre-Code (2-min structural checks)
Logical work item & target regime (T_silicon_floor / T_target):
Output/state owner & reduction/recurrence order:
CTA grid, threads/warps, and eta_wave (short/long/+1 tails):
Bytes read/written, L2 working set vs 126 MB, and eviction policy:
SMEM, TMEM cols/residency, reg_cap (plus streaming KB/SM if HBM-bound):
Required synchronization & graph/recurring-launch boundary:

# Post-Compile / L0 Calibration
ptxas REG/STACK, SMEM, TMEM, and achieved CTAs/SM:
T_meas vs T_silicon_floor / T_target and 5-way attribution verdict:
```

Do not introduce SMEM for a value consumed once in registers, or a CTA-wide barrier for a warp-local
dependency, without explicit reuse or communication benefit.

## Full parallel-pattern sheet

### Logical ownership

```text
Canonical work item and coordinates:
One CTA owns:
One cluster owns:
CTA rank meaning:
Each warp/warpgroup owns:
Each lane owns:
Mutable state and its single writer:
Readers and visibility point:
Tail/empty work ownership:
```

State whether CTA count only partitions independent outputs or changes a reduction. Any partial
reduction needs a fixed logical partial schema and merge order independent of completion order.

### Role and service rates

| role | count | unit of work | work/unit | service time/rate | buffers | wait condition |
|---|---:|---|---|---|---:|---|
| producer | | | | | | |
| MMA consumer | | | | | | |
| SIMT consumer | | | | | | |
| epilogue/store | | | | | | |

Estimate steady state before choosing a P:C ratio. If a producer takes `T_p` per item and `n`
consumers each take `T_c`, balance is near `n ~= T_c/T_p`, subject to independent work, buffers,
residency, and tails. Measure the timeline; instruction counts are not service rates.

### Data lifetimes

| value | producer | consumers | bytes/tile | location | first write | last read | buffers | reuse |
|---|---|---|---:|---|---|---|---:|---:|

Account separately for GMEM/L2, local SMEM, remote DSMEM, TMEM columns/load-store instructions, and
register fragments. Multicast still allocates local SMEM in each receiver. TMEM has allocation
granularity and movement cost.

### Barriers and visibility

| barrier | scope | producer | consumers | arrivals/tx bytes | initial phase | phase owner/update | buffer | fence/proxy transition |
|---|---|---|---|---:|---:|---|---|---|

Review rules:

- one barrier generation protects one named buffer lifetime;
- independent consumers need independent completion state;
- arrivals/transaction bytes match actual participants/transfers;
- one owner advances each phase variable;
- no reuse occurs before all required readers release;
- generic, TMA, TMEM, async-copy, and cluster proxy transitions use required fences;
- CTA-wide synchronization is reachable by every participating thread;
- cluster/DSMEM synchronization names peer ranks and remote lifetime.

### Pipeline timeline

Draw prologue, two steady iterations, and drain:

```text
time  producer/TMA       MMA/TMEM            SIMT/recurrent       store
t0    load tile 0
t1    load tile 1        compute tile 0
t2    load tile 2        compute tile 1      consume tile 0
t3                       compute tile 2      consume tile 1       store tile 0
drain
```

Mark waits and buffer/phase. If roles remain serialized on one dependency chain, specialization only
adds synchronization and idle resources.

### Resources and occupancy

Record pre-code structural caps/checks before implementation and measured `ptxas`/L0 calibration values after (per [`sm100-roofline-stopping-criteria.md` §1.3 & §5.0](../../../../docs/runbooks/sm100-roofline-stopping-criteria.md#50-measure-vs-predict-attribution-matrix)):

```text
# Pre-code caps & structural checks
threads/warps per CTA & target reg_cap (or explicit setmaxregister sum)
static/dynamic SMEM
TMEM columns and residency constraints
expected CTAs/SM, cluster size, and eta_wave at short/median/long/+1 tails
L2 working set (incl. materialized intermediates/outputs) & streaming KB/SM (if HBM-bound)
workspace and graph-captured nodes

# Post-compile / L0 calibration
ptxas registers/thread, registers/CTA by role, and STACK/spills
achieved CTAs/SM
T_meas vs T_silicon_floor / T_target and NCU/ablation finding
5-way attribution verdict (Measurement Bug | Stop Eligible | Topology Redesign | Schedule Bug | Model Gap)
```

One CTA/SM is not automatically bad if it saturates the relevant engines. High occupancy is not
automatically good if redundant work, barriers, or traffic dominate.

## Dispatch and multiple layouts

Short and long workloads may use different execution layouts when each retains arithmetic identity.
Record dispatch inputs; another request's batch composition, page location, or scheduler order must
not select a different arithmetic family for the target element.

Capture must include the intended kernel and helpers, exclude compilation/allocation from recurring
timing, and prove changed-input replay. Separate core time from fills, metadata kernels, and FFI.
