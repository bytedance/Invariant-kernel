---
name: author-cute-sm100-kernels
description: Design, implement, debug, or structurally optimize CuTe DSL and CUTLASS Python kernels for NVIDIA SM100/B200. Use when physical layout, TMA/TMEM, warp specialization, persistent scheduling, producer-consumer pipelines, PDL, clusters, DSMEM, or 2-CTA execution affects the kernel. Use optimize-invariant-kernels for arithmetic qualification and this skill for the CuTe physical schedule; do not use it for ordinary Triton-only edits or unchanged engine integration.
---

<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Author CuTe SM100 Kernels

The model ledger, handoffs, plan/worklog and evidence index named below are roles the
consuming repository provides, not files this repository ships; see
[the suite overview](../README.md#what-the-consuming-repository-has-to-provide).

Own the physical implementation of CuTe DSL kernels on SM100. CuTe exposes enough of the machine
that a valid program can still have a pathological schedule. Treat layout, ownership, pipeline,
barriers, and resource allocation as implementation design rather than expecting the compiler to
infer them.

Use this skill together with `$optimize-invariant-kernels` when arithmetic exactness, semantic
fidelity, or Gate 1/2/3 applies. This skill does not replace those gates and does not authorize a
new arithmetic family, package upgrade, or external source import.

Read the repository instructions and pinned environment contract first. Then read:

- [source-routing.md](references/source-routing.md) before authoring or structurally changing CuTe;
- [physical-schedule-contract.md](references/physical-schedule-contract.md) before choosing thread,
  warp, CTA, cluster, memory, or barrier ownership;
- [sm100-pattern-admission.md](references/sm100-pattern-admission.md) when considering TMA, TMEM,
  warp specialization, persistence/CLC, producer-consumer execution, PDL, clusters, DSMEM, or
  2-CTA MMA.

## Separate arithmetic from realization

Freeze semantic inputs/outputs, visible casts, accumulation and reduction order, state ABI, and
the required comparison graph before changing the CuTe schedule. Label every proposed change as:

1. arithmetic: changes the target element's floating-point DAG or reduction order;
2. execution: changes ownership, transport, placement, overlap, or scheduling while retaining the
   target-element DAG;
3. integration: changes launch, graph, workspace, cache, or frontend lifecycle without changing
   device arithmetic.

Do not hide an arithmetic change behind a layout or pipeline description. Conversely, do not assume
that changing CTA count, warp roles, or state placement changes arithmetic: prove the target element
retains the same instruction/reduction sequence and test the required exactness edges.

## Start from a physical schedule, not CuTe syntax

Before implementing a new topology, write the schedule sheet from
[physical-schedule-contract.md](references/physical-schedule-contract.md). A simple CTA-local SIMT
kernel may use the compact form. A multi-role or multi-CTA kernel must specify:

- logical work item and output/state owned by each CTA;
- warp or warpgroup roles and useful work per role;
- bytes and lifetime in registers, SMEM, TMEM, DSMEM, and GMEM;
- producer and consumer service rates and required role ratio;
- a barrier table naming producer, consumers, scope, arrivals/bytes, phase, buffer, and fences;
- pipeline timeline, resident CTA/cluster feasibility, grid waves, tails, and graph topology.

If ownership, barrier phase, or service rate cannot be stated unambiguously, simplify the topology
before writing code. Compiler success is not evidence that the schedule is correct or useful.
For new topologies or major schedule rewrites (skip for minor fixes), pair the schedule sheet's pre-code structural checks (`eta_wave`, L2 working set, SMEM/TMEM/`reg_cap`, streaming Little's Law) with post-L0 calibration via [`sm100-roofline-stopping-criteria.md` §1.3 & §5.0](../../../docs/runbooks/sm100-roofline-stopping-criteria.md#13-pre-coding-structural-checks-beyond-basic-roofline), and log any newly discovered hardware Model Gap back into §1.3 and [`docs/optimizations/README.md`](../../../docs/optimizations/README.md).

## Admit advanced mechanisms from a measured bottleneck

TMA, TMEM, DSMEM, clusters, 2-CTA MMA, persistence, CLC, PDL, and warp specialization are candidate
mechanisms, not architecture defaults. For each one record:

`[Hypothesis] measured bottleneck X is caused by Y; mechanism Z changes resource/timeline W; reject it if R.`

Use [sm100-pattern-admission.md](references/sm100-pattern-admission.md) for evidence and rejection
conditions. In particular:

- do not use multicast without common data reused by multiple CTAs;
- do not use DSMEM when no peer CTA consumes the produced bytes;
- do not create producer-consumer roles without independent overlap and a service-rate calculation;
- do not use 2-CTA MMA for a SIMT recurrence or merely to increase thread count;
- do not use persistence when ordinary grid waves already balance the required work;
- do not add a global or CTA-wide barrier where consumers require independent progress.

Different short- and long-workload layouts are allowed. Keep each internally exact and make the
dispatch boundary explicit; do not force a long-workload topology onto latency-bound small work for
source uniformity.

## Implement and diagnose one schedule variable at a time

Begin from the smallest correct schedule in the selected arithmetic family. After the first
executable candidate, change one of ownership, tile, stages, placement, roles, scheduler, or
epilogue at a time. For a failure or regression, inspect in this order:

1. actual route, specialization, launch grid/block/cluster, and graph nodes;
2. target-element arithmetic and output/state bytes;
3. ownership, tails, barrier arrival/phase, proxy fence, and buffer reuse;
4. registers/thread and /CTA, SMEM, TMEM columns, spills/local memory, and resident CTAs;
5. producer/consumer issue-wait timeline, useful warp activity, transactions, and bank conflicts;
6. complete recurring boundary including helpers, fills, allocations, and graph replay.

Profile the core kernel separately from wrapper work, then measure the complete recurring operator.
An eager Python call is not decode-kernel latency. A fast consumer alone is not a fused
producer-consumer result. Keep cold compilation and cache behavior separate from warmed execution.
Wrap every experimental SM100 TMA/`mbarrier`/`tcgen05` probe in an explicit shell `timeout`, stream
unbuffered output (`python -u` / `flush=True` per test case), and verify single-arrival /
single-wait `mbarrier` phase parity across loop and fallthrough edges before launching sweeps so a
hardware barrier deadlock cannot silently hang a GPU.
- **Keep TVM-FFI call sites wrapper-free**: compile with `use_tvm_ffi_env_stream=True` and
  `options="--enable-tvm-ffi"`, precompute permuted/sliced tensor views inside `plan.__init__` /
  `bind()`, and pass raw `torch.Tensor` arguments directly at call time instead of running
  `to_cute_tensor(...)`, `.view()/.permute()`, or `cuda.CUstream(...)` per decode step.
- **Explicitly budget per-role registers and decouple `QK` from TMEM `O` rescale**: every
  multi-warpgroup SM100 FMHA schedule must pair explicit `setmaxregister_increase`/`decrease`
  budgets with double-buffered `S`/`P` and 2-CTA multicast/larger MMA tiles where eligible; never
  acquire a 1-stage `pipeline_o` ahead of `QK(t+1)` so UMMA stalls behind Correction's TMEM
  load/mul/store loop on every KV tile.
- **0-ULP CTA-0 contiguous-prefix fold for left-to-right split-KV merge**: when the deterministic
  merge folds splits `[0 .. S-1]` in strict index order, CTA `0` may fold contiguous splits
  `[0, k_0)` purely in registers via the exact merge recurrence and emit slot-0 `(acc, max, den)`
  while CTAs `1..nc-1` populate `[k_0, S)`, eliminating ~`(k_0 - 1) / S` HBM partial traffic with
  zero inter-CTA synchronization and bitwise 0-ULP parity (including `seqused_k == 0` / empty
  prefix handling).
- **`setmaxregister_increase` lower bound vs `ptxas` `.numregs`**: size warp-specialized
  `setmaxregister_increase(N)` strictly `>=` compiled `.numregs` per discrete schedule branch and
  launch-test every branch on SM100 hardware (clean compilation does not catch runtime
  `cudaErrorIllegalInstruction` 715).
- **Zero-arithmetic-risk SM wave-starvation splitting**: when small batches or long single
  sequences leave `grid_CTAs < sm_count`, split along an independent non-reduction output axis
  (e.g., `V`, head, or `M`-tile) keyed to `sm_count` so reduction trees stay bit-identical (`0-ULP`).
- **Bypass `cute.compile` `no_cache=True` cross-process rebuilds**: `CompileCallable._compile`
  hardcodes `kwargs["no_cache"] = True` (defeating `CUTE_DSL_CACHE_DIR` across subprocesses,
  while `@cute.jit` disk cache stores `.mlir` bytecode only and still reruns `ptxas`). Keep
  tuning sweeps in one persistent Python process, bind `CUDA_CACHE_PATH` (`CUDA_CACHE_MAXSIZE=4294967296`)
  and `TORCH_EXTENSIONS_DIR` to a local NVMe cache directory (e.g., `$XDG_CACHE_HOME/invariant_kernel/`), and for repeated multi-process
  launches precompile binary `.o`/`.so` modules under `$XDG_CACHE_HOME/invariant_kernel/cute_aot/` via `cutlass.cute.export`
  and `cutlass.cute.runtime.load_module` (verified `0-ULP` identical to eager `cute.compile`).
- **Align `setmaxregister` CTAs to 128-thread warpgroups & keep small accumulators register-resident**:
  when using `setmaxregister_increase`/`decrease`, keep the CTA thread count an exact multiple of
  128 (4 warps/warpgroup; e.g., `block=(512, 1, 1)`, never `448` / 14 warps which can deadlock
  SM100 register-reallocation barriers), and verify the sum of per-role register budgets fits
  `65,536` regs/CTA (`128*88 + 256*200 + 128*24`) so small accumulators stay register-resident
  instead of spilling through SMEM/TMEM (`sG_spill`/`tGtG`), freeing SMEM and TMEM columns for
  extra stages and `SplitD`.
- **Support non-divisor cluster counts via contiguous split-KV ranges**: instead of requiring
  `num_splits % cluster_size == 0`, partition `[0, num_splits)` into contiguous per-CTA intervals
  `[start_c, end_c)` so `148`-SM B200 configurations can run higher cluster sizes (e.g., `nc=3` for
  `144/148 = 97.3%` occupancy vs `nc=2` `96/148 = 64.9%`) while keeping bitwise `0-ULP`
  left-to-right merge order.
- **Keep TMEM `recast_ptr` at column `0` for `tcgen05` TS-MMA (`S -> P`)**: `cute.recast_ptr(tmem_ptr + col_offset, dtype=BFloat16)` mis-scales or drops non-zero 32-bit TMEM column offsets during TS-MMA lowering. Place `S0` at column `0` (e.g., `S0=0, S1=128, O0=256, O1=384`), call `cute.recast_ptr(tmem_ptr, dtype=BFloat16)` strictly at offset `0`, construct `tOrP_0a = thr_pv.make_fragment_A(tP_0_m)[...]`, and express subsequent `P`-tile offsets on the post-recast `BFloat16` iterator (`tOrP_0a.iterator + 64`, `+ 256`, `+ 320`).
- **Spill CTA-invariant metadata to `ptr_smem` at sharp multi-CTA/SM register cliffs & cut barriers via warp replication**: compute `reg_cap = floor(65536 / (warps_per_cta * target_ctas_per_sm * 32) / 8) * 8` (e.g., `168` regs/thread for 6-warp `2` CTAs/SM = `12` warps/SM). Crossing `169+` halves occupancy (`2 -> 1` CTA/SM); stage CTA-invariant pointers/flags/scales in a tiny SMEM struct (`ptr_smem`) and replicate lightweight scalar softmax/reduction math per warp to slash `bar.sync` stalls rather than sacrificing residency.
- **Pin split-KV partials in L2 for PDL merge while evicting streaming KV (`EVICT_FIRST`)**: when a split-KV decode kernel streams large KV pages through L2 into a compact partial buffer (`<< 126 MiB` L2) consumed immediately by a PDL-chained merge kernel, stream KV TMA with `EVICT_FIRST` while writing partials with L2-cached `st_global_v4_f32` (never `STG.CS`, which evicts partials out of L2 and slows Merge `>3x`). For short-window decode that fits one wave, prefer a zero-HBM `cluster=(1,1,C)` DSMEM fold.
- **Distinguish PDL producers (`stage1`) from PDL consumers (`stage2`) on `.launch(...)`**: a pure PDL producer emits `cute.arch.griddepcontrol_launch_dependents()` *without* `use_pdl=True` on `.launch(...)`; launching `stage1` with `use_pdl=True` turns it into a PDL consumer of the *preceding* kernel and races upstream tail tiles unless it calls `cute.arch.griddepcontrol_wait()` before dependent global loads. Conversely, any consumer calling `griddepcontrol_wait()` must pass `use_pdl=True` on `.launch(...)` or PDL overlap is silently disabled.
- **Compile-time phase splitting, cooperative `LDGSTS.128`, lane-strided SMEM broadcasts & `divisibility=4` FP32 TMA stores**: split bias/mask boundary phases from interior loops at compile time (`PRED_EX2=0`), use 256T cooperative `cp.async.cg.128` (`LDGSTS.E.BYPASS.128`) with HW zero-fill for padded bias tiles, broadcast SMEM via lane-strided `2x LDS.32 + shfl.sync` to eliminate bank conflicts, and set `divisibility=4` on FP32 output fake tensors in 2-CTA GEMMs to unlock 16B vectorized TMA FP32 stores.

## Warp Uniformity & Cluster Barrier Discipline (SM100)

- **Never emit `make_warp_uniform` under divergence:** keep `make_warp_uniform` out of lane-divergent
  `if` blocks, lane-predicated loops, and nested `@cute.jit` helpers called under partial active masks.
- **Pair cluster acquire with a blocking wait:** precede every `mbarrier_acquire_cluster` with a
  blocking `cute.arch.mbarrier_wait` on the same barrier so hardware `CCTL.IVALL` executes only after
  barrier completion rather than behind a non-blocking `trywait`.
- **Explicit cluster release on remote DSMEM reads:** when peer CTAs read shared/DSMEM state across a
  cluster, release with unrestricted `MemScope.CLUSTER, relaxed=False` before signaling completion.

## Concurrent Comm/Aux Stream Scheduling & 2-SM TPC Cluster-Pair Packing (SM100)

- **Pack concurrent multi-CTA comm/aux kernels into `cluster=(2, 1, 1)` with even grids:** B200
  organizes its `148` SMs into **`74` 2-SM TPC (cluster) pairs**, and 2-CTA Tensor Core GEMMs
  (`DeepGEMM` FP8 `1d1d`, `QuACK` `CtaGroup.TWO`) require *both* SMs of an empty TPC pair to launch.
  Launching `47–60` standalone `cluster=(1, 1, 1)` CTAs on a high-priority concurrent stream
  (`comm_stream(priority=-1)`) lets the hardware scheduler scatter 1-SM CTAs across `47–60` separate
  TPC pairs — nominally `~32%–41%` of SMs, yet poisoning **`64%–81%` of all 74 TPC pairs** and
  starving concurrent 2-CTA GEMMs down to `14–27` pairs (`18%–36%` of the GPU). Always launch
  multi-CTA concurrent P2P/comm CuTe kernels with `cluster=(2, 1, 1)` and strictly even CTA grids
  (`active_local % 2 == 0`, `grid_ctas % 2 == 0`) so `N` CTAs occupy `N / 2` TPC pairs (e.g., `46`
  CTAs = `23` TPC pairs, leaving `51` full TPC pairs = `102` SMs clean for 2-CTA GEMMs).
- **Pair clustered overlap with scoped non-oversubscribing `deep_gemm.set_num_sms` inside `try ... finally`:** during
  overlapped FP8 GEMM + clustered P2P windows, cap DeepGEMM to the complementary even SM budget
  `((sm_count - grid_comm) // 2) * 2` (e.g., `102` SMs at `EP=8` wide rows or `114–120` SMs on
  compacted narrow/medium rows on 148-SM B200), strictly maintaining `grid_comm + dg_sms <= sm_count`
  (never oversubscribe TPC pairs, e.g., `28 + 128 = 156 > 148` regresses `+1.36 ms`), and always
  restore the prior SM count in a `finally:` block so solo GEMMs retain full SM occupancy.
- **Avoid small-transfer lockouts and `C->M` launch-order races:** keep small metadata/scalar P2P
  grids compact (`k=1, local=2` = `16` CTAs / `8` TPC pairs at `EP=8`, never `60` unclustered CTAs),
  never overlap tiny `droute` P2P against 148-CTA QuACK `dw2` (defer to a lockstep tail window), and
  insert a **bounded**, deadlock-free GPU `C->M` CTA-admission wait (`grid=(1, 1, 1)` acquire poll
  like `_Sm100EpWaitAdmitKernel`) on `main_stream` before launching 148-CTA QuACK `fc1`/`dw13` so
  overlapped `comm_stream` P2P CTAs enter SMs first.
- **Automated guardrail:** enforced on every `pytest --contract` run by
  `tests/contracts/test_sm100_kernel_hygiene_contracts.py::TestSm100TpcClusterPackingContract` (see
  [`docs/optimizations/moe_and_ep.md`](../../../docs/optimizations/moe_and_ep.md)
  and [`docs/sm100-kernel-optimizations-guide.md`](../../../docs/sm100-kernel-optimizations-guide.md)).

## Handoff

Record pinned source/package identity, arithmetic-family parent, schedule sheet, route envelope,
resource vector, profiler evidence, post-L0 calibration verdict (and Model Gap doc update if applicable), exactness/fidelity, and rejected alternatives. Return
unchanged-arithmetic frontend/lifecycle work to `$integrate-invariant-operators` and complete RL
ranking to end-to-end RL evaluation ([`docs/runbooks/new-model-onboarding.md`](../../../docs/runbooks/new-model-onboarding.md)).
