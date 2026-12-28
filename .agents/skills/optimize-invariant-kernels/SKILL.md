---
name: optimize-invariant-kernels
description: Implement, optimize, diagnose, profile, review, or qualify CUDA, CuTe, Triton, or FlashInfer device arithmetic for invariant attention, GEMM, and MoE. Use for bitwise candidate P-D-F invariance, bounded default fidelity, kernel resources/performance, and RL-workload-weighted kernel Pareto codesign. Use integrate-invariant-operators when arithmetic is unchanged and the problem is an engine frontend or lifecycle.
---

<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Optimize Invariant Kernels

The model ledger, handoffs, plan/worklog and evidence index named below are roles the
consuming repository provides, not files this repository ships; see
[the suite overview](../README.md#what-the-consuming-repository-has-to-provide).

Own device arithmetic and its qualification. Do not absorb paged/packed translation, cache writes,
FSDP state, autograd lifecycle, package selection, model semantics, or VeRL/Ray orchestration merely
because their failure is visible at a kernel call site.

Read the repository instructions, declared scope/environment, and latest
candidate evidence when they exist. Then read:

- [invariance-contract.md](references/invariance-contract.md) for the arithmetic and exactness
  contract;
- [qualification.md](references/qualification.md) for the relevant test tiers;
- [pitfalls.md](references/pitfalls.md) for dispatch, workspace, graph, profiling, or OOM work;
- [triton-kernel-development.md](references/triton-kernel-development.md) before writing or
  structurally changing Triton;
- [$author-cute-sm100-kernels](../author-cute-sm100-kernels/SKILL.md) before writing or
  structurally changing CuTe DSL/CUTLASS Python on SM100, especially when physical layout, TMA,
  TMEM, warp specialization, persistence, producer-consumer execution, PDL, clusters, DSMEM, or
  2-CTA topology is in scope;
- [attention-kernel-authoring.md](references/attention-kernel-authoring.md) for attention producer,
  reducer, or P-D-F-unified authoring;
- [directed-search.md](references/directed-search.md) only for sustained multi-candidate search;
- [full-rl-optimization-contract.md](references/full-rl-optimization-contract.md) when a real RL
  workload is used to rank kernel candidates or construct a kernel↔system Pareto loop.

Keep immutable candidate identity, separate Gate 1/2/3 evidence, and raw-artifact verification
consistent with [qualification.md](references/qualification.md) and
[`docs/testing.md`](../../../docs/testing.md).

Obtain the versioned consuming-workload envelope before declaring a kernel qualified, then project
it to the kernel ABI: real phase/consumer, shape and length distribution, batch/segment topology,
positions/tails, routing, dtype and graph policy. A B=1 short decode is a smoke, not Gate 1, when the
consumer will exercise larger, ragged, packed, batched or different P/D/F shapes.

## Standard Kernel Lifecycle (`Stage 0–1 -> Stage 2 -> Stage 3 -> Stage 4 -> Stage 5`)

1. **Stage 0–1 — Reuse/Roofline, `L0` Microbenchmarks & `+1` Eligibility (1 GPU):** Check shared cores (`kernels/common/*`, `integrations/verl/_*_base.py`) and, for new kernels, new topologies, or major schedule rewrites (skip for minor fixes), run the 2-minute SM100 pre-coding structural checks and post-L0 5-way attribution loop in [`sm100-roofline-stopping-criteria.md` §1.3 & §5.0](../../../docs/runbooks/sm100-roofline-stopping-criteria.md#13-pre-coding-structural-checks-beyond-basic-roofline) (never fabricate pre-code `us` guesses; settle compiler/microarch knobs via 30s `ptxas` + L0 ABBA); run single-process **L0** microbenchmarks (`0-ULP` + changed-input CUDA Graph + `int64` addressing) and `tests/contracts/test_plus1_eligibility_contracts.py` (`0-ULP`/Gate 2 + SM100 route whitelist) in isolated branches/worktrees.
   - **Optional offline pre-screening (`proofline`):** Before occupying GPUs in Stage 0–1, you may run the isolated `proofline` analyzer (see [`sm100-roofline-stopping-criteria.md` §6](../../../docs/runbooks/sm100-roofline-stopping-criteria.md#6-offline-proofline-verification-workflow-b200--sm100)) strictly for **block-level fusion ranking**, **MoE skew bounds**, and **4-bucket Chrome trace attribution** (`--from-trace`). Keep it strictly outside `pyproject.toml`/`uv.lock`, restore SM100 fields dropped by `load_profile()`, and **never** use Proofline to override `0-ULP` contracts, CuTe micro-schedules (`setmaxnreg`/TMA/TMEM), or measured L0 ABBA/NCU stop gates.
   - **Zero-copy packed-view forward/backward:** When an upstream projection/conv already produces a contiguous packed tensor (e.g., QKV/gate) and downstream kernels accept outer strides, read/write the packed buffer directly via `mark_layout_dynamic` / strided views guarded by a 16-byte `data_ptr() % 16 == 0` `.clone()` alignment fallback to eliminate both forward split and backward merge copies.
2. **Stage 2 — Lightweight Single-Process `fast` + `--canary-plus1` (1 GPU):** Run lightweight single-process-per-family `--tier fast` (`fast-probe` L0 sweep covering `1K, 4K, 8K, 16K, 32K, 64K, 131K, 262K` + OSS baselines + Gate 1/2 + Peak Memory in isolated `*_fast` dirs) plus `--canary-plus1` (`<= 1.25x` `+1` cliff check), or record a stop-loss in [`docs/optimizations/README.md`](../../../docs/optimizations/README.md) if a frozen `0-ULP` roofline floor is hit. Keep cleanup local to your own kernel probes and unit tests.
3. **Stage 3 — Centralized Merge, Deduplication, `docs/` & `tests/` Currency (CPU, BEFORE `tier="full"`):** Merge verified branches, deduplicate onto shared bases, remove dead code, sync `docs/` & `tests/` currency, and run `pytest --contract` **before** launching `tier="full"` (so manifest source pins do not drift after full certification).
4. **Stage 4 — `tier="full"` Release Certification:** Run `tools.kernel_benchmark campaign --tier full` once for release certification (the only heavy per-cell isolated subprocess + multi-round 95% CI + peak memory gate runner), generate scorecards, and update [`docs/benchmarks/README.md`](../../../docs/benchmarks/README.md) and [`docs/limitations.md`](../../../docs/limitations.md).
5. **Stage 5 — Independent Read-Only Post-Merge Review & `git push` (CPU):** Have a read-only reviewer verify cross-wave `git diff`, `apply_license_headers.py --check`, `docs/` links/knobs, `--tier fast --dry-run` + `--canary-plus1 --dry-run`, and `pytest -p no:cacheprovider --contract --durations=20 -q` before `git push`.

## Freeze the arithmetic boundary

Before editing, record:

- semantic inputs/outputs, visible dtypes and cast/epilogue order;
- masks, positions, routing/combine order, and model-derived comparison edges;
- bit-sensitive arithmetic identity: logical splits, partial schema, per-output MMA product
  grouping, accumulator recurrence, rounding/cast boundaries and reduction/merge order;
- executed realizations: MMA instruction/atom, tiles, layouts, scheduling and graph topology;
- support envelope: GPU, dtype, shapes, batch/packing, positions, tails, graph mode, workspace and
  topology;
- semantic oracle, invariance oracle, matched default and thresholds frozen before tuning.

Distinguish bit-exact (`0-ULP`) outputs from reordered-reduction outputs (such as chunked FP32 `dw`
accumulation — never claim fixed `~1 ULP` bounds where catastrophic cancellation has no fixed ULP
bound), and explicitly document active vs fallback backends/hardware plus architectural reasons when
distinct paths (e.g., dense fixed-`[M, topk]` vs variable-multiplicity EP) are intentionally not merged.

Kernel tiles and scheduling are search variables, not model semantics. Different P, D and F
specializations are allowed only after every selected path passes the same model-derived comparison
graph. Never choose a kernel or reduction family based on active batch or endpoint unless the cross-
route exactness matrix proves it.

Different MMA atoms, M/N shapes, and even instruction families can implement the same scalar
accumulation program. Keep them available for P/D/F optimization; identical atom names are neither
necessary nor sufficient for invariance. Distinguish logical K, staging K, instruction K and actual
fused accumulation groups. Use the scalar-MMA guidance in
[invariance-contract.md](references/invariance-contract.md#scalar-mma-arithmetic-and-physical-atoms)
to establish equivalence before composing those paths into a complete kernel.

Keep logical request coordinates separate from physical storage. Continuous batching may reset a
request through block tables while contiguous packing places a later sequence mid-tile. When the
canonical program requires tile-local zero, expose segment/tile origin in the ABI and require the
operator frontend to align or pad it. This mapping is operator work unless it changes device
arithmetic.

## Work in one explicit mode

### Qualify or optimize an existing family

Trace the concrete dispatched implementation and time the complete device-resident family, such as
producer plus deterministic reducer. Capture identical logical inputs at the ABI before blaming the
kernel. If inputs and device outputs/state are exact, route the failure upward.
Audit every width, phase, and backward entry point before benchmarking to verify that lossless
HBM-saving and fused paths (fused backward kernels, multi-row 2D block kernels for narrow widths,
unmasked `BLOCK_COL == width` 1D reductions on small decode rows, state-carrying forward/backward
handoffs) are wired as the unconditional default rather than left behind opt-in flags, and delete
superseded slow fallback kernels once the invariant replacement covers their domain.
When bringing up or optimizing a sibling model family (such as Qwen3.5/Qwen3.8 after Gemma 4),
inventory shared arithmetic families first, halt legacy-baseline or legacy-schedule tuning, and
directly overwrite/reuse verified SM100 shared cores (`_sm100_linear_core`, `_sm100_rms_norm`,
`_sm100_moe`, `tcgen05` decode) with thin model-contract wrappers. Optimize latency and
single-invocation Peak Memory together (including memory-optimal backward GEMM ordering and
immediate mid-backward saved-state release), eliminating asymptotic $O(L^2)$ dense masks or
$O(E \cdot T)$ intermediates as first-class regressions. When collapsing per-model kernel clones
onto a shared core, preserve genuine `0-ULP` rollout-matching boundaries as explicit typed flags
(for example FMA vs two-step zero-centered norm, Triton input-dtype lane mapping, EP4 4-leaf BF16
combine trees, or TP-matched `block_k=128` reductions) rather than duplicating files or erasing
rounding boundaries. Route hardware dispatch through `_arch.py` (`get_device_capability()`, never
env switches), wire every CuTe `cute.compile` call through `_cute_aot_cache.load_or_compile_cute_aot`,
and use `tl.int64` row-stride arithmetic (never `m: tl.constexpr`) so `262K`-token cells neither
overflow 32-bit offsets nor recompile per `M`.

### Author a new arithmetic family

Write one testable hypothesis, freeze program coordinates/layouts and estimate registers, shared
memory, workspace and grid growth before implementation. Keep reductions and intermediate dtypes
explicit. Do not edit the oracle or relax the harness. Before duplicating a kernel, check whether
1–2 `tl.constexpr` switches (`HAS_W`, `HAS_BIAS`, `NEED_DW`) on an existing kernel keep stride/mask
addressing as one SSOT; sweep all sibling call sites (models, EP/non-EP, FP8/BF16, prefill/decode,
backward with `grad_output.reshape(...)`), enforce symmetric Fail-Fast shape validation, isolate
disabled writable pointer slots with 1-element dummy buffers, add `tl.device_assert` (`>= 0` and `< N`)
on indirect Triton indices, avoid no-op `del <saved_tensor>` in `backward`, and test against
independent pure-PyTorch unit oracles (see [`$review-invariant-repo`](../review-invariant-repo/SKILL.md)).

### Search a frontier

Every candidate has a parent and one conceptual change. Quantify expected `Δbytes`, `Δwaves`, or
`Δlaunches` (or a bounded `Δus` delta) in `[Hypothesis]` when directly calculable, and state a
directional + ablation-falsifiable prediction for compiler/microarch knobs. Correctness, route,
workspace and graph fit are hard admission gates, never compensating fitness terms. Preserve the
uncollapsed latency and resource vector for every survivor and the stopping gate for every rejection.
Before investing more than one tuning round in residual `1.015x–1.25x` cells, compute the real
end-to-end RL wall-clock delta `ΔT_model = N_layers × (T_cand - T_base)` as a share of a full RL
step (`~60s+`) and run a single controlled ablation isolating any frozen batch-invariant arithmetic
constraint (for example fixed `KV=32` / `R=128` region splits vs native `KV=64` unsplit
execution). Stop micro-tuning immediately when `candidate_over_baseline < 1.015` (`aa_band`) OR
when `(T_cand - T_base) <= 0.3 us` at the launch floor OR
when `ΔT_model < 0.1%` of an RL step and the residual gap is 100% explained by the frozen
arithmetic contract, provided Peak Memory meets `active_peak_ratio <= 1.015` (or
`<= +4 MiB` when baseline active peak is `< 4 MiB`) with zero asymptotic blowup.

## Qualify progressively

1. Compile/import and intended-route smoke.
2. Gate 2 candidate versus untouched/model-derived semantic oracle at one frozen history, including
   a mask/routing/value negative control.
3. Gate 1 byte equality across the workload-derived P/D/F, batch/relocation, packing, position,
   distribution-boundary and tail edges.
4. Long-context workspace/resource feasibility and workload-envelope tail shapes.
5. CUDA Graph capture and changed-input replay with route evidence.
   - Note: `pytest --contract` deselects `@pytest.mark.full` / `@pytest.mark.e2e` and skips GPU
     tests whose dependencies live in another venv. Always run both `pytest --contract` and
     an explicit `-m ""` real-SM100 `0-ULP` `P == D == F` + changed-input CUDA Graph test pass in
     each modified kernel family's native GPU venv before promotion and at final wrap-up, and
     report both result counts separately.
6. Gate 3 matched complete-kernel-family latency, throughput, workspace, launch count and resources.
   Treat ratios as an uncollapsed performance diagnostic and tuning debt, not a generic correctness
   or automatic admission threshold. Explicit feasibility failures such as OOM, unsupported graph
   capture, or a workload-declared hard resource ceiling remain blocking.

Stop at the first unexplained mismatch and preserve the failing packet. Gate 1 reports full equal
count, first mismatch index/bytes and exact visible state. Gate 2 admits on the two predeclared
aggregate metrics over the complete comparison population: mean absolute difference and cosine
similarity. Both thresholds must pass. Global and structured maxima, their locations/values, and
percentiles are localization diagnostics only; a maximum must not independently veto or admit Gate
2. Keep structural contract violations and non-finite values as explicit hard failures rather than
encoding them as a max-difference threshold.

Time device arithmetic without frontend metadata construction, cache writes, Python submission or
lifecycle work. Use graph replay or profiler kernel sums for cross-backend ranking, warm all real and
tail shapes, and report cold/JIT separately. Always match the target benchmark's L2 cache and
multi-copy buffer-rotation regime (cold-L2 multi-copy rotation for prefill and training;
weight-rotated hot-L2 for decode) during inner config selection rather than relying on
single-buffer hot-L2 microbenchmarks, which can mis-rank prefill schedules by 10–20%.

This kernel Gate 3 owns intrinsic device cost. Higher-layer wrapper Gate 3 must hold this exact
provider fixed when measuring integration overhead; do not let an operator/model comparison relabel
a known kernel slowdown as wrapper overhead.

Before promoting any kernel from `L0` to Stage 2 (`1-round single-process fast` + `--canary-plus1`):
- Verify native SM100 execution (forbidding Triton/PyTorch fallback via monkeypatch) and `0-ULP`/Gate 2 parity across `+1` non-aligned/prime-split lengths (`193, 513, 1025, 8193, 16385, 35818, 35841`) in `tests/contracts/test_plus1_eligibility_contracts.py` (using native zero-padding or wave-balanced `nc` where needed).
- Confirm `--canary-plus1` passes (`N+1 / N <= 1.25x`) before launching multi-family `fast` sweeps.

## Treat fusion capability as a handoff property

An invariant kernel is the smallest qualified arithmetic atom, not necessarily the right
performance region. Once its arithmetic is locally stable, do not rank leaf latency in isolation:
carry the kernel's effect on the consuming native fusion region as part of its Pareto vector, while
leaving realization and complete-region measurement to the operator frontend.

Consider execution-region composability while choosing the kernel ABI, not only after bare-kernel
tuning. Fusion capability is family-specific: state which named pre-materialization points or
built-in variants can absorb adjacent work, their dtype/layout/mutation and specialization
constraints, and known inhibitors. Do not invent a universal callback or fusion IR merely to make
unrelated attention, GEMM, MoE and norm families look uniform.

Classify the handoff as compiler/template-composable, a finite set of manually fused variants,
region-complete opaque, or an opaque leaf with explicit integration debt. Record the preferred
execution-region boundary and representative exactness/resource behavior when composition changes
registers, spills, shared memory or arithmetic. The operator frontend owns realization and matched
complete-region measurement; kernel-only evidence does not prove that fusion benefit survived.

## Close the RL codesign loop

An RL histogram is a workload contract, not kernel qualification or an E2E result. Consume only a
versioned workload envelope that distinguishes rollout prefill/decode, actor old-prob, reference,
loss-bearing forward, checkpoint recompute and any changed backward. Preserve batch, sequence,
packing, cache/chunking, call multiplicity, overlap and topology.

Use the trace to rank already-correct candidates and expose structural gaps. Return to orchestration:

- candidate IDs and arithmetic-family parents;
- per-consumer shape/call histogram actually evaluated;
- uncollapsed latency/resource vectors and estimated system delta;
- exactness/fidelity artifacts and route envelope;
- hypotheses requiring matched full-iteration measurement.

Only matched end-to-end RL iteration measurement may turn that estimate into a system Pareto claim.
A new system trace may update weights or reveal a missing shape, but it cannot waive a kernel gate.

## Handoff

Promote only an immutable `kernel` candidate record containing both correctness gates, Gate 3 at the
kernel boundary, provider/ABI and source/package revision, execution route, support envelope,
resource limits, fusion-capability classification and preferred region boundary, uncollapsed
component vector and artifacts. Hand physical frontend work and complete-region qualification to
`$integrate-invariant-operators`. Keep dated candidate pins and benchmark results in experiment
artifacts or the repository benchmark/evidence records, not in this entrypoint.

On kernel wrap-up: make verified optimal configurations the default (removing redundant
off-by-default environment switches, or updating defaults in `docs/implementation/knobs.md` when
arithmetic alignment or boundary fallbacks require keeping a switch); verify non-trivial new kernels
record measured model/training end-to-end ROI (step time, MFU, throughput, or loss impact) beyond
single-op microbenchmarks—or explicitly mark an open stage gate; delete rejected experimental
code and one-off probe scripts from the tree (keeping required fallbacks and test negative controls)
while preserving negative results, metrics, and pre-deletion commit hashes in
[`docs/optimizations/README.md`](../../../docs/optimizations/README.md).
