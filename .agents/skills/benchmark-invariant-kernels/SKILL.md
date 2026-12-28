---
name: benchmark-invariant-kernels
description: Benchmark invariant kernels against optimized open-source baselines (Liger, FA4, FlashInfer, FLA, SonicMoE, cuBLAS) at the kernel boundary. Use for planning, running, resuming or reporting a kernel-vs-OSS campaign, adding a family/adapter to the benchmark harness, or judging whether a kernel timing/ratio is trustworthy. Not for model, serving, FSDP or RL end-to-end performance.
---

<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Benchmark Invariant Kernels

Measure what an invariant kernel family costs relative to an optimized open-source
implementation of the same work. The output is a per-family table of
`T_invariant / T_baseline` with confidence intervals, fidelity and coverage. It is
not qualification evidence and never an E2E or RL speedup claim.

Read the consuming repository's harness runbook and campaign record first (in this
repository: `docs/runbooks/kernel-benchmark-harness.md` and
`docs/runbooks/kernel-benchmark-campaign.md`). Kernel exactness rules come from
[$optimize-invariant-kernels](../optimize-invariant-kernels/SKILL.md).

## A family is done only when it is fully covered

Run all of this without being asked; report every missing cell by name.

- **F_inference prefill**: B=1, one logical sequence, the full length sweep
  (1K, 2K, 4K, 8K, 16K, 32K, 64K, 128K, 160K, 192K, 256K).
- **F_inference decode**: one step per cell, one token per request, concurrency at
  the serving engine's CUDA-graph capture sizes up to 128 (plus KV length
  axes for attention).
- **Training families**: F_training, B and measured F+B over the prefill lengths.
  Decode does not apply.
- **Every real instance** of the family in the model (each width, rows per token,
  head layout), with sources for the shapes.
- **Every executed path**: if training has a default and an opt-in variant, measure
  both and say which one is default.

A partial table is labelled partial. Use the harness `coverage` command; it exits
non-zero while anything is missing or failed.

## Matched work, not matched implementation

- Both arms consume identical input bytes (CPU-generated from one seed; digests
  must match) and produce the same visible outputs, gradients and dtypes. Declare
  any per-arm dtype difference explicitly and compare in FP32.
- Baselines keep their native fusion, autotuning, dispatch and saved state; they
  need not be invariant. Graph/eager byte equality is a hard gate for the
  candidate only.
- F_inference and F_training are separate rows even when they are the same
  program; record the reuse.
- B uses each arm's own forward products and the same upstream gradient. Prepare
  the forward outside the B timing; count recompute that the backward itself
  needs.
- Gradient checkpointing is off. Checkpoint recompute is not part of B. With
  checkpointing, a layer costs about F_training + F+B; present that only as a
  labelled estimate.
- F+B is measured as one continuous body, never as F plus B.
- An unsupported baseline shape is recorded as unsupported. Never substitute
  another backend silently.
- **Phase-matched baselines (serving vs training)**: do not evaluate rollout
  `F_inference` against training-only baselines when an established serving
  implementation exists for that operator and hardware generation (for example
  FlashInfer SM100 paged `trtllm-gen` attention and `cutlass_fused_moe` for
  `F_inference`, versus Liger / SonicMoE / FlexAttention / SDPA / cuBLAS for
  training or dense GEMMs). Split separate campaign entries when interpreters diverge.
- **Per-phase non-exemption, 1.5% (`aa_band`) non-inferiority band, Peak Memory gate, and FLOPS ceiling analysis**:
  evaluate baseline validity per `(phase, mode)`, never by whole-family blanket
  exemption. Any phase with an established strong OSS baseline (e.g., FlashInfer
  SM100 `trtllm-gen` on rollout prefill and decode) is non-exempt and must target
  `>= 90.0%` acceptable / non-inferior cells per family, where a cell is acceptable
  when `candidate_over_baseline < 1.015` (`< 1.5%` slower, aligned with `aa_band`
  `[0.985, 1.015]`), its 95% CI includes `<= 1.015` (`confidence_95[0] <= 1.015`), or
  `T_cand - T_base <= 0.3 us` (sub-microsecond launch-floor noise guard); report strict
  (`lo <= 1.00`) and non-inferior pass rates plus paired Peak Memory pass rates (`>= 90.0%`
  acceptable per family under the decomposed Peak Memory gate: per-layer persistent
  `saved_state_bytes <= 1.015x` or `+4 MiB`, single-call working peak
  `persistent_workspace_bytes + transient_bytes <= 1.05x` or `+64 MiB` — or `<= 1 GiB` O(1) constant-chunk buffer when
  the series tail `max_M` passes — and series tail `max_M` `active_peak <= 1.05x` or `+64 MiB`
  using `max(base_active, base_saved + base_output)` to normalize in-place baselines, ensuring
  zero asymptotic $O(L^2)$/$O(E \cdot T)$ blowup)
  in scorecards. Measure per-arm peak memory (`active_peak_bytes = saved_state_bytes +
  call_peak_delta_bytes`, separating `transient_bytes`, `output_bytes`, `single_input_bytes`,
  and `persistent_workspace_bytes`) via a steady-state post-warmup, pre-`graphs(k)` single
  invocation probe so CUDA Graph timing and legacy `report.json` compatibility remain untouched. When a
  training phase only has a weak/mismatched reference baseline (such as PyTorch
  SDPA/Flex on `D=512` causal or `D=256` local window), 100% wins against that weak
  baseline are insufficient: measure cold-L2 achieved TFLOP/s against the nearest
  strong SM100 architectural reference (e.g., Stock FA4 SM100), target `>= 90%` of the
  hardware-adjusted ceiling, and document the quantitative physical limit where lower.

## Timing method (validated by controls)

- **Cold L2 is the main policy.** A read-only FP32 sweep of twice the L2 runs
  before every invocation. This applies to prefill and training.
- **Decode uses hot L2** (no sweep), as the vLLM kernel benchmarks do.
  - A cold-L2 graph difference is nonlinear at about 2 us (known-2x read 0.56).
  - Rotate weight copies where a real decode would not re-hit them, such as MoE
    experts.
  - Do not accumulate over output length. Per-step cost is independent of the
    step for stateless kernels; for attention, read the KV-length axis.
- **Graph difference.** Each sample times two replayed CUDA Graphs with one outer
  event pair each: K x (reset, sweep, kernel) and K x (reset, sweep). The sample is
  (full - control) / K. Alternate the replay order per sample.
  - Never put per-invocation events inside a Graph. They cost microseconds and
    vary by process.
  - The dirty-L2 write-back paid by the next sweep belongs to the kernel and stays
    in the measurement.
- **Rotate placement.** Rotate the K invocations over separately allocated,
  byte-identical input copies; kernel time depends on physical placement. Choose
  one common K for both arms from the slower arm's pilot (`target_sample_ms` over
  kernel delta, never shrink K for `~49 us` L2-flush duration: B200 microsecond
  kernels already see ~15% sample SD in `(full - control) / K`, so lowering K
  destroys subtraction SNR and breaks `cv_limit`/`aa` controls).
- **Fresh processes.** Each round starts a fresh process per arm, in AB/BA order.
  Run `torch.profiler` (CUPTI) only on `round == 0` to record `kernel_names`
  rather than repeating profiler overhead across all rounds.
  - The unit of inference is the process pair. The interval is a paired Student-t
    on the log ratios of process medians; a bootstrap over few pairs under-covers.
  - Cells under about 10 us need at least 16 pairs.
- **Controls gate every change** to measurement code:
  - A/A (same provider in both arms) must come out unresolved.
  - known-2x (the baseline does two complete cold calls) must come out about 0.5.
  - The resolution floor is about 0.5%.
- **Contention.** Reject a cell when any foreign process has a context on its GPU,
  before or after timing (`gpu_contended`). Placeholder "GPU keepalive" workloads
  and other jobs silently double kernel times.

## Fidelity and failures

Full-output fidelity runs once per cell on round 0: MAE and cosine over the whole
population, with predeclared thresholds; the maximum is for localization only.
Later rounds are tied to round 0 by output digest, and the candidate must
reproduce it exactly.

Over-budget outputs keep their timing and are labelled `partial_validation`.
These are distinct, retained states:

- unsupported
- OOM
- timeout
- gpu_contended
- measurement failure
- invalid comparison

Never drop a row, shorten a length or invent a ratio.

## Reporting

Every table header names the family, model, instance/width, mode, phase,
candidate provider, and baseline name and version. Columns:

- shape (M / length / concurrency)
- candidate time and baseline time
- ratio and 95% CI
- candidate and baseline `active_peak_bytes` (MiB) and `mem_ratio` (`-` for legacy receipts)
- resolution (faster / slower / unresolved)
- process pairs
- fidelity
- validation
- status

Also report the control results and the coverage summary. Do not add ratios
across shapes or phases. Do not infer system speedup.
When sharing a multi-instance `report.md` with users, state `ratio = T_invariant / T_baseline`
(`< 1.0` means faster) and pair the link with a mode/phase breakdown plus the exact sub-table
and absolute microsecond delta of any `candidate_slower` cluster so launch-floor sub-microsecond
decode rows are not mistaken for prefill or backward regressions.

## Workflow

1. Confirm the target model and family, then read the campaign record.
2. Pin the environments (exact versions and digests). A baseline that conflicts
   with the golden environment gets its own environment, labelled
   `cross_runtime` unless both arms share one interpreter.
3. Write or extend the family adapter and its shapes; run the CPU tests.
   Verify strict candidate/baseline contract symmetry before GPU runs: stateful `with_state`
   `B`/`F+B` handoffs (no asymmetric `W13` recompute, duplicate LSE transpose copy, or in-timer
   FP32->BF16 weight cast), matched `F+B` GEMM counts on modular `reduction="none"` chunked heads,
   preallocated `output=out_buf` at `bind()` time for kernels guarding `is_current_stream_capturing()`,
   vectorized input/route builders (zero `O(L)` Python loops at `262K`) backed by `mmap=True`
   deterministic input caches, and per-GPU isolation of every compiler/AOT cache directory
   (`XDG_CACHE_HOME`, `TRITON_CACHE_DIR`, `CUTE_DSL_CACHE_DIR`, `TORCH_EXTENSIONS_DIR`) in `Campaign.gpu_env()`.
4. Run the controls, then the full matrix through the campaign launcher. It
   resumes completed cells and retries contended or transient ones once.
5. Generate the report, check coverage, and update the campaign record with the
   family status and any new pitfall.
6. **Source-pin hygiene during concurrent runs**: keep the primary exported
   candidate module at index `0` of `provider_modules` and append internal
   helper modules (for example `_<family>_sm100`) behind it so `provider_file`
   stays stable. Never edit any module reachable via package `__init__.py`
   eager imports while another live campaign cell is mid-execution on any GPU;
   batch code landings into quiescent windows and run frozen-pin families
   concurrently across idle GPUs.
7. **Explicit GPU binding, cold-JIT controls, and safe resharding**: always pass
   `--gpus <id_list>` (`campaign` ignores parent `CUDA_VISIBLE_DEVICES`). When a
   first-compile or 1000 W cold-to-hot `within_process_drift` transient pushes one
   `known_2x` control slightly outside `[0.475, 0.525]`, let remaining controls
   finish, move only that cold control directory to a backup folder, and rerun it
   warm while keeping passing controls. Before pausing/resharding a live family,
   terminate both `[m]anifests/<fam>` and `[r]uns/<fam>/` workers in standalone
   commands, verify `0 MiB` on those GPUs, and move any incomplete cell directory
   (`status != "diagnostic_complete"`) to a uniquely suffixed backup so `classify()`
   does not skip it under `live_window_s`.
8. **Five-stage workflow (`Stage 0–1 -> Stage 2 -> Stage 3 -> Stage 4 -> Stage 5`) and mid-campaign harness freeze**:
   - **Stage 0–1 (isolated branch/worktree):** Run single-process **L0** microbenchmarks + `tests/contracts/test_plus1_eligibility_contracts.py` (`0-ULP`/Gate 2 + SM100 route whitelist).
   - **Stage 2 (isolated branch/worktree):** Run lightweight single-process-per-family `--tier fast` (`fast-probe` L0 sweep covering `1K, 4K, 8K, 16K, 32K, 64K, 131K, 262K` + OSS baselines + Gate 1/2 + Peak Memory in isolated `*_fast` dirs) and `--canary-plus1` (`<= 1.25x` `+1` cliff check across `2049, 8193, 16385, 32769, 65537, 131073`).
   - **Stage 3 (CPU):** Centralized merge, cross-stack deduplication, `docs/` & `tests/` currency, and `pytest --contract` *before* `tier = "full"`.
   - **Stage 4 (GPUs):** `tier = "full"` release certification (the only heavy per-cell isolated subprocess + multi-round 95% CI + peak memory gate runner, run once for release).
   - **Stage 5 (CPU):** Independent read-only post-merge Review & `git push`.
   Never edit `tools/kernel_benchmark/*.py` (`harness_sources`) while any `tier = "full"` cell is
   in flight: `harness_sources` is checked intra-cell across rounds (`runner.py`) and never stored
   in `manifest.json` (`provider_modules` only), so zero-semantic-risk cache/threading/queue fixes
   may land during any quiescent window once verified with `campaign --dry-run` (`0` changed pins
   on completed families). Keep `provider_file` paths rooted under `repo_root`.
9. **Resumable per-cell L0 checkpointing and `L >= 131072` memory guard**: `fast-probe` (and custom
   L0 microbenchmarks) persist per-cell receipts incrementally after each finished cell so
   re-invoking `--tier fast` skips completed cells via `classify(..., require_full_rounds=False)`,
   and cap `L >= 131072` $O(L^2)$ attention cells at `copies=1, repeat=1` to avoid `> 90 GiB` OOM.
10. **Manifest-preserving campaign throughput without sacrificing SNR**: pre-warm persistent
    per-GPU autotune/JIT caches only *after* installing any required numerical tile filter
    (e.g., QuACK SM100 bad-tile exclusion) and cache large generated inputs with `fcntl.flock`
    + atomic SHA-256 + `mmap=True`; on `tier = "full"`, use `round == 0`-only CUPTI profiling
    and cross-family shared GPU queues to eliminate family-tail idle GPUs while keeping zero
    change to `manifest.json` digests so completed cells remain valid.
11. **Pre-launch checklist (`--tier fast --dry-run`, `--canary-plus1 --dry-run`, `tier="full"` directory isolation, and shared-base hygiene)**:
    before launching any GPU campaign:
    - Run both `python -m tools.kernel_benchmark campaign --config <toml> --tier fast --dry-run`
      and `python -m tools.kernel_benchmark campaign --config <toml> --canary-plus1 --dry-run`
      on `gemma4.toml`, `qwen35.toml`, and `qwen38.toml`; verify exit code `0`, clean `check_envs`,
      100% builder coverage across all enabled families, and zero unintended manifest pin diffs.
    - Verify the resolved `runs_dir`, `manifests_dir`, and `results_dir` do **not** collide
      with any locked `tier = "full"` directory (never run `--tier fast` or `--canary-plus1` in place
      against a completed `tier = "full"` output tree such as `<results_dir>/<model>/`).
    - Verify every new or modified family adapter inherits from `tools/kernel_benchmark/_bases.py`
      and caches multi-MiB inputs exclusively through `tools/kernel_benchmark/_input_cache.py`
      (zero bespoke `KBENCH_*_INPUT_CACHE_DIR` env vars or closure-scraping memory probes).
