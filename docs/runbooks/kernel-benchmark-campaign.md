<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Kernel benchmark campaign runbook

Operational CLI and standing protocol for the invariant-kernel vs open-source
baseline campaign on `NVIDIA B200` (SM100). Campaign methodology lives in
`docs/README.md`,
harness mechanics and axis definitions live in
[`kernel-benchmark-harness.md`](kernel-benchmark-harness.md) and
[`docs/testing.md`](../testing.md), runtime environment pins live in
[`docs/environment.md`](../environment.md), and recurring measurement pitfalls
live in operational notes.

This runbook covers kernel-boundary diagnostics only. Synthetic kernel ratios
are not model, FSDP2, rollout CUDA Graph, or end-to-end RL admission evidence.

## Canonical per-model kernel scorecards

All per-model kernel benchmark tables, Roofline bottlenecks, and release
certification summaries live under [`docs/benchmarks/`](../benchmarks/README.md):

| Model | Campaign config | Canonical kernel scorecard |
| --- | --- | --- |
| **Gemma 4 26B-A4B-it** | [`tools/kernel_benchmark/campaigns/gemma4.toml`](../../tools/kernel_benchmark/campaigns/gemma4.toml) | [`docs/benchmarks/gemma4/kernel.md`](../benchmarks/gemma4/kernel.md) |
| **Qwen3.5-35B-A3B** | [`tools/kernel_benchmark/campaigns/qwen35.toml`](../../tools/kernel_benchmark/campaigns/qwen35.toml) | [`docs/benchmarks/qwen35/kernel.md`](../benchmarks/qwen35/kernel.md) |
| **Qwen3.8-Flash-Next** | [`tools/kernel_benchmark/campaigns/qwen38.toml`](../../tools/kernel_benchmark/campaigns/qwen38.toml) | [`docs/benchmarks/qwen38/kernel.md`](../benchmarks/qwen38/kernel.md) |
| **Qwen4-35B-A3B** | [`tools/kernel_benchmark/campaigns/qwen4_35b.toml`](../../tools/kernel_benchmark/campaigns/qwen4_35b.toml) | [`docs/benchmarks/qwen4_35b/kernel.md`](../benchmarks/qwen4_35b/kernel.md) |
| **GLM-5.3 (744B)** | [`tools/kernel_benchmark/campaigns/glm5.toml`](../../tools/kernel_benchmark/campaigns/glm5.toml) | [`docs/benchmarks/glm5/kernel.md`](../benchmarks/glm5/kernel.md) |

## Gate 3 cache policy, acceptance gates, and isolation

- **Cache policy (Decision 0006).**
  Prefill and training cells run under strict **cold L2** (`265 MB` read-only
  FP32 eviction sweep before every timed invocation). Rollout decode follows
  the vLLM / FlashInfer **hot L2** convention with rotated weight/KV copies
  (`>= 4x L2` reuse distance). The two policies are never pooled.
- **Acceptance criteria (Decision 0009,
  Decision 0011).**
  Control gates enforce `aa_band = [0.985, 1.015]` and
  `known_2x_band = [0.475, 0.525]`. Latency non-inferiority requires
  `candidate_over_baseline < 1.015` or `confidence_95[0] <= 1.015` (plus the
  `<= +0.30 us` sub-microsecond launch floor in dual-gate reporting), reported
  alongside strict `<= 1.00`. Peak memory uses the decomposed gate: per-layer
  persistent `saved_state <= 1.015x` (or `<= +4 MiB`), single-call working
  peak `persistent_workspace + transient <= 1.05x` (or `<= +64 MiB`, or
  `<= 1 GiB` O(1) constant-chunk when series tail `max_M` passes), and series
  tail `max_M` `active_peak <= 1.05x` (or `<= +64 MiB`, normalized against
  `max(base_active, base_saved + base_output)` for in-place baselines).
- **GPU & NVMe isolation (Decision 0007).**
  Run independent families on disjoint GPUs with per-GPU local NVMe caches
  (`${KBENCH_ROOT}/`, never NAS). Named compute jobs are never touched, and
  the harness aborts contended cells (`gpu_contended`).

## Campaign CLI (`--tier fast` vs `--tier full` vs `--canary-plus1`)

- **`--tier fast`:** Daily 1-round persistent `fast-probe` L0 sweep per family
  (Gate 1/2 + Peak Memory, writing into isolated `*_fast` directories without
  touching `tier="full"`). Development signal only — never citable as coverage.
- **`--canary-plus1`:** Non-aligned `N+1 / N <= 1.25x` cliff check across all
  enabled families (paired with `tests/contracts/test_plus1_eligibility_contracts.py`).
- **`--tier full`:** Per-cell isolated subprocesses, multi-round 95% CI, and
  peak memory gate across the complete protocol axes
  ([`kernel-benchmark-harness.md`](kernel-benchmark-harness.md#which-axis-a-run-uses-tiers-and-the-model)).
  The only tier a result may be cited at for release certification.

```bash
# Lightweight single-process-per-family L0 fast sweep (all 16 decode points 1..512) + +1 cliff canary:
python -m tools.kernel_benchmark campaign \
  --config tools/kernel_benchmark/campaigns/<gemma4|qwen35|qwen38|qwen4_35b|glm5>.toml \
  --tier fast [--family <name>] [--phase prefill|decode] [--concurrencies 320 384 512] \
  [--gpus 0,1,...] [--dry-run | --report-only]

python -m tools.kernel_benchmark campaign \
  --config tools/kernel_benchmark/campaigns/<gemma4|qwen35|qwen38|qwen4_35b|glm5>.toml \
  --canary-plus1 [--family <name>] [--gpus 0,1,...] [--dry-run]

# Release certification (per-cell isolated subprocesses + 95% CI):
python -m tools.kernel_benchmark campaign \
  --config tools/kernel_benchmark/campaigns/<gemma4|qwen35|qwen38|qwen4_35b|glm5>.toml \
  --tier full [--family <name>] [--gpus 0,1,...] \
  [--controls-only | --dry-run | --report-only]

# Verify matrix coverage against full axes:
python -m tools.kernel_benchmark coverage \
  --family <family> --model <gemma4|qwen35|qwen38|qwen4_35b|glm5> \
  --runs ${KBENCH_ROOT}/<campaign>/runs/<family>
```
