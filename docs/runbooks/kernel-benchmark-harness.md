<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Kernel benchmark harness

`python -m tools.kernel_benchmark` benchmarks invariant kernels against open-source
baselines across **Gemma 4**, **Qwen3.5-35B-A3B**, **Qwen3.8**, **Qwen4-35B-A3B**, and **GLM-5.3** (`35` registered
`(family, model)` pairs where `set(registry.ENTRIES) == set(registry.GENERATES)`;
the four former Gemma pilot stubs were retired in
Decision 0013). The harness reuses
the repository kernel APIs and the bounded metrics in
`tools/kernel_benchmark/_metrics.py`. Device arithmetic and the golden
environment are unchanged. These are synthetic kernel diagnostics, not complete
Gate 1/2, model, training or E2E evidence. GPU execution of the new harness must
be validated before using its numbers in a public table.

## One-page measurement manifest

Generate a template, replace its source pins and interpreter, freeze the numerical
thresholds for the selected ABI, then validate, probe the exact shape and run:

```bash
python -m tools.kernel_benchmark template --family rms_norm --output /tmp/rms.json   # qwen35, F_inference, hidden
# Edit /tmp/rms.json: absolute Python path, immutable revision, and
# files={absolute imported provider file: SHA256, additional runtime files: SHA256}.
python -m tools.kernel_benchmark validate --manifest /tmp/rms.json
CUDA_VISIBLE_DEVICES=0 python -m tools.kernel_benchmark probe --manifest /tmp/rms.json --output /tmp/rms-probe
CUDA_VISIBLE_DEVICES=0 python -m tools.kernel_benchmark run --manifest /tmp/rms.json --output /tmp/rms-run
```

Use `--model gemma4 --family attention` for Gemma global attention (`Q=16, KV=2, D=512`;
an upstream shape rejection is retained as an explicit failure without substituting another
attention backend). The candidate receives
pre-scaled BF16 Q, and both arms use scale 1, causal masking and expose output plus
LSE. RMSNorm uses BF16 inputs/weights, direct weight, FP32 normalization and an
output cast to BF16. Liger uses `offset=0, casting_mode="gemma", row_mode=None`;
its native dispatch and extra RSTD write remain intact. No zero-centered weight
convention is inferred from the model name.

| Field | Meaning |
| --- | --- |
| `case` | Model, family, phase, mode (`F_inference`, `F_training`, `B`, `F+B`), length, concurrency, width, `instance` and `rows_per_token` (Qwen3.5), priority |
| `arms` | Interpreter, exact provider, revision, expected file SHA256s for each arm |
| `comparison` | `same_runtime` or `cross_runtime`; both use fresh process pairs |
| `measurement` | Cache policy, process rounds, raw samples, exact-shape warmups, timeout, bootstrap and variability limits |
| `fidelity` | Predeclared full-population MAE and cosine limits; template values are pilot defaults, not admission thresholds. Optional `dw_mae` overrides the MAE limit of the summed weight gradient only |
| `workspace_limit_bytes` | Candidate workspace ceiling; native workspace is measured/unknown, not assumed equal |
| `max_output_bytes` | Round-0 full-output artifact limit. It never blocks timing: an over-budget cell is measured and reported as `partial_validation` |
| `artifact_dir` | Optional absolute local-disk directory for round-0 `.pt` artifacts (default: run directory). Keep large artifacts off the NAS |
| `measurement.invocations_per_sample` | `"auto"` (default) or an integer 1–4000: K timed invocations per sample |
| `measurement.target_sample_ms` | Timed work per sample used by `"auto"` (default 10 ms) |
| `seed` | Synthetic CPU-generated input seed; actual tensor hashes must also match across arms |

The machine-readable contract is
[`manifest.schema.json`](../../tools/kernel_benchmark/manifest.schema.json).
Per-process output is validated against
[`record.schema.json`](../../tools/kernel_benchmark/record.schema.json) before use.
The Python validator additionally checks provider/family compatibility and paired
runtime constraints. Paths in a manifest are local execution settings, not public
requirements. Templates intentionally contain unusable pins. Do not install or
upgrade the pinned environment to make a baseline import; use an explicitly
declared second interpreter when necessary.

## Measurement and interpretation

The default main measurement policy is `cold_l2`: a read-only FP32 reduction
sweep of twice the device L2 precedes **every** invocation. A read/write sweep
would leave L2 dirty; an int32 sweep was ~6x slower and dominated noise. CUDA
queries L2 size; a documented byte count in `measurement.l2_bytes` is required if
querying is unavailable.

Timing is a **graph difference**. Per sample, two CUDA Graphs are replayed, each
bracketed by one outer event pair: K x (reset, eviction, arithmetic) and an
eviction-only control K x (reset, eviction). The sample is
(full - control) / K and the replay order alternates per sample. Per-invocation
event nodes inside a Graph are not used: they cost ~3 us each and varied by
process, which made an A/A RMS1K control falsely resolve. The difference
contains the arithmetic kernels, their in-graph dependency gaps, and the
write-back of the dirty L2 lines the invocation leaves, which the next eviction
pays; that write-back is a real memory cost and is kept. With `"auto"`, a
one-process pilot per arm sets a common
K = ceil(target_sample_ms / slower-arm pilot), clamped to [1, 4000]; the resolved
K is written into the run's `manifest.json` and the pilot into
`report.json.calibration`.

Under `cold_l2`, each process allocates up to `measurement.input_copies` (default
16, bounded by `rotation_bytes`, default 4 GiB) byte-identical input copies and
the K invocations rotate across them; the last copies' outputs also stay alive
so output addresses rotate. Kernel time depends on physical placement (16 RMS32K
buffers differed by ~3.5% in one process).

`hot` has no sweep and uses one copy unless the manifest sets `input_copies`. MoE
decode asks for 16 (bounded by `rotation_bytes`), so expert weights are not re-hit.

Eviction is a controlled cache policy, not a claim to reproduce model layer
scheduling. Decode cells are `hot` by convention (vLLM kernel benchmarks), with
their own hot decode controls. Prefill and training cells are `cold_l2`. The two
policies are never pooled.

### Harness controls

`control: "aa"` runs the candidate provider in both arms; `control: "known_2x"`
makes the baseline invocation two complete cold calls (each with its own
eviction; its control graph evicts twice), so the expected ratio is 0.5. Both
must be `same_runtime`. Validation on one B200, 2026-11-06 (working artifacts,
not evidence): A/A RMS1K (16 pairs) 1.0037 [0.995, 1.013], A/A RMS32K 0.9994
[0.998, 1.001], A/A attention 8K 1.0004 [0.998, 1.003], known-2x RMS64K 0.4981
[0.4977, 0.4986]. Treat about 0.5% as the current resolution floor. Run both
controls again after any change to measurement code. Sub-10-us cells show
per-process bimodal modes (~6%) that pairing absorbs only with more pairs; use
`rounds >= 16` for them.

Each round runs A/B or B/A in newly started processes, with fresh exact-shape
warmup/autotune and graph capture. On-disk compiler caches may persist and their
configured locations are recorded. This applies also to `same_runtime`, avoiding
co-resident arm weights and isolating memory measurements. Cross-runtime results
include process/runtime variation; they are labelled separately. Default six
pairs × 31 samples can consume up to twelve process timeouts, plus two calibration processes with `"auto"`. A timeout covers
setup, compilation and measurement, not just device time. There is no automatic
full-grid launch or unbounded retest loop.

`report.json` contains paired process-median ratios (candidate/baseline), a 95%
paired Student-t interval on the log ratios of process pairs, and CV/drift
retest reasons. A percentile bootstrap under-covers with few pairs (A/A RMS32K,
6 pairs: bootstrap excluded 1 for identical kernels); it is kept only as
`bootstrap_confidence_95_diagnostic`. An interval
containing 1 means **unresolved**. Proximity to 1 never triggers retesting. Raw
samples, warmup time, selected adapter configuration, actual CUDA kernel names,
loaded source hashes, Graph changed-input checks, memory and failure stage are
preserved per process. Profiler capture happens after timing. Native FA4 kernel
names do not constitute a complete compiler/tactic or wheel/ABI attestation.

Full output artifacts are written only for round 0 and checked by hash, shape,
dtype and numerical metrics in a separate CPU process; on success the large `.pt`
files are deleted (hashes stay in the receipts), on failure they are retained.
Every round records an output digest. Later candidate rounds must reproduce the
round-0 candidate digest exactly; a changed baseline digest only sets
`baseline_output_digest_varies`. When round-0 outputs exceed `max_output_bytes`,
timing proceeds, no fidelity is run and `report.validation` is
`partial_validation`; such a ratio is not backed by a fidelity check.
Graph changed-input byte equality is a hard gate for the candidate only.
Baselines need not be invariant: their result is recorded
(`graph_exact`, `graph_exact_required=false`) without failing the cell. Signed-zero byte comparison for Graph replay comes from the existing
generic metric helper. P-D-F invariance, semantic mask negative controls, official
input distributions, native binary/build provenance and environment telemetry
are additional qualification work; `main_table_eligible` remains false. Missing
providers, budget exclusions, failed graph/shape checks, OOM and timeouts cannot
become a successful ratio. Failed raw artifacts are retained.

## Matrix planning and extension

```bash
python -m tools.kernel_benchmark matrix --family attention --model gemma4 --phase decode --output /tmp/global-grid.json
python -m tools.kernel_benchmark matrix --family sliding_attention --model gemma4 --phase decode --output /tmp/swa-grid.json
```

`matrix` takes `--model` (each family in `registry.ENTRIES` declares its own default model, and
all `35` registered `(family, model)` pairs are live runnable adapters after Wave 1A retired the
four dead Gemma pilot stubs in Decision 0013),
`--mode`, and `--phase prefill|decode|all`. Defaults preserve the confirmed ten prefill lengths, B=1, and decode concurrency
1–128. `--lengths` and `--concurrencies` allow a later plan revision (including
4K) without changing code. SWA decode uses plan v3 buckets: confirmed KV lengths below the window, the
window, 2K (or 2 x window when the window is >= 2K), 8K and 128K. Priority
follows the family: attention, sliding_attention, GDN, MoE and linear cells are P0; leaf
families such as RMSNorm are P1; GDN has
no KV-length sweep. Resource estimates are explicit lower bounds, with workspace
and graph pools unknown. SWA physical KV storage is not assumed to be a ring.

All registered `(family, model)` pairs across Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, and GLM-5.3 have live
adapters wired in [`tools/kernel_benchmark/registry.py`](../../tools/kernel_benchmark/registry.py). Extend
the provider registry and schema when adding a qualified ABI; never alias a
same-provider wrapper comparison as an OSS baseline. Call-count weighting needs
an explicit sourced invocation inventory; no model-level estimate is inferred
by these synthetic kernel diagnostics.

CPU regression tests: `python -m pytest -q -p no:cacheprovider tests/kernels/test_kernel_benchmark.py tests/kernels/test_kernel_benchmark_leaves.py`
(the second file covers the leaf families and HEADS instances).

### Which axis a run uses: tiers and the model

Three axes decide how many cells a family has, and they are owned in two different places.

- **Lengths and concurrencies are protocol.** `contract.PREFILL_LENGTHS` (fifteen buckets 1K..512K, including 4K, 320K, 384K, 448K, 512K) and
  `contract.CONCURRENCIES` (the 16 vLLM CUDA-graph capture sizes 1..512). A family may restrict them
  structurally and declares that itself: `contract.MOE_PREFILL_LENGTHS` stops at 98304 because the
  single-call benchmark cap is 131071 tokens, and the eight excluded lengths (`131K..512K`) stay in the plan as `not_applicable`.
- **The KV axis belongs to the model.** `registry.AXES_INHERITED` is what a model gets when it declares
  nothing; `registry.AXES[<model>]` holds only that model's deviations, and `registry.axes(<model>)` resolves
  the two. All five registered models (`gemma4`, `qwen35`, `qwen38`, `qwen4_35b`, `glm5`) inherit the whole axis today. A deviation is a claim about a model, so it
  carries its source (a checkpoint config field, a structural cap) beside it; `contract.KV_LENGTHS` is the
  inherited tuple, not "the" KV axis, and an unregistered model is an error rather than an inherited default.
- **`--tier` picks how much of those axes to run.** `full` is the whole axis (strict per-cell isolated subprocesses,
  multi-round 95% CI, peak memory gate) and the only tier a result may be cited at. `fast` is the lightweight
  single-process-per-family L0 development sweep (`fast-probe`): each length/KV axis's minimum, maximum, geometric middle,
  plus the canonical interior milestones (`4K, 8K, 16K, 32K, 64K, 131K, 262K, 320K, 384K`) present in that axis, paired
  with the full 16-point decode concurrency ladder (`1..512`, since decode kernel cells run in microseconds) — pinned in `contract`
  as `FAST_PREFILL_LENGTHS`, `FAST_CONCURRENCIES`, `FAST_KV_LENGTHS` and `FAST_MOE_PREFILL_LENGTHS`, with the length/KV tuples asserted
  against `contract.fast_subset` of their full axes so a changed axis cannot leave a stale representative set behind.

| Axis | `full` | `fast` |
| --- | --- | --- |
| prefill lengths | 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 163840, 196608, 262144, 327680, 393216, 458752, 524288 | **1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 327680, 393216, 524288** |
| concurrencies | 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512 | **1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512** |
| decode KV lengths (inherited) | 512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144 | **512, 4096, 8192, 16384, 32768, 65536, 131072, 262144** |
| MoE prefill lengths | 1024, 2048, 4096, 8192, 16384, 32768, 65536, 98304 | **1024, 4096, 8192, 16384, 32768, 65536, 98304** |

Across all 35 generatable `(family, model)` pairs (`registry.GENERATES`, matching
`registry.ENTRIES`), the fast tier is a strict subset of `full` (per-family totals are printed by `campaign --dry-run`). Two properties make the fast tier safe rather than merely shorter, and both are asserted:

- every fast `cell_id` is one the full matrix also requires, so a fast run is partial progress on the full
  matrix and `coverage` counts it as such — it can never produce a cell no claim would ever cover;
- fast keeps each axis's minimum, which is the representative point a whole-axis `not_applicable` declaration
  names, so those 162 declarations are identical at both tiers. A per-point declaration (a resource ceiling,
  the MoE cap) exists only where it is visited, so the fast tier carries fewer of them. That is not a gap:
  `coverage` derives what a family owes from the full axis, never from a run, and never takes a tier.

`--tier` is accepted by `matrix`, `manifests`, and `campaign`; a campaign family may also set `tier = "fast"` in its TOML entry.
An axis the caller pins explicitly (`--lengths`, `--kv-lengths`, or `lengths = [...]` in the config) wins over
the tier on that axis, so one axis can be fixed while the rest stay representative.

## Per-family instance tables and adapters

Authoritative per-model instance dimensions, strides, provider sets, `not_applicable`
declarations, and fidelity contracts live directly in code rather than duplicated prose:

- Protocol axes, mode contracts, provider sets, and fidelity/output declarations:
  [`tools/kernel_benchmark/contract.py`](../../tools/kernel_benchmark/contract.py)
- Sourced per-model `(family, model)` shape tables, call-site citations, and adapter hooks:
  [`tools/kernel_benchmark/registry.py`](../../tools/kernel_benchmark/registry.py)
- Campaign execution CLI and per-model results:
  [`kernel-benchmark-campaign.md`](kernel-benchmark-campaign.md) and [`docs/benchmarks/README.md`](../benchmarks/README.md)
