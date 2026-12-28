# Test tiers and representative axes

Two different things in this repository are tiered, they answer different questions, and neither
substitutes for the other:

- the **pytest suite** asks whether the contracts in this tree still hold. It is CPU-only by default
  and says nothing about a GPU;
- the **kernel benchmark** asks what a candidate kernel costs against a baseline on a real device. It
  never runs under pytest.

What a gate requires, and which boundary a result may be cited at, is not a tier question: see
[`ARCHITECTURE.md`](../ARCHITECTURE.md) and [`docs/README.md`](README.md).

## The pytest suite

`pytest --contract` is the whole development loop. `pyproject.toml` supplies the selection and `-ra`:
the default run is everything except the `full` and `e2e` markers, **deselected** rather than
skipped, so the report says "not run" instead of showing a skip in the same green as a pass.
`pytest-xdist` (`test` extra in [`pyproject.toml`](../pyproject.toml)) is supported out of the box:
[`tests/conftest.py`](../tests/conftest.py) aggregates worker test and collection skips back to the
controller (`pytest_testnodedown`), so `--contract` and `--update-expected-skips` work safely under
`-n 8 --dist loadfile` (recommended on multi-core NAS checkouts to avoid `25`-way cold import
contention) or `-n auto --dist loadfile`.

`--contract` fails the run on a skip whose `(module, reason)` pair is not in
[`tests/expected_skips.txt`](../tests/expected_skips.txt), because a skipped gate is not a passed
gate. Record a new pair only when the skip is intended — otherwise mark the test for the resource it
needs. `--update-expected-skips` regenerates the baseline. A recorded pair that does not fire is not
a failure, so the same check works on a host where the optional GPU stack is installed.

Run the CPU-only contract loop with `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1
pytest -p no:cacheprovider --contract -n 8 --dist loadfile` (using the shared AST cache in
`tests/_shared/repo_ast_cache.py`, batched Gloo/table suites, and `@full` shape tiering).
Use `pytest --collect-only -q` to inspect live collected/deselected counts for the current
checkout (current snapshot: `233` test modules across `contracts/` [`37`], `kernels/` [`66`],
`trainer/` [`62`], `verl/` [`31`], and `vllm/` [`37`]).
The negative control — the baseline moved aside — exits 1 and names the
unrecorded pairs.

> **Tip:** Prefer `pytest -p no:cacheprovider --contract -n 8 --dist loadfile` on NAS-backed
> checkouts (or run from a local-NVMe worktree) to share session `tests/_shared/repo_ast_cache.py`
> parses per worker file group without triggering 25-way concurrent `torch`/`vllm` cold-import
> contention across NAS.

| Marker | Means | Applied |
| --- | --- | --- |
| `gpu` | needs a CUDA device | yes (SM100/sequence-packing/decode/lifecycle suites) |
| `sm100` | needs an SM100 device; elsewhere the candidate does not exist, which is not a skip | yes |
| `stack` | needs an optional GPU-stack package | yes |
| `gate1` | invariance: byte equality across the required prefill/decode/forward arms | yes |
| `gate2` | fidelity against the untouched default's native execution strategy | yes |
| `tools` | exercises a script under `tools/` rather than this package | yes (harness symmetry & contract suites) |
| `full` | the whole parameter matrix or closure gate; required before a claim, not on every change (e.g., `pytest -m "kernel and full"`) | yes (inspect live counts via `pytest -m "kernel and full" --collect-only -q`, plus lifecycle/VeOmni closure suites) |
| `e2e` | end-to-end; never selected by default | registered, reserved for multi-GPU RL runs |

### Orthogonal boundary markers

Every test module in `tests/` lives inside one of five boundary subdirectories
(`tests/kernels/`, `tests/trainer/`, `tests/vllm/`, `tests/verl/`, `tests/contracts/`)
and is deterministically classified in `tests/conftest.py`
(`pytest_collection_modifyitems`, preserving explicit markers, multi-boundary overlaps,
and all resource/tier markers above) into one or more of five orthogonal boundary markers.
Coverage of 100% of test files (0 flat `tests/test_*.py` leftovers) and 0-orphan
reachability of all production kernel modules under `src/invariant_kernel/kernels/` are locked in
`tests/contracts/test_kernel_registry_contracts.py`. Shared test utilities live under
`tests/_shared/` (`numerics.py`, `loaders.py`, `cuda.py`, `refs.py`, `repo_ast_cache.py`), `tests/_kbench_helpers.py`,
and `tests/_abi/` (`ast_walkers.py`, `checks.py`, `context.py`, `pin_parity.py`, `ray_arms.py`,
`signature_checks.py`, `tiny_models.py`). Use `pytest --collect-only -q` to inspect live module and
item counts across the five boundary subdirectories (`contracts/`, `kernels/`, `trainer/`, `verl/`,
`vllm/`).

| Boundary marker | Scope |
| --- | --- |
| `kernel` | pure device arithmetic (`0-ULP`, `gate2`, `+1` eligibility, `int64`, single-kernel CUDA Graph; combine with `gpu`/`full`, e.g., `pytest -m "kernel and full"`) |
| `trainer` | HF / VeOmni / FSDP2 forward, backward, `old_log_prob`, offload/reload, sequence packing |
| `vllm` | vLLM rollout frontends, paged KV/Mamba cache, V2 runner, dynamic batching, sampler |
| `verl` | `configs/rl/`, arm isolation, `entry/rl/`, rewards, Ray `cloudpickle`, tiny E2E lifecycle |
| `contract` | pure CPU static/AST/reflection/docs/license/registry contract gates |

### Change Type → Light-to-Heavy Verification Ladder

Run the cheapest authoritative rung first and escalate only after the lighter rungs are green.
To automatically derive the exact reverse-reachable Layer 1–4 GPU regression commands for any git
diff, run `python tools/impact_test_selector.py --base <base> [--head HEAD] [--json] [--print-commands]`
(or `--all-models` for the full 7-model pre-release plan). For a full 7-model release cut, use
`python tools/run_release_qualification.py --models-root ./models --dry-run --json --markdown`
(or `--execute` / `--scorecard-dir <dir>`) to plan, run, and aggregate the 4-wave SM100 release
qualification matrix (`Wave 1`: Layer 1 GPU pytest + `7/7` tiny lifecycle + 7-model
`--tier fast`/`--canary-plus1` [never `--tier full`]; `Wave 2`: standalone vLLM `0-ULP`
`--arm both --check-zero-ulp`; `Wave 3`: 8-GPU models SFT `20` steps + RL `20` steps; `Wave 4`:
32-GPU giant models SFT `20` steps + RL `10` steps) with explicit `MISSING_CHECKPOINT` reporting,
hard exit gates (`0-ULP`, `degradations=[]`, `allocator_oom_retries == 0`, dual-side steady
`jitter_ratio <= 1.25x` [`JITTER_FAIL`], SFT `6N MFU >= 18.0%` `@2,250 TFLOPS` with explicit
allowlist floors for `qwen38 >= 10.0%` and `qwen4_35b >= 14.5%`), headroom/startup alerts
(`HBM_HEADROOM_WARN` when `peak_mem_reserved_gib > 172.0 GiB`; `ENGINE_INIT_WARN` when Wave 2
vLLM `engine_init_s > 600s` or regresses `> +25%` vs `Prev Best`),
and automatic Prev Best comparison against per-model append-only history ledgers
(`--history-dir`, defaulting to `docs/benchmarks/history/<model>.jsonl`, with optional
`--compare-mode`, `--compare-date`, `--compare-version`, `--compare-commit`, and
`--append-history --record-comment "..."`, rendering
`Prev Best (date@sha) -> Current (Delta / Verdict)` with `IMPROVED` / `FLAT` / `REGRESSION` /
`WORKLOAD_MISMATCH` across all 4 stages (`kernel`, `inference`, `sft`, `rl`) in JSON + Markdown
and failing on unacknowledged regressions: kernel `canary_plus1_max_ratio > 1.25` or family geomean
`> 5%` slower, SFT MFU drop `> 1.0 pp` or `> 5%` relative, vLLM `tok/s` drop `> 5%`, RL
`med_step_s` slowdown `> 10%`, or Peak HBM jump `> 8%`):

| Change type | Light (CPU, ~5–35s) | Medium (1-GPU, ~1–5 min) | Heavy (Full matrix / Release) |
| --- | --- | --- | --- |
| **Kernel change** | `pytest -p no:cacheprovider --contract -m "contract or (kernel and not gpu)"`; `tools.kernel_benchmark campaign --config <toml> --tier fast --dry-run` & `--canary-plus1 --dry-run` | `pytest -m "kernel and gpu and not full"` (`0-ULP`, `+1` eligibility, changed-input CUDA Graph); `pytest -m full tests/contracts/test_kernel_realism_contracts.py` (heterogeneous/skewed cliff gate); `tools.kernel_benchmark campaign --tier fast` & `--canary-plus1` | `pytest -m "kernel and full"` (whole-matrix & 512K `int64` closure); `tools.kernel_benchmark campaign --tier full` (95% CI + peak memory certification); 8-GPU `tools/bench_veomni_train_standalone.py --profile-breakdown` |
| **vLLM upgrade** | `pytest -p no:cacheprovider --contract -m "contract or (vllm and not gpu)"` (upstream ABI reflection, plugin/V2 runner/stateless-plan guards) | `pytest -m "vllm and gpu and not full"` (`tests/contracts/test_dynamic_batching_contracts.py`, V2 sampler); `python tools/bench_vllm_standalone.py --arm invariant --check-zero-ulp` (`B=1` vs `B=N` parity + steady/ragged timing vs `--arm native`) | `pytest -m "vllm and full"` (`tests/verl/test_e2e_tiny_model_lifecycle.py` real `load_weights`, PIL multimodal `0-ULP`, `sleep(2)`/`wake_up`); 8-GPU RL smoke |
| **VeOmni / Transformers / VeRL upgrade** | `pytest -p no:cacheprovider --contract -m "contract or trainer or verl"` (4-way pin parity, AST/reflection ABI audit, Ray `cloudpickle`, `entry.rl.main validate --diff-against`, `bench_veomni_train_standalone.py --dry-run`) | `pytest -m "(trainer or verl) and gpu and not full"` (sequence packing, FSDP2 precision, backward/`old_log_prob` parity) | `pytest -m "(trainer or verl) and full"` (`tests/verl/test_e2e_tiny_model_lifecycle.py`, `tests/trainer/test_veomni_offload_and_sync.py`, `tests/trainer/test_veomni_fair_warm.py`); 8-GPU `torchrun --standalone --nproc_per_node=8 tools/bench_veomni_train_standalone.py --profile-breakdown` (`invariant_veomni` vs `native_veomni` MFU + FSDP/EP knee + anomaly check); matched multi-arm RL run |
| **New model onboarding** | CPU Roofline pre-flight (`tools/proofline/fsdp_offload_roofline.py --plan` / `--plan-inference`); register in `tests/_abi/tiny_models.py` (`REGISTERED_SPECS`) & `tests/contracts/test_dynamic_batching_contracts.py` (`DYNAMIC_BATCHING_MODEL_SPECS`); full `pytest -p no:cacheprovider --contract` + campaign `--dry-run` + `entry.rl.main validate` | `pytest -m "gpu and not full"`; `python tools/bench_vllm_standalone.py --arm invariant --check-zero-ulp`; `tools.kernel_benchmark campaign --tier fast` & `--canary-plus1` | `pytest -m full` (`kernel and full` + `tests/contracts/test_kernel_realism_contracts.py` + `tests/verl/test_e2e_tiny_model_lifecycle.py`); `tools.kernel_benchmark campaign --tier full`; **Stage 3A** 8-GPU shallow tiny SFT (`~30%` 6N MFU target + Roofline calibration) -> **Stage 3B** full-model multi-node SFT (**hard gate `>= 18.0%` 6N MFU `@2250`** [allowlist: `qwen38 >= 10.0%`, `qwen4_35b >= 14.5%`] + bottleneck audit) -> **Stage 4** 8-GPU smoke & multi-node full-model RL |

### Five-Stage Performance & Realism Pipeline (`Kernel -> Inference -> SFT-3A -> SFT-3B -> RL`)

To prevent real-workload regressions or under-optimized SFT runs from entering expensive multi-node RL, every model and operator optimization follows five decoupled, Roofline-screened stages (artifact-verified numbers live under [Benchmarks overview](benchmarks/README.md)):

1. **Stage 1 — Kernel Layer (`tools/kernel_benchmark/` + `tests/contracts/test_kernel_realism_contracts.py`)**: Verify `0-ULP` Gate 1, Gate 2 fidelity, `+1` eligibility, SM100 Roofline stop thresholds ([Roofline guide](runbooks/sm100-roofline-stopping-criteria.md)), and realistic non-homogeneous inputs (heterogeneous per-query QSA routes, Zipf/empty-expert MoE routing, packed varlen/ragged sequences) before touching any engine.
2. **Stage 2 — Standalone vLLM Inference (`tools/bench_vllm_standalone.py`)**: Run CPU Roofline `TP` pre-flight (`fsdp_offload_roofline.py --plan-inference`), then fixed-length (`ignore_eos=True`) `bench_vllm_standalone.py --arm both --suite quick|long32k|concurrency --check-zero-ulp` (`--suite concurrency` sweeps `B = 1, 2, 16, 32, 64, 96, 128, 256, 512` at `P=512, G=128` inside one booted `LLM` instance with `max_num_seqs >= 512` and CUDA graph capture through `512`) for prefill/decode throughput, `engine_init_s`, `steady_jitter_ratio <= 1.25x`, `B=1 == B=N` parity, and a fine-grained bottleneck audit.
3. **Stage 3A — Single-Node Reduced-Layer SFT (`8×B200`, `L=4..8` full width/E)**: Run CPU Roofline pre-flight + `tools/bench_veomni_train_standalone.py --profile-breakdown` without CPU offload to isolate kernel and intra-node `FSDP × EP` efficiency, optimize **`6N` MFU toward `~30%` (`@2,250 TFLOPS`)** with `0` profiler anomalies, and calibrate the full-model Roofline parameters (`--calibrate-from-sft-json`). *(Models fitting full-depth on 8 GPUs merge 3A/3B.)*
4. **Stage 3B — Full-Model Multi-Node SFT (`32+` GPUs, Hard Gate Before RL)**: Run 2-tier CPU Roofline screening (`fsdp_offload_roofline.py --plan`: hard-filter only blatant `> 1.15×` HBM/Host-RAM OOM; rank by FSDP/PCIe hiding knees & EP regime, never hard-prune by predicted MFU), then measure full-depth `bench_veomni_train_standalone.py` (with `--fsdp-cpu-offload` where required). **Hard exit gate: steady-state `6N MFU >= 18.0%` (`@2,250 TFLOPS`; explicit allowlist floors: `qwen38 >= 10.0%`, `qwen4_35b >= 14.5%`)** + mandatory fine-grained bottleneck audit (`fwd/bwd/grad_acc/clip/opt/host` + GPU kernel breakdown + `#1` next target).
5. **Stage 4 — End-to-End Multi-Arm RL (`entry.rl.main` / `tools/run_3arm_rl_suite.sh`)**: Launch pure-VeOmni RL (`native_veomni` vs `invariant_veomni` / `invariant_veomni_fp8` vs `native_veomni_tis`) only after Stages 1–3B pass, verifying full-trajectory `training/rollout_probs_diff_max == 0.0`, weight publication, reward health, and step-level bottleneck breakdown.

### Process Hardening Rules & OSS Pre-Push Checklist

Every release cut and qualifying PR follows four standing hardening rules (mirrored in
[`.agents/skills/review-invariant-repo/SKILL.md`](../.agents/skills/review-invariant-repo/SKILL.md)):

1. **High-concurrency decode & rollout coverage (`1..512`):** `kbench --tier fast` runs all 16
   decode concurrencies `(1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512)`
   (supporting incremental `--phase decode` resumes on existing `--runs-dir`); standalone vLLM
   inference adds `--suite concurrency` (`B = 1, 2, 16, 32, 64, 96, 128, 256, 512` at
   `P=512, G=128` in one booted `LLM` instance with `max_num_seqs >= 512` and CUDA graphs up to
   `512`).
2. **Dual-side steady jitter redline, HBM headroom & `engine_init_s` alerts:** Both training (SFT
   canonical `2` warmup + `18` timed iterations = `20` total steps, measuring steady timed window
   `s2..s19`, and RL steady steps `s2..N`, `step_ms_max / step_ms_median`) and inference (vLLM
   steady bench iterations after warmup, `max(iters) / median(iters)`) must pass
   `jitter_ratio <= 1.25x` (hard `JITTER_FAIL`), alongside `allocator_oom_retries == 0`.
   `peak_mem_reserved_gib > 172.0 GiB` emits `HBM_HEADROOM_WARN` (while `oom_retries > 0` remains
   hard `FAIL`), and vLLM `engine_init_s > 600s` (or `> +25%` regression vs `Prev Best`) emits
   `ENGINE_INIT_WARN`.
3. **Checkpoint & vision change rule:** Any change touching checkpoint save/load, DCP sharding,
   FSDP2 state lifecycle, or vision/multimodal encoders/frontends must verify 2-step DCP
   save/resume bitwise continuity and multimodal `0-ULP` rollout-vs-training parity before merge.
4. **4-item OSS pre-push checklist:** Before pushing public/release branches, confirm:
   (i) public noreply committer email in git history, (ii) 0-leak scan across tracked files, docs,
   configs, and history ledgers, (iii) dual-venv `pytest -p no:cacheprovider --contract` passing in
   both the exact GitHub Actions `--extra test` CPU venv and the full-stack golden venv, and
   (iv) clean wheel build (`uv lock --check --offline`) + `apply_license_headers.py --check` +
   `python tools/run_release_qualification.py --check-docs`.

The contract tier is the *complement* of `full or e2e`, backed by
`tests/expected_skips.txt` for CPU-only skips on partially GPU-dependent files.

End-to-end tests are never selected by default and are not run unless a task says so.

## The kernel benchmark

`--tier full` is the whole axis and the only tier a result may be cited at. `--tier fast` is the
lightweight single-process-per-family L0 development sweep: each axis's minimum, maximum, geometric
middle, plus the canonical interior milestones (`4K, 8K, 16K, 32K, 64K, 131K, 262K, 320K, 384K`) present in that axis.

| Axis | Owned by | `full` | `fast` |
| --- | --- | --- | --- |
| prefill lengths | `contract.PREFILL_LENGTHS` | 1024, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 163840, 196608, 262144, 327680, 393216, 458752, 524288 | **1024, 4096, 8192, 16384, 32768, 65536, 131072, 262144, 327680, 393216, 524288** |
| concurrencies | `contract.CONCURRENCIES` | 1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512 | **1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320, 384, 512** |
| decode KV lengths | `registry.AXES` per model | 512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144 | **512, 4096, 8192, 16384, 32768, 65536, 131072, 262144** |
| MoE prefill lengths | `contract.MOE_PREFILL_LENGTHS` | 1024, 2048, 4096, 8192, 16384, 32768, 65536, 98304 | **1024, 4096, 8192, 16384, 32768, 65536, 98304** |

Each fast tuple is pinned in `contract` (`FAST_PREFILL_LENGTHS`, `FAST_CONCURRENCIES`,
`FAST_KV_LENGTHS`, `FAST_MOE_PREFILL_LENGTHS`). Prefill, KV, and MoE prefill tuples are asserted
against `contract.fast_subset` of their full axes, while `FAST_CONCURRENCIES` covers the full
16-point decode concurrency ladder (`1..512`) because decode kernel cells execute in microseconds.

**Lengths and concurrencies are protocol** — the plan's prefill buckets and the vLLM CUDA-graph
capture sizes. A family may restrict them structurally and says so itself: MoE stops at 98304 because
the single-call activation/workspace exceeds the benchmark cap above 131071 tokens, and the eight
excluded lengths (`131K..512K`) stay in the plan as `not_applicable` declarations.

**The KV axis is a property of the model.** `registry.AXES_INHERITED` is what a model gets when it
declares nothing; `registry.AXES[<model>]` holds only that model's deviations; `registry.axes(<model>)`
resolves the two. All seven registered models (Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3, Inkling-2-Small, and DeepSeek-V4.1-Flash) inherit the whole axis today, and a later model
inherits it by adding one empty entry. A deviation is a claim about a model, so it carries its source
beside it — a checkpoint config field, a structural cap — and an unregistered model is an error, not
an inherited default, so adding a model cannot silently change another model's matrix.

Across all **35** generatable `(family, model)` pairs (`registry.GENERATES`, matching
`registry.ENTRIES`), the fast tier is a strict
subset of `full` (per-family counts are derived dynamically by `tools.kernel_benchmark campaign --dry-run`). Two properties make
it safe rather than merely shorter, both asserted in `tests/kernels/test_kernel_benchmark.py`:

- every fast `cell_id` is one the full matrix also requires, so a fast run is partial progress on the
  full matrix and can never produce a cell no claim would ever cover;
- fast keeps each axis's minimum, which is the point a whole-axis `not_applicable` declaration names,
  so whole-axis `not_applicable` declarations read identically at both tiers (inspect live counts via `tools.kernel_benchmark campaign --dry-run`).

`coverage` derives what a family owes from the full axis, never from a run, and never takes a tier: a
family is complete only when every full-matrix cell has a valid ratio. So a green fast tier is a
development signal, never coverage.

Mechanics, per-family cell counts and the campaign config key `tier`:
[harness runbook](runbooks/kernel-benchmark-harness.md#which-axis-a-run-uses-tiers-and-the-model).

## Device

The qualification device is the NVIDIA B200 (SM100) recorded in
[environment](environment.md#1-host-requirements). H100 is SM90, where the SM100 CuTe candidates do
not exist at all — that is a different candidate set, not a skipped gate, which is why the `sm100`
marker says so in its own definition rather than being treated as missing hardware.

## Open

- Gemma 4 `tier = "full"` (`1,470/1,470` runnable cells) and `--tier fast` + `--canary-plus1`
  sweeps across all seven supported models (`qwen35`, `qwen38`, `qwen4_35b`, `glm5`, `gemma4`,
  `inkling2`, `deepseek_v41`) have run on B200 GPUs (see [campaign record](runbooks/kernel-benchmark-campaign.md));
  refreshed `tier = "full"` release certification on the unified `vLLM 0.35.0 / VeRL 0.10.0` lock
  remains open, and `tier = "fast"` still carries no hard wall-clock SLA.
- `gate1` and `gate2` are applied on newer SM100 test suites (inspect live counts via
  `pytest -m gate1 --collect-only -q` and `pytest -m gate2 --collect-only -q`; current snapshot:
  `105` `gate1` and `29` `gate2` marker sites),
  while older GPU test files still rely on `skipif` guards rather than explicit gate
  markers.
