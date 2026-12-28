---
name: review-invariant-repo
description: Perform a structured three-layer code review on invariant-kernel changes across kernels, engine integrations, RL configs, tests, and docs. Use for PR review, pre-merge/post-merge independent audits, multi-wave diff verification, and identifying 0-ULP/CUDA-Graph/PDL hazards, GPU/autograd defensive-safety bugs, cross-stack/constexpr duplication, asymmetric input shims, non-independent test oracles, unverified E2E ROI claims, dead code, or documentation drift.
---

<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Review Invariant Repo

A crisp, repeatable three-layer methodology for reviewing changes in `invariant-kernel`.

**Single sources of truth (read, do not duplicate):**
- Coding, dispatch, reuse, 64-bit addressing, causal-only/`+1`, and zero-hardcode ABI rules live in
  [`.agents/rules/coding-standards.md`](../../rules/coding-standards.md).
- Workflow, claim boundaries, and documentation-currency rules live in [`AGENTS.md`](../../../AGENTS.md).
- Retained optimizations and settled negative results live in [`docs/optimizations/README.md`](../../../docs/optimizations/README.md).

Never spend manual review effort re-checking invariants that automated CPU gates already enforce.

---

## Inter-Stage Lightweight Hygiene & Reuse Review (Between Stages)

During multi-round optimization loops (`Kernel <-> Inference <-> SFT-3A <-> SFT-3B <-> RL`
per [`docs/runbooks/new-model-onboarding.md`](../../../docs/runbooks/new-model-onboarding.md)), run this
**3–5 minute CPU-only gate** before every stage transition (ideally in an independent read-only
CPU review pass before starting the next stage):

1. **Dead & redundant code sweep:** identify and delete superseded experimental kernel variants,
   unused helpers, stale debug prints, and one-off probe scripts introduced in the current round
   (recording negative results and pre-deletion SHAs in `docs/optimizations/`).
2. **Cross-model, `tl.constexpr` & call-site reuse check:** inspect the stage diff (`git diff <prev-checkpoint>..HEAD`)
   for logic duplicated from `kernels/common/`, sibling models across all registered models,
   or same-family kernels differing only by 1–2 `tl.constexpr` flags (`HAS_W`, `HAS_BIAS`, `NEED_DW`),
   and confirm core-op updates swept all sibling call sites; factor genuine `0-ULP` differences into
   shared parameterized cores before moving on.
3. **Fast contract gate & clean checkpoint:** verify `python tools/apply_license_headers.py --check`
   and `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider --contract -n 8 --dist loadfile -q`,
   and commit a clean checkpoint before advancing to the next stage.

---

## Phase 1 — Automated Machine Gate Pass (Run First, ~30–90s CPU)

Run all CPU-only automated gates first with `CUDA_VISIBLE_DEVICES=""` and `PYTHONDONTWRITEBYTECODE=1`
(use `-p no:cacheprovider` when running inside a shared/read-only worktree):

1. **Contract test suite** (AST reuse/acyclicity, Decision-0011 env-knob guardrails, doc links/paths,
   upstream ABI reflection, license headers, dynamic-batching & RL config contracts, expected skips):
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
     pytest -p no:cacheprovider --contract --durations=20 -q
   ```
2. **License header check**:
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python tools/apply_license_headers.py --check
   ```
3. **RL config composition & single-variable arm isolation** (for any touched `configs/rl/` or `entry/rl/`):
   ```bash
   PYTHONDONTWRITEBYTECODE=1 python -m entry.rl.main validate \
     --recipe configs/rl/recipes/qwen35_geo3k.yaml \
     --arm invariant_veomni --diff-against native_veomni
   PYTHONDONTWRITEBYTECODE=1 python -m entry.rl.main validate \
     --recipe configs/rl/recipes/qwen35_geo3k.yaml \
     --arm native_veomni_tis --diff-against native_veomni
   ```
   (Run for each affected recipe/arm pair.)
4. **Kernel benchmark campaign dry-runs** (for any touched `kernels/`, `tools/kernel_benchmark/`, or
   multi-wave merges, covering all registered campaign configs):
   ```bash
   for cfg in tools/kernel_benchmark/campaigns/*.toml; do
     PYTHONDONTWRITEBYTECODE=1 python -m tools.kernel_benchmark campaign \
       --config "${cfg}" --tier fast --dry-run
     PYTHONDONTWRITEBYTECODE=1 python -m tools.kernel_benchmark campaign \
       --config "${cfg}" --canary-plus1 --dry-run
   done
   ```

Record exact exit codes, pass/skip/fail counts, and slowest durations. Any Phase 1 failure is an
immediate finding; do not re-audit rules that Phase 1 already passed unless inspecting whether a new
file or code path escaped coverage.

### Boundary Markers & Change Type → Light-to-Heavy Verification Ladder

Every test file under `tests/` is auto-classified into orthogonal boundary markers (`kernel`, `trainer`, `vllm`, `verl`, `contract`, plus resource/tier markers `gpu`, `sm100`, `full`, `e2e`). Match verification depth (Light / Medium / Heavy) to the change boundary per [`docs/testing.md`](../../../docs/testing.md#orthogonal-boundary-markers) (enforced by `tests/contracts/test_kernel_registry_contracts.py`).

### Pre-Release GPU Regression Gate (Mandatory Before Cutting a Release)

Whenever changes touch `src/invariant_kernel/kernels/` or `src/invariant_kernel/integrations/`
(or `configs/rl/`), **before cutting a release**, run the diff-driven impact selector:

```bash
PYTHONDONTWRITEBYTECODE=1 python tools/impact_test_selector.py --base <release-base> --head HEAD
```

When `status == GPU_REGRESSION_REQUIRED`, execute its selected Layer 1–4 GPU regression commands on
real SM100 hardware before release. Never treat a CPU-only `CUDA_VISIBLE_DEVICES=""` run with
expected GPU skips as GPU-verified for release.

For full-model release cuts (e.g., `v0.2.0` across all 7 registered models), generate and execute
the structured **4-wave pre-release full-model qualification workflow** via
`tools/impact_test_selector.py --all-models` and `tools/run_release_qualification.py`:

```bash
PYTHONDONTWRITEBYTECODE=1 python tools/run_release_qualification.py \
    --models-root ./models --dry-run --json --markdown
```

- **Wave 1 — Fast GPU Pytest, 7/7 Lifecycle & Fast Kernel Benchmarks:** Layer 1 GPU pytest +
  `7/7` `tests/verl/test_e2e_tiny_model_lifecycle.py` + all 7 model `tools.kernel_benchmark`
  campaigns at `--tier fast` + `--canary-plus1` (**no `--tier full`**).
- **Wave 2 — Standalone vLLM `0-ULP`:** `tools/bench_vllm_standalone.py --arm both --check-zero-ulp`
  across all 7 models.
- **Wave 3 — 8-GPU Models SFT + RL (fanned out across 8-GPU nodes):** `gemma4`, `qwen35`, `qwen38`,
  `qwen4_35b` — standalone VeOmni SFT (`20` steps on real DAPO-Math-17k) + VeRL RL (`20` steps).
- **Wave 4 — 32-GPU Giant Models SFT + RL:** `glm5`, `inkling2`, `deepseek_v41` — 4×8-GPU VeOmni
  SFT (`20` steps with `--fsdp-cpu-offload`) + 4×8-GPU VeRL RL (`10` steps).
- **Hard Exit Gates, Prev Best History Diff & Scorecard:** Absent checkpoints must fail loudly as
  `MISSING_CHECKPOINT` (never silently skipped). Every completed wave/model must pass **`0-ULP`**,
  **`degradations=[]`**, **`allocator_oom_retries == 0`**, the **dual-side steady-state jitter
  redline (`max/median <= 1.25x`, hard `JITTER_FAIL`)**, and the **SFT `6N MFU >= 18.0%`
  (`@2250`)** hard gate (with explicit allowlist floors for `qwen38 >= 10.0%` and
  `qwen4_35b >= 14.5%` per [`docs/runbooks/new-model-onboarding.md`](../../../docs/runbooks/new-model-onboarding.md)).
  `tools/run_release_qualification.py` also emits non-blocking headroom/startup alerts:
  **`HBM_HEADROOM_WARN`** whenever `peak_mem_reserved_gib > 172.0 GiB` (even with `oom_retries == 0`)
  and **`ENGINE_INIT_WARN`** whenever Wave 2 vLLM `engine_init_s > 600s` or regresses `> +25%` vs
  `Prev Best`.
  `tools/run_release_qualification.py` automatically reads the per-model append-only history ledgers
  under `docs/benchmarks/history/<model>.jsonl` (`stage` in `{"kernel", "inference", "sft", "rl"}`;
  `--history-dir`, plus optional `--compare-mode`, `--compare-date`, `--compare-version`,
  `--compare-commit`), compares Wave 1 kernels (family geomeans + `canary_plus1_max_ratio`), Wave 2
  vLLM (`steady_gen_tok_s`, `ragged_gen_tok_s`, `engine_init_s`), Wave 3/4 SFT (`mfu_6n_2250`,
  `step_ms`, `peak_hbm_gib`), and Wave 3/4 RL (`med_step_s`, `peak_hbm_gib`) against the
  matching-workload **`Prev Best`**, tags `IMPROVED` / `FLAT` / `REGRESSION` / `WORKLOAD_MISMATCH`,
  fails the release gate on any unacknowledged regression (kernel `canary_plus1_max_ratio > 1.25`
  or family geomean `> 5%` slower, SFT MFU drop `> 1.0 pp` or `> 5%` relative, vLLM `tok/s` drop
  `> 5%`, RL `med_step_s` slowdown `> 10%`, or Peak HBM jump `> 8%`), and renders
  `Prev Best (date@sha) -> Current (Delta / Verdict)` in both JSON and Markdown scorecards
  (`--scorecard-dir` / `--json-output` / `--markdown-output`).
- **Process Hardening Rules (Mandatory Pre-Merge & Pre-Release Gates):**
  1. **16-Point Decode Concurrency (`1..512`) & vLLM Concurrency Sweep:** `tools.kernel_benchmark`
     covers all 16 decode concurrencies `(1, 2, 4, 8, 16, 24, 32, 48, 64, 96, 128, 192, 256, 320,
     384, 512)` in both `--tier full` and `--tier fast` (supporting incremental `--phase decode`
     resumes on existing `--runs-dir` without re-running prior passing cells). Standalone vLLM
     rollout qualification includes `tools/bench_vllm_standalone.py --suite concurrency`
     (`B = 1, 2, 16, 32, 64, 96, 128, 256, 512` at `P=512, G=128` inside one booted `LLM` instance,
     enforcing `max_num_seqs >= 512` and `cudagraph_capture_sizes` covering `512`).
  2. **Dual-Side Steady Jitter Redline, HBM Ceiling & `engine_init_s` Monitoring:** Both training
     (SFT + RL steady steps `s2..N`, `step_ms_max / step_ms_median`) and inference (vLLM steady
     bench iterations after warmup, `max(iters) / median(iters)`) must stay `<= 1.25x` (hard
     `JITTER_FAIL` gate above `1.25x`), alongside `allocator_oom_retries == 0`. Reserved HBM
     `peak_mem_reserved_gib > 172.0 GiB` triggers `HBM_HEADROOM_WARN` in the scorecard; vLLM
     `engine_init_s > 600s` (or `> +25%` regression vs `Prev Best`) triggers `ENGINE_INIT_WARN`.
  3. **Checkpoint & Vision Change Rule:** Any PR touching checkpoint save/load, DCP sharding,
     FSDP2 weight/optimizer state lifecycle, or vision/multimodal encoders/frontends must verify
     (i) **2-step DCP save/resume bitwise continuity** (resumed step matches uninterrupted run
     bit-for-bit) and (ii) **multimodal `0-ULP` rollout-vs-training parity** before merge/release.
  4. **4-Item OSS Pre-Push Checklist (Mandatory Before Pushing Public / Release Branches):**
     - **Public noreply committer email:** verify commit author/committer emails use public noreply
       addresses (zero private/corporate email leakage in `git log`).
     - **0-leak scan:** verify all tracked files, diffs, docs, configs, and history ledgers contain
       zero internal hostnames, private IPs, personal filesystem paths, internal URLs, or tokens.
     - **Dual-venv `--contract`:** run `pytest -p no:cacheprovider --contract` cleanly in **both**
       the exact minimal GitHub Actions `--extra test` CPU venv (no optional GPU stack) **and** the
       full-stack golden venv.
     - **Clean wheel build + `--check-docs`:** verify a clean wheel build (`uv lock --check --offline`
       + wheel/sdist build), `python tools/apply_license_headers.py --check`, and
       `python tools/run_release_qualification.py --check-docs` all pass with exit `0`.
- **History Ledger Append & Single-Source Doc Sync Policy (`docs/benchmarks/history/<model>.jsonl`, append-only, required non-empty `comment`):**
  - **Must append + re-render** (`--append-history --record-comment "<why>"` and
    `python tools/run_release_qualification.py --render-docs` — never overwrite prior lines or hand-edit
    the `<!-- BEGIN AUTO-HISTORY --> ... <!-- END AUTO-HISTORY -->` table in `docs/benchmarks/README.md`):
    (a) Release qualification (`v0.2.0`, etc.),
    (b) Performance optimization or stack upgrade PR that shifts metrics,
    (c) New model onboarding completing 5-stage qualification.
  - **Do NOT append:** Routine bugfixes, refactors, or doc/test-only PRs (run read-only Prev Best
    regression comparison only; exempt from appending).
  - **Pre-Merge Review Check:** Verify `python tools/run_release_qualification.py --check-docs`
    (also enforced by `pytest --contract`) is green; for perf, release, stack-upgrade, or new-model
    PRs, confirm both `--append-history --record-comment` and `--render-docs` were run in the same PR.
- **Independent Cross-Review Gate (Major Releases & Shared-Core Refactors):** Before cutting a major
  release or landing a core shared-kernel/runtime refactor, execute an independent cross-review and
  stateful fix-verification loop until `0 P0 / 0 P1` remain (using an independent reviewer or fresh
  context).

---

## Phase 2 — Semantic Review (Focus Strictly on Machine Blindspots)

Inspect the diff (`git diff <base>..HEAD` and untracked files) along four high-signal axes that
static AST checks cannot prove:

### 1. Regressions, `0-ULP`, GPU/Autograd Safety & Graph/Async Hazards
- **Scale & Hardware-Limit Invariance:** never bind dynamic dimensions (batch, sequence length, or
  packed document count) to narrow hardware limits (e.g., `gridDim.y/z <= 65,535`, `int32`
  indexing); compute capacity, memory, and chunk budgets from unified hardware-resource formulas
  (accounting for lazily allocated persistent slabs) with zero magic constants, and expose every
  fallback or degraded path symmetrically via `record_degradation` with no silent performance cliffs.
- **Public Entrypoint Honesty:** tests and benchmarks must exercise the real public entrypoints
  callers invoke (never bypassing standard `forward(labels=...)`, plugin registration, or config
  truncation via internal shortcuts), verifying that public paths at large scale and under
  non-default configs (such as shallow layer truncation) neither materialize `O(T × V)` giant
  intermediates nor crash on out-of-range per-layer metadata.
- **Async Lifecycle Safety & Portable Cache Keys:** audit cross-thread, cross-stream, and
  cross-step async states (offload, prefetch, background writeback, checkpoint) for four invariants:
  fail-closed error propagation, idempotent locked state transitions, complete drain/rebind across
  save/resume, and bounded background concurrency that avoids starving main-thread CPU pools;
  persistent/AOT cache keys must depend strictly on package-relative paths and content hashes,
  never absolute working directories.
- **Uncovered fast-path branches & `+1` cliffs:** check dispatch predicates for power-of-two cutoffs
  (`1024`, `16384`), exact-divisibility guards (`N % 128 == 0`, `splits % nc == 0`), odd/ragged batch
  shapes, or prime split counts that regress `N -> N+1` or drop off SM100 onto slow paths.
- **Silent fallbacks (`0-ULP` correct, silently slow):** check `try/except`, `supports_*` guards,
  shape/stride predicates, and fallback branches that quietly route real serving/training shapes to
  Triton/FLA/eager loops, shape-keyed plan caches, or per-request Python loops.
- **Contract symmetry & unified Fail-Fast (no single-branch silent shims):** reject silent local
  compatibility patches (e.g., reshaping `1D -> 2D`, squeezing/padding, or silently coercing inputs
  only in non-EP or single-GPU branches while EP or sibling routes assert strict shapes). Enforce
  uniform Fail-Fast shape/dtype/layout validation across every entrypoint, and verify external or
  AI-review compatibility suggestions against full-system contracts before accepting them.
- **`VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` default policy:** verify every vLLM invariant
  model integration (`integrations/vllm/compilation.py`, `configs/rl/models/<model>.yaml`, and
  `tools/bench_vllm_standalone.py`) defaults to `VLLM_COMPILE` (`mode=3`, `backend="inductor"`
  around opaque `0-ULP` `torch.library.custom_op` / `splitting_ops` boundaries) +
  `cudagraph_mode="FULL_AND_PIECEWISE"`. Flag any downgrade to `mode=0` (`CompilationMode.NONE`),
  `backend="eager"`, `enforce_eager=true`, or `FULL_DECODE_ONLY` — or `torch.compiler.is_compiling()`
  silent slow-path bypasses in place of opaque custom ops — as a **P0/P1** finding.
- **GPU & Autograd defensive safety (Triton pointers, OOB asserts, `backward` views & `saved_tensors`):**
  - **Writable pointer isolation:** never pass a read-only input tensor into a writable kernel output
    pointer slot when an optional output or gradient is disabled (e.g., `dw if dw is not None else w`
    or `dx if dx is not None else x`); require a 1-element dummy buffer so future kernel refactors
    cannot alias or corrupt live inputs.
  - **Indirect-index `tl.device_assert` bounds:** require both lower (`>= 0`) and upper (`< N`)
    `tl.device_assert` OOB checks on indirect-index gather, scatter, routed-MoE, and paged/block-table
    Triton kernels.
  - **Non-contiguous upstream gradients:** prefer `grad_output.reshape(...)` (or explicit
    `.contiguous()`) over `.view(...)` inside `autograd.Function.backward`, since sliced, transposed,
    or EP-routed upstream gradients frequently arrive non-contiguous.
  - **No misleading `del <saved_tensor>` in `backward`:** reject no-op `del x` statements inside
    `torch.autograd.Function.backward` on tensors unpacked from `ctx.saved_tensors` (autograd retains
    the underlying reference until `backward` returns; genuine memory savings come from eliminating
    intermediate buffers or not saving redundant tensors in `ctx.save_for_backward(...)`, storing
    lightweight shapes/dtypes on `ctx` instead).
- **Async host-staging, CUDA Graph, TMEM & PDL races:**
  - Every Triton/CUDA PDL consumer launched with `launch_pdl=True` must call `tl.extra.cuda.gdc_wait()`
    before reading dependent data; every SM100 TMEM `cute.copy` must be followed by
    `cute.arch.fence_view_async_tmem_load()` strictly *before* `consumer_release`.
  - All compiled CuTe/Triton specs and scratch buffers must register/allocate before CUDA Graph
    capture; changed-input replay must not depend on stale host scalars or unregistered specs.
  - Check for hidden GPU->CPU stream syncs (`.item()`, `.tolist()`, `.cpu()`, `torch.equal`) on
    dynamic-batching hot paths, missing `record_stream` on auxiliary-stream borrows, and
    CUTLASS/Triton version-sensitive intrinsics (e.g., `shuffle_sync_up` clamp defaults, Triton
    unit-scalar `0`/`1` `.to(tl.int64)` specialization).
  - **SM100 cubin SASS inspection (`nvdisasm`):** for modified CuTe SM100 kernels, inspect compiled
    SASS (`memfd` + `nvdisasm`) for unexpected `WARPSYNC`/`BRA.DIV` from divergent `make_warp_uniform`,
    confirm `CCTL.IVALL` is preceded by blocking `TRYWAIT`/`SYNCS.PHASECHK` (not bare `mbarrier_acquire_cluster`),
    and verify `MEMBAR.ALL.GPU`/cluster release scope on cross-CTA DSMEM consumers.
  - **CPU per-token, detokenize, Python-container & Ray IPC hot-path hazards:** on any rollout or
    training path that runs per-token (`B * L`) or per-top-K (`B * L * K`), reject hidden
    single-threaded CPU bottlenecks — including unnecessary `detokenize=True` / `decoded_token`
    conversion (e.g., vLLM `LogprobsProcessor` detokenizing `K=128` candidates per token on a
    token-in-token-out RL server), per-token `dict[int, Logprob]` / `list[list]` Python object
    construction, per-row `.item()` loops or per-chunk `.any()` host syncs, and redundant Ray RPC /
    Pydantic `model_dump()` shipping of large `extra_fields` tensors to workers (e.g.,
    `RewardLoopWorker`) that never read them. Require contiguous NumPy/Torch `(T, K)` buffers and
    CPU throughput microbenchmarks at realistic RL scale (`2048 seqs x 1024+ tokens`).
- **Cross-group & buffer aliasing:** verify shared step plans never alias per-group mutable state
  rows/buffers; verify in-place `*_into` helpers return the expected tensor (not `None`) and never
  clobber sibling prefill/decode slices; verify `int64` row/token and non-contiguous column/dim stride indexing up to `320K`.

### 2. Cross-Model, Kernel-Internal & Whole-Repo Call-Site Reuse
- **Kernel-internal `tl.constexpr` reuse before duplicating kernels:** before admitting a new Triton
  or CuTe kernel variant in the same module/family, check whether it differs from an existing kernel
  only by 1–2 compile-time `tl.constexpr` switches (e.g., `HAS_W`, `HAS_BIAS`, `NEED_DW`). Keep
  stride, mask, and `int64` pointer addressing as a Single Source of Truth to prevent silent
  wrong-answer drift; when distinct kernels are intentionally not merged for architectural reasons
  (e.g., dense fixed-`[M, topk]` routing vs variable-multiplicity EP), require an explicit docstring
  or comment stating why.
- **Whole-repo call-site sweep & cross-module `0-ULP`/`rtol=0` parity:** when replacing or optimizing
  a core op (gather/scatter, MoE permute/unpermute/combine, RMSNorm, linear/LM-head, RoPE, GDN,
  attention), grep all sibling call sites across all registered models,
  EP vs non-EP, FP8 vs BF16, prefill vs decode, and autograd backward so parallel paths do not drift
  or break cross-module bit-exact (`0-ULP` / `rtol=0`) parity.
- **Cross-stack shared cores & import hygiene:** check for duplicated math, scheduling, wrapper,
  config, or benchmark-adapter logic across `kernels/`, `integrations/{vllm,veomni,transformers,verl}/`,
  `entry/rl/`, and `tools/` that should be parameterized onto the canonical shared cores listed in
  [`.agents/rules/coding-standards.md`](../../rules/coding-standards.md).
  Flag leaky cross-model private imports, parallel hand-written builders that drift from
  `FamilyAdapter` / `entry/rl/validate.py`, or model-specific wrappers re-encoding shared invariants.
- **Rebase & merge semantic preservation:** after rebasing or merging multi-wave branches, verify
  newly landed upstream parameters, flags, and dispatch features (e.g., trainable-only export flags,
  active-expert counts, quantized modes) were preserved across all touched call sites rather than
  silently dropped during conflict resolution.

### 3. Test Signal, Independent Oracles & Lessons-to-Tests Closure
- **Independent pure-PyTorch unit oracles (no shared-helper blindspots):** unit-test reference
  oracles must be independent pure-PyTorch mathematical implementations — never reuse production
  scatter, gather, index, packing, or helper functions from `invariant_kernel` that could mask a
  shared bug on both sides of the assertion (distinguish mathematical correctness unit tests from
  intentional cross-route parity tests such as prefill vs decode or CuTe vs Triton).
- **High-signal test shapes & real fallback reuse:** prefer representative `(shape, layout/contiguity, +1)`
  pairs over bloated Cartesian-product `@pytest.mark.parametrize` grids; in full-layer or integration
  tests, invoke real production reference/fallback routes rather than duplicating hand-written unfused
  closures; verify mocks preserve real return types (e.g., `None` vs tensor on `*_into`), dtypes, and
  signatures instead of making tests tautological.
- **Bug-fix-to-tests generic closure:** map every bug fix in the diff—and any touched area overlapping
  documented failure modes in [`docs/optimizations/README.md`](../../../docs/optimizations/README.md)—to a **generic, zero-hardcode**
  anti-regression test (never pin specific past bug/method names in ABI audits) at the cheapest
  authoritative tier:
  - **CPU AST / contract** (`tests/contracts/test_no_legacy_qwen_traps.py`,
    `tests/contracts/test_docs_and_reuse_contract.py`, `tests/contracts/test_upstream_abi_contracts.py`,
    `tests/contracts/test_wrapper_320k_capacity_contracts.py`,
    `tests/contracts/test_vllm_compile_policy_contracts.py`) for structural, import, ABI, compilation-policy, and capacity rules.
  - **1-GPU contract / lifecycle** (`tests/contracts/test_plus1_eligibility_contracts.py`,
    `tests/contracts/test_dynamic_batching_contracts.py`, `tests/verl/test_e2e_tiny_model_lifecycle.py`) for `0-ULP`,
    changed-input CUDA Graph replay, ragged batching, and offload/reload/sleep/wake invariants.
- Verify any new skip in `tests/expected_skips.txt` is genuinely resource-gated, sorted, and not
  silencing a broken CPU test.

### 4. Numerical Contract Honesty, End-to-End ROI, Dead Code & Doc Currency
- **Dead code & shims:** reject leftover backward-compatibility shims, `_LegacySubmoduleFinder`
  hooks, superseded kernel variants, zero-caller `*_v2`/`*_v3` or one-off probe scripts, and
  over-engineered abstractions where an existing direct call suffices.
- **Bloat, dedup & mixed-worktree hygiene:** flag duplicated cross-model/cross-mode wrapper
  bindings, hardcoded head counts / `H*D` dims, dead imports/constants, misplaced
  `docs/optimizations/` Retained/Rejected entries, and sibling-worktree entries leaking into
  `tests/expected_skips.txt`.
- **Honest numerical contracts & explicit scope boundaries:** distinguish bit-exact (`0-ULP`) outputs
  from reordered-reduction outputs (e.g., chunked or split FP32 `dw` accumulation); never claim
  unfounded fixed-ULP bounds (such as `~1 ULP` or `<= 1 ULP`) on reordered floating-point reductions
  where catastrophic cancellation admits no fixed ULP bound. Explicitly document active vs fallback
  backends/hardware capabilities and architectural reasons when distinct paths (e.g., dense
  fixed-`[M, topk]` vs variable-multiplicity EP) are intentionally kept separate; reject upgraded
  claims across kernel / operator / model / RL boundaries, non-I/O env knobs (see [`docs/implementation/knobs.md`](../../../docs/implementation/knobs.md)), or
  stale outer-wrapper token caps.
- **End-to-end ROI closure:** for non-trivial new Triton/CuTe kernels or schedule rewrites, verify
  that beyond single-op L0/campaign microbenchmarks, real model/serving/training end-to-end impact
  (step time, MFU, throughput, peak memory, or loss parity) is measured or explicitly marked as an
  open stage gate per [`docs/runbooks/new-model-onboarding.md`](../../../docs/runbooks/new-model-onboarding.md).
- **Documentation currency (`AGENTS.md`):** confirm provider, route, knob, support-matrix, and
  optimization changes updated the matching docs in the **same commit**
  (`ARCHITECTURE.md`, `docs/implementation/*.md`, `docs/implementation/knobs.md`,
  `docs/limitations.md`, `docs/benchmarks/`, `docs/optimizations/`, `configs/rl/README.md`,
  `experiments/README.md`).

---

## Phase 3 — Standard Output Template

Emit every review using this exact structure:

```markdown
## Machine Gate Summary
| Gate | Command | Status | Notes |
| --- | --- | --- | --- |
| Contract tests | `pytest -p no:cacheprovider --contract --durations=20 -q` | PASS / FAIL | `<passed> passed, <skipped> skipped in <T>s` |
| License headers | `python tools/apply_license_headers.py --check` | PASS / FAIL | `<N> scanned` |
| RL config validate | `python -m entry.rl.main validate ...` | PASS / FAIL / N/A | `<recipes/arms checked>` |
| Campaign dry-run | `tools.kernel_benchmark campaign --tier fast / --canary-plus1 --dry-run` | PASS / FAIL / N/A | `<all registered campaign configs>` |

## Findings (P0 / P1 / P2)
- **[P0]** `path/to/file.py:123` — **Mechanism:** <exact bug, race, 0-ULP break, or contract violation>. **Minimal fix:** <concrete change>.
- **[P1]** `path/to/file.py:456` — **Mechanism:** <silent fallback, `+1` cliff, missing doc currency, or incomplete lifecycle guard>. **Minimal fix:** <concrete change>.
- **[P2]** `path/to/file.py:789` — **Mechanism:** <minor hygiene, clarity, or non-blocking cleanup>. **Minimal fix:** <concrete change>.
*(Write `None.` if no findings at any level.)*

## Reuse & Deduplication Targets
- `path/a.py:L1-L2` duplicates `path/b.py:L3-L4` -> consolidate into `<canonical shared module>`. *(Or `None.`)*

## Missing Anti-Regression Tests
- `<fix or failure mechanism>` -> add `<CPU contract | 1-GPU>` check in `tests/<target>.py`. *(Or `None.`)*

## Promote-to-AST/Lint Candidates
- `<recurring Phase 2 blindspot>` -> enforceable via `<AST/contract rule in tests/...>`. *(Or `None.`)*

## Verdict
**APPROVE** | **REQUEST CHANGES**
*(Any unresolved `P0` or `P1` finding requires `REQUEST CHANGES` and blocks merge/push.)*
```
