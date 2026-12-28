<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Repository Guide for Contributors & Coding Agents

Bitwise-identical (`0-ULP`) token log-probabilities between vLLM rollout and Hugging Face / VeRL /
VeOmni FSDP2 training. Project overview and headline measurements live in [`README.md`](README.md);
documentation architecture and SSOT ownership live in [`docs/README.md`](docs/README.md).

This file holds durable engineering rules that survive model, provider, and benchmark updates.
Architecture parameters and support claims live under `docs/`; when this file and an owning
document disagree, the owning document wins.

## Before You Start

1. **Read the design before writing code.** Start with [`ARCHITECTURE.md`](ARCHITECTURE.md)
   (repository map, acyclic package DAG, four layers, and per-model routes), then read the relevant
   contract under `docs/implementation/`. Do not infer design from code alone.
2. **Check settled findings and limits.** Read [`docs/optimizations/README.md`](docs/optimizations/README.md)
   (retained schemes and rejected negative results) and [`docs/limitations.md`](docs/limitations.md)
   (supported configurations and startup rejections) so settled conclusions are not rediscovered.
3. **Follow coding standards and specialist skills.** Apply
   [`.agents/rules/coding-standards.md`](.agents/rules/coding-standards.md) to every change and
   route domain work through the six skills in [`.agents/skills/README.md`](.agents/skills/README.md):
   - [`optimize-invariant-kernels`](.agents/skills/optimize-invariant-kernels/SKILL.md) — device arithmetic and `0-ULP` qualification
   - [`author-cute-sm100-kernels`](.agents/skills/author-cute-sm100-kernels/SKILL.md) — SM100 CuTe DSL physical schedules
   - [`benchmark-invariant-kernels`](.agents/skills/benchmark-invariant-kernels/SKILL.md) — kernel-vs-OSS benchmark campaigns
   - [`integrate-invariant-operators`](.agents/skills/integrate-invariant-operators/SKILL.md) — vLLM rollout and HF/FSDP operator frontends
   - [`integrate-invariant-model`](.agents/skills/integrate-invariant-model/SKILL.md) — official-checkpoint model semantics and P-D-F fidelity
   - [`review-invariant-repo`](.agents/skills/review-invariant-repo/SKILL.md) — three-layer pre-merge and pre-release code review

## Core Engineering Contracts

- **Claim boundaries:** Never upgrade a claim across kernel, rollout operator, training operator,
  model, package, and RL/system boundaries; keep Gate 1 (bitwise `0-ULP`), Gate 2 (bounded
  untouched-default fidelity), and Gate 3 (matched performance/resources) evidence separate. CUDA
  Graph replay preserves arithmetic and must never be disabled as an invariance workaround —
  localize the lowering, input, or state plumbing instead.
- **Pinned environment & ownership:** The reproducible runtime is pinned by `pyproject.toml`,
  `uv.lock`, and `provenance/sources.toml` ([`docs/environment.md`](docs/environment.md)); a
  matching version string or rebuilt wheel is a new candidate payload. `src/invariant_kernel/kernels/`
  owns device arithmetic; `src/invariant_kernel/{ops,nn}/` own the framework-free public kernel API;
  `src/invariant_kernel/integrations/{vllm,transformers,verl,veomni}/` own upstream engine
  integrations; `patches/` carries only minimal upstream compatibility seams.
- **Measurement & dispatch hygiene:** Change one variable at a time, pass correctness gates before
  claiming performance, and verify numerical claims against raw artifacts first. Enable verified
  optimal schedules unconditionally via SM capability dispatch ([`docs/implementation/knobs.md`](docs/implementation/knobs.md))
  rather than off-by-default env vars, and delete superseded experimental variants while preserving
  negative findings and pre-deletion SHAs in [`docs/optimizations/README.md`](docs/optimizations/README.md).

## Before You Finish

1. **Run CPU contract and license gates:**
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 pytest --contract
   python tools/apply_license_headers.py --check
   ```
   `pytest --contract` enforces `tests/expected_skips.txt`, acyclic imports, ABI reflection,
   doc link/path integrity, and retired-knob guardrails ([`docs/testing.md`](docs/testing.md)).
2. **Run targeted GPU verification when touching kernels or integrations:** Use
   `python tools/impact_test_selector.py --base <base> --head HEAD` to determine required Layer 1–4
   GPU tests before claiming GPU verification.
3. **Record benchmarks and archive experiments:** Update [`docs/benchmarks/README.md`](docs/benchmarks/README.md)
   and [`docs/optimizations/README.md`](docs/optimizations/README.md) for verified kernel/operator
   changes; archive completed RL/SFT/inference sweeps under `experiments/<YYYY-MM-DD>_<model>_<scope>/`
   (lightweight Markdown + JSON, indexed in [`experiments/README.md`](experiments/README.md) and
   free of private hostnames, IPs, or tokens).
4. **Keep documentation current in the same commit:** Update the single owning document in the SSOT
   Ownership Table of [`docs/README.md`](docs/README.md) whenever changing a provider, knob/constant,
   supported configuration ([`docs/limitations.md`](docs/limitations.md)), or archived experiment.
