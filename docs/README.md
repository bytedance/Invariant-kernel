<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Documentation Architecture & SSOT Contract

This repository maintains bitwise-identical (`0-ULP`) rollout-to-training forward arithmetic across
its supported model families (**Gemma 4**, **Qwen3.5**, **Qwen3.8**, **Qwen4-35B-A3B**, **GLM-5.3**, **Inkling-2-Small**, and **DeepSeek-V4.1-Flash**, all sharing the unified Python `3.12` vLLM `0.35.0` / VeRL `0.10.0` / Transformers `5.27.1` / VeOmni `0.1.15` stack). Every engineering fact
belongs in **exactly one owning document** below; every other document links to it rather than
duplicating tables, paths, constants, or CLI blocks.

## 1. Context Layering & Organization

| Layer | Files | Load Scope | Purpose |
| --- | --- | --- | --- |
| **A. Root navigation** | [`../README.md`](../README.md), [`../ARCHITECTURE.md`](../ARCHITECTURE.md), [`../CONTRIBUTING.md`](../CONTRIBUTING.md), [`../SECURITY.md`](../SECURITY.md) | Repository entry | Project overview, acyclic DAG, contribution workflow, security reporting, and route index; link-only to `docs/` owners. |
| **B. Specialist `docs/`** | `docs/**` | On-demand by subsystem | Implementation contracts, optimizations, benchmark scorecards, and operational runbooks. |
| **C. Experiment archives** | [`../experiments/README.md`](../experiments/README.md) (`experiments/2026-*/`) | Historical reference | Immutable reports and structured JSON receipts for completed RL, SFT, and inference sweeps. |

## 2. Single Source of Truth (SSOT) Ownership Table

When a change touches any fact class below, update its sole owning document **in the same commit**:

| Fact Class | Sole Owning Document | Link-Only Consumers |
| --- | --- | --- |
| Project overview & headline positioning | [`../README.md`](../README.md) | `docs/README.md` |
| Repository map, acyclic DAG, 4 layers & per-model router | [`../ARCHITECTURE.md`](../ARCHITECTURE.md) | `docs/implementation/*`, `runbooks/*` |
| Documentation architecture, layering & SSOT rules | [`README.md`](README.md) *(this file)* | `ARCHITECTURE.md` |
| Provider contracts & fixed `0-ULP` arithmetic | `implementation/` ([attention](implementation/attention.md), [deepseek_v41](implementation/deepseek_v41.md), [gdn](implementation/gdn.md), [glm5](implementation/glm5.md), [inkling2](implementation/inkling2.md), [moe](implementation/moe.md), [qwen38](implementation/qwen38.md), [training](implementation/training.md)) | `ARCHITECTURE.md`, `optimizations/*` |
| Active I/O env vars, frozen constants & retired knobs | [`implementation/knobs.md`](implementation/knobs.md) | `ARCHITECTURE.md`, `runbooks/*` |
| Dependency lock, upstream pins & build environment | [`environment.md`](environment.md) *(code SSOT: `pyproject.toml`, `uv.lock`, `provenance/sources.toml`)* | `runbooks/*`, `benchmarks/*` |
| Support claims, tested RL matrix & startup rejections | [`limitations.md`](limitations.md) | `README.md`, `ARCHITECTURE.md` |
| Test tiers, markers & expected-skip contract | [`testing.md`](testing.md) & `tests/expected_skips.txt` | `CONTRIBUTING.md`, `runbooks/*` |
| Retained optimizations & settled negative results | [`optimizations/README.md`](optimizations/README.md) | `benchmarks/*` |
| Per-model 4-stage benchmark scorecards | [`benchmarks/README.md`](benchmarks/README.md) | `README.md`, `runbooks/*` |
| Reproducible operational & benchmark CLIs | `runbooks/` (indexed below) | `benchmarks/*`, `tools/README.md` |
| Completed RL / SFT / inference experiment archives | [`../experiments/README.md`](../experiments/README.md) (`experiments/2026-*/`) | `benchmarks/*`, `optimizations/*` |
| Build patches, RL configs & tool CLIs | [`../patches/README.md`](../patches/README.md), [`../configs/rl/README.md`](../configs/rl/README.md), [`../tools/README.md`](../tools/README.md) | `environment.md`, `runbooks/*` |

## 3. Document Lifecycles

- **Live overwrite** (`ARCHITECTURE.md`, `implementation/*`, `environment.md`, `limitations.md`, `testing.md`, `runbooks/*`, `benchmarks/*`): update in place in the same commit as the code, route, knob, or support change. Never leave retired knobs or superseded numbers active.
- **Append-only history** (`experiments/2026-*/`, `benchmarks/history/*.jsonl`): never rewrite completed experiment reports or historical JSONL lines to match the present; archive new sweeps under new dated experiment directories and append new verified performance lines to `benchmarks/history/<model>.jsonl` (pruning superseded lines only after 6–12 months).

## 4. Mechanical Anti-Drift Guardrails

Documentation integrity is verified on CPU (`< 1s`) on every `pytest --contract` run by
`tests/contracts/test_docs_and_reuse_contract.py`:
- All relative Markdown links, heading anchors, and `#Lstart-Lend` line ranges across `docs/`, `src/**/README.md`, and root entrypoints resolve cleanly.
- Backticked `src/invariant_kernel/*.py`, `tools/*.{py,sh}`, and `tests/**/test_*.py` paths exist on disk.
- Active docs, patches, configs, and entrypoint READMEs contain zero active retired non-I/O environment knobs across active Markdown docs.
- Directory-to-index parity holds across `optimizations/`, `implementation/` (both `ARCHITECTURE.md` and `docs/README.md`), `runbooks/`, `benchmarks/`, and tracked `experiments/`.
- Frozen constants in documentation match imported code values.
- SPDX license headers are checked by `tests/contracts/test_license_headers.py` and `python tools/apply_license_headers.py --check`.

## 5. `docs/` Directory Index

### Core Reference & Governance
- [Environment](environment.md) — Python 3.12 golden dependency lock and build instructions
- [Limitations](limitations.md) — tested RL configurations, startup rejections, and design limits
- [Testing](testing.md) — pytest tiers, kernel benchmark tiers, and `tests/expected_skips.txt`
- [Benchmarks](benchmarks/README.md) — 4-stage scorecards (Kernel / Inference / SFT / RL) for Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3, Inkling-2-Small, and DeepSeek-V4.1-Flash
- [Optimizations](optimizations/README.md) — retained operator/system schemes and settled negative results
- [SM100 Kernel Optimizations Guide](sm100-kernel-optimizations-guide.md) — B200 SM100 CuTe/Triton optimization techniques, patterns, and roofline takeaways

### Implementation Contracts (`docs/implementation/`)
- [Attention](implementation/attention.md) — FA4 virtual-split, SWA, packed QKV, RoPE, and causal input contracts
- [DeepSeek-V4.1-Flash](implementation/deepseek_v41.md) — 40L CSA2 Sparse MQA (`64Q/1KV, D=512`) + Softmax-Gated Compressor + Two-Level Lightning Indexer (`topk=512`), 4-stream `mHC`, frozen `1×32` FP8 Engram, Dual Interleaved YaRN RoPE-64 + inverse RoPE, VL `sqrt(softplus)` Top-6 router, Pure-FP8 `swiglu_limit=10.0, K=6` MoE (`E=384`), `RMSNorm(1e-20)` widths `128–5120`, `V=129280` head, and frozen 32L ViT + trainable Aligner
- [GDN](implementation/gdn.md) — SM100 Causal-WY (`C=64`) / CPR fallback arithmetic, native paged state, `causal_conv1d`, and SM100 CuTe backward
- [GLM-5.3](implementation/glm5.md) — MLA+DSA (`D_qk=576/D_v=512`), Lightning Indexer (`IndexShare`), sigmoid/noaux-TC router, FP8 W8A8 MoE, and canonical `TP=8 + EP=8` binary-tree replay
- [Inkling-2-Small](implementation/inkling2.md) — 48L hybrid SWA+Global Wave-2 SM100 CuTe OTF fwd/decode/bwd (`GQA=6, D=128`, unsheared rel-bias, sink/gate), CuTe `H=4608` RMSNorm, static/dynamic `k=4` ShortConv, Block AttnRes, MXFP8/FP8 SiTU MoE (`E=384, K=8`), aligned `V=200,064` FP32 softcap-30 head, and frozen Perception Encoder ViT
- [Knobs](implementation/knobs.md) — pure-I/O env vars, frozen constants, SM dispatch, and retired non-I/O switches
- [MoE](implementation/moe.md) — shared SM100 SwiGLU, Gemma Triton, `SymmP2P`, and hierarchical cross-node EP
- [Qwen3.8](implementation/qwen38.md) — QSA, GR, PLE, vision, and `SymmetricMemory` NVLink P2P TP
- [Training](implementation/training.md) — HF Transformers, VeRL, VeOmni FSDP2, FP32 export, and selected-logprob policy

### Operational Runbooks (`docs/runbooks/`)
- [Kernel benchmark campaign](runbooks/kernel-benchmark-campaign.md) — running `--tier fast`, `--tier full`, and `--canary-plus1` campaigns
- [Kernel benchmark harness](runbooks/kernel-benchmark-harness.md) — manifest schema, controls, tiers, and adding a family
- [SM100 roofline & stopping criteria](runbooks/sm100-roofline-stopping-criteria.md) — B200 hardware ceilings, FLOP/byte equations, and diagnostic checklist
- [Standalone SFT & inference benchmarks](runbooks/standalone-sft-and-inference-benchmarks.md) — 1-GPU vLLM rollout and 8-GPU VeOmni SFT suites
- [New model onboarding](runbooks/new-model-onboarding.md) — 5-stage Roofline-screened model onboarding workflow from kernel to RL
- [Second-machine RL quickstart](runbooks/second-machine-rl-quickstart.md) — cold-start node bootstrap, 3-arm RL launch, and PGID-safe teardown

Numerical claims are always checked against the immutable raw artifact and manifest first, then its
scoped report and scorecard. A source cleanup or rebuilt wheel is a new candidate payload, not an
inherited admission.
