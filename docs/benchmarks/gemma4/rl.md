<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Gemma 4 26B-A4B-it — Stage 4: End-to-End RL (`8xB200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | [SFT](sft.md) | **RL**.
Composable RL config layers live in [`configs/rl/README.md`](../../../configs/rl/README.md).

---

## 1. Latest `8xB200` Geo3K 10-Step `0-ULP` RL Verification (`release baseline 4b47d5e`, `2026-12-08`)

Executed on `8x NVIDIA B200` (`FSDP2`, rollout `8x TP=1`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `use_v1=true`, `bs=64, n=8`, zero CLI workaround overrides) using [`configs/rl/recipes/gemma4_geo3k.yaml`](../../../configs/rl/recipes/gemma4_geo3k.yaml) with `--arm invariant_hf` (sole supported Gemma 4 RL arm: VeOmni `0.1.12` lacks a native `gemma4` model class and no `native_hf` arm exists in `configs/rl/arms/`). Archived in [`experiments/2026-12-08_five_model_2348c5c_closeout/report.md`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/summary.json).

- **Step-0 Gate 1 (`0-ULP`):** **PASS** — **`685,817 / 685,817`** bitwise-equal tokens (`source_shape=[512, 2048]`, `0` mismatches, exact matching `actor == rollout` SHA-256 `85dc03d1d3c19819...`).
- **10-Step Invariance (`s1..s10`):** **`10/10` steps EXACT `0-ULP`** (`max(dmax)=0.0`, `max(dmean)=0.0`, `max(kl)=0.0`, `ppl_ratio=1.0`, `RC=0`).

| Scope (`invariant_hf`, `8×B200`) | Steps (`0-ULP`) | `step` (s) | `gen` (s) | `old_lp` (s) | `ref` (s) | `upd_act` (s) | `upd_w` (s) | Throughput (`tok/s/GPU`) | Actor MFU* | Peak HBM (`Alloc / Resv` GiB) | Reward `critic/rewards/mean` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Step 1 (warmup / JIT) | `1` (`0.0` / `0.0`) | `134.182` | `23.419` | `9.772` | `7.909` | `59.185` | `13.385` | `798.8` | `0.0%`* | `90.61 / 107.39` | `0.5480` |
| **Steady `s2..s10` Mean (`n=9`)** | **`9` (`0.0` / `0.0`)** | **`66.325`** (`58.90–77.57`) | **`19.986`** | `8.938` | `6.214` | **`16.062`** | `14.727` | **`1,095.7`** (`579.6K` tok/step) | `0.0%`* | **`90.61 / 107.39`** | `s10=0.7969`, mean **`0.7440`**, peak **`0.8768@s9`** |

*\*VeRL `0.9.1`'s built-in FLOP estimator does not recognize `model_type=gemma4`, so `perf/mfu/actor` logs `0.0` verbatim.*

- **Zero-arithmetic compatibility fixes validated (`4b47d5e`):** Resolved vLLM `0.32.0` `AutoWeightsLoader._check_skipped_aliases` on bucketed tied-`lm_head` weight sync, `transformers==5.19.0` `Gemma4VisionRotaryEmbedding.compute_axial_rope_parameters` CUDA-vs-CPU `inv_freq` 1-ULP drift at `x >= 76` (eliminating `38,292 -> 0` mismatches on 4/64 wide-aspect Geo3K prompts), `TaskRunnerV1` Gate 1 capture, `Gemma4Processor` placeholder synthesis, and `FSDPOptimizerConfig` `AdamW` casing.

---

## 2. Supported Recipes & Arm Scope

Gemma 4 `26B-A4B-it` is supported in the repository's standalone FSDP2/VeOmni SFT benchmark harness
(see [SFT](sft.md)), whereas a VeRL pure-VeOmni RL arm requires upstream VeOmni `0.1.12` native
Gemma 4 model support (so Gemma 4 is excluded from pure-VeOmni 3-arm RL comparisons). Its VeRL
`0.9.1` RL recipes use the `invariant_hf` FSDP2 training arm paired with invariant vLLM
`0.32.0` (`TP=1`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE` CUDA Graphs).

| Recipe | Model / Arm Config | Topology & Task | Status |
| --- | --- | --- | --- |
| [`configs/rl/recipes/gemma4_geo3k.yaml`](../../../configs/rl/recipes/gemma4_geo3k.yaml) | [`models/gemma4.yaml`](../../../configs/rl/models/gemma4.yaml) + [`arms/invariant_hf.yaml`](../../../configs/rl/arms/invariant_hf.yaml) | `8xB200` FSDP2, rollout `TP=1`, Geo3K multimodal geometry | **10-step `0-ULP` PASS** (`685,817/685,817` Step-0 tokens, `66.33s/step`, `0.5480 -> 0.7969`); 100-step campaign pending |
| [`configs/rl/recipes/gemma4_dapo.yaml`](../../../configs/rl/recipes/gemma4_dapo.yaml) | [`models/gemma4.yaml`](../../../configs/rl/models/gemma4.yaml) + [`arms/invariant_hf.yaml`](../../../configs/rl/arms/invariant_hf.yaml) | `8xB200` FSDP2, rollout `TP=1`, DAPO-Math-17k (`max_model_len=10240`, `enable_thinking=false`) | Config & ABI validated; full 100-step RL campaign pending |

---

## 3. Reproduction

Standardized benchmark and validation/launch CLI commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md) (see also [`configs/rl/README.md`](../../../configs/rl/README.md) for `entry.rl.main validate` / `launch`).
