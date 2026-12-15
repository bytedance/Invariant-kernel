<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen4-35B-A3B — Stage 2: Standalone vLLM Inference (`TP=1`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | **Inference** | [SFT](sft.md) | [RL](rl.md).
Unified runtime pins live in [`docs/environment.md`](../../environment.md);
CLI reproduction commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).

---

## 1. Latest Standalone vLLM `1×B200` (`TP=1`, `release baseline 2348c5c`, `2026-12-06`)

Executed on `1× NVIDIA B200` (`rl_v32`, `vLLM 0.32.0`, `TP=1`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `cpu_offload_gb=48`, `--suite quick --check-zero-ulp`; archived in [`experiments/2026-12-08_five_model_2348c5c_closeout/report.md`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/summary.json); wall ratio `= T_invariant / T_stock`, `< 1.0` faster):

| Case (`B / P / G`) | Stock Native Steady (`wall_s` / `gen tok/s`) | Inv BF16 Steady (`wall_s` / `gen tok/s` / ratio) | **Inv FP8 Steady (`wall_s` / `gen tok/s` / ratio)** | Ragged `stock` / `inv` / **`inv_fp8`** (`gen tok/s`) | `0-ULP` (`BF16` / `FP8`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `bs96_p256_g256` | `4.047s` / `6,073.3` | **`3.755s` / `6,544.8` (`0.9280x`, `-7.20%`)** | **`2.925s` / `8,401.7` (`0.7229x`, `-27.71%`)** | `4,506.2` / **`5,010.3`** (`0.8994x`) / **`6,084.4`** (`0.7406x`) | **PASS** / **PASS** (`0/1,024`) |
| `bs64_p512_g4096` | `48.729s` / `5,379.7` | **`46.334s` / `5,657.7` (`0.9509x`, `-4.91%`)** | **`37.909s` / `6,915.1` (`0.7780x`, `-22.20%`)** | `3,920.6` / **`4,203.5`** (`0.9327x`) / **`4,914.0`** (`0.7978x`) | **PASS** / **PASS** (`0/16,384`) |

- **`4/4` case-arms `0-ULP` PASS (`0 / 34,816` bit diffs, `0` token diffs):** `invariant_fp8` further improved over `0c6becc` (`bs96` `3.028s -> 2.925s` = **`+38.34%`** gen tok/s vs stock; `4K` `38.130s -> 37.909s` = **`+28.54%`** gen tok/s vs stock), while `invariant` BF16 beats stock cleanly on both steady (`-7.20% / -4.91%`) and ragged (`-10.06% / -6.73%`).

---

## 2. Historical Standalone vLLM (`TP=1`, `0c6becc`)

Executed on `1× NVIDIA B200` (`rl_v32`, pinned `vllm==0.32.0+batchinvariant1` via zero-upgrade `qwen4_moe` bridge, `TP=1`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE` CUDA Graphs, `cpu_offload_gb=48` for the `38.15 GiB` frozen BF16 PLE table):

| Case (`B / P / G`) | Stock Native BF16 (gen tok/s / wall) | Invariant BF16 (gen tok/s / wall / delta) | Invariant FP8 W8A8 (gen tok/s / wall / delta) | `0-ULP` Parity (`BF16` / `FP8`) |
| --- | ---: | ---: | ---: | --- |
| `bs96_p256_g256` | `6,074.7` (`4.046s`) | **`6,780.1`** (`3.625s`, **`+11.6%` faster**) | **`8,115.7`** (`3.028s`, **`+33.6%` faster**) | **PASS** / **PASS** |
| `bs64_p512_g4096` | `5,483.7` (`47.804s`) | **`5,858.1`** (`44.749s`, **`+6.8%` faster**) | **`6,874.9`** (`38.130s`, **`+25.4%` faster**) | **PASS** / **PASS** |

- Both **Invariant BF16** (`+6.8%` to `+11.6%`) and **Invariant FP8 W8A8** (`+25.4%` to `+33.6%`) outperform Stock native BF16 on both short-gen (`bs96_p256_g256`) and RL-regime long-gen (`bs64_p512_g4096`) workloads while passing strict `0-ULP` parity (`B=1 == B=N`).
- Single-GPU `TP=1` incurs `0%` cross-rank P2P overhead while keeping the `38.15 GiB` PLE `ngram_embedding` offloaded via `cpu_offload_gb=48`.

---

## 3. Layer 2 Tiny Multimodal Lifecycle (`tests/verl/test_e2e_tiny_model_lifecycle.py`)

| Test Case | Result | Verified Contract |
| --- | --- | --- |
| `test_e2e_tiny_model_lifecycle[qwen4_35b]` | **PASS** | 6-stage `0-ULP` multimodal VeOmni FSDP2 vs vLLM parity + dual-format reload + `sleep`/`wake_up` lifecycle |
| `test_tiny_model_no_silent_eager_fallback[qwen4_35b]` | **PASS** | Enforces mandatory `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE` with zero silent eager fallback |

**Total:** **`2/2` PASS**.
