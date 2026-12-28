<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Gemma 4 26B-A4B-it — Stage 2: Standalone vLLM Inference (`1xB200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | **Inference** | [SFT](sft.md) | [RL](rl.md).
Exact CLI commands and `--suite` definitions live in
[`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).

---

## 1. Latest Standalone vLLM `quick` + `long32k` (`TP=1`, `release baseline v0.1.0a0-rc`, `2026-12-07`)

Measured on `1x NVIDIA B200` (`rl_v32`, `vLLM 0.32.0`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE` CUDA Graphs, `ignore_eos=True`, `--check-zero-ulp`; archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json); wall ratio `= T_invariant / T_stock`, `< 1.0` faster):

| Suite & Case (`B / P / G`) | Stock Steady (`wall_s` / `gen tok/s`) | Inv Steady (`wall_s` / `gen tok/s`) | Steady Ratio (`%`) | Stock Ragged (`wall_s` / `gen tok/s`) | Inv Ragged (`wall_s` / `gen tok/s`) | Ragged Ratio (`%`) | `0-ULP` (`B=1 == B=N`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `quick` `bs96_p256_g256` | `2.391s` / `10,278.1` | `2.557s` / `9,612.9` | `1.0692x` (`+6.92%`) | `2.014s` / `7,624.9` | `2.072s` / `7,413.5` | `1.0285x` (`+2.85%`) | **PASS** (`0 / 1,024`) |
| `quick` `bs64_p512_g4096` | `36.970s` / `7,090.8` | `37.970s` / `6,904.0` | `1.0271x` (`+2.71%`) | `30.346s` / `5,399.1` | `30.876s` / `5,306.5` | `1.0175x` (`+1.75%`) | **PASS** (`0 / 16,384`) |
| `long32k` `bs96_p256_g256` | `2.402s` / `10,232.5` | `2.544s` / `9,662.2` | `1.0590x` (`+5.90%`) | `2.035s` / `7,547.0` | `2.063s` / `7,446.1` | `1.0136x` (`+1.36%`) | **PASS** (`0 / 1,024`) |
| `long32k` `bs64_p512_g4096` | `37.424s` / `7,004.7` | `38.348s` / `6,835.9` | `1.0247x` (`+2.47%`) | `30.101s` / `5,442.9` | **`30.038s` / `5,454.4`** | **`0.9979x` (`-0.21%`)** | **PASS** (`0 / 16,384`) |
| `long32k` `bs32_p512_g16384` | `125.433s` / `4,179.8` | `125.860s` / `4,165.6` | `1.0034x` (`+0.34%`) | `105.131s` / `3,116.9` | **`100.521s` / `3,259.8`** | **`0.9562x` (`-4.38%`)** | **PASS** (`0 / 65,536`) |
| `long32k` `bs16_p512_g32768` | `215.633s` / `2,431.4` | `217.764s` / `2,407.6` | `1.0099x` (`+0.99%`) | `186.754s` / `1,754.6` | **`180.932s` / `1,811.1`** | **`0.9688x` (`-3.12%`)** | **PASS** (`0 / 131,072`) |

- **Exact `0-ULP` (`6/6` cases, `0 / 231,424` bit diffs, `0` token diffs):** Across `4K..32K` on `v0.1.0a0-rc`, `invariant` stays within `+0.34%..+2.47%` steady and **beats stock on ragged mixed `+1` batches** at `4K` (`-0.21%`), `16K` (`-4.38%`), and `32K` (`-3.12%`).

---

## 2. Historical `--suite quick` (`TP=1`, `2026-11-27` / `pre-release 2026-11-26` / `pre-release 2026-11-29`)

Measured on `1x NVIDIA B200` (`rl_v32`, patched `vLLM 0.32.0`, `VLLM_COMPILE` `mode=3` +
`FULL_AND_PIECEWISE` CUDA Graphs, `ignore_eos=True`, `--suite quick --check-zero-ulp`,
`invariant` at `pre-release 2026-11-27` `/tmp/vllm_20261127_g4_inv.json` and `pre-release 2026-11-26` `/tmp/vllm_20261126_final_g4_inv.json` vs `native` at `pre-release 2026-11-25` `/tmp/vllm_20261125_g4_native.json`).
Commit `pre-release` resolved the `pre-release 2026-11-25` `EngineCore` startup crash (PyTorch 2.13 `FxGraphCache` stale bundled-libdevice `is_saveable_2_10` serialization bug + `transformers 5.19` `pooler_output` tuple ABI), unblocking Gemma 4 `invariant` inference with full `0-ULP` parity (re-verified post-Waves-1–7 compression at `pre-release 2026-11-27`):

| Case (`B / P / G`) | Native wall (s) | Inv `pre-release 2026-11-26` wall (s) | Inv `pre-release 2026-11-27` wall (s) | Native gen tok/s | Inv `pre-release 2026-11-27` gen tok/s | Overhead % | Ragged Inv `pre-release 2026-11-27` wall / tok/s | `B=1 == B=N` `0-ULP` | Artifacts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `bs96_p256_g256` | `2.384` | **`2.523`** | `2.564` | `10,308.1` | `9,585.0` | `+7.55%` | `2.060s` / `7,457.5` (`+2.79%`) | **PASS** | `/tmp/vllm_20261127_g4_inv.json` |
| `bs64_p512_g4096` | `37.609` | **`38.958`** | `39.242` | `6,970.3` | `6,680.2` | `+4.34%` | `30.642s` / `5,346.8` (`+1.57%`) | **PASS** | `/tmp/vllm_20261127_g4_inv.json` |
| `bs96_p256_g256` (Lean TMA GEMM) | `2.437` | `2.564` | **`2.571`** | `10,085.2` | `9,557.1` | `+5.50%` | `2.071s` / `7,416.8` (`+2.58%`) | **PASS** | `/tmp/vllm_20261129_gemma4_combined_inv.json` |
| `bs64_p512_g4096` (Lean TMA GEMM) | `37.193` | `39.242` | **`37.667`** | `7,048.2` | **`6,959.4`** | **`+1.27%`** | **`30.302s` / `5,406.9`** (`-0.63%` vs native) | **PASS** | `/tmp/vllm_20261129_gemma4_combined_inv.json` |

- **`bs96_p256_g256` overhead cut from `+7.87%` to `+5.83%`** following the `M=256` decode GEMM fixes (`n2816k2112` `2.016x -> 1.235x`, `n4224k2816` `1.594x -> 1.121x`) and Gemma 4 Router `M=257` fix (`2.09x`).

---

## 3. Historical Reference: Standalone vLLM `long32k` (`TP=1`)

Measured on `NVIDIA B200` (`rl_v32`, patched `vLLM 0.32.0`, `VLLM_COMPILE` `mode=3` +
`FULL_AND_PIECEWISE` CUDA Graphs, `ignore_eos=True`, `--arm both --suite long32k --check-zero-ulp`,
in pre-release history with varlen paged FA4 prefill, `LBNHC` `DecodeSm100`, `bm=16` fast MoE, and zero-Triton decode metadata):

| Case (`B / P / G`) | Stock wall (s) | Inv wall (s) | Stock gen tok/s | Inv gen tok/s | Overhead % | Ragged Inv gen tok/s | `B=1 == B=N` `0-ULP` | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `bs96_p256_g256` | `2.366` | `2.552` | `10,386.8` | `9,628.9` | `+7.87%` | `7,426.7` | **PASS** (`0 / 1,024`) | `/tmp/bench_gemma4_e2e_fixed.json` |
| `bs64_p512_g4096` | `38.030` | `38.380` | `6,893.1` | `6,830.3` | **`+0.92%`** | `5,340.3` | **PASS** (`0 / 16,384`) | `/tmp/bench_gemma4_e2e_fixed.json` |
| `bs32_p512_g16384` | `127.928` | `123.006` | `4,098.3` | `4,262.3` | **`-3.85%`** | `3,252.6` | **PASS** (`0 / 65,536`) | `/tmp/bench_gemma4_e2e_fixed.json` |
| `bs16_p512_g32768` | `216.441` | `219.288` | `2,422.3` | `2,390.9` | **`+1.32%`** | `1,797.2` | **PASS** (`0 / 131,072`) | `/tmp/bench_gemma4_e2e_fixed.json` |

### Key Takeaways

- **Exact `0-ULP` across all 4 contexts:** `0` token-ID mismatches and `0 / 214,016` FP32 logprob bit mismatches (`B=1` vs `B=N`).
- **Near-zero / negative overhead across `4K–32K`:** Steady-state overhead stayed within **`-3.85%` to `+1.32%`** across `4K`, `16K`, and `32K` generation on `pre-release` (`-1.27%`, `-4.17%`, and `-1.04%` on ragged mixed prefill+decode vs stock vLLM; see [`docs/optimizations/`](../../optimizations/README.md)). On `pre-release 2026-11-26`, after fixing the `pre-release 2026-11-25` `EngineCore` startup crash and `M=256` decode GEMMs, `bs96_p256_g256` narrowed from `+7.87%` to **`+5.83%`** (`2.523s`, `9,742.5 tok/s`, `0-ULP PASS`).
