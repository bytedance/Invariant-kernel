<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.5-35B-A3B — Stage 2: Standalone vLLM Inference (`1xB200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | **Inference** | [SFT](sft.md) | [RL](rl.md).
Exact CLI commands and `--suite` definitions live in
[`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).

---

## 1. Latest Standalone vLLM `quick` + `long32k` (BF16 & FP8 W8A8, `TP=1`, `release baseline v0.1.0a0-rc`, `2026-12-07`)

Measured on `1x NVIDIA B200` (`rl_v32`, `vLLM 0.32.0`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `ignore_eos=True`, `--check-zero-ulp`; archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json); wall ratio `= T_invariant / T_stock`, `< 1.0` faster):

| Suite & Case (`B / P / G`) | Stock Steady (`wall_s` / `gen tok/s`) | Inv BF16 Steady (`wall_s` / `gen tok/s` / ratio) | **Inv FP8 Steady (`wall_s` / `gen tok/s` / ratio)** | Ragged `stock` / `inv` / **`inv_fp8`** (`gen tok/s`) | `0-ULP` (`BF16` / `FP8`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `quick` `bs96_p256_g256` | `2.778s` / `8,847.7` | `2.893s` / `8,494.0` (`1.0416x`) | **`2.260s` / `10,874.7` (`0.8136x`, `-18.64%`)** | `6,566.7` / `6,329.3` / **`8,120.3`** (`0.8087x`) | **PASS** / **PASS** (`0/1,024`) |
| `quick` `bs64_p512_g4096` | `40.405s` / `6,487.9` | `40.709s` / `6,439.5` (`1.0075x`) | **`31.189s` / `8,405.0` (`0.7719x`, `-22.81%`)** | `5,147.3` / **`5,185.4`** / **`6,868.5`** (`0.7494x`) | **PASS** / **PASS** (`0/16,384`) |
| `long32k` `bs96_p256_g256` | `2.734s` / `8,989.3` | `2.863s` / `8,582.8` (`1.0474x`) | **`2.259s` / `10,877.0` (`0.8264x`, `-17.36%`)** | `6,592.0` / `6,296.4` / **`8,067.7`** (`0.8171x`) | **PASS** / **PASS** (`0/1,024`) |
| `long32k` `bs64_p512_g4096` | `40.473s` / `6,477.0` | `40.794s` / `6,426.0` (`1.0079x`) | **`31.303s` / `8,374.4` (`0.7734x`, `-22.66%`)** | `5,205.9` / `5,179.2` / **`6,838.7`** (`0.7612x`) | **PASS** / **PASS** (`0/16,384`) |
| `long32k` `bs32_p512_g16384` | `133.306s` / `3,933.0` | **`129.650s` / `4,043.9` (`0.9726x`)** | **`105.556s` / `4,966.9` (`0.7918x`, `-20.82%`)** | `3,171.5` / **`3,225.8`** / **`4,035.4`** (`0.7859x`) | **PASS** / **PASS** (`0/65,536`) |
| `long32k` `bs16_p512_g32768` | `201.665s` / `2,599.8` | `202.238s` / `2,592.4` (`1.0028x`) | **`170.326s` / `3,078.1` (`0.8446x`, `-15.54%`)** | `1,963.3` / `1,929.3` / **`2,250.9`** (`0.8722x`) | **PASS** / **PASS** (`0/131,072`) |

- **Major FP8 reversal vs `pre-release 2026-11-30`:** On `v0.1.0a0-rc`, `invariant_fp8` achieves **`12/12` `0-ULP` PASS** (`0 / 462,848` combined BF16+FP8 checked tokens) and outperforms stock across **every** steady and ragged case (`4K` **`+29.55%`** steady / **`+33.44%`** ragged gen tok/s; `16K` **`+26.29%`**; and **`32K` flipped from slower `214.955s` to `-15.54%` faster `170.326s` / `+18.40%` gen tok/s**). Invariant BF16 also beats stock at `16K` (`0.9726x`) and tracks within `+0.28%..+0.79%` at `4K` and `32K`.

---

## 2. Historical `--suite quick` (`TP=1`, `2026-11-27` / `pre-release 2026-11-26` / `pre-release 2026-12-03`)

Measured on `1x NVIDIA B200` (`rl_v32`, patched `vLLM 0.32.0`, `VLLM_COMPILE` `mode=3` +
`FULL_AND_PIECEWISE` CUDA Graphs, `ignore_eos=True`, `--suite quick --check-zero-ulp`,
`invariant` at `pre-release 2026-11-27` `/tmp/vllm_20261127_q35_inv.json` and `pre-release 2026-11-26` `/tmp/vllm_20261126_final_q35_inv.json` vs `native` at `pre-release 2026-11-25` `/tmp/vllm_20261125_q35_native.json`):

| Case (`B / P / G`) | Native wall (s) | Inv `pre-release 2026-11-26` wall (s) | Inv `pre-release 2026-11-27` wall (s) | Native gen tok/s | Inv `pre-release 2026-11-27` gen tok/s | Overhead % | Ragged Inv `pre-release 2026-11-27` wall / tok/s | `B=1 == B=N` `0-ULP` | Artifacts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `bs96_p256_g256` | `2.763` | `2.976` | `2.995` | `8,894.3` | `8,204.6` | `+8.40%` | `2.640s` / `5,819.3` | **PASS** | `/tmp/vllm_20261127_q35_inv.json` |
| `bs64_p512_g4096` | `41.135` | `40.447` | **`40.275`** | `6,372.7` | **`6,508.8`** | **`-2.09%`** | **`30.884s` / `5,304.9`** (`-1.22%` vs native) | **PASS** | `/tmp/vllm_20261127_q35_inv.json` |

- **Crossover widens at `4K` generation on `pre-release 2026-11-27`:** At `bs64_p512_g4096`, `invariant` (**`40.275s` / `6,508.8 tok/s`**, `0-ULP` PASS) **beats `native`** (`41.135s` / `6,372.7 tok/s`, **`-2.09%`** wall, widened from `-1.67%` on `pre-release 2026-11-26`; ragged **`30.884s` / `5,304.9 tok/s`**, **`-1.22%`** vs native `31.265s`).
- **Short-generation `bs96_p256_g256` (`+7.71%`, improved from `+8.13%` / `+8.83%`):** Driven by prefill deterministic FP32-SIMT GDN CPR plus remaining `M=128/256` decode GEMM tails (`n2048k512`, `n4096k2048`).
- **Causal-WY (`C=64`) + FA4 PDL refresh (`2026-11-29`):** `bs96_p256_g256` improves to **`2.902s`** (`8,470.0 tok/s`, `+6.93%` vs same-day native `2.714s`, `0-ULP PASS`); `bs64_p512_g4096` measures **`40.712s`** (`6,439.0 tok/s`, `+0.68%` vs native `40.438s`; ragged **`31.665s` vs `31.834s` = `-0.53%`**, `0-ULP PASS`).
- **SM100 `MambaSpec` 3→2 physical compaction (`2026-12-02`):** Halves raw Mamba page size (`4.047 -> 2.047 MiB`, `-49.42%`), cuts hybrid `block_size` (`2,176 -> 1,152` tok, `-47.06%`), expands GPU KV blocks **`+88.95%`** (`1,358 -> 2,566`) and effective 8K concurrency **`+34.97%`** (`135.8x -> 183.3x`), and further speeds up `bs96_p256_g256` to **`2.818s`** (`8,720.3 tok/s`, `+3.84%` vs native; ragged `2.423s`, `-3.3%` vs 3-payload) and `bs64_p512_g4096` to `40.809s` (ragged **`31.691s` = `0.9955x` faster than native**, `0-ULP PASS`, `/tmp/vllm_20261202_q35_mamba2_inv.json`).
- **V2-only GDN consolidation & V1 runner retirement (`2026-12-03`):** Re-qualified on untouched `vLLM 0.32.0` (`TP=1`) with zero regression: `bs96_p256_g256` steady **`2.891s`** (`8,500.4 tok/s`, `min=2.773s`, ragged **`2.432s`**, **`0 / 1,024`** `0-ULP PASS`) and `bs64_p512_g4096` steady **`40.685s`** (`6,443.2 tok/s`, ragged **`31.606s`**, **`0 / 16,384`** `0-ULP PASS`, `/tmp/vllm_20261203_q35_v2_clean.json`).

---

## 3. Historical Long-Context Reference (`long32k`, `TP=1`)

Measured on `NVIDIA B200` (`rl_v32`, patched `vLLM 0.32.0`, `VLLM_COMPILE` `mode=3` +
`FULL_AND_PIECEWISE` CUDA Graphs, `ignore_eos=True`, `--arm both --suite long32k --check-zero-ulp`,
in pre-release history with SM100 CuTe `scalar_gate+mul` + 6-kernel fused GDN `layer_batched_resync`):

| Case (`B / P / G`) | Stock wall (s) | Inv wall (s) | Stock gen tok/s | Inv gen tok/s | Overhead % | Ragged Inv gen tok/s | `B=1 == B=N` `0-ULP` | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `bs96_p256_g256` | `2.767` | `3.011` | `8,882.4` | `8,161.7` | `+8.83%` | `5,776.5` | **PASS** (`0 / 1,024`) | `/tmp/bench_qwen35_e2e_1ae9100.json` |
| `bs64_p512_g4096` | `40.807` | `42.063` | `6,424.0` | `6,232.2` | `+3.08%` | `5,314.2` | **PASS** (`0 / 16,384`) | `/tmp/bench_qwen35_e2e_1ae9100.json` |
| `bs32_p512_g16384` | `128.721` | `128.450` | `4,073.0` | `4,081.7` | **`-0.21%`** | `3,442.7` | **PASS** (`0 / 65,536`) | `/tmp/bench_qwen35_e2e_1ae9100.json` |
| `bs16_p512_g32768` | `199.638` | `194.611` | `2,626.2` | `2,694.0` | **`-2.52%`** | `2,118.7` | **PASS** (`0 / 131,072`) | `/tmp/bench_qwen35_e2e_1ae9100.json` |

### Key Takeaways

- **Exact `0-ULP` across all contexts:** `0` token-ID mismatches and `0 / 214,016` FP32 logprob bit mismatches between `B=1` and `B=N` across `256 -> 32,768` generation lengths, re-verified `0 / 17,408` on `pre-release 2026-11-25`.
- **Prefill vs Decode crossover:** Invariant V2 decode CUDA Graphs run faster than stock native vLLM V2 (`7.88 ms` vs `8.01 ms` per step at `bs=32, KV=16K`). By `pre-release 2026-11-25`, invariant vLLM already outperforms stock vLLM at `4K` (`-1.14%`), extending to `-0.21%` at `16K` and `-2.52%` at `32K`.

---

## 4. Historical Opt-In FP8 W8A8 (`long32k`, `TP=1`, `2026-11-30`)

Historical Stage 1–3 qualification (`2026-11-30`, `additional_config.qwen35_fp8_w8a8=true`, `1x NVIDIA B200`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`; superseded by the `v0.1.0a0-rc` closeout in Section 1 and [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md)):

| Case (`B / P / G`) | `stock` Steady (wall / tok/s) | `invariant` BF16 Steady (`0-ULP`) | **`invariant_fp8` Steady (`0-ULP`)** | Ragged `stock` / `inv` / `inv_fp8` (tok/s) |
| --- | ---: | ---: | ---: | ---: |
| `bs96_p256_g256` | `2.761s` / `8,900.9` | `2.903s` / `8,464.3` (`PASS`) | **`2.725s` / `9,020.3`** (`PASS`) | `6,491.6` / `6,153.2` / **`6,801.0`** |
| `bs64_p512_g4096` | `40.382s` / `6,491.6` | `40.821s` / `6,421.8` (`PASS`) | **`36.840s` / `7,115.7`** (`PASS`, **`+9.6%`** vs stock) | `5,254.8` / `5,165.7` / **`5,564.4`** |
| `bs32_p512_g16384` | `127.376s` / `4,116.1` | `130.145s` / `4,028.5` (`PASS`) | **`127.124s` / `4,124.2`** (`PASS`) | **`3,221.3`** / `3,231.2` / `3,148.9` |
| `bs16_p512_g32768` | `207.330s` / `2,528.8` | **`203.485s` / `2,576.5`** (`PASS`) | `214.955s` / `2,439.1` (`PASS`) | `1,897.0` / **`1,926.2`** / `1,707.0` |

- `invariant_fp8` passed `0` bit mismatches across all 4 `long32k` cases and outperformed both `stock` and `invariant` BF16 at `256`, `4K` (`+9.6%` vs stock), and `16K`.
