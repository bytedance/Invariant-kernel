<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Benchmarks Overview (Per-Model 4-Stage Records)

This directory is the single source of truth for artifact-verified performance,
memory, Roofline, and end-to-end RL numbers across the repository's supported models,
organized along the five-stage gated pipeline
(stored across four per-model record files: **Kernel**, **Inference**, **SFT (3A + 3B)**, and **RL**):

> **Revision labels:** the public git history starts at `v0.1.0a0`; the internal development
> history before it is not published. Measurements are therefore labeled `v0.1.0a0-rc` (the
> 2026-12-07/08 release-candidate tree that became `v0.1.0a0`) or `pre-release <date>` (earlier
> internal builds) instead of commit hashes.


1. **Stage 1 — Kernel (`kernel.md`)**: Kernel-boundary latency vs open-source
   baselines (`FA4`, `FlashInfer`, `Liger`, `FLA`, `FlashQLA`, `SonicMoE`,
   `cuBLAS`), peak HBM, `+1` eligibility, and B200
   Roofline efficiency (see [Kernel campaign record](../runbooks/kernel-benchmark-campaign.md)
   and [SM100 Roofline guide](../runbooks/sm100-roofline-stopping-criteria.md)).
2. **Stage 2 — Standalone Inference (`inference.md`)**:
   Roofline-screened `TP/EP` vLLM rollout throughput, `0-ULP` parity, and
   fine-grained bottleneck audits decoupled from RL orchestration.
3. **Stage 3A & 3B — Two-Phase Standalone SFT (`sft.md`)**:
   Single-node reduced-layer SFT (**Stage 3A**, optimizing `6N` MFU toward `~30%` `@2,250 TFLOPS`
   and calibrating full-model Roofline parameters) followed by full-model multi-node SFT
   (**Stage 3B**, hard gate **`6N MFU >= 13%` `@2,250 TFLOPS`** before RL), with FSDP2 × EP
   hiding knees and pure-GPU `--profile-breakdown` bottleneck audits (see
   [Standalone SFT & Inference runbook](../runbooks/standalone-sft-and-inference-benchmarks.md)).
4. **Stage 4 — End-to-End RL (`rl.md`)**: Multi-arm pure-VeOmni RL trajectories,
   step-time breakdowns, peak HBM, reward stability, and full-trajectory `0-ULP`
   rollout-training parity (linking [`experiments/`](../../experiments/README.md)
   and [`configs/rl/`](../../configs/rl/README.md)).

> **Claim boundary rule:** Evidence earned at one stage does not upgrade claims
> at a higher stage (see [`docs/README.md`](../README.md) and [Testing tiers](../testing.md)).
> All numerical tables below and in per-model files are transcribed verbatim
> from immutable raw artifacts.

---

## 1. Per-Model × 4-Stage Navigation (Release Baseline, `2026-12-07/08`)

The repository tracks five model benchmark directories covering **Gemma 4 (`26B-A4B-it`)**, **Qwen3.5 (`35B-A3B`)**, **Qwen3.8 (`Flash-Next`)**, **Qwen4-35B-A3B**, and **GLM-5.3 (`744B`)**.
The unified `v0.1.0a0-rc` (`2026-12-07/08`) release baseline (archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../experiments/2026-12-08_five_model_release_closeout/summary.json)) spans **`39/39` enabled `--tier fast` kernel families** across all five models (`5,558` completed cells, `93.31%` `lat_ok`, `96.02%` `mem_ok`, `ratio = T_invariant / T_baseline` `< 1.0` faster; `48` upstream `quack 0.6.5` `V=154880` fails + `2` pre-existing `partial_validation` cells exceeding `16 GiB`) + **`12/12` `+1` canaries PASS (`87/87` pairs)**, **`37/37` standalone vLLM serving `0-ULP` case-arms PASS** (`0 / 1,210,368` FP32 logprob bit diffs), standalone VeOmni SFT sweeps (`8×` and `32×B200`), and completed end-to-end RL trajectories across all five models (**`0-ULP` at every step**; Gemma 4 RL verified on `pre-release`).
Historical cross-model baselines remain preserved inside each per-model file (`2026-11-28`, `2026-11-25`, and `2026-11-18` Gemma 4 `--tier full` release certification). Short commit SHAs such as `v0.1.0a0-rc`, `pre-release`, `pre-release 2026-11-28`, `pre-release 2026-11-25`, and `pre-release 2026-11-18` denote the pre-release qualification snapshot commits recorded in the provenance receipts (`experiments/` and `summary.json`) prior to cutting the squashed public release history.

| Model | Stage 1: Kernel vs OSS (`--tier fast`, `v0.1.0a0-rc`) | Stage 2: Standalone vLLM Inference (`v0.1.0a0-rc`) | Stage 3A+3B: Standalone VeOmni SFT (`v0.1.0a0-rc`) | Stage 4: End-to-End RL (`v0.1.0a0-rc` + Archives) |
| --- | --- | --- | --- | --- |
| **Qwen3.5-35B-A3B** | [qwen35/kernel.md](qwen35/kernel.md) (`9/9`, `1,230` cells: **`93.98%`** `lat_ok`, **`99.84%`** `mem_ok`, `moe` **`128/128 (100%)`**, `gdn` vs `fla_gdn` **`47/48 (97.9%)`**, `attention` **`86.4%`**, `3/3` `+1` PASS) | [qwen35/inference.md](qwen35/inference.md) (`TP=1`, `0/462,848` `0-ULP` PASS: FP8 beats stock across `bs96..32K` **`0.772x–0.845x`** [`4K` `-22.8%`, `32K` **`-15.5%`**]; BF16 `16K` **`0.973x`**) | [qwen35/sft.md](qwen35/sft.md) (`8×B200`: FP8 beats BF16 at all 5 lengths `4K..256K` — `256K@256K` **`32,570.3 ms` (`8,048.6 tok/s/GPU`, `29.45%/36.82%` 6N / `39.27%/49.09%` 8N)**, `4K@64K` **`25,796.2 tok/s/GPU`** [`+62.8%` vs native]) | [qwen35/rl.md](qwen35/rl.md) (50-step 3-arm Geo3K: `inv` **`50/50` `0-ULP`**, **`79.58s`**, `last10 0.9037`; `inv_fp8` **`50/50` `0-ULP`**, **`74.00s`** [`-16.9%` vs nat], `last10 0.9046`; `native` `89.01s`, `kl->24.02` collapse `0.7095`; + archived 100-step suites) |
| **Qwen3.8-Flash-Next** | [qwen38/kernel.md](qwen38/kernel.md) (`11/11`, `1,345` cells: **`93.31%`** `lat_ok`, **`96.95%`** `mem_ok`, `qsa` **`69/69 (100%) <= 1.00`**, `linear` **`94.6%`**, `gdn` vs `fla_gdn` **`45/48 (93.8%)`**, `moe` **`95.5%`**, `3/3` `+1` PASS) | [qwen38/inference.md](qwen38/inference.md) (`TP=4` `long32k`, `0/428,032` `0-ULP` PASS: FP8 beats stock through `16K` **`0.856x` (`bs96`) / `0.841x` (`4K`) / `0.904x` (`16K`)**, `32K` `1.040x`; BF16 `quick 4K` **`0.979x`**) | [qwen38/sft.md](qwen38/sft.md) (`8×B200` `EP=8`: `4K@16K` FP8 **`2,228.0 ms` (`7,353.6 tok/s/GPU`, `13.64%` 6N)**; `4K@32K` **`4,527.6 ms` (`7,237.4 tok/s/GPU`, `13.42%` 6N)**; offload `4K/32K@65K`; + `32×B200` `6,398.8 tok/s/GPU`) | [qwen38/rl.md](qwen38/rl.md) (`8×B200` Geo3K: `native_veomni` OOMs at Step 1; 10s BF16 **`73.65s`** [`-40.0%` vs `pre-release 2026-11-26`], 10s FP8 **`69.71s`**, **30s FP8 `61.18s`** [`-45.1%` vs earlier Invariant BF16 `pre-release 2026-11-24` `111.49s`, `last10 0.8592`, pk `0.9395`, `50/50` combined `0-ULP`]; + 100s archive & 8K DAPO) |
| **Qwen4-35B-A3B** | [qwen4_35b/kernel.md](qwen4_35b/kernel.md) (`6/6`, `863` cells: **`85.75%`** `lat_ok`, **`96.52%`** `mem_ok`, `moe` **`128/128 (100%)`**, `qsa` **`65/68 (95.6%)`**, `gdn` vs `fla_gdn` **`47/48 (97.9%)`**, `3/3` `+1` PASS) | [qwen4_35b/inference.md](qwen4_35b/inference.md) (`TP=1`, `0/34,816` `0-ULP` PASS: FP8 beats stock **`0.723x` (`bs96`, `-27.7%`) / `0.778x` (`4K`, `-22.2%`)**; BF16 **`0.928x` / `0.951x`**) | [qwen4_35b/sft.md](qwen4_35b/sft.md) (`8×B200` `FSDP=8, EP=1`: `native` OOMs at `4K/32K`; `4K@65K` **`18,849.0 tok/s/GPU`** [`17.49%` 6N, `85.56 GiB`], `32K@65K` FP8 **`15,984.8 tok/s/GPU`** [`15.02%` 6N]) | [qwen4_35b/rl.md](qwen4_35b/rl.md) (`8×B200` 10-step 3-arm Geo3K: BF16 **`10/10` `0-ULP`**, **`104.09s`** [`2.21×` vs nat `230.49s`]; FP8 **`10/10` `0-ULP`**, **`101.21s`** [`2.28×`], `-9.4 GiB` resv HBM; + 100-step 5-arm archive) |
| **Gemma 4 26B-A4B-it** | [gemma4/kernel.md](gemma4/kernel.md) (`11/11`, `1,784` cells: **`98.54%`** `lat_ok`, **`94.39%`** strict, **`92.10%`** `mem_ok`, `moe` **`128/128 (100%)`**, `linear` **`98.8%`**, `attention` **`56/59 (94.9%)`** [0 timeouts], `rms_norm` **`99.3%`** [`2` pv], `3/3` `+1` PASS; + `pre-release 2026-11-18` `--tier full`) | [gemma4/inference.md](gemma4/inference.md) (`TP=1` `long32k`, `0/214,016` `0-ULP` PASS: steady `4K..32K` within `+0.34%..+2.47%` [`1.003x–1.025x`], beats stock ragged **`0.998x` (`4K`) / `0.956x` (`16K`) / `0.969x` (`32K`)**) | [gemma4/sft.md](gemma4/sft.md) (`8×B200` varlen: `4K@64K` **`22,462.3 tok/s/GPU`** [`2,917.6 ms`, `25.00%` 6N], `32K@64K` **`16,052.9`**, `64K@131K` **`12,371.7`**; **NEW** `native` `4K@32K` proves **`4.17×`** speedup & **`-108.55 GiB`** alloc) | [gemma4/rl.md](gemma4/rl.md) (`8×B200` `invariant_hf` 10-step Geo3K: **`10/10` `0-ULP`**, **`685,817`** Step-0 tokens, **`66.33s/step`** [`1,095.7 tok/s/GPU`], `90.6/107.4 GiB`, reward `0.5480 -> 0.7969` [pk `0.8768@s9`]) |
| **GLM-5.3 (744B)** | [glm5/kernel.md](glm5/kernel.md) (`2/2` enabled, `336` cells: **`82.44%`** `lat_ok`, **`97.92%`** `mem_ok` [`48` upstream `quack 0.6.5` `V=154880` fails]; + dedicated GPU MLA+DSA v5, `IndexShare`, router/RoPE & 2-SM EP P2P suites) | [glm5/inference.md](glm5/inference.md) (Tier-B `TP=8` FP8 ragged **`0.948x` (`bs96`) / `0.986x` (`4K`)**, steady `+2.50%`; **Full 744B `TP=8+EP=8`** standalone `0-ULP` PASS `0/1,024`) | [glm5/sft.md](glm5/sft.md) (Tier-B `8×B200` FP8 **`21,075.6 tok/s/GPU`** [`30.79%` 6N]; **Full 744B `32×B200` FP8 `32K@65K` `45.55s`** [`1,438.65 tok/s/GPU`, **`17.90% / 22.38%` 6N** on real DAPO-17k]) | [glm5/rl.md](glm5/rl.md) (`32×B200` Full 744B 32K-response FP8 DAPO RL: **`8,738,028/8,738,028`** Step-0 `0-ULP` SHA-256 PASS, **`3/3` `0-ULP`**, **`13.91%`** steady Actor MFU; + 4K-response & Tier-B archives) |

*\*Note on Stage 1 `partial_validation` cells (`2` cells): both are pre-existing `gemma4_rms_norm` `524288 F+B` cells exceeding `max_output_bytes = 16 GiB` (both `candidate_faster`).*

---

## 2. Hardware, Runtime Stack & Cache Pins

- **Hardware:** `8× NVIDIA B200` (SM100, `148 SMs`, `178.35 GiB` usable HBM3e/GPU; multi-node runs use `4 × 8 × B200` over `400 Gb/s` RoCEv2 IB). Primary BF16 dense Tensor Core peak: **`2,250 TFLOPS`** (reference: **`1,800 TFLOPS`**).
- **Runtime & package pins:** Canonical Python `3.12` `.venv` virtualenv (labeled `rl_v32` in pre-release benchmark receipts) bootstrapped via [`tools/init_rl_node.sh`](../../tools/init_rl_node.sh); PyTorch, vLLM `0.32.0` (`VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`), VeRL, VeOmni, FA4, CuTe DSL, QuACK, and FlashInfer pins live in [`docs/environment.md`](../environment.md).
- **Persistent NVMe compile cache:** Node-local SSD/NVMe cache root (`--cache-root`) populated by [`tools/precompile_kernels.py`](../../tools/precompile_kernels.py).

---

## 3. B200 (SM100) Roofline Reference Methodology

All kernel Roofline figures use decimal SI units (`1 GB = 10^9 B`, `1 TB/s = 10^12 B/s`,
`1 TFLOP/s = 10^12 FLOP/s`), minimum algorithmic bytes/FLOPs (`1 MAC = 2 FLOPs`), and Cold-L2
eviction sweeps (`265 MB` read-only FP32 flush before prefill/training; hot L2 with rotated copies on decode). Authoritative
B200 hardware ceilings (HBM3e, BF16 Tensor Core, FP32 SIMT, L2, NVLink 5), equations, and stopping
criteria live in [`docs/runbooks/sm100-roofline-stopping-criteria.md`](../runbooks/sm100-roofline-stopping-criteria.md).

---

## 4. Exact `6N` MFU vs `8N` HFU Accounting

`compute_active_flops_per_token` in
[`tools/bench_veomni_train_standalone.py`](../../tools/bench_veomni_train_standalone.py)
derives every dimension dynamically from each checkpoint's `config.json` and evaluates
every `(seq_len, tokens_per_gpu)` sweep point using its own `seq_len` and packed
sequence partition:

- **Active parameter boundary:** Includes all active per-token linear/conv projections
  (attention/GDN/QSA projections, routed top-`k` MoE + router + shared experts, parallel
  dense MLP, gated residual, dense PLE projections, and `lm_head`). Strictly **excludes**
  token embedding gathers (`embed_tokens`) and frozen sparse PLE n-gram lookup tables
  (`ngram_embedding`, e.g., Qwen3.8's `~51.2B` frozen table).
- **Effective FLOPs/token (`6N` MFU):**
  - Trainable active linear/conv projections: `6 * N_trainable` (`2N` fwd + `4N` bwd),
    plus `2 * N_fwd_only` for discrete forward-only QSA indexer projections.
  - Attention core: exact causal `(q, k)` pair count `12 * H_q * D * avg_causal_kv_len`
    (`4` fwd + `8` bwd per attended pair) — full causal `(S + 1) / 2` for FA4,
    window-capped (`sliding_window=1024`) for Gemma 4 SWA, and budget-capped
    (`indexer_budget=2048`, `indexer_compress_ratio=4`) for Qwen3.8 QSA plus
    forward-only compressed indexer scores (`2` FLOPs/dot).
  - GDN recurrence: strictly `O(1)` in `seq_len` (`15 * H_v * d_k * d_v` per
    linear-attention layer).
- **Hardware FLOPs/token (`8N` HFU with `grad_ckpt=True`):** Accounts for activation
  recomputation during backward (`8 * N_trainable + 4 * N_fwd_only`, `4/3x` attention/GDN
  core, `2x` forward-only QSA indexer — `1.333x` for Qwen3.5 / Gemma 4 and
  `1.334x–1.335x` for Qwen3.8). Equals `6N` (`1.000x`) when `--no-grad-ckpt`.
- **Precision & offload hygiene:** Runs directly under VeOmni FSDP2
  `MixedPrecisionConfig(enable=True)` without an outer `torch.autocast` wrapper, and
  defaults to `--no-async-activation-offload` (`enable_async_activation_offload=False`)
  unless explicitly enabled at `64K+` near HBM ceiling.

### Per-checkpoint active parameters & `config.json` FLOPs/token (`grad_ckpt=True`)

| Model Profile | Checkpoint | Active Params (excl. embed & frozen PLE) | Layer Schedule | `seq_len` | Eff GFLOPs/tok (`6N`) | HW GFLOPs/tok (`8N`) | Breakdown (Lin / Attn / GDN) |
| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |
| `qwen35` | `Qwen3.5-35B-A3B` | `2.9463 B` (`2,946,252,800`) | `30 GDN + 10 Full` | `4096` | `18.9203` | `25.2271` | `17.678 / 1.007 / 0.236` |
| `qwen35` | `Qwen3.5-35B-A3B` | `2.9463 B` | `30 GDN + 10 Full` | `32768` | `25.9668` | `34.6223` | `17.678 / 8.053 / 0.236` |
| `qwen35` | `Qwen3.5-35B-A3B` | `2.9463 B` | `30 GDN + 10 Full` | `65536` | `34.0198` | `45.3598` | `17.678 / 16.106 / 0.236` |
| `qwen35` | `Qwen3.5-35B-A3B` | `2.9463 B` | `30 GDN + 10 Full` | `131072` | `50.1259` | `66.8346` | `17.678 / 32.213 / 0.236` |
| `qwen35` | `Qwen3.5-35B-A3B` | `2.9463 B` | `30 GDN + 10 Full` | `262144` | `82.3382` | `109.7843` | `17.678 / 64.425 / 0.236` |
| `qwen38` | `Qwen3.8-Flash-Next` | `6.6703 B` (`6,670,254,080`) | `36 GDN + 12 QSA` | `4096` | `41.7337` | `55.6753` | `39.943 / 1.366 / 0.425` |
| `qwen38` | `Qwen3.8-Flash-Next` | `6.6703 B` | `36 GDN + 12 QSA` | `8192` | `41.9667` | `55.9902` | `39.943 / 1.599 / 0.425` |
| `qwen38` | `Qwen3.8-Flash-Next` | `6.6703 B` | `36 GDN + 12 QSA` | `32768` | `42.1745` | `56.2924` | `39.943 / 1.807 / 0.425` |
| `gemma4` | `gemma-4-26B-A4B-it` | `3.8218 B` (`3,821,830,144`) | `25 SWA + 5 Full` | `4096` | `25.0390` | `33.3854` | `22.931 / 2.108 / 0.000` |
| `gemma4` | `gemma-4-26B-A4B-it` | `3.8218 B` | `25 SWA + 5 Full` | `32768` | `32.2229` | `42.9639` | `22.931 / 9.292 / 0.000` |
| `gemma4` | `gemma-4-26B-A4B-it` | `3.8218 B` | `25 SWA + 5 Full` | `65536` | `40.2858` | `53.7144` | `22.931 / 17.355 / 0.000` |
