<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# DeepSeek-V4.1-Flash — Stage 4: End-to-End Pure-VeOmni FP8 RL (`8×` & `32×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | [SFT](sft.md) | **RL**.
Composable RL config layers live in [`configs/rl/README.md`](../../../configs/rl/README.md);
model profile lives in [`configs/rl/models/deepseek_v41.yaml`](../../../configs/rl/models/deepseek_v41.yaml);
implementation contract lives in [`docs/implementation/deepseek_v41.md`](../../implementation/deepseek_v41.md).

---

## 1. Stage 4A — Single-Node `8×B200` Tier-B 6L (`182.81B` / `84.09B` Trainable) Pure-VeOmni FP8 RL

Recipe: [`configs/rl/recipes/deepseek_v41_tierb_fp8_8gpu.yaml`](../../../configs/rl/recipes/deepseek_v41_tierb_fp8_8gpu.yaml)
(`FSDP=8, EP=8`, `enable_fsdp_offload=true`, `param_offload=false`, `optimizer_offload=false`,
rollout `TP=8 + EP=8`, `kv_cache_dtype=bfloat16`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`,
`enable_prefix_caching=true`, `GATE1_MODELS["deepseek_v41"]` capture in
`src/invariant_kernel/integrations/verl/gate1.py`).

### 1.1 Verified Tier-B 6L DAPO-Math-17k Pure-Text 2-Step `0-ULP` RL (`dapo_2step_pre-release`, `EXIT_CODE=0`)

- **Gate 1 (`gate1_step0.json`):** **`gate1_passed: true`**, **`2,097,152 / 2,097,152` bitwise equal**
  (`0` mismatches, `first_mismatch: null`, shape `[256, 8192]` FP32); identical raw payload SHA-256
  `344574e88d68b4b2d11c95a4abbd414d7a82aa61a29a0a23b46e143f8b4e8605` (`8,388,608 B`) on both
  `actor_old_logprobs` and `rollout_logprobs` (`token_ids` SHA-256
  `854562d0c301facd1be9f818c703f4eb6dba133d61c24cd1a6ee16957eab3203`, `resolved_sha256`
  `3d965b809f032f34085de3cbaaacc664b1ac54a3c9cda6f392b7bc90bd0ef090`).
- **Prior bug localized by `dapo_2step_v2`:** Before `pre-release`, `dapo_2step_v2` showed `313,464 / 2,097,152`
  mismatches (`14.95%`), which bisected to `H=128` SM100 RMSNorm splitting 32-lane warps across 2 rows at
  `rows > 2048` on `indexer.k_norm`. Fixing `block_r=8, num_warps=8` (`pre-release`; see
  operational notes) brought Gate 1 directly to
  **`0 / 2,097,152`** (`100.00%` bitwise equal).

| Step | Tokens | `probs_diff_max` | `kl` / `k3_kl` | `pearson_corr` | `ppl_ratio` (`train == rollout` PPL) | `gen` (s) | `old_lp` (s) | `adv` (s) | `update_actor` (s) | `update_weights` (s) | `step` (s) | Peak Actor HBM Alloc / Resv (GiB) | CPU Mem (GB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `2,124,088` | **`0.0`** | **`0.0` / `0.0`** | **`1.0`** | **`1.0`** (`222.111084`) | `189.83` | `50.57` | `0.18` | `119.97` *(1st-step compile)* | `10.32` | `386.19` | `65.56 / 96.12` | `1,835.4` |
| **2** | `2,120,168` | **`0.0`** | **`0.0` / `0.0`** | **`1.0`** | **`1.0`** (`268.223541`) | `193.62` | **`9.23`** | `0.18` | **`51.53`** | `10.05` | **`264.64`** | `65.56 / 96.12` | `2,001.6` |

### 1.2 Verified Tier-B 6L Geo3K Multimodal 2-Step `0-ULP` RL (`geo3k_2step_pre-release`, `EXIT_CODE=0`)

- **Gate 1 (`gate1_step0.json`):** **`gate1_passed: true`**, **`524,288 / 524,288` bitwise equal**
  (`0` mismatches, `first_mismatch: null`, shape `[256, 2048]` FP32); identical raw payload SHA-256
  `2c4201132e35e507022a12b0cfdde51d862a26f78a9ea45aa7dfe32a328190b8` (`2,097,152 B`) on both
  `actor_old_logprobs` and `rollout_logprobs` (`token_ids` SHA-256
  `e7e16c8713272b2fcae2c3a0102cdea2fbee33c145bf81aeb562a93d3af1467e`).

| Step | Tokens | `probs_diff_max` | `kl` / `k3_kl` | `pearson_corr` | `ppl_ratio` (`train == rollout` PPL) | `gen` (s) | `old_lp` (s) | `adv` (s) | `update_actor` (s) | `update_weights` (s) | `step` (s) | Peak Actor HBM Alloc / Resv (GiB) | CPU Mem (GB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `591,208` | **`0.0`** | **`0.0` / `0.0`** | **`1.0`** | **`1.0`** (`503.269043`) | `93.72` | `43.25` | `0.12` | `45.52` *(1st-step compile)* | `10.02` | `208.52` | `55.74 / 80.38` | `2,341.5` |
| **2** | `592,472` | **`0.0`** | **`0.0` / `0.0`** | **`1.0`** | **`1.0`** (`506.525879`) | `63.67` | **`4.73`** | `0.12` | **`23.90`** | `9.98` | **`102.50`** | `55.80 / 89.00` | `2,017.1` |

### 1.3 Forensic Resolution of Intra-Step `actor/old_logprobs_mismatch_count` (`weight_decay=0.0` RL Guidance)

In both 6L Tier-B smoke runs above, rollout-vs-actor parity was exact **`0-ULP`** (`training/rollout_probs_diff_max = 0.0`,
`rollout_corr/kl = 0.0`, `0` rollout mismatches on both Step 1 and Step 2), yet `actor/old_logprobs_mismatch_count`
reported `524,288` (DAPO, `25%`) / `131,072` (Geo3K, `25%`, `50%` of MB1) with `actor/ppo_kl ~ 0.07` even though
`actor/grad_norm = 0.0` (6L truncated weights produce `reward = 0.0` -> `adv = 0.0`). Forensic MB0 -> MB1 bisection
proved **zero bugs in FSDP2, FP8 caches, or invariant kernels**: `configs/rl/base.yaml` inherits decoupled
`AdamW(weight_decay=0.01, lr=3e-6)`, which multiplies 42 live FP32 `hc_*`/`attn_sink` parameters by
`(1 - 3e-8)` (`1 FP32 ULP`) during MB0's `optimizer.step()` even when `grad == 0`, cascading through MoE
Top-6/384 discrete router tie boundaries (`0/64 -> 61/64` tokens flipped across L0..L5, `D_KL = +0.1548`).
Setting `actor_rollout_ref.actor.optim.weight_decay=0.0` eliminates this intra-step drift completely (documented in
operational notes).

---

## 2. Stage 4B — `32×B200` Full 40L (`748.98B`) Pure-VeOmni FP8 `0-ULP` RL

Full `4×8 = 32×B200` Pure-VeOmni FP8 W8A8 (`invariant_veomni_fp8`) RL on official 40L
`deepseek-ai/DeepSeek-V4.1-Flash-1214` weights (`FSDP=32 × EP=8`, `enable_fsdp_offload=true`,
`keep_dense_unsharded_after_forward=false` saving `+12.77 GiB` HBM headroom, `4× vLLM TP=8 + EP=8`,
`VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `gmu=0.80`, `T_mb=32768`, `train_batch_size=64, n=8`,
`actor_rollout_ref.actor.optim.weight_decay=0.0`, `lr=3e-6`) **PASSED `2/2` steps on BOTH DAPO-Math-17k
(pure text) and Geo3K (multimodal, frozen 32L ViT + trainable Aligner)** with **exact `0-ULP` parity**
both pre- and post-optimizer refit + `sleep(level=2)`/wake, **`exit_code=0`**, **`0` OOMs**, and **`0`
aborted trajectories** (wall time: DAPO `39m50s`, Geo3K `33m46s`).

### 2.1 Verified Stage 4B Gate 1 & SHA-256 Receipts (`32×B200` Full 40L)

| Recipe & Run | `exit_code` | `launch_id` | `resolved_sha256` | Step 1 Gate 1 (`gate1_step0.json`) | Step 1 `actor == rollout` SHA-256 (`token_ids`) | Step 2 Post-Refit Gate 1 |
| --- | ---: | --- | --- | --- | --- | --- |
| [`deepseek_v41_dapo_fp8_32gpu.yaml`](../../../configs/rl/recipes/deepseek_v41_dapo_fp8_32gpu.yaml) (`dapo_2step_pre_release`) | **`0`** | `20261223T010641Z-bed84a145d` | `f1c14f076314500915b5dbf646c949c974009ffb4d231fb92d7951e3bc02b1b8` | **`1,265,275 / 1,265,275`** (`mm=0`, `[512, 8795]`) | `0c15adf5b0b12b0e831002fb2ff9991d29e78d09a1c12132e735b8f6ce1e81fa` (`5,061,100 B`; `7d15a52d...`) | **`mm=0.0`**, `diff_max=0.0`, `kl=0.0`, `k3_kl=0.0`, `ppl_ratio=1.0`, `chi2=0.0` (`1,199,224` toks) |
| [`deepseek_v41_geo3k_fp8_32gpu.yaml`](../../../configs/rl/recipes/deepseek_v41_geo3k_fp8_32gpu.yaml) (`geo3k_2step_pre_release`) | **`0`** | `20261223T014829Z-bb79ccf010` | `62049b018d629710622b322f35014e4e65210b55ca9359cbb896280678d9c1d9` | **`479,697 / 479,697`** (`mm=0`, `[512, 2048]`) | `59558092587c991883085998e5494e0204d9c6b09444c8df87b91037840cd082` (`1,918,788 B`; `cdf209a0...`) | **`mm=0.0`**, `diff_max=0.0`, `kl=0.0`, `k3_kl=0.0`, `ppl_ratio=1.0`, `chi2=0.0` (`568,876` toks) |

### 2.2 Stage 4B Per-Step RL Health, Timings & Peak HBM/RAM (`32×B200` Full 40L)

| Run / Step | Tokens | `probs_diff_max` | `rollout_corr/kl` | `actor/ppo_kl` | `grad_norm` | `critic/score` | `resp_len` (`mean`/`max`) | `gen` / `old_lp` / `upd_actor` / `upd_wts` / **`step`** (s) | Actor HBM (`alloc`/`resv`) | Telemetry Peak HBM / Host RAM |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | ---: | ---: |
| **DAPO Step 1** | `1,315,227` | **`0.0`** | **`0.0`** | `0.00146` | `0.0651` | `0.7750` | `2,471` / `8,795` | `154.24` / `29.39` / `58.42` / `24.40` / **`279.81s`** | `99.22 / 114.40 GiB` | `157.06 / 178.35 GiB` |
| **DAPO Step 2** | `1,199,224` | **`0.0`** | **`0.0`** | `0.00148` | `0.0608` | `0.7697` | `2,239` / `8,259` | `160.76` / **`6.27`** / **`32.84`** / `23.73` / **`223.95s`** | `99.22 / 116.97 GiB` | `2,504.7 / 3,904.8 GiB` RAM |
| **Geo3K Step 1** | `614,801` | **`0.0`** | **`0.0`** | `0.00223` | `0.1380` | `0.7490` | `937` / `2,048` | `122.63` / `25.75` / `69.31` / `23.49` / **`254.88s`** | `53.22 / 68.90 GiB` | `160.29 / 178.35 GiB` |
| **Geo3K Step 2** | `568,876` | **`0.0`** | **`0.0`** | `0.00199` | `0.1247` | **`0.8135`** | `845` / `2,048` | `92.53` / **`3.58`** / **`35.97`** / `23.45` / **`155.92s`** | `53.22 / 68.90 GiB` | `2,496.1 / 3,904.8 GiB` RAM |

- **Steady-state efficiency & headroom:** Steady-state `old_log_prob` runs in **`3.58–6.27s`**, `update_actor` in **`32.84–35.97s`**, and `update_weights` in **`23.45–23.73s`**, leaving **`+18–21 GiB`** GPU HBM headroom and **`+1.4 TiB`** Host RAM headroom on every node.
- **Archive:** [`experiments/2026-12-23_deepseek_v41_onboarding/report.md`](../../../experiments/2026-12-23_deepseek_v41_onboarding/report.md).
