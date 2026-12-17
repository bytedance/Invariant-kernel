<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# GLM-5.3 (744B) — Stage 4: End-to-End Pure-VeOmni FP8 RL (`8×` & `32×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | [SFT](sft.md) | **RL**.
Composable RL config layers live in [`configs/rl/README.md`](../../../configs/rl/README.md);
complete closeout Gate 1 SHA-256 receipts and per-step metrics live in
[`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md).

---

## 1. Latest `release baseline 2348c5c` `32×B200` Full 744B **32K-Response** FP8 DAPO RL (`2026-12-07`)

First full-scale **`max_response_length=32768`** (`enable_thinking=true`, `bs=64, n=8`, `ppo_max_token_len_per_gpu=69632`, `FSDP32 × EP8`, `4× vLLM TP=8+EP=8`, `enable_fsdp_offload=true`) 744B RL receipt via [`configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml`](../../../configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml) (archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json)):

- **Step-0 Gate 1 (`0-ULP`):** **`8,738,028 / 8,738,028`** bitwise-equal tokens (`source_shape=[512, 32768]`, `0` mismatches, exact matching `actor == rollout` SHA-256 `d5cfbd1f6726bada...`).
- **`3 / 3` steps EXACT `0-ULP`** (`dmax=0.0, kl=0.0, pearson=1.0`), reaching **`13.91%` steady Actor MFU** (`2.78×` higher than the 4K-response `5.01%` run below):

| Step | Tokens (`resp_len` / `clip`) | `dmax` / `kl` | `grad_norm` | `critic/score/mean` | `gen` (s) | `old_lp` (s) | `update_actor` (s) | `update_weights` (s) | `step` (s) | Actor MFU | Peak HBM (`Alloc / Resv`) |
| ---: | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `8,791,820` (`17,066.5` / `0.2969`) | **`0.0` / `0.0`** | `0.0713` | `0.7227` | `1,869.59` | `65.45` | `299.33` | `29.06` | `2,282.13` | `11.26%` | `108.24 / 145.08 GiB` |
| 2 | `6,982,245` (`13,524.9` / `0.1875`) | **`0.0` / `0.0`** | `0.0564` | **`0.8002`** | `1,653.54` | `38.60` | **`184.48`** | `29.90` | **`1,908.73`** | `13.70%` | `122.12 / 168.59 GiB` |
| 3 | `7,835,787` (`15,208.3` / `0.2598`) | **`0.0` / `0.0`** | `0.1043` | `0.7480` | `1,749.51` | `41.34` | `211.80` | `30.31` | `2,035.20` | **`14.12%`** | `122.12 / 168.59 GiB` |
| **Steady `s2..3` Mean** | `7,409,016` | **`0.0` / `0.0`** | — | `0.7741` | `1,701.53` (`86.3%`) | `39.97` | **`198.14`** | `30.10` | **`1,971.96`** | **`13.91%`** | `122.12 / 168.59 GiB` |

---

## 2. Historical Single-Node `8×B200` Tier-B (`7L, 42.6B`) End-to-End `0-ULP` FP8 RL (`2026-12-02`)

| Run | Rollout / Offload | Step 0 Gate 1 (`0-ULP`) | Steps Logged | `diff_max` / `kl` / `ppl_ratio` | Peak HBM (`alloc / resv`) | Steady Step Time |
| --- | --- | --- | ---: | --- | --- | ---: |
| `tp1_verify` | `TP=1`, `SwapAdamW` | **`65,077 / 65,077` PASS** (`0` diff) | `3 / 3` | `0.0 / 0.0 / 1.0` | `66.72 / 101.86 GiB` | `24.9–31.5s` |
| `tp8_ep8_fsdp_offload` | `TP=8 + EP=8`, `enable_fsdp_offload=true` | **`65,536 / 65,536` PASS** (`0` diff) | `2 / 2` | `0.0 / 0.0 / 1.0` | **`23.14 / 37.84 GiB`** | `37.15s` |

---

## 3. 4-Node `32×B200` Full 744B `GLM-5.3` FP8 W8A8 `0-ULP` RL (DAPO-Math-17k)

All 32-GPU runs executed `FSDP32 × EP8`, `4× vLLM TP=8 + EP=8` (`kv_cache_dtype=bfloat16`,
`VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`), `max_prompt_length=1024`, `max_response_length=4096`,
`use_kl_loss=false`, `save_freq=-1`, and `enable_fsdp_offload=true`.
Recipes: [`configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml`](../../../configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml)
and [`configs/rl/recipes/glm5_dapo_fp8.yaml`](../../../configs/rl/recipes/glm5_dapo_fp8.yaml).

### 3.1 Run Progression (`train_batch_size=32, n=8`, `2026-12-02 / 12-03`)

| Run | Precision & Optimizer | `ppo_max_token_len_per_gpu` | Load Time | Step 0 Gate 1 (`0-ULP`) | Steps | Steady `update_actor` | Steady Step | Peak HBM (`alloc / resv`) | Host RAM / Node |
| --- | --- | ---: | ---: | --- | ---: | ---: | ---: | --- | --- |
| Run v1 | FP32 `mixed_precision=true`, CPU `AdamW(foreach=True)` | `16384` (2 MBs) | `75m` (rank0 bcast) | **`872,449 / 872,449` PASS** | Gate 1 only | Host-RAM OOM (`foreach` spike) | — | — | `3.89 TiB` (hit Ray 95%) |
| Run v2 | BF16 `mixed_precision=false`, `AnyPrecisionAdamW`, `OMP=8` | `16384` (2–3 MBs) | `19.5m` (`ep_sharded_stream_load`) | **`885,549 / 885,549` PASS** | **`5 / 5`** (`0-ULP`) | `132.8–182.9s` | `285.2–349.3s` | `39.31 / 46.93 GiB` | `2.61 / 3.81 TiB` |
| **Run v3 (Final)** | **Full FP32 `mixed_precision=true` (`reduce_dtype=fp32`), FP32 `AdamW(foreach=False)`, `OMP=24`** | **`32768` (1 MB)** | **`7.1m`** (`ep_sharded_stream_load`) | **`873,838 / 873,838` PASS** | **`3 / 3`** (`0-ULP`) | **`97.1–98.7s`** (`-30%` to `-46%`) | **`255.6–263.9s`** | `69.56 / 79.73 GiB` | `3.73 / 3.81 TiB` (`0` OOM) |

### 3.2 Per-Step Trajectory — Run v3 (`32×B200`, Full FP32 Mixed Precision)

| Step | Tokens | `diff_max` | `kl` | `ppl_ratio` | `grad_norm` | `rewards/mean` | `gen` | `old_lp` | `update_actor` | `update_weights` | `step` |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | `902,646` | **`0.0`** | **`0.0`** | **`1.0`** | `0.1020` | `0.2820` | `125.13s` | `18.67s` | `323.52s` *(1st-step lazy FP32 `m/v` page-fault)* | `26.91s` | `509.28s` |
| 2 | `973,877` | **`0.0`** | **`0.0`** | **`1.0`** | `0.1224` | `0.2227` | `127.38s` | `8.55s` | **`98.69s`** | `29.07s` | **`263.86s`** |
| 3 | `830,819` | **`0.0`** | **`0.0`** | **`1.0`** | `0.1544` | **`0.4344`** | `123.54s` | `7.98s` | **`97.06s`** | `26.87s` | **`255.61s`** |

---

## 4. Post-Offload Optimization RL Verification (`7ebd90b`, `32×B200` Full 744B)

With bit-exact FSDP2 CPU-offload acceleration (`src/invariant_kernel/integrations/veomni/fsdp2_cpu_offload_opt.py`:
async flat D2H grad accumulation, CPU `AdamW(fused=True, foreach=False)` under physical-core thread scoping,
and multi-threaded MKL `clip_grad_norm_`; recorded in [`docs/optimizations/runtime_and_system.md`](../../optimizations/runtime_and_system.md)):

- **Workload:** `32×B200` `GLM-5.3-BF16` (`744B`, `bs=64, M=2, K=2, max_resp=4096, 1.77M` tokens).
- **Gate 1 (`0-ULP`):** **`1,818,180 / 1,818,180`** bitwise-equal tokens (`rollout_corr/kl = 0.0` across Steps 1–2).
- **Performance & Memory:** Steady-state `update_actor = 133.62s` (`5.01%` MFU) vs `532.0s` (`1.24%` MFU) stock (**`4.0×` speedup**), peak HBM `50.0 / 57.8 GiB`, and **`2m 24s`** warm `fast_stream_load`.
