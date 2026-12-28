<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# GLM-5.3 (744B) — Stage 4: End-to-End Pure-VeOmni FP8 RL (`8×` / `32×` / `64×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | [SFT](sft.md) | **RL**.
Composable RL config layers live in [`configs/rl/README.md`](../../../configs/rl/README.md);
complete raw logs, Gate 1 SHA-256 receipts, and per-step metrics live in
`experiments/2026-12-02_glm53_onboarding_and_rl/report.md`,
`experiments/2026-12-06_glm5_pure_fp8/summary.md`
(`summary.json`), and
`experiments/2026-12-07_glm5_pure_fp8_64gpu/summary.md`
(`summary.json`).

---

## 1. Latest `v0.1.0a0-rc` `32×B200` Full 744B **32K-Response** FP8 DAPO RL (`2026-12-07`)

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

## 4. Post-Offload Optimization RL Verification (`32×B200` Full 744B)

With bit-exact FSDP2 CPU-offload acceleration (`src/invariant_kernel/integrations/veomni/fsdp2_cpu_offload_opt.py`:
async flat D2H grad accumulation, CPU `AdamW(fused=True, foreach=False)` under physical-core thread scoping,
and multi-threaded MKL `clip_grad_norm_`; recorded in [`docs/optimizations/runtime_and_system.md`](../../optimizations/runtime_and_system.md)):

- **Workload:** `32×B200` `GLM-5.3-BF16` (`744B`, `bs=64, M=2, K=2, max_resp=4096, 1.77M` tokens).
- **Gate 1 (`0-ULP`):** **`1,818,180 / 1,818,180`** bitwise-equal tokens (`rollout_corr/kl = 0.0` across Steps 1–2).
- **Performance & Memory:** Steady-state `update_actor = 133.62s` (`5.01%` MFU) vs `532.0s` (`1.24%` MFU) stock (**`4.0×` speedup**), peak HBM `50.0 / 57.8 GiB`, and **`2m 24s`** warm `fast_stream_load`.

---

## 5. Certified Pure-FP8 32K DAPO RL (precision-hardened at `pre-release`)

From `experiments/2026-12-06_glm5_pure_fp8/summary.md`
and `summary.json`
(`32×B200`, `FSDP=32, EP=8`, `4× vLLM TP=8`, `configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml`,
`DAPO-Math-17k`, `32K` max response, `train_batch_size=64, n=8, ppo_mini_batch_size=32`):

| Metric | RL v5 | Pure-FP8 Certified | Delta / Verdict |
| --- | ---: | ---: | --- |
| Status & Gate 1 (`0-ULP`) | `2/2` (`8,633,709 / 8,633,709`) | **`2/2` PASS (`rc=0`, `8,705,664 / 8,705,664`, SHA `71fea1ec...`)** | Exact **`0-ULP`** (`diff_max=0.0, kl=0.0, ppl_ratio=1.0`) |
| Step 1 `update_actor` (`ms/tok`, MFU) | `441.00 s` (`0.05076`, `10.33%`) | **`267.03 s`** (`0.03048`, **`12.75%`**) | **`1.65x`** (`-39.5%`, `+2.42 pp` MFU) |
| Step 2 `old_log_prob` / `update_actor` | `38.34 s` / `213.56 s` (`11.78%`) | **`27.18 s`** / **`195.24 s`** (**`12.61%`**) | **`1.41x`** `old_lp`, **`1.09x`** actor (combined 2-step **`1.42x`**, `-192.30 s`) |
| Peak HBM (`alloc / resv`) | `112.40 / 152.24 GiB` | **`115.23 / 141.77 GiB`** (`+0.00 GiB` s1→s2) | **`-10.47 GiB`** resv, `0` OOM retries, `0` `CheckpointError`s |
| Runtime & reward health | `0.7332 -> 0.7732` | **`0.7160 -> 0.7896`** (`32/32` `_PosixVmmSymmHandle` SymmP2P, `gpu_l2_cache=False`, `150/150` CPU L1) | Healthy convergence; Step-2 `grad_norm=0.06016` (`0` warnings) |

- **Post-audit precision hardening:** Following a single Step-1 MB1 non-finite `grad_norm` skip (MB0 stepped cleanly; Step 2 ran `0` warnings), `pre-release` lowered backward-only UE8M0 `FP8_BWD_SCALE_FLOOR = 1e-12` (keeping Pass-1 forward untouched at `1e-4` for `0-ULP`), added `Inf`/`NaN` guards to `_fp8_ep_quant_pack_dx_active_kernel`, and restored default `bf16_reduce_scatter_fp32_groups=False` so FP32 router/indexer/norm groups keep full FP32 ReduceScatter.

---

## 6. 8-Node `64×B200` Full 744B Pure-FP8 v2 DAPO-32K RL Gate 1

From `experiments/2026-12-07_glm5_pure_fp8_64gpu/summary.md`
and `summary.json`
(`8×8 = 64×B200`, `FSDP=64, EP=8`, `8× vLLM TP=8 + EP=8`, `configs/rl/recipes/glm5_dapo_fp8.yaml`,
`resolved_sha256: 24c58883a61100b2...`, `DAPO-Math-17k`, `32K` max response, `train_batch_size=64, n=8, ppo_mini_batch_size=32, ppo_max_token_len_per_gpu=81920`):

| Scale & Run | Topology | Refit `#0` | Step 0 Gate 1 (`0-ULP`) | Actor == Rollout SHA-256 | Step-0 `update_actor` Finding & Resolution |
| --- | --- | ---: | --- | --- | --- |
| **`8×8×B200` (`64` GPUs) Pure-FP8 v2** | `FSDP=64, EP=8` + `8× vLLM TP=8` | `16.49 s` (`150/150` CPU L1, `gpu_l2=0`, `bf16_rs_fp32_groups=0`) | **`8,797,873 / 8,797,873` PASS** (`0` mismatches, `512 × 32,768`) | **`95a95181a49e6527...`** | Localized `12.05 GiB` `sorted_dx` OOM (`m_total > _STREAM_MAX_SAVE_UNIQ_TOKENS = 524,288` dropping `fc1_end_w` → `8×` worst-case `t_pad_cap` + `58.75 GiB` fragmentation); resolved by raising `_STREAM_MAX_SAVE_UNIQ_TOKENS = 655,360` + `actual_recv_slots` `t_pad_cap_override` fallback (operational notes). |
