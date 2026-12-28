<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.8-Flash-Next — Stage 4: End-to-End RL (`8xB200` & `32xB200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | [SFT](sft.md) | **RL**.
Composable RL config layers live in [`configs/rl/README.md`](../../../configs/rl/README.md);
multi-node bootstrap and launch steps live in [`docs/runbooks/second-machine-rl-quickstart.md`](../../runbooks/second-machine-rl-quickstart.md).

---

## 1. Latest `v0.1.0a0-rc` `8×B200` Geo3K RL (BF16 10-Step + FP8 10-Step & 30-Step, `2026-12-07`)

Executed on `8x NVIDIA B200` (`FSDP=8 + EP=8`, rollout `TP=4 × 2`, `bs=32, n=8, mb=16`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `SwapAdamW`; 3 Step-0 Gate 1 binary SHA-256 receipts archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json)):

| Run & Arm (`v0.1.0a0-rc`) | Steps (`0-ULP`) | Step-0 Gate 1 Tokens (`SHA-256`) | Max `dmax` / Max `kl` | `Step 1` (`step / gen / old / act / w`) | Steady `s2..N` `step_s` (`gen / old / act / w`) | Peak HBM (`Alloc / Resv` GiB) | Reward (`s1 -> s_end` \| `Last-10` \| Peak) |
| --- | ---: | ---: | --- | --- | --- | ---: | --- |
| 10-step `invariant_veomni` (BF16) | **`10` (`10/10`)** | **`305,669`** (`d7b17033...`, PASS) | **`0.0` / `0.0`** | `177.96` (`54.12 / 52.54 / 44.28 / 7.05`) | **`73.65s`** (`28.78 / 6.53 / 31.22 / 6.90`) | `138.42 / 157.23` | `0.6574 -> 0.7977` \| — \| `0.8617@s3` |
| 10-step `invariant_veomni_fp8` | **`10` (`10/10`)** | **`307,809`** (`38757906...`, PASS) | **`0.0` / `0.0`** | `123.91` (`43.79 / 15.54 / 38.57 / 6.84`) | **`69.71s`** (`28.51 / 5.98 / 28.19 / 6.81`) | `137.92 / 157.57` | `0.6676 -> 0.8180` \| — \| `0.8383@s3` |
| **30-step `invariant_veomni_fp8`** | **`30` (`30/30`)** | **`288,662`** (`ef4d96a6...`, PASS) | **`0.0` / `0.0`** | `98.77` (`26.01 / 15.28 / 31.23 / 6.59`) | **`61.18s`** (`23.41 / 4.97 / 25.57 / 7.00`) | **`137.53 / 157.77`** | **`0.6848 -> 0.8250`** \| **`0.8592`** \| **`0.9395@s19`** |

- **Massive `-40.0%` to `-45.1%` end-to-end RL speedup + first Qwen3.8 FP8 RL record:** Across all **`50/50`** combined steps (`902,140` Step-0 binary-verified tokens), `dmax=0.0, kl=0.0, pearson=1.0` held identically. Steady BF16 step time dropped **`-40.0%` (`1.67×`)** vs `pre-release 2026-11-26` (`122.69s -> 73.65s`), and 30-step FP8 dropped **`-45.1%` (`1.82×`)** vs archived 100-step BF16 `pre-release 2026-11-24` (`111.49s -> 61.18s`, `2.01×` vs `pre-release 2026-11-26`) with `20.6 GiB` HBM headroom (`157.77 / 178.35 GiB`).

---

## 2. Historical `8xB200` Geo3K Verification (`2026-11-26`) & 100-Step Archive

Executed on `8x NVIDIA B200` (`FSDP=8 + EP=8`, `enable_async_activation_offload=False`, rollout `TP=4 x 2`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `SwapAdamW` CPU offload) using [`configs/rl/recipes/qwen38_geo3k_8gpu.yaml`](../../../configs/rl/recipes/qwen38_geo3k_8gpu.yaml) (`arm=invariant_veomni`, `train_batch_size=32`, `ppo_mini_batch_size=16`, `rollout.n=8`, `max_prompt_length=1024`, `max_response_length=2048`, `kl_loss_coef=0.0`, git `pre-release 2026-11-26`, raw log `/tmp/q38_geo3k_20261126_2step.log`):

| Step | `probs_diff_max` / `kl` / `ppl_ratio` / `pearson` | `step` (s) | `gen` (s) | `old_log_prob` (s) | `update_actor` (s) | `update_weights` (s) | Peak HBM Alloc / Res (GiB) | Tokens (`tok/s/GPU`) | Reward / Val Metrics |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **1** (warmup) | **`0.0` / `0.0` / `1.0` / `1.0`** | `168.18` | `46.92` | `38.33` | `56.43` | `10.97` | `137.90 / 159.08` | `355,772` (`264.4`) | `critic/score 0.6758` |
| **2** (steady) | **`0.0` / `0.0` / `1.0` / `1.0`** | **`122.69`** | **`42.92`** | **`13.98`** | **`54.67`** | **`10.90`** | **`137.90 / 159.08`** | `328,008` (`334.2`) | `critic/score 0.7523`; **Geo3K val `acc 0.8020` / `score 0.8082`** (`format 0.8636`, `testing 101.07s`) |
| *Prior `pre-release 2026-11-25` Step 2* | `0.0` / `0.0` / `1.0` / `1.0` | `125.84` | `44.73` | `14.09` | `55.73` | `11.07` | `138.09 / 159.33` | `364,459` (`362.0`) | `critic/score 0.6668`; Geo3K val `acc 0.7687` / `score 0.7762` (`/tmp/q38_geo3k_v2_2step.log`) |

- **2/2 steps EXACT `0-ULP` across weight updates:** `training/rollout_probs_diff_max == 0.0`, `training/rollout_probs_diff_mean == 0.0`, `rollout_corr/kl == 0.0`, `rollout_corr/k3_kl == 0.0`, `rollout_corr/ppl_ratio == 1.0`, and `training/rollout_actor_probs_pearson_corr == 1.0` held identically on Step 1 and Step 2 (after `SwapAdamW.step()` + `update_weights` + `sleep(2)`/`wake_up`), cutting steady-state step time **`-3.15s`** (`125.84 -> 122.69s`) with `19.27 GiB` HBM headroom (`159.08 / 178.35 GiB`).
- **Archived 100-step `8xB200` Geo3K trajectory (`pre-release 2026-11-24`):** Full report & structured JSON archived in `experiments/2026-11-24_qwen38_180b_geo3k_8gpu_100step/report.md` — completed `100` steps in `3.12h` (`111.49s/step` steady-state `s2..s100`: `gen 34.90s`, `old_log_prob 13.76s`, `update_actor 51.55s`, `update_weights 11.89s`), lifted Geo3K validation accuracy **`72.88% -> 87.19%`** (`+14.31 pp` @ `s100`, peak **`88.35%`** @ `s60`), format **`77.04% -> 94.84%`** (peak `97.84%`), train reward `last10=0.8442` / peak `0.9711`, peak HBM `154.82 / 161.32 GiB`, peak host RAM `3688.0 GiB`, and `97/100` exact `0-ULP` prior to fixing the stale `/ sqrt(128)` contiguous QSA indexer divisor (verified `0/256` exact `0-ULP` on Batch 22 + Batch 63 replay and `2/2` exact `0-ULP` on `pre-release`; see operational notes).

---

## 3. Qualification Status Across Topologies

| Topology & Recipe | Engine & Parallelism | Status | Verified Metrics / Notes |
| --- | --- | --- | --- |
| **Single-node `8xB200` (Geo3K)**<br>[`qwen38_geo3k_8gpu.yaml`](../../../configs/rl/recipes/qwen38_geo3k_8gpu.yaml) | VeOmni `0.1.12` `FSDP8 + EP8` (`ep_fsdp_size=1`), `mmap` PLE offload, `SwapAdamW`, rollout `TP4 x 2` | **BF16 10-step + FP8 10-step & 30-step `0-ULP` verified (`v0.1.0a0-rc`) + 100-step archive** | **`v0.1.0a0-rc` (`50/50` combined `0-ULP`, `902,140` Step-0 SHA-256 verified tokens; [`closeout report`](../../../experiments/2026-12-08_five_model_release_closeout/report.md)):** 10s BF16 steady **`73.65s`** (`-40.0%` vs `pre-release`), 10s FP8 **`69.71s`**, and 30s FP8 **`61.18s`** (`-45.1%` vs `pre-release`, `last10=0.8592`, pk `0.9395@s19`, `137.53 / 157.77 GiB` HBM). Archived 100-step run (`report.md`): `100` steps (`3.12h`, `111.49s/step`), Geo3K val **`acc 72.88% -> 87.19%`** (peak **`88.35%`** @ `s60`), `97/100` `0-ULP` pre-fix; post-fix `pre-release`: `2/2` `0-ULP`, `122.69s`, val `acc 0.8020`. |
| **Single-node `8xB200` (DAPO)**<br>[`qwen38_dapo_8gpu.yaml`](../../../configs/rl/recipes/qwen38_dapo_8gpu.yaml) | Same `8xB200` `FSDP8 + EP8` + rollout `TP4 x 2` stack (`kl=0`, `ppo_max_token_len_per_gpu=16384`, `log_prob_max_token_len_per_gpu=32768`) | **Full 8K-response 6-step `0-ULP` verified (`pre-release`, Causal-WY `C=64`)** | **`pre-release 2026-11-30` 6-step `bench_rl_dapo_comparison.py` (`bs=32, mini=16, n=8, max_resp=8192, kl=0`, `/tmp/rl_dapo_20261130_q38_v2.{json,md}`):** **`invariant_veomni` passed `6/6` EXACT `0-ULP`** (`max probs_diff_max=0.0, max kl=0.0, ppl_ratio=1.0, min pearson=1.000000`), steady-state Steps `2..6` **`342.84s/step`** (`gen 183.36s, old_lp 29.49s, update_actor 118.00s, update_weights 11.66s`, `617.4 tok/s/GPU`), Peak HBM **`143.80 / 156.29 GiB`** (`22.1 GiB` headroom), Reward climbing **`0.3781 -> 0.5934`** (`+21.5 pts`). On the same single-node 8-GPU recipe, `native_veomni` OOMs in Step 1 `old_log_prob` (`Tried to allocate 62.63 GiB`) due to upstream un-fused `[32K, vocab]` FP32 logits materialization. |
| **Multi-node `32xB200` (`4x8 B200`)**<br>[`qwen38_dapo.yaml`](../../../configs/rl/recipes/qwen38_dapo.yaml) | VeOmni `FSDP32`, rollout `TP4 x 8` over Ray cluster | **Config & ABI validated**; 100-step 3-arm cluster campaign ready | Full bootstrap and `RAY_ADDRESS="auto"` launch steps in [`second-machine-rl-quickstart.md`](../../runbooks/second-machine-rl-quickstart.md) |

*(Note: on single-node `8xB200`, `qwen38_{dapo,geo3k}_8gpu.yaml` sets `enable_async_activation_offload: false` by default for maximum SFT/actor throughput and `save_freq: -1` so `SwapAdamW` DCP saves do not double host optimizer memory on 3.9 TiB hosts.)*

---

## 4. Reproduction

Exact `entry.rl.main` validation/launch commands, `tools/run_3arm_rl_suite.sh` cluster commands, and standardized benchmark CLI references live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md) (see also [`docs/runbooks/second-machine-rl-quickstart.md`](../../runbooks/second-machine-rl-quickstart.md) and [`configs/rl/README.md`](../../../configs/rl/README.md)).
