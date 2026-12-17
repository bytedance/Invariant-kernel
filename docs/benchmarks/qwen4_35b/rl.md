<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen4-35B-A3B — Stage 4: End-to-End Pure-VeOmni RL (`1×8×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | [SFT](sft.md) | **RL**.
Composable RL config layers live in [`configs/rl/README.md`](../../../configs/rl/README.md);
closeout archive lives in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md).

All runs below execute on `1×8×B200` with the official 40L + 27L ViT `Qwen/Qwen4-35B-A3B` checkpoint
(`FSDP=8, EP=1`, rollout `TP=1`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `cpu_offload_gb=48`,
`load_format=auto`). Full Geo3K runs in Sections 1 and 5 use `train_batch_size=256, rollout.n=8,
ppo_mini_batch_size=128`; the 2-step onboarding smokes in Sections 2–4 use `train_batch_size=32, rollout.n=4`.

---

## 1. Latest `release baseline 2348c5c` 10-Step 3-Arm Geo3K RL (Post-`(1604, 440)` Fix Closure, `2026-12-06/07`)

Executed on `1×8×B200` with the full Geo3K RL recipe (`bs=256, n=8, mb=128`, `FSDP=8, EP=1`, rollout `TP=1`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`; archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json)):

| Arm (`2348c5c`, Geo3K 10-step) | Steps (`0-ULP`) | Max `dmax` / Max `kl` | `Step 1` (`step / gen / old / act / w`) | Steady `s2..10` `step_s` (`gen / old / act / w`) | Peak HBM (`Alloc / Resv` GiB) | Reward (`s1 -> s10` \| Peak) |
| --- | ---: | --- | --- | --- | ---: | --- |
| `native_veomni` (BF16) | `10` (`0/10`) | `1.000` / `1.935e-2` *(pearson `0.960–0.989`)* | `277.28` (`56.94 / 26.98 / 141.20 / 9.18`) | `230.49s` (`54.66 / 24.78 / 115.62 / 8.97`) | `133.94 / 159.31` | `0.6610 -> 0.6938` \| `0.7647@s7` |
| **`invariant_veomni` (BF16)** | **`10` (`10/10`)** | **`0.0` / `0.0`** | `165.94` (`52.76 / 18.98 / 56.44 / 7.36`) | **`104.09s`** (`46.16 / 10.46 / 28.26 / 7.45`, **`2.21×`** vs nat) | **`130.76 / 149.86`** | `0.6685 -> 0.7251` \| `0.7755@s7` |
| **`invariant_veomni_fp8` (FP8)** | **`10` (`10/10`)** | **`0.0` / `0.0`** | `157.34` (`44.82 / 16.03 / 57.20 / 9.43`) | **`101.21s`** (`41.32 / 10.27 / 28.64 / 9.13`, **`2.28×`** vs nat) | `132.24 / 149.95` | `0.6411 -> 0.7071` \| `0.7666@s8` |

- **Closes the pre-fix `(1604, 440)` `63/100` gap in full RL:** Both `invariant_veomni` (`10/10`) and `invariant_veomni_fp8` (`10/10`) achieve **100% exact `0-ULP`** (`dmax=0.0, dmean=0.0, kl=0.0, pearson=1.0` on every step) while running **`2.21×–2.28×` faster** than `native_veomni` (`update_actor` **`4.09×`** faster: `28.26s` vs `115.62s`) and saving **`-9.4 GiB`** reserved HBM. *(Note: `rl_qwen4_35b` scripts did not export the retired `BATCH_INVARIANT_RL_GATE1_ARTIFACT` path, now `--gate1-artifact`, so parity is logged per-step in VeRL metrics rather than `.f32le.bin`.)*

---

## 2. Historical Geo3K Multimodal BF16 (`qwen4_35b_geo3k`, `invariant_veomni`, 2 Steps, `0c6becc`)

Recipe: [`configs/rl/recipes/qwen4_35b_geo3k.yaml`](../../../configs/rl/recipes/qwen4_35b_geo3k.yaml).

| Step | `training/rollout_probs_diff_max` | `rollout_corr/kl` | `training_ppl` / `rollout_ppl` | `critic/score/mean` | `grad_norm` | Step Wall (s) | Weight Update (s) | Peak HBM (GiB) |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **1** | **`0.0`** | **`0.0`** | **`1.173857` / `1.173857`** | `0.657` | `0.387` | `89.9` | — | — |
| **2** (post update + sleep/wake) | **`0.0`** | **`0.0`** | **`1.166373` / `1.166373`** | `0.585` | `0.361` | **`52.8`** | `3.92` | **`81.8`** |

- **`2/2` steps EXACT `0-ULP`** across full multimodal rollout, training forward, optimizer update, `3.92s` trainable-only weight publication (`load_format=auto`), and vLLM `sleep`/`wake_up`.

---

## 3. Geo3K Multimodal FP8 W8A8 (`qwen4_35b_geo3k_fp8`, `invariant_veomni_fp8`, 2 Steps)

Recipe: [`configs/rl/recipes/qwen4_35b_geo3k_fp8.yaml`](../../../configs/rl/recipes/qwen4_35b_geo3k_fp8.yaml).

| Step | `training/rollout_probs_diff_max` | `rollout_corr/kl` | `training_ppl` / `rollout_ppl` | `critic/score/mean` | `grad_norm` | Step Wall (s) | FP8 Weight Update (s) | Peak HBM (GiB) |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: |
| **1** | **`0.0`** | **`0.0`** | **`1.170613` / `1.170613`** | `0.596` | `0.411` | `92.5` | — | — |
| **2** (post update + sleep/wake) | **`0.0`** | **`0.0`** | **`1.168429` / `1.168429`** | `0.620` | `0.377` | **`44.1`** | `5.39` | **`81.9`** |

- **`2/2` steps EXACT `0-ULP`** across FP8 W8A8 rollout + VeOmni FP8 training forward + BF16 STE backward + `5.39s` FP8 weight sync + `sleep`/`wake_up`, cutting steady Step-2 wall time from `52.8s` (BF16) to **`44.1s`** at virtually identical peak HBM (`81.9 GiB` vs `81.8 GiB`).

---

## 4. DAPO Pure-Text BF16 (`qwen4_35b_dapo`, `invariant_veomni`, 2 Steps)

Recipe: [`configs/rl/recipes/qwen4_35b_dapo.yaml`](../../../configs/rl/recipes/qwen4_35b_dapo.yaml) (`max_response_length=4096`; FP8 counterpart: [`configs/rl/recipes/qwen4_35b_dapo_fp8.yaml`](../../../configs/rl/recipes/qwen4_35b_dapo_fp8.yaml)).

| Step | `training/rollout_probs_diff_max` | `rollout_corr/kl` | `training_ppl` / `rollout_ppl` | `critic/score/mean` | `grad_norm` | `response_length/mean` | Tokens / Step | Step Wall (s) | Weight Update (s) | Peak HBM (GiB) |
| ---: | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | **`0.0`** | **`0.0`** | **`1.387602` / `1.387602`** | `0.482` | `0.163` | `2,885.0` | `385,208` | `110.9` | — | **`81.8`** |
| **2** (post update + sleep/wake) | **`0.0`** | **`0.0`** | **`1.427431` / `1.427431`** | `0.422` | `0.115` | `3,144.7` | `416,728` | **`58.58`** | `3.93` | **`105.7`** |

- **`2/2` steps EXACT `0-ULP`** across pure-text DAPO rollout (`max_response_length=4096`), training forward, optimizer update, `3.93s` weight sync, and vLLM `sleep`/`wake_up`.

---

## 5. Aligned 100-Step 5-Arm Geo3K Multimodal Comparison (`bs=256, n=8, mb=128`)

Aligned with [`2026-11-21_qwen35_35b_geo3k_100step`](../../../experiments/2026-11-21_qwen35_35b_geo3k_100step/report.md) (`train_batch_size=256`, `n=8`, `ppo_mini_batch_size=128`, `seed=42`, `shuffle=false`, `save_freq=-1`, `100` steps on `1×8×B200` per arm):

| Arm | `Last-10` / `s100` / Peak | Exact `0-ULP` Steps | `rollout_corr/kl` (mean / max) | `update_actor` (avg) | Steady Step Wall (`s2..100`) | Total Wall | Peak Reserved HBM |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_veomni` (BF16 `ppo_clip`) | `0.8994` / `0.8896` / `0.9361` | `0/100` | `6.50e-3` / `2.01e-2` | `84.91s` | `172.45s` | `4.85h` | `157.76 GiB` |
| `native_veomni_tis` (BF16+TIS `ppo_clip`) | `0.8794` / `0.8635` / `0.9082` | `0/100` | `5.77e-3` / `1.99e-2` | `89.67s` | `182.93s` | `5.15h` | `156.90 GiB` |
| `native_veomni_sc` (BF16+SC Top-K=128 `reinforce`) | **`0.9348` / `0.9303` / `0.9626`** | `0/100` | `1.16e-2` / `2.06e-2` | `92.70s` | `170.22s` | `4.75h` | `159.26 GiB` |
| **`invariant_veomni`** (BF16 `0-ULP` `ppo_clip`) | **`0.9241` / `0.9265` / `0.9486`** | **`63/100`** *(all non-`(1604,440)` steps)* | **`3.32e-6` / `2.89e-5`** | **`26.12s`** (`3.25×`) | **`94.97s`** (`1.82×`) | **`2.68h`** | **`150.03 GiB`** |
| **`invariant_veomni_fp8`** (FP8 W8A8 `0-ULP` `ppo_clip`) | **`0.9159` / `0.9169` / `0.9401`** | **`63/100`** *(all non-`(1604,440)` steps)* | **`3.78e-6` / `3.80e-5`** | **`25.87s`** (`3.28×`) | **`90.93s`** (`1.90×`) | **`2.57h`** | **`149.82 GiB`** |

- **Post-run `(1604, 440)` `0-ULP` closure (`2026-12-06`)**: The 4-row `(1604, 440)` (`grid_thw=[[1, 28, 100]]`) micro-mismatch was localized to CUDA vs CPU FP32 `inv_freq` (`1` FP32 ULP at `inv_freq[1]` flipping BF16 `cos_sin_cache` starting at `pos=76`) in `integrations/transformers/qwen3_5/invariant_vision.py`. After aligning `build_qwen_vllm_vision_cos_sin_cache` with vLLM's CPU-`inv_freq` -> CUDA-trig path (`tests/vllm/test_qwen4_35b_mm_1604x440_0ulp.py`), official 40L Qwen4-35B-A3B vLLM `TP=1` vs VeOmni forward verified **`0/4,041`** BF16 and **`0/3,667`** FP8 W8A8 bit diffs (`diff_max=0.0`, `kl=0.0`) across all 4 `(1604, 440)` rows (single & packed, including `L=2187 > 2048` QSA). Historical 100-step table entries above remain unchanged as recorded at commit `331b7d6`.
