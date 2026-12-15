<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.5-35B-A3B MMR1-RL Multimodal 32K Thinking 100-Step 4-Arm Comparison (8×B200)

- **Date:** 2026-11-23 – 2026-11-25
- **Hardware:** 8× NVIDIA B200 (180 GB HBM3e) per arm (4 nodes in parallel, 1 node per arm)
- **Code Revisions:**
  - **Primary v2 (`2.5` epochs):** `55c199f455c3923c53978ae32b684b4e5695b106` (symmetric actor-only unfreezing of `visual.merger` = `30,679,808` trainable params + `MMR1_DECIMAL_REL_TOL=0.01` on unspecified pure-decimal GTs + `--max-train-rows 2560`, `total_epochs=5`)
  - **Baseline v1 ablation (`0.67` epoch):** `e26a97f07f95a441b9b48e89a270a986e6eb0673` (frozen `visual.merger`, strict exact decimal grading, `9,497` rule-gradable rows)
- **Dataset (`v2`):** `./data/mmr1_rl` from `MMR1/MMR1-RL @ b9712c8e` (`filter_policy=rule-gradable`: `raw=14,996`, `kept_filtered=9,497`, deterministic `seed=0` downsample to `train=2,560`, `input_check=64`, `max_pixels=1572864`; `train` categories: `861` plain numbers, `813` single-letter MC, `609` clean math exprs, `239` number+unit, `27` yes/no, `11` prefix MC)
- **Recipe:** `configs/rl/recipes/qwen35_mmr1_rl.yaml` (`train_batch_size=64` → `40` steps/epoch in v2 / `2.5` epochs in `100` steps, `ppo_mini_batch_size=32`, `max_prompt_length=2048`, `max_response_length=32768`, `max_model_len=36864`, `enable_thinking=true`, `freeze_vision_tower=true`)
- **WandB Project (`v2`):** `invariant-kernel-rl`
  - Arm 1 (`native_veomni`): `redacted` (v1: `redacted`)
  - Arm 2 (`invariant_veomni`): `redacted` (v1: `redacted`)
  - Arm 3 (`native_veomni_tis`): `redacted` (v1: `redacted`)
  - Arm 4 (`native_veomni_sc` — Score Centering bypass mode): `redacted` (v1: `redacted`)
- **Structured Data:** [`metrics.json`](metrics.json) (all 100 steps × 4 arms for both v2 and v1), [`receipts.json`](receipts.json) (exact `RL_LAUNCH_RECEIPT`s)

## 1. Cross-Epoch Reward Trajectory (`v2`, `40` Steps / Epoch)

| Arm | S1 | Ep1 (`1–40`) | S40 | Ep2 (`41–80`) | S80 | Ep2.5 (`81–100`) | S100 | Delta (`Ep1 → Ep2.5`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`invariant_veomni`** | `0.6637` | **`0.6751`** | `0.6061` | **`0.6959`** | `0.6373` | **`0.7172`** | **`0.7477`** | **`+0.0421` (`+4.21 pts`)** |
| `native_veomni_sc` | `0.6164` | `0.5596` | `0.5010` | `0.5711` | `0.5184` | `0.5841` | `0.5488` | `+0.0245` (`+2.45 pts`) |
| `native_veomni_tis` | `0.6080` | `0.5423` | `0.4977` | `0.5601` | `0.5443` | `0.5830` | `0.5883` | `+0.0407` (`+4.07 pts`) |
| `native_veomni` | `0.5865` | `0.5497` | `0.4969` | `0.4615` | `0.4125` | `0.4537` | `0.4344` | `-0.0960` (`-9.60 pts`) |

## 2. Final 100-Step Comparison (`v2`)

| Metric | Arm 1 (`native_veomni`) | Arm 4 (`native_veomni_sc`) | Arm 3 (`native_veomni_tis`) | Arm 2 (`invariant_veomni`) |
| --- | ---: | ---: | ---: | ---: |
| Steps completed | 100 | 100 | 100 | 100 |
| `avg timing_s/gen` | `316.0s` | `270.1s` | `259.4s` | **`242.7s`** |
| `avg timing_s/step` (`total`) | `465.4s` (`12.93h`) | `373.6s` (`10.38h`) | `377.0s` (`10.47h`) | **`342.5s` (`9.51h`)** |
| `Last-5` / `Last-10` mean | `0.4525` / `0.4516` | `0.5842` / `0.5742` | `0.6017` / `0.5833` | **`0.7490` / `0.7188`** |
| `Last-20` (`Ep2.5`) / `All-100` | `0.4537` / `0.4952` | `0.5841` / `0.5691` | `0.5830` / `0.5576` | **`0.7172` / `0.6918`** |
| Max / Min score (step) | `0.6557` (s36) / `0.2607` (s48) | `0.6676` (s89) / `0.4273` (s55) | `0.6816` (s98) / `0.4152` (s15) | **`0.7953` (s98)** / `0.5145` (s15) |
| `Last-20` resp len / clip | `13806.6` / `0.2821` | `12873.6` / `0.0145` | `9561.6` / `0.0047` | `9063.0` / `0.0071` |
| `grad_norm` mean / max | `0.7585` / `11.6537` | `0.0750` / `0.1543` | `0.0510` / `0.1859` | `0.0834` / `0.2390` |
| Off-policy KL (`mean` / `max` / `s100`) | `0.9785` / `8.2630` / `1.3254` | `0.0215` / `0.0327` / `0.0162` (SC) | `0.0109` / `0.0186` / `0.0072` | **`0.0` / `0.0` / `0.0`** |
| `training/rollout_probs_diff_max` | `1.0` (`100/100`) | bypass (`sc_abs_mean=0.1333`) | `1.0` (`100/100`) | **`0.0` (`0/100`)** |
| Peak GPU allocated memory | `123.11 GiB` | `123.24 GiB` | `123.09 GiB` | **`112.43 GiB`** (`-10.7 GiB`) |

## 3. Ablation: `v1` (Frozen `visual.merger`, `9,497` rows) vs `v2` (Unfrozen `visual.merger`, `1%` Tol, `2,560` rows)

| Arm | `v1` `Last-10` / `Last-20` / `Max` / `S100` | `v2` `Last-10` / `Last-20` / `Max` / `S100` | `v2 − v1` (`Last-10`) |
| --- | --- | --- | ---: |
| **`invariant_veomni`** | `0.6541` / `0.6677` / `0.7627` / `0.6061` | **`0.7188` / `0.7172` / `0.7953` / `0.7477`** | **`+6.47 pts`** |
| `native_veomni_tis` | `0.5087` / `0.5276` / `0.6232` / `0.4861` | `0.5833` / `0.5830` / `0.6816` / `0.5883` | `+7.46 pts` |
| `native_veomni_sc` | `0.5637` / `0.5739` / `0.6676` / `0.5773` | `0.5742` / `0.5841` / `0.6676` / `0.5488` | `+1.05 pts` |
| `native_veomni` | `0.0021` (collapsed) / `0.0087` / `0.6570` / `0.0000` | `0.4516` (collapsed) / `0.4537` / `0.6557` / `0.4344` | `+44.95 pts` |

## 4. Key Findings

1. **Exact `0-ULP` with Unfrozen `visual.merger` & Monotonic Multi-Epoch Scaling (`invariant_veomni`):** Unfreezing `30,679,808` Qwen3.5 `visual.merger` parameters on the actor (keeping ViT encoder + ref vision 100% frozen) preserved **100/100 exact `0-ULP` training-rollout parity** (`max_dmax=0.0`, `max_kl=0.0`, `ppl_ratio=1.0`, `pearson_mean=1.0000000`) across `2.5` full epochs while climbing monotonically every epoch: **`0.6751` (Ep1) → `0.6959` (Ep2) → `0.7172` (Ep2.5)**, peaking at **`0.7953`** (Step 98).
2. **Decisive 4-Arm Lead + Fastest Throughput + Lowest HBM (`invariant_veomni`):** On `last10` (`0.7188`), `invariant_veomni` beat `native_veomni_tis` by **`+13.55 pts`**, `native_veomni_sc` by **`+14.46 pts`**, and `native_veomni` by **`+26.72 pts`**. It was also the **fastest** arm (`342.5s/step` vs `373.6s` SC, `377.0s` TIS, `465.4s` Native) and used **`10.66–10.81 GiB` less peak GPU HBM** (`112.43 GiB` vs `123.09–123.24 GiB`).
3. **Why `v1` Plateaued vs `v2` (`+6.47 pts`):** Freezing `visual.merger` prevented multimodal adapter adaptation during RL, strict decimal equality penalized valid rounded outputs, and `9,497` rows (`148` steps/epoch) prevented completing a single epoch inside 100 steps. Resolving all three together yielded `+6.47 pts` on `last10` (`0.6541 → 0.7188`) and `+14.16 pts` at Step 100 (`0.6061 → 0.7477`).
4. **Mitigation Arms vs Unmitigated Baseline:** Both `native_veomni_sc` (`Ep2.5=0.5841`, `last10=0.5742`) and `native_veomni_tis` (`Ep2.5=0.5830`, `last10=0.5833`) avoided collapse and improved across epochs, yet remained ~`13.6–14.5 pts` below exact `0-ULP`. Unmitigated `native_veomni` repeatedly collapsed around Step 36–40 in both v1 (`last10=0.0021`, `max_kl=74.01`) and v2 (`last10=0.4516`, `max_kl=8.2630`, `last20_clip=28.2%`).

## 5. Reproducible Launch Commands

```bash
# Prepare model and rule-gradable 2,560-row MMR1-RL dataset
python tools/prepare_rl_assets.py model qwen35
python tools/prepare_rl_assets.py dataset mmr1_rl

# Launch all 4 pure-VeOmni arms (sequentially on one 8xB200 node, or pass one --arms value per node)
bash tools/run_3arm_rl_suite.sh \
  --model qwen35 \
  --dataset mmr1_rl \
  --steps 100 \
  --arms native_veomni,invariant_veomni,native_veomni_tis,native_veomni_sc
```
