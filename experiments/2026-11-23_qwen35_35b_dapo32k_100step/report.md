<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.5-35B-A3B DAPO-Math-17k 32K Thinking 100-Step 3-Arm Comparison (8×B200)

- **Date:** 2026-11-22 – 2026-11-23
- **Hardware:** 8× NVIDIA B200 (180 GB HBM3e) per arm (3 nodes in parallel, 1 node per arm)
- **Code Revision:** pre-release internal tree (clean working tree across all 3 arms; the internal history before `v0.1.0a0` is not public)
- **Runtime:** `.venv` (`vllm==0.32.0`, `verl==0.9.1`, `veomni==0.1.12`, `transformers==5.19.0`, `torch==2.13.0`)
- **Dataset:** `dapo17k` (`17,250` deduplicated train rows from `DeepExperience/REAL`, `64` input-check rows; `269` steps/epoch)
- **Recipe:** `configs/rl/recipes/qwen35_dapo.yaml` (`train_batch_size=64`, `ppo_mini_batch_size=32`, `max_prompt_length=2048`, `max_response_length=32768`, `max_model_len=36864`, `enable_thinking=true`, `freeze_vision_tower=true`)
- **WandB Project:** `invariant-kernel-rl`
  - Arm 1 (`native_veomni`): `redacted`
  - Arm 2 (`invariant_veomni`): `redacted`
  - Arm 3 (`native_veomni_tis`): `redacted`
- **Structured Data:** [`metrics.json`](metrics.json) (all 100 steps × 3 arms), [`receipts.json`](receipts.json) (exact `RL_LAUNCH_RECEIPT`s)

## 1. 100-Step Side-by-Side Summary

| Metric | Arm 1 (`native_veomni`) | Arm 3 (`native_veomni_tis`) | Arm 2 (`invariant_veomni`) |
| --- | ---: | ---: | ---: |
| Steps completed | 100 | 100 | 100 |
| `avg timing_s/gen` | `261.0s` | `282.6s` | `315.9s` |
| `avg timing_s/old_log_prob` | `20.8s` | `23.5s` | `30.4s` |
| `avg timing_s/ref` | `19.9s` | `22.4s` | `23.2s` |
| `avg timing_s/update_actor` | `66.8s` | `77.3s` | `81.8s` |
| `avg timing_s/step` (`total`) | `376.9s` (`10.47h`) | `415.8s` (`11.55h`) | `459.1s` (`12.75h`) |
| `critic/score/mean` (s1 → s14 → s40 → s75 → s100) | `0.509` → `0.961` → `0.895` → `0.742` → `0.699` | `0.524` → `0.966` → `0.903` → `0.875` → `0.909` | `0.531` → `0.970` → `0.931` → `0.936` → `0.998` |
| `Last-5` / `Last-10` / `Last-20` mean | `0.6095` / **`0.5612`** / `0.5947` | `0.7774` / **`0.7524`** / `0.8065` | **`0.9404`** / **`0.9405`** / **`0.9426`** |
| `All-100` mean / Peak score (step) | `0.7957` / `0.9609` (s14) | `0.8664` / `0.9660` (s14) | **`0.9094`** / **`1.0000`** (s99) |
| Avg / s100 `response_length/mean` | `11647.2` / `4101.6` | `13655.3` / `7927.7` | `16913.5` / `16367.7` |
| `rollout_corr/kl` (`s1` / `max` / `s100`) | `0.0022` / `0.0039` / `0.0030` | `0.0021` / `0.0031` / `0.0031` | **`0.0` / `0.0` / `0.0`** |
| `training/rollout_probs_diff_max` (`nonzero steps`) | `~1.0` (`100/100`) | `~1.0` (`100/100`) | **`0.0` (`0/100`)** |
| `actor/entropy` (`s1` → `s100`) | `0.375` → **`3.580`** | `0.376` → `0.097` | `0.372` → `0.291` |
| Peak GPU allocated memory | `122.80 GiB` | `122.91 GiB` | **`112.33 GiB`** (`-10.5 GiB`) |

## 2. Key Findings

1. **100/100 Exact `0-ULP` & +18.8–37.9 pt Reward Lead (`invariant_veomni`):** On 32K thinking DAPO-Math-17k, `invariant_veomni` preserved `training/rollout_probs_diff_max == 0.0`, `rollout_corr/kl == 0.0`, and `rollout_corr/ppl_ratio == 1.0` on **all 100/100 steps**, finishing at **`last10 = 0.9405`** and **`s100 = 0.9980`** (peaking at `1.0000` at Step 99). This beats `native_veomni_tis` (`0.7524`) by **`+18.81 pts`** and `native_veomni` (`0.5612`) by **`+37.93 pts`** on `last10`, while sustaining long-horizon chain-of-thought reasoning (`16367.7` avg response tokens at Step 100 vs `7927.7` and `4101.6`) and using **`10.47–10.58 GiB` less peak GPU HBM** (`112.33 GiB` vs `122.80` / `122.91 GiB`).
2. **Native Baseline Entropy Explosion (`native_veomni`):** Unmitigated `native_veomni` diverged cleanly starting around Step 60: `actor/entropy` surged from `0.375` to **`3.580`** while reward dropped from a peak of `0.9609` (Step 14) to `last10 = 0.5612`.
3. **Token-TIS Mitigation (`native_veomni_tis`):** Decoupled Token-TIS prevented the severe entropy blowup and recovered late-stage accuracy to `last10 = 0.7524` / `s100 = 0.9090`, but collapsed reasoning length (`13655.3` overall → `7927.7` at Step 100, `entropy=0.097`) and trailed `invariant_veomni` by `18.81` points on `last10`.

## 3. Reproducible Launch Commands

```bash
# Prepare model and deduplicated DAPO-Math-17k dataset
python tools/prepare_rl_assets.py model qwen35
python tools/prepare_rl_assets.py dataset dapo17k

# Launch the 3 pure-VeOmni arms (sequentially on one 8xB200 node, or pass one --arms value per node)
bash tools/run_3arm_rl_suite.sh \
  --model qwen35 \
  --dataset dapo17k \
  --steps 100 \
  --arms native_veomni,invariant_veomni,native_veomni_tis
```
