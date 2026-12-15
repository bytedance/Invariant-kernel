<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.5-35B-A3B Geo3K 100-Step 3-Arm Comparison (8×B200)

- **Date:** 2026-11-21 – 2026-11-22
- **Hardware:** 8× NVIDIA B200 (180 GB HBM3e), single node
- **Runtime:** `.venv` (`vllm==0.32.0`, `verl==0.9.1`, `veomni==0.1.12`, `transformers==5.19.0`, `torch==2.13.0`, `triton==3.7.1`, `cutlass==4.7.1`, `transferqueue==0.1.12`)
- **Recipe:** `configs/rl/recipes/qwen35_geo3k.yaml` (`train_batch_size=256`, `n=8`, `ppo_mini_batch_size=128`, `use_dynamic_bsz=true`, `FULL_AND_PIECEWISE` CUDA Graphs up to `2048`, `seed=42`, `shuffle=false`)
- **WandB Project:** `invariant-kernel-rl`
  - Arm 1 (`native_veomni`): `redacted`
  - Arm 2 (`invariant_veomni`): `redacted`
  - Arm 3 (`native_veomni_tis`): `redacted`
- **Structured Data:** [`metrics.json`](metrics.json) (all 100 steps per arm), [`receipts.json`](receipts.json) (exact `RL_LAUNCH_RECEIPT`s)

## 1. 100-Step Side-by-Side Summary

| Metric | Arm 1 (`native_veomni`) | Arm 3 (`native_veomni_tis`) | Arm 2 (`invariant_veomni`) |
| --- | ---: | ---: | ---: |
| Steps completed | 100 | 100 | 100 |
| `avg timing_s/gen` | `37.0s` | `38.1s` | `42.5s` *(pre Opt #1)* |
| `avg timing_s/old_log_prob` | `13.0s` | `12.9s` | `13.3s` |
| `avg timing_s/ref` | `12.6s` | `12.6s` | **`11.9s`** |
| `avg timing_s/update_actor` | `31.4s` | `30.6s` | **`28.8s`** (-8.3%) |
| `avg timing_s/update_weights` | `6.1s` | `6.0s` | **`5.4s`** (-11.5%) |
| `avg timing_s/step` | `103.7s` | `102.7s` | `105.6s` |
| `critic/score/mean` (s1 → s10 → s25 → s50 → s75 → s100) | `0.570 → 0.719 → 0.746 → 0.659 → 0.743 →` **`0.341`** | `0.572 → 0.698 → 0.815 → 0.849 → 0.920 →` **`0.874`** | `0.606 → 0.771 → 0.862 → 0.906 → 0.944 →` **`0.939`** |
| `rollout_corr/kl` (s1 → s50 → s75 → s100) | `0.021 → 21.4 → 21.4 → 4.03` (peak `49.7`) | `0.021 → 0.057 → 0.091 →` **`1.986`** | **0.0 (100/100)** |
| `rollout_corr/ppl_ratio` (s100) | `1.72e+30` | **`2.4e+08`** | **`1.0`** |
| `actor/entropy` (s1 → peak → s100) | `0.215 → 0.215 → 0.0065` | `0.215 → 1.502 (s79) → 0.293` | `0.200 → 0.150` |
| `training/rollout_probs_diff_max` | `~1.0` (100/100 steps) | `1.0` (100/100 steps) | **`0.0` (100/100 steps)** |

## 2. Key Findings

1. **Exact 0-ULP invariance throughout 100 steps (Arm 2):** `training/rollout_probs_diff_max == 0.0`, `rollout_corr/kl == 0.0`, `rollout_corr/ppl_ratio == 1.0`, and `rollout_corr/log_ppl_diff_max == 0.0` on **100/100 steps**, climbing monotonically to `critic/score/mean = 0.939` with stable entropy (`0.150`) and 8.3% faster `update_actor` than native VeOmni.
2. **Root cause of Arm 1 collapse:** Not a single config/dtype bug (`mamba_ssm_cache_dtype` auto-resolves to `float32` on native vLLM 0.32). Even at **Step 1** (fresh official checkpoint, 0 RL updates), native Arm 1 already exhibits `kl=0.021`, `probs_diff_max=1.0`, and `10×` higher intra-VeOmni `actor/kl_loss` (`0.0101` vs `0.0010`) due to 3-way GDN divergence (vLLM FlashInfer SM100 prefill + FP32 token-recurrent decode vs VeOmni FLA 0.5.2 BF16-state-cast WY chunks), 256-expert top-8 MoE router flips (`trtllm_bf16_moe` vs `fused_quack`), and Step-2+ VeOmni FSDP2 BF16 truncation of `A_log` vs FP32 exported weights. Without rollout IS, off-policy gradients explode at Steps 15–35 (`kl: 0.08 → 16.0`, `grad_norm → 40.2`) and collapse reward to `0.341` by Step 100.
3. **Token-TIS mitigation vs root fix (Arm 3):** Adding decoupled Token-TIS (`rollout_is=token`, `threshold=2.0`) prevents the Steps 15–35 blowup and peaks at `0.920` (Step 75), but underlying GDN+MoE+`A_log` TIM continues to accumulate (`entropy` spikes to `1.502` at Step 79; by Step 100 `kl=1.986`, `ppl_ratio=2.4e8`, `score` drops to `0.874`, trailing Arm 2 by 6.5 points).
4. **Post-run mixed-step GDN glue optimization (Opt #1):** On 1×B200 standalone `Qwen3.5-35B-A3B` (`tools/bench_vllm_standalone.py --arm invariant --batch-size 96 --prompt-len 256 --gen-len 256 --check-zero-ulp`), steady-state `B=96` generation drops to **`3.051s`** (`8,054.4 gen tok/s`, only **`+2.8%`** over stock vLLM V2 `2.968s`) with `0/1024` logprob bit mismatches (`B=1` vs `B=96`).

## 3. Reproducible Launch Commands

```bash
# Arm 1 (native_veomni), Arm 2 (invariant_veomni), Arm 3 (native_veomni_tis)
for ARM in native_veomni invariant_veomni native_veomni_tis; do
  PYTHONPATH=.:src .venv/bin/python -m entry.rl.main launch \
    --recipe qwen35_geo3k \
    --arm "$ARM" \
    --experiment-name "qwen35_35b_geo3k_${ARM}_100step" \
    --set trainer.total_training_steps=100 \
    --set 'trainer.logger=json:["console","wandb"]'
done
```
