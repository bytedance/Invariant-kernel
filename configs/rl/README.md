<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Composable RL Experiment Configs (`configs/rl/`)

Layered, zero-private-dependency VeRL 0.10.0 experiment definitions paired with the
unified CLI in [`entry/rl/main.py`](../../entry/rl/main.py) and pre-launch checks in
[`entry/rl/validate.py`](../../entry/rl/validate.py).

## Directory Layout

| Layer | Files | Responsibility |
| --- | --- | --- |
| Base | `base.yaml` | VeRL 0.10.0 V1 + 8-GPU FSDP2 common trainer, GRPO, rollout sampling, and offline env defaults |
| Models | `models/{qwen35,gemma4,qwen38,qwen4_35b,glm5,inkling2,deepseek_v41}.yaml` | Default local NVMe checkpoint path (`./models/<name>`), rollout topology, and per-arm model hook wiring |
| Datasets | `datasets/{geo3k,dapo17k,mmr1_rl}.yaml` | Default local NVMe parquet paths (`./data/<name>/`), sequence length budgets, and portable reward scorers under `entry/rl/datasets/` |
| Arms | `arms/{native_veomni,invariant_veomni,invariant_veomni_fp8,native_veomni_tis,native_veomni_sc,invariant_hf}.yaml` | Single-variable switch between native VeOmni + stock vLLM (Arm 1), batch-invariant VeOmni + invariant vLLM (Arm 2), opt-in SM100 FP8 W8A8 batch-invariant VeOmni + vLLM for Qwen3.5 `EP=1`, Qwen3.8 `TP4/EP8`, Qwen4-35B-A3B `TP1/EP1`, GLM-5.3 `EP=8`, Inkling-2-Small `TP8/EP8`, and DeepSeek-V4.1-Flash `TP8/EP8` (Arm 2-FP8), native VeOmni + stock vLLM with Token-TIS rollout correction (Arm 3), native VeOmni + stock vLLM with Score Centering (Arm 4), and legacy HF/FSDP2 + invariant vLLM |
| Recipes | `recipes/{qwen35_geo3k,qwen35_geo3k_fp8,qwen35_dapo,qwen35_dapo_fp8,qwen35_mmr1_rl,qwen35_mmr1_rl_fp8,gemma4_geo3k,gemma4_dapo,qwen38_geo3k_8gpu,qwen38_geo3k_8gpu_fp8,qwen38_dapo,qwen38_dapo_8gpu,qwen4_35b_geo3k,qwen4_35b_geo3k_fp8,qwen4_35b_dapo,qwen4_35b_dapo_fp8,glm5_dapo,glm5_dapo_32gpu,glm5_dapo_fp8,glm5_dapo_fp8_32gpu,inkling2_small_dapo_fp8_32gpu,inkling2_small_geo3k_fp8_32gpu,inkling2_small_tierb_8gpu,deepseek_v41_dapo_fp8_32gpu,deepseek_v41_geo3k_fp8_32gpu,deepseek_v41_tierb_fp8_8gpu}.yaml` | Minimal experiment declarations (`defaults: [base, models/..., datasets/..., arms/...]`) plus task-specific deltas |

## Single-Variable Arm Isolation

`native_veomni` and `invariant_veomni` share the exact same VeRL 0.10.0 VeOmni FSDP2
engine (`model_engine: veomni`, `use_remove_padding: true`), data pipeline, reward
scorer, GRPO objective, optimizer schedule, rollout sampling, and trainer lifecycle.
Switching `--arm native_veomni` vs `--arm invariant_veomni` changes **strictly**:

- `actor_rollout_ref.model.{external_lib, use_fused_kernels}`
- `actor_rollout_ref.actor.{use_fused_kernels, veomni.*_implementation}`
- `actor_rollout_ref.ref.veomni.*_implementation`
- `actor_rollout_ref.rollout.engine_kwargs.vllm.*` (model-specific invariant cache/plugin settings)
- `ray_kwargs.ray_init.runtime_env.env_vars.{VLLM_BATCH_INVARIANT, VLLM_PLUGINS, VERL_USE_EXTERNAL_MODULES, VERL_USE_EXTERNAL_PLUGINS}`

Arm 2-FP8 (`arms/invariant_veomni_fp8.yaml`, extending `arms/invariant_veomni` with per-model `_arm_overrides` in `models/{qwen35,qwen38,qwen4_35b,glm5,inkling2,deepseek_v41}.yaml`) inherits the same VeOmni FSDP2 engine, BF16 KV cache, STE/Pure-FP8 backward, data pipeline, and rollout sampling as `arms/invariant_veomni.yaml` for Qwen3.5 (`EP=1`), Qwen3.8 (`TP4/EP8`), Qwen4-35B-A3B (`TP1/EP1`), GLM-5.3 (`TP8/EP8`), Inkling-2-Small (`TP8/EP8`), and DeepSeek-V4.1-Flash (`TP8/EP8`), switching **strictly** to SM100 FP8 W8A8 (`E4M3`, `1x128` act / `128x128` weight, `0-ULP`) via `actor_rollout_ref.model.external_lib` (`invariant_kernel.integrations.veomni.verl_qwen3_5_fp8` / `verl_qwen3_8_fp8` / `verl_qwen4_35b_fp8` / `verl_glm5_fp8` / `verl_inkling2_fp8` / `verl_deepseek_v41_fp8`), `ray_kwargs.ray_init.runtime_env.env_vars.VERL_USE_EXTERNAL_MODULES`, and `actor_rollout_ref.rollout.engine_kwargs.vllm.additional_config.{qwen35_fp8_w8a8,qwen38_fp8_w8a8,qwen4_fp8_w8a8,glm5_fp8_w8a8,inkling2_fp8_w8a8,deepseek_v41_fp8_w8a8}: true` (verified by `entry/rl/validate.py`, including strict `native_veomni` vs `invariant_veomni_fp8` isolation). `configs/rl/base.yaml` and `entry/rl/main.py` also pin `VERL_FILE_LOGGER_ROOT` off the repository root so VeRL's `FileLogger` never creates a shadowing `<repo_root>/invariant_kernel/` namespace directory.

Arm 3 (`arms/native_veomni_tis.yaml`) shares the exact same native VeOmni FSDP2 engine, stock vLLM
rollout, and runtime environment as `native_veomni` (`VLLM_BATCH_INVARIANT: "0"`,
`VLLM_PLUGINS: ""`, zero-arithmetic `verl_default` compat shim), enabling VeRL Token-level
Truncated Importance Sampling (Token-TIS) rollout correction
(`algorithm.rollout_correction.rollout_is: token`, `rollout_is_threshold: 2.0`,
`bypass_mode: false`, `rollout_is_batch_normalize: false`, `loss_type: ppo_clip`).
Switching `--arm native_veomni` vs `--arm native_veomni_tis` changes **strictly** keys under
`algorithm.rollout_correction.*` (verified by `entry/rl/validate.py`).

Arm 4 (`arms/native_veomni_sc.yaml`) inherits `arms/native_veomni` verbatim (zero
`invariant_kernel` operators or vLLM plugins), enabling Score Centering (`bypass_mode: true`,
`loss_type: reinforce`, `actor.policy_loss.loss_mode: score_centering`, Top-K=128 vLLM logprob
capture with `max_logprobs: 128`, and `invariant_kernel.integrations.verl.score_centering` in
`VERL_USE_EXTERNAL_MODULES`). Switching `--arm native_veomni` vs `--arm native_veomni_sc` changes
**strictly** score-centering rollout correction, `actor.policy_loss.*`,
`rollout.custom.score_centering*`, `rollout.engine_kwargs.vllm.max_logprobs`, and
`VERL_USE_EXTERNAL_MODULES` (verified by `entry/rl/validate.py`).

No non-I/O environment switches appear in any config layer.

## Quickstart

Prepare model checkpoints and VeRL parquet datasets once on local NVMe:

```bash
python3 tools/prepare_rl_assets.py model qwen35
python3 tools/prepare_rl_assets.py dataset geo3k
```

Compose and inspect clean resolved YAML (CPU-only, writes nothing with `--dry-run`):

```bash
python3 -m entry.rl.main compose \
  --recipe configs/rl/recipes/qwen35_geo3k.yaml \
  --arm native_veomni \
  --dry-run

python3 -m entry.rl.main compose \
  --recipe configs/rl/recipes/qwen35_geo3k.yaml \
  --arm invariant_veomni \
  --dry-run
```

Materialize a resolved config and provenance receipt into an output directory:

```bash
python3 -m entry.rl.main compose \
  --recipe configs/rl/recipes/qwen35_geo3k.yaml \
  --arm invariant_veomni \
  --model-path ./models/Qwen3.5-35B-A3B \
  --data-dir ./data/geo3k \
  --output-dir ./outputs/qwen35_geo3k_inv
```

Validate configuration contracts, asset paths, and single-variable arm isolation:

```bash
python3 -m entry.rl.main validate \
  --recipe configs/rl/recipes/qwen35_geo3k.yaml \
  --arm invariant_veomni \
  --diff-against native_veomni \
  --check-paths
```

Dry-run or launch through VeRL 0.10.0 (using the frozen RL interpreter):

```bash
.venv/bin/python -m entry.rl.main launch \
  --recipe configs/rl/recipes/qwen35_geo3k.yaml \
  --arm invariant_veomni \
  --output-dir ./outputs/qwen35_geo3k_inv \
  --dry-run
```

## Portable Dataset Reward Scorers

Dataset scoring functions live outside the core `invariant_kernel` kernel/integration
package under [`entry/rl/datasets/`](../../entry/rl/datasets/__init__.py):

- `entry/rl/datasets/geo3k.py` (`compute_boxed_score`, `compute_score`) — Geo3K and DAPO-17k
- `entry/rl/datasets/mmr1.py` (`compute_boxed_score`) — MMR1-RL strictly rule-gradable multimodal math & science
