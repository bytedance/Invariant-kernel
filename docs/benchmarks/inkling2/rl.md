<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Inkling-2-Small — Stage 4: End-to-End Pure-VeOmni FP8 RL (`8×` & `32×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | [SFT](sft.md) | **RL**.
Composable RL config layers live in [`configs/rl/README.md`](../../../configs/rl/README.md);
model profile lives in [`configs/rl/models/inkling2.yaml`](../../../configs/rl/models/inkling2.yaml);
implementation contract lives in [`docs/implementation/inkling2.md`](../../implementation/inkling2.md).

---

## 1. Single-Node `8×B200` Tier-B 6L (`76.16B`) Pure-VeOmni FP8 RL Smoke

Recipe: [`configs/rl/recipes/inkling2_small_tierb_8gpu.yaml`](../../../configs/rl/recipes/inkling2_small_tierb_8gpu.yaml)
(`FSDP=8, EP=8`, `enable_fsdp_offload=false`, `param_offload=true`, `optimizer_offload=true`,
rollout `TP=8 + EP=8`, `kv_cache_dtype=bfloat16`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`,
`gpu_memory_utilization=0.85`, `train_batch_size=32`, `max_prompt_length=2048`, `max_response_length=8192`,
`GATE1_MODELS["inkling2"]` capture in `src/invariant_kernel/integrations/verl/gate1.py`, and single-node
Socket NCCL `runtime_env` forwarding in `tools/launch_rl_job.sh` at `pre-release`).

### Verified Stage 4 2-Step `0-ULP` RL Smoke (`8×B200` Tier-B 6L, `invariant_veomni_fp8`)

Full `8×B200` VeRL-VeOmni `invariant_veomni_fp8` 2-step RL smoke passed end-to-end with **`exit_code=0`** and exact **`0-ULP`** parity at `pre-release` (`FSDP=8, EP=8`, `enable_fsdp_offload=true`, `param_offload=false`, `optimizer_offload=false`, rollout `TP=8 + EP=8`, `enable_prefix_caching=true`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `cudagraph_capture_sizes=[1,2,4,8,16,32,64]`, `gmu=0.75`, `train_batch_size=8, n=4`, `max_prompt_length=1024, max_response_length=512, max_model_len=2048`, `temperature=1.0`, wall `6m25s`):

- **Gate 1 (`gate1_step0.json`):** **`gate1_passed: true`**, **`16,384 / 16,384` bitwise equal** (`0` mismatches, `first_mismatch: null`, shape `[32, 512]` FP32); identical raw payload SHA-256 `dc70ae6c3c75fd675c64b14b12d3c01e82d0c4f59a0457246446fb411b791916` on both `actor_old_logprobs` and `rollout_logprobs` (`token_ids` SHA-256 `7de41535d0582d76a87a5ab2e5c872d05a5a996c0c0a94640628bfd3df0c82e3`).
- **Stage 4 Fixes Verified in This Run:** `pre-release` (`GATE1_MODELS["inkling2"]`), `pre-release` (`NCCL_NET=Socket` + `NCCL_IB_DISABLE=1` Ray `runtime_env` forwarding), `pre-release` (`Inkling2Processor` `hf_processor` wrapper), `pre-release` (persistent non-frozen `e_score_correction_bias` export under `export_trainable_only=True`), and `pre-release` (2-pass paged ShortConv eliminating same-step prefix-cache RAW race + native `page_size=256` SM100 CuTe paged attention with fail-closed dispatch).

| Step | Tokens | `probs_diff_max` | `kl` / `k3_kl` | `pearson_corr` | `ppl_ratio` (`train == rollout` PPL) | `gen` (s) | `old_lp` (s) | `adv` (s) | `update_actor` (s) | `update_weights` (s) | `step` (s) | Peak HBM Alloc / Resv (GiB) | Reward |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `28,976` | **`0.0`** | **`0.0` / `0.0`** | **`1.0`** | **`1.0`** (`80228.859375`) | `9.20` | `15.41` | `0.05` | `49.55` *(1st-step compile)* | `13.13` *(refit `6.91s` init / `2.18s` s1)* | `103.34` | `23.94 / 45.21` | `0.0` *(6L tiny)* |
| **2** | `28,520` | **`0.0`** | **`0.0` / `0.0`** | **`1.0`** | **`1.0`** (`81238.703125`) | `3.25` | `9.24` | `0.05` | `5.26` | `9.26` *(worker refit `2.17s`)* | **`27.07`** | `23.94 / 45.22` | `0.0` *(6L tiny)* |

### Verified Stage 4 Pure-FP8 Forward + Backward 2-Step `0-ULP` RL (`8×B200` Tier-B 6L, `invariant_veomni_fp8`)

Re-run of the identical `8×B200` Tier-B 6L 2-step RL recipe on **`pre-release`** (Pure-FP8 MoE forward + backward with `dSiTU` / `1e-12` bwd floor, FSDP2 FP8 AllGather with `gpu_l2_cache=False` in colocated RL, backward-overlapped AVX-512 BF16 CPU AdamW with `bf16_rs_fp32_groups=0`, and hybrid `cpu:gloo,cuda:nccl` `_PosixVmmSymmHandle` SymmP2P) passed end-to-end with **`exit_code=0`**, **`0-ULP`** parity across every token of Steps 0–2, **`1.85×`** faster steady step, and **`-8.03 / -10.57 GiB`** lower actor peak HBM (`enable_prefix_caching=true`, wall **`5m33s` = `333s`**):

- **Gate 1 (`gate1_step0.json`):** **`gate1_passed: true`**, **`16,384 / 16,384` bitwise equal** (`0` mismatches, `first_mismatch: null`, shape `[32, 512]` FP32); identical raw payload SHA-256 `742a156145dc00abfc243f0bb8ba11ab227024cc4f9a33154600d420eca521a7` on both `actor_old_logprobs` and `rollout_logprobs` (`token_ids` SHA-256 `89350aca381cd5f36823a04766eb60abbc1a333303e9e8533ec0ee48cc062fcb`).
- **Route Audit (`INKLING2_VEOMNI_INVARIANT_FP8_TRAINING_ROUTE`):** `fp8_w8a8=true`, `fp8_backward=true`, `fp8_all_gather_params=12`, `fp8_cpu_cache_enabled_params=12` (prefilled `12`), `fp8_gpu_l2_cache_enabled_params=0` (`gpu_l2_cache=False` preserving vLLM sleep/wake HBM headroom), `bf16_rs_groups=36`, **`bf16_rs_fp32_groups=0`**, `cpu_adamw_state_dtype="bfloat16_mixed_fp32_small"` (`97.55%` BF16 elements, `40` FP32-contract params preserved), and **`0` SymmP2P fallback warnings**.

| Step | Tokens | `probs_diff_max` | `kl` / `k3_kl` | `pearson_corr` | `ppl_ratio` (`train == rollout` PPL) | `gen` (s) | `old_lp` (s) | `adv` (s) | `update_actor` (s) | `update_weights` (s) | `step` (s) | Peak HBM Alloc / Resv (GiB) | CPU Mem (GB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `28,976` | **`0.0`** | **`0.0` / `0.0`** | **`1.0`** | **`1.0`** (`80897.984375`) | `7.10` | `18.24` | `0.05` | `8.40` | `9.66` *(refit `6.62s` init / `2.20s` s1)* | `59.60` | **`15.91 / 34.65`** | `1,242.4` |
| **2** | `28,520` | **`0.0`** | **`0.0` / `0.0`** | **`1.0`** | **`1.0`** (`81873.96875`) | **`3.08`** (`-5.2%`) | **`0.65`** (**`14.2×`**) | `0.05` | **`2.97`** (**`1.77×`**) | **`7.86`** (`-15.2%`, refit `2.20s`) | **`14.62`** (**`1.85×`**) | **`15.91 / 34.65`** (**`-8.03 / -10.57`**) | `1,531.3` |

- **Step 2 Speedup vs `pre-release` BF16-STE:** Full step `27.07 -> 14.62s` (**`1.85×` / `-46.0%`**, `243.87 tok/s/GPU`), `old_log_prob` `9.24 -> 0.65s` (**`14.2×` / `-93.0%`** via cached FP8 AllGather), `update_actor` `5.26 -> 2.97s` (**`1.77×` / `-43.5%`** via Pure-FP8 MoE bwd + bwd-overlapped AVX-512 BF16 CPU AdamW), `update_weights` `9.26 -> 7.86s` (`-15.2%`), and peak actor HBM `23.94 / 45.22 -> 15.91 / 34.65 GiB` (**`-8.03 / -10.57 GiB`**).

- **Cold Initialization Milestone:** `8/8` VeOmni Actor & Ref init `138s` (`ep_sharded_stream_load` `6/6` MXFP8 shards + page-cache eviction), `vLLMHttpServer` (`TP=8 + EP=8`) `177s` cold compile (`PIECEWISE 7/7 [00:00]` + `FULL 7/7 [00:07]`, `enable_sleep_mode=True`, `visual.*` preservation), `checkpoint engine manager initialized` → `all initialize finished, ready to fit` (`419s` cold init).
- **Archive:** `experiments/2026-12-06_inkling2_small_onboarding/summary.md`.

---

## 2. 4-Node `32×B200` Full 48L (`594.05B`) Pure-VeOmni FP8 RL

| Recipe | Workload | Topology & Offload | Context Envelope | Measured / Screened Operating Point (`32×B200`) | Status |
| --- | --- | --- | --- | --- | --- |
| [`inkling2_small_geo3k_fp8_32gpu.yaml`](../../../configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml) | Geo3K multimodal (`invariant_veomni_fp8`, `freeze_vision_tower=true`) | `FSDP32 × EP8`, `enable_fsdp_offload=true`, `4× vLLM TP=8 + EP=8`, `gmu=0.85` | `max_model_len=4096`, `T_mb=65536 (K=1)`, frozen 23L ViT (`0.328B`) | **10/10 steps `0-ULP`** (`624,006/624,006` Gate 1 bitwise equal), steady **`130–147s/step`**, Actor **`52.94 / 73.85 GiB`** HBM (`+104 GiB` headroom), Step-10 test **`acc@1 = 85.36%`** | **PASS (`pre-release`, 10-step)** |
| [`inkling2_small_dapo_fp8_32gpu.yaml`](../../../configs/rl/recipes/inkling2_small_dapo_fp8_32gpu.yaml) | DAPO-Math-17k pure text (`invariant_veomni_fp8`) | `FSDP32 × EP8`, `enable_fsdp_offload=true`, `4× vLLM TP=8 + EP=8`, `gmu=0.85` | `max_response_length=16384`, `max_model_len=20480`, `T_mb=65536 (K=1)` | Actor `60.0 GiB` HBM (`+118.4 GiB`), Host RAM `3,124 GiB/node` (`+776 GiB`), Rollout `+62.1 GiB` KV & `+18.3 GiB` wake margin | Ready (`8×B200` 6L DAPO control **`8,192/8,192` `0-ULP` PASS**) |

### Verified 4-Node `32×B200` Full 48L (`594.05B`) Wave-2 OTF Geo3K Multimodal 10-Step `0-ULP` RL

Full `4×8 = 32×B200` Pure-VeOmni FP8 W8A8 (`invariant_veomni_fp8`) + Wave-2 SM100 `tcgen05` OTF `mRel/mDRel` attention + `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` CUDA Graphs + frozen 23L Perception Encoder ViT (`visual.*` sleep preservation + Step-0 422 frozen parameter sync) passed **10/10 steps** end-to-end on real 48L Inkling-2-Small weights and real Geo3K multimodal geometry (`exit_code=0`, wall `37m12s` including startup, 10 training steps, and Step-10 601-sample Geo3K test validation):

- **Gate 1 (`gate1_step0.json`):** **`gate1_passed: true`**, **`624,006 / 624,006` response tokens bitwise equal** (`0` mismatches, `first_mismatch: null`, shape `[512, 2048]` FP32); identical raw payload SHA-256 `9eb52caa1bf4cf96910d90bdbf71f4994bcad25a37a15cd4cb1842a3e3b66f36` on both `actor_old_logprobs` and `rollout_logprobs` (`token_ids` SHA-256 `3b0e5267a6d2d2c1ade7cbb302430561b57665d8ec69ff064e3bcf9196ea6c30`).
- **Multimodal `0-ULP` Fixes Verified in This Run:** (1) `Inkling2InvariantMultiModalProcessor` deduplicates consecutive `IMAGE_PAD_ID` (`200054`) runs from VeRL's HF-expanded `TokensPrompt` and matches ordered targets `[200005, 200054] -> [200005] -> [200054]`, eliminating double-expansion (`70 -> 119` tokens); (2) `inkling2_vit_bias_gelu_exact` uses ATen `F.gelu(..., approximate="none")` instead of Triton `libdevice.erf`, eliminating `1-ULP` drift between vLLM's `TRITON_LIBDEVICE_PATH` (`/usr/local/cuda/nvvm/libdevice/libdevice.10.bc`) and VeOmni's Triton-bundled `libdevice.10.bc`.

| Step | Tokens | `probs_diff_max` | `kl` | `grad_norm` | `pg_loss` | `resp_len` | `gen` (s) | `old_lp` (s) | `update_actor` (s) | `refit` (s) | `step` (s) | Peak Actor HBM Alloc / Resv (GiB) | Train Reward |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `719,638` | **`0.0`** | **`0.0`** | `0.208` | `0.0348` | `1,218.8` | `84.5` | `26.1` | `100.7` | `28.5` | `254.7` | `48.60 / 73.85` | `0.7193` |
| **2** | `687,954` | **`0.0`** | **`0.0`** | `0.140` | `0.0050` | `1,154.6` | `69.5` | `12.0` | `63.1` | `29.3` | `174.2` | `49.43 / 73.85` | `0.7256` |
| **3** | `791,850` | **`0.0`** | **`0.0`** | `0.126` | `0.0082` | `1,371.1` | `67.5` | `14.4` | `54.1` | `29.3` | `165.6` | `52.94 / 73.85` | `0.6676` |
| **4** | `761,790` | **`0.0`** | **`0.0`** | `0.162` | `0.0156` | `1,303.9` | `75.5` | `3.9` | `50.5` | `29.0` | `159.3` | `52.94 / 73.85` | `0.6572` |
| **5** | `760,107` | **`0.0`** | **`0.0`** | `0.154` | `0.0175` | `1,313.6` | `71.5` | `6.3` | `47.4` | `29.1` | `155.4` | `52.94 / 73.85` | `0.6799` |
| **6** | `736,579` | **`0.0`** | **`0.0`** | `0.097` | `0.0003` | `1,265.8` | `57.5` | `3.8` | `42.4` | `29.1` | `133.2` | `52.94 / 73.85` | `0.7314` |
| **7** | `613,234` | **`0.0`** | **`0.0`** | `0.102` | `0.0142` | `1,015.5` | `51.9` | `3.8` | `44.6` | `29.4` | `130.1` | `52.94 / 73.85` | `0.8166` |
| **8** | `699,465` | **`0.0`** | **`0.0`** | `0.131` | `-0.0135` | `1,185.6` | `63.5` | `3.8` | `46.4` | `29.4` | `143.4` | `52.94 / 73.85` | `0.7709` |
| **9** | `581,686` | **`0.0`** | **`0.0`** | `0.093` | `0.0054` | `954.4` | `55.5` | `6.4` | `44.6` | `29.4` | `136.4` | `52.94 / 73.85` | **`0.8744`** |
| **10** | `628,762` | **`0.0`** | **`0.0`** | `0.120` | `0.0177` | `1,057.9` | `53.5` | `11.3` | `51.9` | `29.3` | `146.5` | `52.94 / 73.85` | `0.7672` |

- **Step-10 Geo3K Test Validation (601 samples, `56.6s`):** **`val-core/acc@1 = 85.36%`** (`0.8536`), `val-aux/reward@1 = 0.8592`, `val-aux/format@1 = 91.01%`, zero aborted responses, zero OOMs across all 32 GPUs.
- **Archive:** [`experiments/2026-12-08_inkling2_small_wave2_otf_sft_and_geo3k_rl/report.md`](../../../experiments/2026-12-08_inkling2_small_wave2_otf_sft_and_geo3k_rl/report.md).
