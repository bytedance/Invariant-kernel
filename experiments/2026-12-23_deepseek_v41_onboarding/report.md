<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# DeepSeek-V4.1-Flash (`749B` / `552B` Trainable) End-to-End SM100 Pure-FP8 `0-ULP` Onboarding Report

- **Model:** `deepseek-ai/DeepSeek-V4.1-Flash-1214` (40L = 2L SWA + 38L CSA2 Sparse MQA + Two-Level Lightning Indexer, `748.98B` total excl. 3 MTP draft layers = `551.95B` trainable + `196.61B` frozen `1×32` UE8M0 FP8 Engram [`188.83 GiB`] + `411.8M` frozen 32L ViT with `73.4M` trainable Aligner; `E=384, K=6, I=2304, swiglu_limit=10.0` routed MoE + `1` shared expert, `H=5120, V=129280, RMSNorm eps=1e-20`, 4-stream `mHC`).
- **Hardware:** `1×8` and `4×8 = 32×` NVIDIA B200 (180 GB HBM3e, 400G RoCEv2).
- **Stack & Commits:** Unified Python `3.12` stack (`vllm 0.35.0+batchinvariant1.cu131`, `verl 0.10.0`, `transformers 5.27.1`, `veomni 0.1.15`, `torch 2.14.0`, `triton 3.8.0`, `cutlass-dsl 4.8.0`); milestones `pre-release`.
- **Structured Data & SSOT Scorecards:** [`metrics.json`](metrics.json) | [Kernel](../../docs/benchmarks/deepseek_v41/kernel.md) | [Inference](../../docs/benchmarks/deepseek_v41/inference.md) | [SFT](../../docs/benchmarks/deepseek_v41/sft.md) | [RL](../../docs/benchmarks/deepseek_v41/rl.md) | [Implementation](../../docs/implementation/deepseek_v41.md).

---

## 1. Stage 0 — Gate-2 Official-Weight Fidelity & Roofline Pre-Flight

- **Full-40L Official-Weight Gate-2 Verdict:** Pure-FP8 (`1×128 / 128×128` UE8M0) with `enable_kv_round=False` default passes Gate 2 vs official `32×32` FP8 + `1×32` MXFP4 + `kv_round=True` at `S=2048` (`cos=0.9911`, `KL=0.00788`, `top1=97.12%`, `top1@5=99.95%`, `selLP_MAE=0.0332`, `0-ULP` batch-invariant).
- **Topologies:** `1×8×B200` `TP=8 + EP=8` Pure-FP8 rollout (`94.5 GiB/GPU` incl. `23.6 GiB` TP8-sharded Engram, `+48.8 GiB` KV headroom at `gmu=0.88`, `3.6 GiB/GPU` compressed+SWA KV at `bs=64, seq=17,191`); `32×B200` `FSDP=32 × EP=8` SFT & RL (`16.7922B` active params, `6N = 110.59 / 110.95 GFLOPs/tok` at `16K / 32K`).

---

## 2. Stage 1 — SM100 `0-ULP` Kernels, `9/9` Campaign & Lever 2A/2B

- **Complete `9/9` `kbench --tier fast`:** `786/786` runnable `diagnostic_complete` (`0` fail, `20` NA), **`88.93%` `lat_ok`**, **`98.47%` `mem_ok`**, primary baselines (excl. QuACK) **`604/610 (99.02%)` `lat_ok`**: `sparse_mqa` **`72/72` (`0.3935x`, `2.54×` vs TileLang)**, `indexer` **`66/66` (`0.0380x`, `26.3×`, `54.9×` less student HBM)**, `mhc` **`83/84` (`0.3863x`, `2.59×`)**, `engram` **`28/28` (`0.0802x`, `12.5×`)**, `rope` **`72/72` (`0.0540x`, `18.5×`)**, `moe_route` **`56/56` (`0.1501x`, `6.66×`)**, `moe` (`swiglu_limit=10.0` vs `0.0`) **`56/56` (`1.0033x`)**, `rms_norm` vs Liger **`144/144` (`0.6365x`)**. **`9/9` `--canary-plus1` PASS (`60/60` pairs, `max 1.0751x`)**; `7/7` precompile (`242` CuTe AOT `.o`, `7.98s` warm); `10/10` GPU realism PASS.
- **Wave-1 / Wave-2 & Lever 2A/2B (`pre-release`, `21/21` GPU PASS, `0-ULP = EXACT`):**
  - `V=129,280` `sm100_selected`: `lat_ok` `37/64 -> 41/64` (`quack` `10/32 -> 15/32`), decode `B=1` **`306.53 -> 199.24 us` (`1.54×`, `0.9561x` Liger, `0.9999x` QuACK)**, isolated kernel **`123.9 -> 14.3 us` (`8.64×`)**, canary `6/6` `1.0424x`.
  - `H=128` RMSNorm `>2048` `0-ULP` fix: `block_r=8, num_warps=8` eliminates `1-ULP` FP32 `rstd` warp-split on `indexer.k_norm` (fixing `313,464 -> 0` RL Gate-1 mismatches).
  - Lever 2A/2B (`T=32768`, `1×B200`): `mHC` `_mhc_bwd_dx_pre_accum_kernel` `do_not_specialize=["M"]` **`16.141 -> 1.233 ms` (`13.1×`)** and 1L Attn+FFN `11.478 -> 9.374 ms` (**`-84.2 ms/40L`**; `POST_BWD 1024/4` `1.195 vs 1.047 ms` reverted in `pre-release`), `SharedSwiGLU` **`121.9 -> 14.0 ms/40L` (`8.73×`, `-107.9 ms/40L`)**, `wq_a+wkv` `dx_accum` **`1.398 -> 1.104 ms` (`1.27×`, `-15.3 ms/40L`)**, `L2-5` `win_topk` hoist (`80 -> 1`), grouped FP8 `wo_a` bwd **`4.871 -> 3.612 ms` (`1.35×`, `1,217.6 TF/s`, `-50.4 ms/40L`)**, in-place trailing RoPE bwd **`0.733 -> 0.138 ms` (`5.30×`)** + fused `sparse_mqa` inv-RoPE.
  - Guardrails: byte-budget EP/FSDP2 fast-path formulas + one-shot `degradation.py` telemetry + `tests/contracts/test_no_silent_perf_cliffs.py`.

---

## 3. Stage 2 — Full 40L `8×B200` Standalone vLLM (`TP=8 + EP=8`)

Mandatory `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` CUDA Graphs + `31×` GPU-dequant load (`952s -> 22.9–30.7s`):

| Case / Gate | Arm (`Commit`) | `0-ULP` Parity | Steady `gen_tok/s` (`med s`) | Ragged `gen_tok/s` (`med s`) | Notes |
| --- | --- | --- | ---: | ---: | --- |
| **C1** (`bs=96, P=256, G=256`) | `invariant_fp8` | **`PASS` (`0/1,024`)** | `4,422.3` (`5.557s`) | **`3,407.2`** (`4.508s`) | `pre-release`: `4,492.8` / `2,194.8` (`0/1,024`) |
| **C1** (`bs=96, P=256, G=256`) | `stock` (MXFP4 ref) | **`FAIL` (`1,023/1,024`)** | `8,833.2` (`2.782s`) | `6,449.5` (`2.382s`) | `0.53B/p` MXFP4 vs `1.03B/p` Pure-FP8 (`1.94×` weight bytes) |
| **C2** (`bs=64, P=512, G=4096`) | `invariant_fp8` | **`PASS` (`0/16,384`)** | `3,413.2` (`76.802s`, min `68.80s`) | **`2,743.9`** (`59.712s`) | `pre-release`: `3,738.7` / `2,689.5` (`0/16,384`) |
| **C2** (`bs=64, P=512, G=4096`) | `stock` (MXFP4 ref) | **`FAIL` (`16,381/16,384`)** | `6,550.4` (`40.019s`) | `4,861.5` (`33.701s`) | Non-invariant FlashInfer MXFP4 |
| **Geo3K MM + `sleep(level=2)`** | `invariant_fp8` | **`PASS` (`0/1,024` pre, `0/512` post-wake)** | — | — | HBM `1,036.18 -> 19.46 GiB` (**`1,016.72 GiB` freed**, `528.49 GiB` extra FP8 discarded), `8/8` frozen checksums exact |

---

## 4. Stage 3A & 3B — Standalone VeOmni Pure-FP8 SFT (`8×` & `32×B200`)

- **Stage 3A (`8×B200` Tier-B 6L, `3.7691B` active, `32K` DAPO-17k):** Pure-GPU `65K` hits **`20.84% / 26.05%` 6N MFU** (`27.69% / 34.61%` 8N HFU, `19,578.4 tok/s/GPU`, `3,347.4 ms`, `162.30 / 173.44 GiB`); offload `131K` hits **`18.24% / 22.81%` 6N MFU** (`7,646.5 ms`, `17,141.4 tok/s/GPU`).
- **Stage 3B R1 (`32×B200` Full 40L Official Weights + Real DAPO-Math-17k, `FSDP=32 × EP=8`, `pre-release`):**

| Workload (`seq @ tok/GPU`) | Offload / Code State | `step_ms` | `tok/s/GPU` (`total`) | **6N MFU (`@2250/@1800`)** | **8N HFU (`@2250/@1800`)** | Peak HBM (`alloc / resv`) | Loss |
| --- | --- | ---: | ---: | :---: | :---: | :---: | ---: |
| `16K @ 32K` (`2` seqs) | `FSDP2-CPU-AdamW` | `10,152.4` | `3,227.6` (`103.3K`) | `15.86% / 19.83%` | `21.12% / 26.40%` | `126.05 / 151.89 GiB` | `0.7007` |
| `32K @ 32K` (`1` seq) | `FSDP2-CPU-AdamW` | `10,382.7` | `3,156.0` (`101.0K`) | `15.56% / 19.45%` | `20.71% / 25.89%` | `126.05 / 153.76 GiB` | `0.6784` |
| `16K @ 49K` (`3` seqs) | Lever 1A `--async-activation-offload` | `14,044.8` | `3,499.7` (`112.0K`) | `17.20% / 21.50%` | `22.90% / 28.63%` | **`96.73 / 129.03 GiB`** | `0.6951` |
| **`16K @ 65K`** (`4` seqs) | **R1 Lever 1A `--async-activation-offload` (`pre-release`, `64G`)** | **`16,152.0`** | **`4,057.5`** (**`129.8K`**) | **`19.94% / 24.93%`** | **`26.55% / 33.19%`** | `107.87 / 142.73 GiB` | `0.6872` |
| **`16K @ 65K`** (`4` seqs) | **R2 Lever 2A/2B (`pre-release`, `host_cap=20G`, `degradations=[]`)** | `16,369.7` | `4,003.5` (`128.1K`) | **`19.68% / 24.60%`** | `26.20% / 32.75%` | **`104.36 / 132.66 GiB`** | `0.6874` |
| **`32K @ 65K`** (`2` seqs) | **R2 Lever 2A/2B (`pre-release`, `host_cap=20G`, `degradations=[]`)** | `16,353.3` | `4,007.5` (`128.2K`) | **`19.76% / 24.70%`** | **`26.30% / 32.87%`** | **`104.36 / 136.58 GiB`** | `0.6820` |
| **`16K @ 65K`** (R3) | **R3 Lever 1B Partial-Layer Offload (`pre-release`, `K=24/40`, `63G`, `degradations=[]`)** | **`15,409.5`** | **`4,253.0`** (**`136.1K`**) | **`20.90% / 26.13%`** | **`27.83% / 34.79%`** | `136.41 / 171.66 GiB` | `0.6875` |
| **`32K @ 65K`** (R3) | **R3 Lever 1B Partial-Layer Offload (`pre-release`, `K=24/40`, `63G`, `degradations=[]`)** | **`15,518.0`** | **`4,223.2`** (**`135.1K`**) | **`20.83% / 26.03%`** | **`27.71% / 34.64%`** | `136.41 / 164.12 GiB` | `0.6821` |

- **R2 -> R3 Compute & Partial-Offload Realization:** R2 verified Lever 2 compute savings on `32×B200` (`Elementwise/Copy 1,812.7 -> 517.3 ms` **`-71.5% / -1,295 ms`**, `mHC/Engram -17.6%`, `GEMM -158.6 ms`, `LM Head 9.08 -> 0.56 ms` **`16.2×`**, `degradations=[]`), while exposing that `host_cap=20G < 100G` live all-layer offloads saved `0 GiB` RAM and caused `32/40`-layer synchronous `cudaFreeHost` evictions (`NCCL/FSDP +3,584 ms`). **Lever 1B** (`pre-release`, `integrations/veomni/activation_offload.py`) replaced all-layer offload with HBM-derived early-layer partial offload (`32/32` ranks `source=auto_hbm, K=24/40, host_cap=63G, degradations=[], 0 retries/OOMs`): Stage 3B R3 cut **`Memcpy/Offload -4,212.5 ms (-33.3%)`**, **`EP P2P -928.5 ms`**, **`NCCL/FSDP -684.6 ms`**, and **Peak Host RAM `-488 GiB/node`** (`3,489.7 -> 2,995–3,002 GiB`), realizing **`15,409.5 ms` (`20.90%/26.13%` 6N MFU, `136.1K total tok/s`, `+5.04 pp` vs `16K@32K`)** at `16K@65K` and **`15,518.0 ms` (`20.83%/26.03%` 6N MFU, `+5.27 pp` vs `32K@32K`)** at `32K@65K`.

---

## 5. Stage 4A & 4B — Pure-VeOmni FP8 `0-ULP` RL (`8×` & `32×B200`)

- **Stage 4A (`8×B200` Tier-B 6L, `pre-release`, `EXIT_CODE=0`):**
  - **DAPO-Math-17k 2-step:** Gate 1 **`2,097,152 / 2,097,152` `0-ULP` PASS** (`[256, 8192]`, SHA-256 `344574e88d68b4b2d11c95a4abbd414d7a82aa61a29a0a23b46e143f8b4e8605`), Steps 1–2 `dmax=0.0, kl=0.0, pearson=1.0`, Step 2 `264.64s` (`65.56 / 96.12 GiB`).
  - **Geo3K Multimodal 2-step:** Gate 1 **`524,288 / 524,288` `0-ULP` PASS** (`[256, 2048]`, SHA-256 `2c4201132e35e507022a12b0cfdde51d862a26f78a9ea45aa7dfe32a328190b8`), Steps 1–2 `dmax=0.0, kl=0.0, pearson=1.0`, Step 2 `102.50s` (`55.80 / 89.00 GiB`).
  - **MB1 `weight_decay=0.0` finding:** Intra-step `actor/old_logprobs_mismatch_count` under `grad_norm=0` was localized to decoupled `AdamW(wd=0.01)` nudging 42 live FP32 `hc_*`/`attn_sink` params by `3e-8` (`1 FP32 ULP`) between MB0 and MB1 (`0/64 -> 61/64` MoE router flips, `D_KL=+0.1548`); setting `actor_rollout_ref.actor.optim.weight_decay=0.0` eliminates it completely.
- **Stage 4B (`32×B200` Full 40L, `pre-release`, `weight_decay=0.0`, `EXIT_CODE=0` on BOTH runs):**
  - **4B-1 DAPO-Math-17k 2-step (`dapo_2step_pre_release`, `39m50s`):** Step 1 Gate 1 **`1,265,275 / 1,265,275` `0-ULP` PASS** (`[512, 8795]`, identical SHA-256 `0c15adf5b0b12b0e831002fb2ff9991d29e78d09a1c12132e735b8f6ce1e81fa`, `resolved_sha256` `f1c14f07...`), Step 2 post-refit + `sleep(2)`/wake **`0 / 1,199,224` `0-ULP`** (`kl=0.0, k3_kl=0.0, ppl_ratio=1.0, chi2=0.0`), `actor/ppo_kl=0.00148`, `grad_norm=0.0608`, **`critic/score=0.7750 -> 0.7697`**, Step 2 **`223.95s`** (`old_lp=6.27s`, `upd_actor=32.84s`, `upd_wts=23.73s`), Actor `99.22 / 116.97 GiB` (telemetry peak `157.06 / 178.35 GiB`, Host RAM `2,504.7 / 3,904.8 GiB`).
  - **4B-2 Geo3K Multimodal 2-step (`geo3k_2step_pre_release`, `33m46s`, frozen 32L ViT + trainable Aligner):** Step 1 Gate 1 **`479,697 / 479,697` `0-ULP` PASS** (`[512, 2048]`, identical SHA-256 `59558092587c991883085998e5494e0204d9c6b09444c8df87b91037840cd082`, `resolved_sha256` `62049b01...`), Step 2 post-refit **`0 / 568,876` `0-ULP`** (`kl=0.0, k3_kl=0.0, ppl_ratio=1.0, chi2=0.0`), `actor/ppo_kl=0.00199`, `grad_norm=0.1247`, **`critic/score=0.7490 -> 0.8135`**, Step 2 **`155.92s`** (`old_lp=3.58s`, `upd_actor=35.97s`, `upd_wts=23.45s`), Actor `53.22 / 68.90 GiB` (telemetry peak `160.29 / 178.35 GiB`, Host RAM `2,496.1 / 3,904.8 GiB`).
