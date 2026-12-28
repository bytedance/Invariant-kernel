<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# DeepSeek-V4.1-Flash — Stage 2: Standalone vLLM Inference (`TP=8 + EP=8`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | **Inference** | [SFT](sft.md) | [RL](rl.md).
Implementation contract lives in [`docs/implementation/deepseek_v41.md`](../../implementation/deepseek_v41.md)
and Decision 0022;
CLI reproduction commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).

---

## 1. CPU Roofline Pre-Flight (`1×8×B200`, Full 40L `748.98B` / `551.95B` Trainable)

Screened via `tools/proofline/fsdp_offload_roofline.py` with exact parameter accounting across the
40-layer backbone (excl. 3 DSPark MTP draft layers): `543.58B` native MXFP4 (`1×32` UE8M0) routed
MoE + `8.37B` non-MoE trainable (`16.87B` active) + `196.61B` frozen `1×32` UE8M0 FP8 Engram
(`188.83 GiB` total: L1 `94.42 GiB`, L14 `94.42 GiB`) + `411.8M` frozen 32L ViT (`73.4M` trainable
Aligner). Exact 4-layer compressed KV (`2.5` effective KV-source layers: L2/L8/L14 `r=2` + L20
`r=1`, `512` KV + `128` index K in BF16 = `3,200 B/tok` -> `3.3 GiB/GPU` at `bs=64, seq=17,191`)
plus 40L `W=128` SWA ring (`0.31 GiB/GPU`) totals **`3.6 GiB/GPU`**:

| Rollout Weight Mode (`TP=8 + EP=8`, `bs=64`, `seq=17,191`, `gmu=0.88`) | Status | Exact Weights / GPU | KV + SWA / GPU | KV Headroom | Wake Margin | Decode Read | TP P2P Floor | Verdict |
| --- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| **Native MXFP4 MoE + FP8 Attn + TP8-Sharded FP8 Engram** | **FEASIBLE** | `62.1 GiB` (`38.5 + 23.6`) | `3.6 GiB` | `+81.2 GiB` | `+18.4 GiB` | — | `1.44 ms` | Stock vLLM reference (non-invariant) |
| **Pure-FP8 W8A8 Rollout (`0-ULP`) + TP8-Sharded FP8 Engram** | **FEASIBLE** | **`94.5 GiB`** (`70.9 + 23.6`) | **`3.6 GiB`** | **`+48.8 GiB`** | **`+18.4 GiB`** | **`8.32 ms`** | `1.44 ms` | **Primary Stage 2 & Stage 4 RL rollout** |
| **Pure-FP8 W8A8 Rollout (`0-ULP`) + CPU-Pinned Engram** | **FEASIBLE** | `70.9 GiB` (`0` GPU Engram) | `3.6 GiB` | `+72.4 GiB` | `+18.4 GiB` | `8.32 ms` | `1.44 ms` | Optional extra-KV mode |

---

## 2. Stage 2 — Full 40L `8×B200` Standalone vLLM (`TP=8 + EP=8`)

Executed on `1×8×B200` (`vllm==0.35.0+batchinvariant1.cu131`, official `deepseek-ai/DeepSeek-V4.1-Flash-1214`
40L checkpoint, `TP=8, EP=8`, `dtype=bfloat16`, `kv_cache_dtype="bfloat16"`, `gpu_memory_utilization=0.75`,
`enable_chunked_prefill=True`, `enable_prefix_caching=True`, `max_num_batched_tokens=16384`,
`max_num_seqs=96`, mandatory `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` CUDA Graphs on
`invariant_fp8`). GPU-side MXFP4/FP8 dequant + UE8M0 re-quant cut 40L checkpoint load
by **`31×`** (`952s -> 22.9–30.7s`).

> **Precision attribution note:** `stock` vLLM (`VLLM_BATCH_INVARIANT=0`, `FLASHINFER_MLA_SPARSE_DSV41`)
> executes native MXFP4 (`0.53125 B/param`) routed MoE weights and fails `0-ULP` parity on `>99.9%`
> of tokens, whereas `invariant_fp8` executes Pure-FP8 W8A8 (`1.03125 B/param`, `1.94×` MoE weight
> bytes per decode step) to match VeOmni Pure-FP8 training bit-for-bit (`0-ULP`).

### 2.1 Full 40L Pure-Text Head-to-Head (`C1` & `C2`, `8×B200`, `TP=8 + EP=8`)

| Case & Workload | Arm (`Commit`) | `0-ULP` Parity (`B=1 == B=N`) | Steady Median (s) | Steady `gen_tok/s` (`total_tok/s`) | Ragged Median (s) *(min)* | Ragged `gen_tok/s` (`total_tok/s`) |
| --- | --- | --- | ---: | ---: | ---: | ---: |
| **C1** (`bs=96`, `P=256`, `G=256`, `max_len=4096`) | `invariant_fp8` | **`PASS` (`0/1,024` bit, `0/1,024` tok)** | `5.470` | `4,492.8` (`8,985.6`) | `6.998` *(4.498)* | `2,194.8` (`4,034.9`) |
| **C1** (`bs=96`, `P=256`, `G=256`, `max_len=4096`) | **`invariant_fp8`** | **`PASS` (`0/1,024` bit, `0/1,024` tok)** | **`5.557`** *(min `5.481`)* | **`4,422.3`** (`8,844.7`) | **`4.508`** *(min `4.445`)* | **`3,407.2`** (`6,263.7`) |
| **C1** (`bs=96`, `P=256`, `G=256`, `max_len=4096`) | `stock` (MXFP4 ref) | **`FAIL`** (`1,023/1,024` bit, `867` tok) | `2.782` | `8,833.2` (`17,666.5`) | `2.382` *(2.361)* | `6,449.5` (`11,856.5`) |
| **C2** (`bs=64`, `P=512`, `G=4096`, `max_len=8192`) | `invariant_fp8` | **`PASS` (`0/16,384` bit, `0/16,384` tok)** | `70.117` | `3,738.7` (`4,206.0`) | `60.918` *(60.880)* | `2,689.5` (`2,968.8`) |
| **C2** (`bs=64`, `P=512`, `G=4096`, `max_len=8192`) | **`invariant_fp8`** | **`PASS` (`0/16,384` bit, `0/16,384` tok)** | **`76.802`** *(min `68.799`)* | **`3,413.2`** (`3,839.9`) | **`59.712`** *(min `59.667`)* | **`2,743.9`** (`3,028.8`) |
| **C2** (`bs=64`, `P=512`, `G=4096`, `max_len=8192`) | `stock` (MXFP4 ref) | **`FAIL`** (`16,381/16,384` bit, `14,125` tok) | `40.019` | `6,550.4` (`7,369.2`) | `33.701` *(33.420)* | `4,861.5` (`5,366.3`) |

- **Exact `0-ULP` across all 4 `invariant_fp8` full-40L runs:** `0 / 34,816` combined bit mismatches (`0/1,024` on both C1 runs and `0/16,384` on both C2 runs), with `133.65–134.10 GiB/GPU` runtime footprint (`786,572–789,683` KV tokens at `gmu=0.75`).
- **Ragged `+1` non-128 stability:** C1 ragged throughput improved **`+55.2%`** (`2,194.8 -> 3,407.2 gen_tok/s`, median `6.998 -> 4.508s`) and C2 ragged improved to **`2,743.9 gen_tok/s`** (`59.712s` median, `0.4s` iter spread).

---

## 3. Full 40L Multimodal Geo3K `0-ULP` & `sleep (level=2)` / `wake_up` Lifecycle

Verified on `1×8×B200` (`TP=8 + EP=8`, official 40L weights, real Geo3K multimodal prompts `gen_len=64`, `load_time_s = 114.62s`, `total_wall_s = 263.26s`, `all_gates_passed = true`; matched identically on `pre-release`):

| Verification Phase | Gate / Metric | Verified Result |
| --- | --- | --- |
| **Phase 1: Pre-Sleep Geo3K MM `0-ULP`** | `pre_sleep_B8_vs_B1` (`8` samples × `64` tok) | **`PASS`** (`0/512` bit diffs, `0` tok diffs, `max_abs=0.0`, `b8=1.047s`) |
| **Phase 1: Pre-Sleep Geo3K MM `0-ULP`** | `pre_sleep_B16_vs_B1` (`16` samples × `64` tok) | **`PASS`** (`0/1,024` bit diffs, `0` tok diffs, `max_abs=0.0`, `b16=8.910s`) |
| **Phase 2: `sleep(level=2)` HBM Free** | `8×B200` GPU HBM sum (pre-sleep -> asleep) | **`1,036.178 -> 19.458 GiB`** (**`1,016.720 GiB` freed**, max **`2.441 GiB/GPU`** asleep) |
| **Phase 2: Extra FP8 Discardable Pool** | `cumem_asleep_total` (`discarded` / `cpu_backup`) | `733.469 GiB` (`535.375 GiB` discarded directly incl. **`528.486 GiB`** extra FP8 + `198.094 GiB` CPU backup; `worker_rss` delta `+198.426 GiB`) |
| **Phase 2: Frozen Preservation Checksums** | `vision.*`, `engram.*`, `rope_cos`, `engram_token_map` (`8/8` ranks) | **`preserved_frozen_checksums_exact_match = true`** (`8/8` TP ranks bit-exact) |
| **Phase 2: Lifecycle Timings** | `sleep_level2` / `wake_weights` / `reload_weights` / `wake_kv` | `11.107 s` / `2.125 s` / `26.621 s` / `0.263 s` |
| **Phase 3: Post-Wake Geo3K MM `0-ULP`** | `post_wake_B8_vs_pre_sleep_B1` & `post_wake_B8_vs_post_wake_B1` | **`PASS` (`0/512` & `0/512` bit diffs, `max_abs=0.0`)** |
