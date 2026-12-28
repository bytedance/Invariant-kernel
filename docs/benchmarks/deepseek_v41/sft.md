<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# DeepSeek-V4.1-Flash — Stage 3A & 3B: Standalone VeOmni FP8 SFT (`8×` & `32×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | **SFT** | [RL](rl.md).
Exact `6N` MFU / `8N` HFU methodology lives in [Benchmarks Overview](../README.md#4-exact-6n-mfu-vs-8n-hfu-accounting);
reproduction CLI commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md);
retained kernel and FSDP2 offload optimizations live in [`docs/optimizations/norms_rope_head.md`](../../optimizations/norms_rope_head.md),
[`docs/optimizations/linear_and_gr.md`](../../optimizations/linear_and_gr.md),
[`docs/optimizations/moe_and_ep.md`](../../optimizations/moe_and_ep.md), and
[`docs/optimizations/runtime_and_system.md`](../../optimizations/runtime_and_system.md).

---

## 1. Stage 3A — `8×B200` Tier-B 6L (`182.81B` / `84.09B` Trainable) Standalone VeOmni FP8 SFT

Measured on `1×8×B200` (representative 6L Tier-B checkpoint `[0, 1, 2, 3, 20, 24] -> [0..5]`,
real tokenized **DAPO-Math-17k**, `FSDP=8, EP=8`, `ep_fsdp=1`, `seq_len=32768`,
`use_remove_padding=True`, `grad_ckpt=True`, `reshard_after_forward=all`). Active linear/conv
parameters (`compute_active_flops_per_token`, excl. embed, frozen L1 Engram `94.42 GiB`, and frozen
32L ViT): **`3.7691B`** (`3,769,139,200`; `2` SWA + `4` CSA2), **`6N = 23.9485 GFLOPs/tok`**
(`22.549` lin + `1.399` attn), **`8N = 31.8197 GFLOPs/tok`** (`1.329x`).

### 1.1 Stage 3A Pure-Text Progression (`invariant_veomni_fp8`, `FSDP=8, EP=8`, `seq_len=32768`)

| Run (`Commit`) | Offload / Optimizer | `tok/GPU` | `fwd_ms` | `bwd_ms` | `opt_ms` | `step_ms` | `tok/s/GPU` (`8×` total) | MFU `6N` (`@2250 / @1800`) | HFU `8N` (`@2250 / @1800`) | Peak HBM (`alloc / resv`) | Loss / Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `tierb6l_sweep` | `FSDP2-CPU-AdamW` (`opt_step=True`) | `32,768` | `3,875.2` | `2,437.7` | `5.33` | `6,308.3` | `5,194.5` (`41,556`) | `5.53% / 6.91%` | `7.35% / 9.18%` | `70.29 / 92.03 GiB` | `14.4137` (`ok`) |
| `tierb6l_sweep` | `FSDP2-CPU-AdamW` (`opt_step=True`) | `65,536` | `3,934.1` | `2,686.2` | `3.19` | `6,617.7` | `9,903.2` (`79,225`) | `10.54% / 13.18%` | `14.01% / 17.51%` | `100.59 / 128.63 GiB` | `12.0892` (`ok`) |
| `tierb6l_sweep` | `FSDP2-CPU-AdamW` (`opt_step=True`) | `131,072` | `3,315.2` | `4,321.2` | `2.21` | `7,646.5` | `17,141.4` (`137,131`) | **`18.24% / 22.81%`** | `24.24% / 30.30%` | `133.71 / 172.90 GiB` | `10.3232` (`ok`) |
| `r2_offload` | `FSDP2-CPU-AdamW` (`opt_step=True`) | `131,072` | `3,349.9` | `4,326.5` | `8.16` | `7,695.6` | `17,032.1` (`136,257`) | `18.13% / 22.66%` | `24.09% / 30.11%` | `150.60 / 173.21 GiB` | `14.3497` (`ok`) |
| **`r2_puregpu`** | `none` (`--no-include-optimizer-step`) | **`65,536`** | **`630.0`** | **`2,692.8`** | `0.00` | **`3,347.4`** | **`19,578.4`** (**`156,628`**) | **`20.84% / 26.05%`** | **`27.69% / 34.61%`** | `162.30 / 173.44 GiB` | `15.2196` (`ok`; `131K` OOM) |
| `r2_puregpu_actoff` | `none` + `--async-activation-offload` | `65,536` | `1,049.6` | `2,662.3` | `0.00` | `3,792.9` | `17,278.5` (`138,228`) | `18.39% / 22.99%` | `24.44% / 30.54%` | `162.31 / 173.40 GiB` | `15.2196` (`ok`; `98K/131K` OOM) |

- **Stage 3A Device Kernel Attribution:**
  - `r2_puregpu` (`65K`, wall `3,141.7 ms` / GPU sum `2,597.5 ms` = `82.7%`): `GEMM` `1,163.0 ms` (`37.0%` wall), `EP P2P` `748.3 ms` (`23.8%`), `Elementwise/Copy` `260.2 ms` (`8.3%`), `NCCL/FSDP` `142.9 ms` (`4.5%`), `Other` `92.8 ms` (`3.0%`), `mHC/Engram` `83.7 ms` (`2.7%`), `QSA` `54.3 ms` (`1.7%`), `Memcpy/Offload` `35.4 ms`, `LM Head` `9.0 ms`, `MoE non-GEMM` `8.1 ms`.
  - `r2_offload` (`131K`, wall `5,950.5 ms` / GPU sum `6,775.2 ms` = `113.9%`): `GEMM` `2,399.1 ms` (`40.3%`), `EP P2P` `1,805.7 ms` (`30.4%`), `Memcpy/Offload` `1,377.4 ms` (`23.1%`), `Elementwise/Copy` `473.6 ms` (`8.0%`), `NCCL/FSDP` `244.3 ms` (`4.1%`), `Other` `168.7 ms`, `mHC/Engram` `166.1 ms`, `QSA` `106.5 ms`.

---

## 2. Stage 3B R1 — `32×B200` Full 40L (`748.98B`) Official Real-Weight SFT

Full 40L active linear/conv params (`compute_active_flops_per_token`, excl. embed, frozen `188.83 GiB`
L1+L14 Engram, and frozen 32L ViT): **`16.7922B`** (`16,792,158,208`; `2` SWA + `38` CSA2),
`6N = 110.5915 GFLOPs/tok` (`8N = 147.2472`, `1.3315x`) at `seq_len=16384` and
`6N = 110.9534 GFLOPs/tok` (`8N = 147.6402`, `1.3307x`) at `seq_len=32768`.
Certified on official `deepseek-ai/DeepSeek-V4.1-Flash-1214` with real tokenized **DAPO-Math-17k**
(`FSDP=32, EP=8, ep_fsdp=4`, `--fsdp-cpu-offload --include-optimizer-step`, `reshard_after_forward=all`,
`grad_ckpt=True`, `seed=42`):

### 2.1 Stage 3B R1 Pure-Text DAPO-Math-17k Results (`32×B200`)

| Workload (`seq @ tok/GPU`) | Offload Configuration | `fwd_ms` | `bwd_ms` | `opt_ms` | `step_ms` | `tok/s/GPU` | `total tok/s` | **6N MFU (`@2250/@1800`)** | **8N HFU (`@2250/@1800`)** | Peak HBM Alloc / Resv | **SFT Loss** |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: |
| `16K @ 32K` (`2` seqs) | `FSDP2-CPU-AdamW` (`act_offload=False`) | `3,828.7` | `6,373.4` | `14.4` | `10,152.4` | `3,227.6` | `103,283.1` | `15.86% / 19.83%` | `21.12% / 26.40%` | `126.05 / 151.89 GiB` | `0.7007` |
| `32K @ 32K` (`1` seq) | `FSDP2-CPU-AdamW` (`act_offload=False`) | `3,966.8` | `6,365.1` | `14.3` | `10,382.7` | `3,156.0` | `100,993.1` | `15.56% / 19.45%` | `20.71% / 25.89%` | `126.05 / 153.76 GiB` | `0.6784` |
| `16K @ 49K` (`3` seqs) | `FSDP2-CPU-AdamW` + **`--async-activation-offload`** (Lever 1A) | `4,690.1` | `9,327.2` | `8.7` | `14,044.8` | `3,499.7` | `111,989.4` | `17.20% / 21.50%` | `22.90% / 28.63%` | **`96.73 / 129.03 GiB`** | `0.6951` |
| **`16K @ 65K`** (`4` seqs) | `FSDP2-CPU-AdamW` + **`--async-activation-offload`** (Lever 1A) | **`5,048.4`** | **`11,120.1`** | **`8.6`** | **`16,152.0`** | **`4,057.5`** | **`129,838.7`** | **`19.94% / 24.93%`** | **`26.55% / 33.19%`** | **`107.87 / 142.73 GiB`** | **`0.6872`** |

- **Lever 1A (`--async-activation-offload`) Impact:** Offloading 40L saved checkpoint frames (`48.75 GiB` in `mhc.py` alone at `32K`) cut `Post-Forward` activation delta from `+69.52 GiB` (`32K`) to `+25.66 GiB` (`65K`, **`-68.5 GiB`** vs OOM at `65K`), unlocked `49K` and `65K tok/GPU` with **`0` allocator retries / `0` OOMs**, and lifted `6N` MFU by **`+4.08 pp`** (`15.86% -> 19.94% @2250`, **`24.93% @1800`**, exceeding the `>= 18%` Stage 3B gate in Decision 0022).
- **Host-RAM Cache Limit Guardrail:** On `3,904 GiB/node` hosts, uncapped or `64–96 GB/rank` `--activation-offload-host-cache-limit-gb` drove host RAM to `3,713–3,721 / 3,904 GiB` (`8` ranks/node + `~2.6 TiB` FSDP2 CPU states) and triggered Linux OOM; capping `--activation-offload-host-cache-limit-gb` to `16–24 GB/rank` (`20 GB/rank` in Stage 3B R2) keeps host RAM cleanly bounded.

### 2.2 Stage 3B R1 Pure-GPU Kernel Breakdown & Rank-0 HBM Timeline (`32×B200`)

- **`16K@32K`:** Profiled wall = `9,514.8 ms` | Pure GPU sum = `19,979.9 ms` (`210.0%` GPU busy, `excluded_cpu_events=24`).
- **`32K@32K`:** Profiled wall = `9,520.7 ms` | Pure GPU sum = `20,108.0 ms` (`211.2%` GPU busy, `excluded_cpu_events=24`).
- **`16K@65K` (Lever 1A):** Profiled wall = `16,819.5 ms` | Pure GPU sum = `41,545.9 ms` (`247.0%` GPU busy, `excluded_cpu_events=24`).

| Bucket | `16K@32K` ms (`% wall`, `calls`) | `32K@32K` ms (`% wall`, `calls`) | `16K@65K` Lever 1A ms (`% wall`, `calls`) | Attribution / Lever 2 Target |
| --- | ---: | ---: | ---: | --- |
| `NCCL/FSDP` | `9,687.7` (`101.8%`, `210`) | `9,611.3` (`101.0%`, `210`) | `11,091.4` (`65.9%`, `210`) | 4-node IB floor (amortized `-35.9 pp` wall share at `65K`) |
| `Memcpy/Offload` | `1,811.3` (`19.0%`, `1,514`) | `1,820.7` (`19.1%`, `1,514`) | `12,711.4` (`75.6%`, `1,992`) | Overlapped D2H/H2D activation + FSDP offload streams |
| `GEMM` | `4,252.4` (`44.7%`, `7,535`) | `4,236.2` (`44.5%`, `7,535`) | `8,323.5` (`49.5%`, `8,239`) | Pure-FP8 routed/shared/dense GEMMs (Lever 2B `wo_a` `-50.4 ms/40L @32K`) |
| `EP P2P` | `2,780.1` (`29.2%`, `1,960`) | `2,936.4` (`30.8%`, `1,960`) | `6,384.2` (`38.0%`, `2,840`) | Real DAPO routing-skew NVLink 5 `EP=8` P2P |
| `Elementwise/Copy` | `857.7` (`9.0%`, `10,005`) | `857.2` (`9.0%`, `9,981`) | `1,812.7` (`10.8%`, `13,255`) | Primary **Lever 2A** target (`SharedSwiGLU` + `mHC` + `wq_a+wkv`) |
| `Other` + `mHC/Engram` | `536.4` (`5.6%`, `3,462`) | `536.3` (`5.6%`, `3,466`) | `1,102.4` (`6.6%`, `4,230`) | **Lever 2A** single-consumer `mHC` + `L2-5` index hoist |
| `QSA` + `MoE non-GEMM` + `LM Head` | `54.2` (`0.6%`, `1,007`) | `110.1` (`1.2%`, `1,083`) | `120.3` (`0.7%`, `1,499`) | Negligible (`< 1.2%` wall) |

- **Rank-0 HBM Phase Timeline (`32K@32K` vs `16K@65K` Lever 1A):**
  - Pre-Forward: `21.901 / 26.246 GiB` vs `21.945 / 30.121 GiB`.
  - Post-Forward (saved ckpts): `91.422 GiB` (`+69.522`) vs **`47.600 GiB` (`+25.655`)**.
  - Peak Backward: `126.043 / 141.644 GiB` vs **`107.868 / 139.068 GiB`** (`0` retries, `0` OOMs; clean drain back to `21.901 / 21.945 GiB` post-step).

---

## 3. Stage 3B R2 — Post-Lever-2A/2B `32×B200` Full 40L SFT

Verified on `4×8 = 32×B200` (`pre-release`, `FSDP=32, EP=8, ep_fsdp=4`, official 40L checkpoint + real
**DAPO-Math-17k**, `--async-activation-offload --activation-offload-host-cache-limit-gb 20`):
both `16K@65K` and `32K@65K` passed `4/4` nodes with **`degradations=[]` (`0` silent cliffs)**,
**`0` allocator retries / `0` OOMs**, **`+414 GiB` Host RAM headroom** (`3,465.7–3,489.8 / 3,904 GiB`),
and **`-3.51 GiB` alloc / `-10.07 GiB` reserved HBM** vs R1:

| Workload (`seq @ tok/GPU`, `pre-release`) | `fwd_ms` | `bwd_ms` | `opt_ms` | `step_ms` | `tok/s/GPU` (`total`) | **6N MFU (`@2250/@1800`)** | **8N HFU (`@2250/@1800`)** | Peak HBM (`alloc / resv`) | Peak Host RAM | `degradations` | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | ---: |
| **`16K @ 65K`** (`host_cap=20G`) | **`4,849.2`** | `11,518.0` | `8.1` | `16,369.7` | `4,003.5` (`128,112`) | **`19.68% / 24.60%`** | `26.20% / 32.75%` | **`104.36 / 132.66 GiB`** | `3,470.5–3,489.7 GiB` | **`[]` (0)** | `0.6874` |
| **`32K @ 65K`** (`host_cap=20G`) | **`4,809.4`** | `11,534.0` | `7.9` | `16,353.3` | **`4,007.5`** (`128,240`) | **`19.76% / 24.70%`** *(**`+4.20 pp`** vs `32K@32K`)* | **`26.30% / 32.87%`** | **`104.36 / 136.58 GiB`** | `3,465.7–3,489.8 GiB` | **`[]` (0)** | `0.6820` |

### 3.1 Lever 2 Compute Delta (`16K@65K`: `pre-release`) & `host_cap=20G` Eviction-Stall Diagnosis

- **Profiled step wall:** `16K@65K`: `16,629.4 ms` (`44,048.0 ms` pure GPU = `264.9%`, `excluded_cpu_events=24`); `32K@65K`: `16,605.5 ms` (`44,964.9 ms` pure GPU = `270.8%`).

| Bucket (`16K@65K`) | R1 `pre-release` ms (`calls`) | R2 `pre-release` ms (`calls`) | R2 `32K@65K` ms (`calls`) | Verified Delta (`16K@65K`) |
| --- | ---: | ---: | ---: | --- |
| `Elementwise/Copy` | `1,812.7` (`13,255`) | **`517.3`** (`4,095`) | `522.2` (`4,095`) | **`-1,295.4 ms` (`-71.5%`, `-9,160` launches)** — Lever 2A `SharedSwiGLU`/`mHC`/`wq_a+wkv` |
| `mHC/Engram` | `531.6` (`815`) | **`438.0`** (`655`) | `437.2` (`655`) | **`-93.5 ms` (`-17.6%`, `-160` launches)** (`_mhc_bwd_dx_pre_accum` `198.3 ms` in `Other`) |
| `GEMM` | `8,323.5` (`8,239`) | **`8,164.9`** (`6,689`) | `8,383.2` (`6,689`) | **`-158.6 ms` (`-1,550` launches)** — Lever 2B grouped FP8 `wo_a` bwd |
| `LM Head` | `9.08` (`96`) | **`0.56`** (`96`) | `0.56` (`96`) | **`16.2×` faster** (`sm100_selected V=129,280`) |
| `QSA` + `MoE non-GEMM` + `Other` | `682.0` (`4,818`) | `815.6` (`5,035`) | `912.3` (`5,259`) | Includes `_mhc_bwd_dx_pre_accum_kernel` (`198.3 ms`) |
| `EP P2P` | `6,384.2` (`2,840`) | `6,787.9` (`2,840`) | `6,399.0` (`2,840`) | NVLink 5 `EP=8` straggler wait |
| `Memcpy/Offload` | `12,711.4` (`1,992`) | `12,648.5` (`744`) | `12,179.2` (`744`) | All 40/40 layers offloaded (`100 GiB/rank` live PCIe traffic) |
| `NCCL/FSDP` | `11,091.4` (`210`) | `14,675.1` (`210`) | `16,131.2` (`210`) | **`+3,583.7 ms` regression** caused by `host_cap=20G < 100G` `PinnedBufferPool` evictions |

- **Root Cause of `bwd_ms` Masking (`-1.46s` compute win hidden by `+3.58s` NCCL jitter):** All 40 layers × `2.50 GiB` = `100 GiB/rank` are live at end-of-forward regardless of `host_cache_limit`, so setting `host_cap=20G` saved **`0 GiB`** peak Host RAM (`3,489.7 GiB`) while forcing `PinnedBufferPool.release` (`veomni/distributed/async_offload.py`) to wait synchronously and call `cudaFreeHost`/`cudaHostAlloc` on **32/40 layers (`640 GiB/node`)** every step (`mmap_sem` jitter across 32 ranks). Meanwhile GPU HBM stayed at `104.36 / 178.35 GiB` (`+74 GiB` idle HBM), motivating **Lever 1B** (`pre-release`: `src/invariant_kernel/integrations/veomni/activation_offload.py`) below.

---

## 4. Stage 3B R3 — Lever 1B HBM-Derived Partial-Layer Offload

Verified on `4×8 = 32×B200` (`pre-release` with Lever 1B `pre-release`, `FSDP=32, EP=8, ep_fsdp=4`,
official 40L checkpoint + real **DAPO-Math-17k**, `--async-activation-offload` with auto partial-layer
selection & zero-eviction host pool sizing): `32/32` ranks converged deterministically on
`source=auto_hbm`, `offloaded_layers=24/40 (0..23)`, `kept_on_hbm=16 (24..39)`, `sentinel=24`,
`boundary=2.500 GiB/L`, `live_offload=60.00 GiB`, `kept_hbm=40.00 GiB`, `ckpt_budget=41.50 GiB`,
`host_pool_cap=63.00 GiB` (`recommended=63.00 GiB`, `underprovisioned=False`), with
**`degradations=[]`**, **`0` allocator retries / `0` OOMs**, and **`-488 GiB/node` Peak Host RAM**
(`2,995–3,006 / 3,904 GiB`, `+898–903 GiB` headroom):

| Workload (`seq @ tok/GPU`, `pre-release`, `K=24/40`, `host_cap=63G`) | `fwd_ms` | `bwd_ms` | `opt_ms` | `step_ms` | `tok/s/GPU` (`total`) | **6N MFU (`@2250/@1800`)** | **8N HFU (`@2250/@1800`)** | Peak HBM (`alloc / resv`) | Peak Host RAM | `degradations` | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | :---: | ---: |
| **`16K @ 65K`** (auto partial `K=24/40`) | **`4,292.4`** | **`11,103.3`** | `8.1` | **`15,409.5`** | **`4,253.0`** (**`136,095`**) | **`20.90% / 26.13%`** *(**`+5.04 pp`** vs `16K@32K`)* | **`27.83% / 34.79%`** | `136.41 / 171.66 GiB` | **`2,995–3,002 GiB`** | **`[]` (0)** | `0.6875` |
| **`32K @ 65K`** (auto partial `K=24/40`) | **`4,454.0`** | **`11,104.4`** | `9.2` | **`15,518.0`** | **`4,223.2`** (**`135,143`**) | **`20.83% / 26.03%`** *(**`+5.27 pp`** vs `32K@32K`)* | **`27.71% / 34.64%`** | `136.41 / 164.12 GiB` | **`2,999–3,006 GiB`** | **`[]` (0)** | `0.6821` |

### 4.1 Stage 3B R2 -> R3 Pure-GPU Kernel Breakdown & Rank-0 HBM Timeline

- **Profiled step wall:** `16K@65K`: `15,851.0 ms` (`38,201.8 ms` pure GPU = `241.0%`, `excluded_cpu_events=24`); `32K@65K`: `15,879.8 ms` (`39,139.4 ms` pure GPU = `246.5%`, `excluded_cpu_events=24`).

| Bucket (`16K@65K` & `32K@65K`) | R2 `16K@65K` ms (`calls`) | **R3 `16K@65K` ms (`% wall`, `calls`)** | **R3 `32K@65K` ms (`% wall`, `calls`)** | Verified R2 -> R3 Delta (`16K@65K` / `32K@65K`) |
| --- | ---: | ---: | ---: | --- |
| `Memcpy/Offload` | `12,648.5` (`744`) | **`8,436.1`** (`53.2%`, `699`) | **`8,153.5`** (`51.4%`, `699`) | **`-4,212.5 ms (-33.3%)`** / **`-4,025.7 ms (-33.1%)`** — Lever 1B `K=24/40` |
| `NCCL/FSDP` | `14,675.1` (`210`) | **`13,990.5`** (`88.3%`, `210`) | **`15,156.0`** (`95.4%`, `210`) | **`-684.6 ms`** / **`-975.1 ms`** (`0` `cudaFreeHost` eviction jitter) |
| `EP P2P` | `6,787.9` (`2,840`) | **`5,859.4`** (`37.0%`, `2,840`) | **`5,725.0`** (`36.0%`, `2,840`) | **`-928.5 ms`** / **`-674.0 ms`** (reduced PCIe/host contention) |
| `GEMM` | `8,164.9` (`6,689`) | `8,196.5` (`51.7%`, `6,689`) | `8,304.9` (`52.3%`, `6,689`) | Steady Pure-FP8 routed/shared/dense + grouped `wo_a` |
| `Elementwise/Copy` | `517.3` (`4,095`) | **`504.2`** (`3.2%`, `4,095`) | **`510.9`** (`3.2%`, `4,095`) | **`-72.2%`** vs R1 `1,812.7 ms` (Lever 2A retained) |
| `mHC/Engram` | `438.0` (`655`) | `435.0` (`2.7%`, `655`) | `431.8` (`2.7%`, `655`) | `-18.2%` vs R1 `531.6 ms` |
| `QSA` + `MoE non-GEMM` + `Other` | `815.6` (`5,035`) | `779.5` (`4.9%`, `5,035`) | `856.7` (`5.4%`, `5,259`) | Compact attention/MoE overhead (`QSA`: `57.1 / 159.1 ms`) |
| `LM Head` | `0.56` (`96`) | **`0.58`** (`0.0%`, `96`) | **`0.58`** (`0.0%`, `96`) | **`15.7×`** faster vs R1 `9.08 ms` |

- **Rank-0 HBM Phase Timeline (`16K@65K`, `pre-release`):** Pre-Forward `21.946 / 27.592 GiB` -> Post-Forward `85.294 GiB` (`+63.348 GiB`, keeping 16 late layers = `40.00 GiB` resident in HBM) -> Peak Forward `112.955 / 127.633 GiB` -> Peak Backward **`136.404 / 156.147 GiB`** (`32K@65K`: `136.40 / 159.30 GiB`; `0` allocator retries, `0` OOMs), improving step wall by **`-960.2 ms` (`+1.22 pp` 6N MFU)** over R2 and **`-742.5 ms` (`+0.96 pp` 6N MFU)** over R1 at `16K@65K` (and **`-835.3 ms` / `+1.07 pp` vs R2**, **`+5.27 pp` vs `32K@32K`** at `32K@65K`).
- **Auto-Offload Planner Calibration Update (`usable_hbm_fraction=0.84` + `forward_prefetch_blocks` reserve):** Subsequent calibration in [`src/invariant_kernel/integrations/veomni/activation_offload.py`](../../../src/invariant_kernel/integrations/veomni/activation_offload.py) updated `estimate_available_ckpt_hbm_budget_bytes()` with `_DEFAULT_USABLE_HBM_FRACTION = 0.84` and an explicit `1.8 GiB * max(0, forward_prefetch_blocks - 1)` reserve for extra prefetched FSDP2 blocks, auto-deriving **`K=18/40`** (`48 GiB` pow2 slab) at `65,536 tok/GPU` and **`K=24/40`** at `73,728 tok/GPU` (`forward_prefetch_blocks=2`).
