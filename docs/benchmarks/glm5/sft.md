<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# GLM-5.3 (744B) — Stage 3A & 3B: Standalone VeOmni FP8 SFT (`8×` / `32×` / `64×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | **SFT** | [RL](rl.md).
Exact `6N` MFU / `8N` HFU methodology lives in [Benchmarks Overview](../README.md#4-exact-6n-mfu-vs-8n-hfu-accounting);
reproduction CLI commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md);
optimization details live in [`docs/optimizations/moe_and_ep.md`](../../optimizations/moe_and_ep.md) and [`docs/optimizations/runtime_and_system.md`](../../optimizations/runtime_and_system.md).

---

## 1. Latest `v0.1.0a0-rc` SFT: Tier-B (`8×B200`) & Full 744B (`32×B200`, `2026-12-07`)

Archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json). Full 744B ran on `4×8×B200` (`FSDP=32, EP=8, grad_ckpt=True, fsdp_offload=True, opt_step=True`, real DAPO-17k parquet `17,398` docs, `loss_mean=0.5819`); Tier-B ran on `1×8×B200` (`FSDP=8, EP=8, grad_ckpt=True, opt_step=False`).

| Scale & Arm (`v0.1.0a0-rc`) | Topology | `(seq_len, tok/GPU)` | fwd_ms | bwd_ms | step_ms | tok/s/GPU (Total) | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Resv (GiB) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Tier-B (`7L`) BF16 | `FSDP=8, EP=8` | `(4096, 16384)` | `192.52` | `691.77` | `886.19` | `18,488.1` (`147,905`) | `27.01% / 33.77%` | `36.09% / 45.12%` | `78.07 / 115.43` | `ok` |
| Tier-B (`7L`) BF16 | `FSDP=8, EP=8` | `(4096, 32768)` | `364.87` | `1,326.72` | `1,687.32` | `19,420.2` (`155,361`) | `28.37% / 35.47%` | `37.91% / 47.39%` | `86.64 / 120.65` | `ok` |
| Tier-B (`7L`) **FP8** | `FSDP=8, EP=8` | `(4096, 16384)` | `160.30` | `654.44` | **`813.28`** | **`20,145.5`** (`161,164`) | `29.43% / 36.79%` | `39.33% / 49.16%` | `78.39 / 107.57` | `+8.96%` vs BF16 |
| Tier-B (`7L`) **FP8** | `FSDP=8, EP=8` | `(4096, 32768)` | `289.10` | `1,268.57` | **`1,554.79`** | **`21,075.6`** (`168,604`) | **`30.79% / 38.49%`** | **`41.15% / 51.43%`** | `87.15 / 126.26` | `+8.52%` vs BF16 |
| **Full 744B (`32×B200`) FP8** | **`FSDP=32, EP=8`** | **`(32768, 65536)`** | **`15,445.74`** | **`30,056.21`** | **`45,553.73`** (`45.55s`) | **`1,438.65`** (**`46,036.9`**) | **`17.90% / 22.38%`** | **`24.00% / 30.00%`** | **`135.22 / 166.24`** | **`-5.14s (-10.1%)`** vs `50.69s` (`opt=41.36 ms`) |

- **Major `-10.1%` Full-744B `32×B200` speedup:** Median step time dropped from `50.69s` (`16.09%` 6N on `2026-12-02`) to **`45.55s`** (`step_latencies_ms = [45554.2, 45414.4, 45553.7]`, **`17.90% / 22.38%` 6N MFU**, `402.76` eff / `540.09` hw TFLOP/s/GPU, real DAPO-17k parquet). Pure-GPU breakdown (`39,081.9 ms` wall, `68,530.4 ms` GPU = `175.35%` overlap): `NCCL/FSDP 17,310.6 ms (25.26% GPU)`, `GEMM 15,812.8 ms (23.07%)`, `MLA/DSA 12,526.7 ms (18.28%)`, `EP P2P 10,308.3 ms (15.04% GPU / 26.38% wall)`, `Memcpy/Offload 9,143.9 ms (13.34% GPU / 23.40% wall)`, `Elementwise/Copy 2,532.0 ms (3.69%)`.
- *Methodological note:* The Full 744B `32×B200` run above (`sft_glm5_32gpu_fp8.json`) executed on real DAPO-Math-17k parquet (`opt_step=True`), whereas the two single-node Tier-B `v0.1.0a0-rc` runs executed before real-dataset loading was added, with `dataset_path=None` (synthetic tokens, `opt_step=False`).

---

## 2. Historical Stage 3A — Tier-B (`7L, 42.6B`) Standalone VeOmni FP8 EP SFT (`1×8×B200`, `2026-12-02`)

From `experiments/2026-12-02_glm53_onboarding_and_rl/report.md`
and `metrics.json`
(`GLM-5.3-tiny-tierB`, `5.1405B` active params, `grad_ckpt=true`, `6N = 32.8742 GFLOPs/tok @4K`, `33.9605 GFLOPs/tok @32K`):

| Topology & Stage | `seq_len` / `tok/GPU` | Step Time | Throughput (`tok/s/GPU`) | Peak HBM (`alloc / resv`) | Speedup vs Baseline |
| --- | --- | ---: | ---: | --- | --- |
| `FSDP4 × EP4` FP8 baseline | `4K / 16K` | `1,310.4 ms` | `12,502.7` | `107.79 / 157.33 GiB` | `1.000x` |
| `FSDP4 × EP4` BF16 Round 2b | `4K / 16K` | `967.0 ms` | `16,943.8` | `107.91 / 150.65 GiB` | `+35.5%` |
| `FSDP4 × EP4` FP8 Round 2a | `16K / 16K` | `971.4 ms` | `16,866.2` | `107.79 / 139.85 GiB` | `+34.9%` |
| `FSDP4 × EP4` FP8 Round 3 | `4K / 16K` | **`847.7 ms`** | **`19,328.5`** | `107.72 / 142.62 GiB` | **`+54.6%`** |
| `FSDP4 × EP4` FP8 Round 3 | `32K / 32K` | **`1,696.2 ms`** | **`19,318.9`** | `113.09 / 154.62 GiB` | `99.95%` 4K retention |
| **`FSDP8 × EP8` FP8 Round 3** | **`4K / 16K`** | **`819.7 ms`** | **`19,988.4`** (`159,907` total) | **`60.60 / 94.53 GiB`** | **`+60.0%`** |
| `FSDP8 × EP8` Offload baseline | `32K / 65K` | `7,165.9 ms` | `9,145.5` (`13.80%` 6N `@2250`) | `71.22 / 104.31 GiB` | `1.000x` (offload ref) |
| **`FSDP8 × EP8` Pure-FP8 Offload** | **`32K / 65K`** | **`4,340.7 ms`** *(min `4,093.0 ms`)* | **`15,098.1`** (**`22.79% / 28.49%`** 6N) | **`61.07 / 80.66 GiB`** (`-23.65 GiB`) | **`+65.1%`** (`0-ULP` s1; DAPO-17K s5 `+0.0004`) |
| **`FSDP8 × EP8` Pure-FP8 GPU-Res** | **`32K / 65K`** | **`2,931.6 ms`** *(vs `3,369.2 ms`)* | **`22,355.0`** (**`33.74% / 42.18%`** 6N) | `146.92 / 175.63 GiB` | **`+14.9%`** (10-step DAPO-17K max `\|diff\|` `0.0026`) |

---

## 3. Stage 3B — Full 744B (`78L`) Multi-Node VeOmni FP8 SFT (`32×B200` & `64×B200`)

Measured on full `GLM-5.3-BF16` (`41.2493B` active params, `6N = 279.9529 GFLOPs/tok @32K`,
`8N = 375.4120 GFLOPs/tok @32K`, `seq_len=32768`, `tok/GPU=65536`, `--fsdp-cpu-offload`,
`--include-optimizer-step`; certified Pure-FP8 records archived in
`experiments/2026-12-06_glm5_pure_fp8/summary.md`
(`summary.json`) and
`experiments/2026-12-07_glm5_pure_fp8_64gpu/summary.md`
(`summary.json`); optimization
details in [`docs/optimizations/runtime_and_system.md`](../../optimizations/runtime_and_system.md)
and [`docs/optimizations/moe_and_ep.md`](../../optimizations/moe_and_ep.md)):

| Scale & Configuration | Topology | `seq_len` / `tok/GPU` | Median Step | `tok/s/GPU` (Total `tok/s`) | MFU `6N` (`@2250 / @1800`) | HFU `8N` (`@2250`) | Peak Alloc / Resv HBM | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `4×8×B200` (`32` GPUs), pre-opt | `FSDP=32, EP=8` | `32K / 65,536` | `57.29 s` | `1,143.9` (`36,605.9`) | `14.23% / 17.79%` | `19.09%` | `135.22 / 154.24 GiB` | `fwd + opt = 23.05 s` (`9.39 + 13.66 s`) |
| `4×8×B200` (`32` GPUs), `opt_v2` baseline | `FSDP=32, EP=8` | `32K / 65,536` | `50.69 s` *(min `49.45 s`)* | `1,292.8` (`41,369.5`, `+13.0%`) | `16.09% / 20.11%` | `21.57%` | `135.22 / 166.24 GiB` | Pipelined CPU AdamW + `cluster=(2,1,1)` EP P2P (`fwd + opt = 15.60 s`, `-32.3%`) |
| **`4×8×B200` (`32` GPUs), Pure-FP8 certified** | **`FSDP=32, EP=8`** | `32K / 65,536` | **`32,358.9 ms` (`32.36 s`)** *(min `31.20 s`)* | **`2,025.3`** (**`64,809.1`**, **`+56.66%`** vs `opt_v2`) | **`25.20% / 31.50%`** | **`33.79%`** (`42.24% @1800`) | **`136.97 / 164.31 GiB`** (`-1.93 GiB` resv) | Pure-FP8 bwd + coalesced FP8 AG + Two-Level L1→L2 cache + bwd-overlapped AVX-512 CPU AdamW (pure GPU `74.92s -> 47.05s`, `-37.2%`; precision-hardened at `pre-release`) |
| `8×8×B200` (`64` GPUs), cold page cache | `FSDP=64, EP=8` | `32K / 65,536` | `54.01 s` | — | `15.1%` (`@2250`) | — | `135.22 GiB` alloc | Cold post-download `fwd_ms = 19.36 s` |
| `8×8×B200` (`64` GPUs), warm / evicted (`opt_v2`) | `FSDP=64, EP=8` | `32K / 65,536` | `44.57 s` | `1,470.5` (`94,114`) | `18.3% / 22.9%` | — | `135.22 GiB` alloc | `fwd_ms = 9.44 s`; protected by `posix_fadvise(POSIX_FADV_DONTNEED)` in `fast_stream_load.py` |
| `8×8×B200` (`64` GPUs), BF16 (`invariant_veomni`, `pre-release`) | `FSDP=64, EP=8` | `32K / 65,536` | `39,263.29 ms` (`39.26 s`) | `1,669.1` (`106,825.1`) | `20.77% / 25.96%` | `27.85%` (`34.81% @1800`) | `128.12 / 157.49 GiB` | DAPO-17k `50` bench iters (`44/50` finite `0.5817 -> 0.0685`, `fwd 9.95s / bwd 29.32s`) |
| **`8×8×B200` (`64` GPUs), Pure-FP8 v2 (`invariant_veomni_fp8`, `pre-release`)** | **`FSDP=64, EP=8`** | `32K / 65,536` | **`28,020.01 ms` (`28.02 s`)** *(min `27.82 s`, `0.24%` CV)* | **`2,338.9`** (**`149,689.6`**, **`+40.13%`** vs 64G BF16) | **`29.10% / 36.38%`** | **`39.02%`** (`48.78% @1800`) | **`126.44 / 156.56 GiB`** (`-10.53 / -7.75 GiB` vs 32G) | **DAPO-17k `50/50` finite (`0.6134 -> 0.4969`); `1.4013x` vs 64G BF16 (`+8.33 pp` MFU); `115.48%` superlinear 32G→64G weak scaling (`1.1549x` per-GPU, `2.3097x` total); `150/150` GPU-L2 `10.55 GiB` slab (`100.0%` hit), `bf16_rs_fp32_groups=0`** |

---

## 4. Gate Verdict & Bottleneck Closures

- **Stage 3B Hard Gate (`>= 18.0%` `6N` MFU `@2250` per Decision 0018, 2026-12-28 amendment): PASS.**
  - Full 744B **Pure-FP8** clears the `>= 18.0%` hard gate decisively: **`1.40×`** above gate on `32×B200` (**`25.20%`** / `31.50% @1800`, `32,358.9 ms`, `+56.66%` vs `50.69 s` `opt_v2`) and **`1.62×`** above gate on `64×B200` (**`29.10%`** / `36.38% @1800`, `39.02% / 48.78%` 8N HFU, **`28,020.01 ms`**, `0.24%` CV, **`149,689.6` cluster tok/s**, `126.44 / 156.56 GiB`, `50/50` finite, `0` OOMs); the earlier pre-Pure-FP8 BF16-STE closeout snapshot (`v0.1.0a0-rc`: **`17.90%`** / `22.38% @1800`, `45.55 s` on `32×B200`) cleared the original `>= 13%` gate prior to the Pure-FP8 merge.
- **Host-side & EP P2P Baseline Gains (`32×B200`):** Combining Forward-Order Cross-Step Pipelined CPU AdamW (`src/invariant_kernel/integrations/veomni/fsdp2_cpu_offload_opt.py`) with SM100 `cluster=(2,1,1)` 2-SM TPC-packed EP P2P (`src/invariant_kernel/kernels/common/moe/ep_all2all.py`) cut `fwd + opt` by `-7.45 s` (`-32.3%`), dropped `Sm100EpStreamP2pKernel` from `16,807 -> 15,356 ms` (`-8.6%`), reduced `deep_gemm W13` by `-14.7%` and `QuACK` by `-6.3%` (`-2,497 ms` total pure GPU kernel sum), and lowered median step time from `57.29 s -> 50.69 s -> 45.55 s` (`v0.1.0a0-rc`).
- **64×B200 Superlinear Weak Scaling (`115.48%`, `pre-release`):** Scaling Pure-FP8 v2 from `32×B200` (`FSDP=32, EP=8`) to `64×B200` (`FSDP=64, EP=8`) achieves **`1.1549×` per-GPU** (**`2.3097×` total**) throughput while cutting peak HBM **`-10.53 GiB` allocated / `-7.75 GiB` reserved** (`136.97 -> 126.44 GiB` alloc). Halving FSDP shards shrinks the Two-Level FP8 shard cache from `21.10 -> 10.55 GiB`, holding all **`150/150`** FP8 shards inside GPU L2 (`7,800/7,800` hits, `100.0%` hit rate) and cutting `Memcpy/Offload` `-64.0%` (`2.40 -> 0.86 s`) and `EP P2P` `-41.2%` (`10.41 -> 6.12 s`), even with precision-hardened `bf16_rs_fp32_groups=0` (`NCCL/FSDP 16.09 s`, `GEMM 12.18 s`, `MLA/DSA 10.39 s`, `EP P2P 6.12 s`, `162.51%` GPU busy). Compared head-to-head against 64G BF16 (`39,263.29 ms`, `20.77%/25.96%` 6N MFU, `44/50` finite), Pure-FP8 v2 delivers **`1.4013×` (`+40.13%`, `+8.33 pp` MFU)** and `50/50` finite stability.
- **Pure-FP8 Closed-Loop Gains (`32×B200`, `pre-release`, precision-hardened at `pre-release`):** Combining Pure-FP8 SM100 dense/MoE/Sparse-MLA backward (`-28.2%` GEMM, `-19.6%` MLA/DSA, `-78.6%` MLA calls via `uint16` indexer skip), 4-wave FP8/INT8-`dx` EP `SymmP2P` (`-34.6%` EP P2P), coalesced 1B FP8 FSDP2 AllGather (`-42.0%` NCCL/FSDP), Two-Level CPU-L1→GPU-L2 FP8 shard cache + BF16 D2H persistent THP grads (`-73.1%` Memcpy/Offload), and backward-overlapped AVX-512 CPU AdamW (`1,145` units / `5,820` params, `-2.25 s` forward stall) cut pure GPU kernel sum from `74.92 s -> 47.05 s` (`-37.2%`) and median step from `50.69 s -> 32.36 s`. Post-audit hardening lowered backward-only `FP8_BWD_SCALE_FLOOR = 1e-12`, guarded INT8 `dx` against `Inf`/`NaN`, and restored `bf16_reduce_scatter_fp32_groups=False` default so FP32 router/indexer/norm groups retain full FP32 ReduceScatter.
- **Cold-Node Page-Cache Protection (`64×B200`):** Evicting newly staged `~1.5 TB` safetensors page cache via `posix_fadvise(POSIX_FADV_DONTNEED)` in `src/invariant_kernel/integrations/veomni/fast_stream_load.py` prevents Linux page-reclaim stalls that otherwise inflated `fwd_ms` from `9.44 s` to `19.36 s`.
