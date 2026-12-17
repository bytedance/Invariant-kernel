<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# GLM-5.3 (744B) — Stage 3A & 3B: Standalone VeOmni FP8 SFT (`8×` / `32×` / `64×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | **SFT** | [RL](rl.md).
Exact `6N` MFU / `8N` HFU methodology lives in [Benchmarks Overview](../README.md#4-exact-6n-mfu-vs-8n-hfu-accounting);
reproduction CLI commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md);
optimization details live in [`docs/optimizations/moe_and_ep.md`](../../optimizations/moe_and_ep.md) and [`docs/optimizations/runtime_and_system.md`](../../optimizations/runtime_and_system.md).

---

## 1. Latest `release baseline v0.1.0a0-rc` SFT: Tier-B (`8×B200`) & Full 744B (`32×B200`, `2026-12-07`)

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

Recorded during the `2026-12-02` Tier-B onboarding sweep
(`GLM-5.3-tiny-tierB`, `5.1405B` active params, `grad_ckpt=true`, `6N = 32.8742 GFLOPs/tok @4K`, `33.9605 GFLOPs/tok @32K`):

| Topology & Stage | `seq_len` / `tok/GPU` | Step Time | Throughput (`tok/s/GPU`) | Peak HBM (`alloc / resv`) | Speedup vs Baseline |
| --- | --- | ---: | ---: | --- | --- |
| `FSDP4 × EP4` FP8 baseline | `4K / 16K` | `1,310.4 ms` | `12,502.7` | `107.79 / 157.33 GiB` | `1.000x` |
| `FSDP4 × EP4` BF16 Round 2b | `4K / 16K` | `967.0 ms` | `16,943.8` | `107.91 / 150.65 GiB` | `+35.5%` |
| `FSDP4 × EP4` FP8 Round 2a | `16K / 16K` | `971.4 ms` | `16,866.2` | `107.79 / 139.85 GiB` | `+34.9%` |
| `FSDP4 × EP4` FP8 Round 3 | `4K / 16K` | **`847.7 ms`** | **`19,328.5`** | `107.72 / 142.62 GiB` | **`+54.6%`** |
| `FSDP4 × EP4` FP8 Round 3 | `32K / 32K` | **`1,696.2 ms`** | **`19,318.9`** | `113.09 / 154.62 GiB` | `99.95%` 4K retention |
| **`FSDP8 × EP8` FP8 Round 3** | **`4K / 16K`** | **`819.7 ms`** | **`19,988.4`** (`159,907` total) | **`60.60 / 94.53 GiB`** | **`+60.0%`** |

---

## 3. Stage 3B — Full 744B (`78L`) Multi-Node VeOmni FP8 SFT (`32×B200` & `64×B200`)

Measured on full `GLM-5.3-BF16` (`41.2493B` active params, `6N = 279.9529 GFLOPs/tok @32K`,
`8N = 375.4120 GFLOPs/tok @32K`, `seq_len=32768`, `tok/GPU=65536`, `--fsdp-cpu-offload`,
`--include-optimizer-step`; recorded in [`docs/optimizations/runtime_and_system.md`](../../optimizations/runtime_and_system.md)
and [`docs/optimizations/moe_and_ep.md`](../../optimizations/moe_and_ep.md)):

| Scale & Configuration | Topology | `seq_len` / `tok/GPU` | Median Step | `tok/s/GPU` (Total `tok/s`) | MFU `6N` (`@2250 / @1800`) | HFU `8N` (`@2250`) | Peak Alloc HBM | Notes |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `4×8×B200` (`32` GPUs), pre-opt | `FSDP=32, EP=8` | `32K / 65,536` | `57.29 s` | `1,143.9` (`36,605.9`) | `14.23% / 17.79%` | `19.09%` | `135.22 GiB` | `fwd + opt = 23.05 s` (`9.39 + 13.66 s`) |
| **`4×8×B200` (`32` GPUs), optimized** | **`FSDP=32, EP=8`** | `32K / 65,536` | **`50.69 s`** *(min `49.45 s`)* | **`1,292.8`** (**`41,369.5`**, **`+13.0%`**) | **`16.09% / 20.11%`** | **`21.57%`** | **`135.22 GiB`** | Pipelined CPU AdamW + `cluster=(2,1,1)` EP P2P (`fwd + opt = 15.60 s`, `-32.3%`) |
| `8×8×B200` (`64` GPUs), cold page cache | `FSDP=64, EP=8` | `32K / 65,536` | `54.01 s` | — | `15.1%` (`@2250`) | — | `135.22 GiB` | Cold post-download `fwd_ms = 19.36 s` |
| **`8×8×B200` (`64` GPUs), warm / evicted** | **`FSDP=64, EP=8`** | `32K / 65,536` | **`44.57 s`** | **`1,470.5`** (**`94,114`**) | **`18.3% / 22.9%`** | — | **`135.22 GiB`** | `fwd_ms = 9.44 s`; protected by `posix_fadvise(POSIX_FADV_DONTNEED)` in `fast_stream_load.py` |

---

## 4. Gate Verdict & Bottleneck Closures

- **Stage 3B Hard Gate (`>= 13%` `6N` MFU `@2250`): PASS.**
  - Full 744B clears the hard gate decisively at **`17.90%`** (`22.38% @1800`, `45.55s` step on `v0.1.0a0-rc`, up from `16.09%` / `20.11%`) on `32×B200` and **`18.3%`** (`22.9% @1800`) on `64×B200` with `135.22 GiB` peak allocated HBM (`~43 GiB` headroom under B200's `178.35 GiB`).
- **Host-side & EP P2P Gains (`32×B200`):** Combining Forward-Order Cross-Step Pipelined CPU AdamW (`src/invariant_kernel/integrations/veomni/fsdp2_cpu_offload_opt.py`) with SM100 `cluster=(2,1,1)` 2-SM TPC-packed EP P2P (`src/invariant_kernel/kernels/common/moe/ep_all2all.py`) cut `fwd + opt` by `-7.45 s` (`-32.3%`), dropped `Sm100EpStreamP2pKernel` from `16,807 -> 15,356 ms` (`-8.6%`), reduced `deep_gemm W13` by `-14.7%` and `QuACK` by `-6.3%` (`-2,497 ms` total pure GPU kernel sum), and lowered median step time by `-11.5%` (`+13.0%` throughput).
- **Cold-Node Page-Cache Protection (`64×B200`):** Evicting newly staged `~1.5 TB` safetensors page cache via `posix_fadvise(POSIX_FADV_DONTNEED)` in `src/invariant_kernel/integrations/veomni/fast_stream_load.py` prevents Linux page-reclaim stalls that otherwise inflated `fwd_ms` from `9.44 s` to `19.36 s`.
