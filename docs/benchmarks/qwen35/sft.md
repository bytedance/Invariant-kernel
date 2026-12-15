<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.5-35B-A3B — Stage 3A & 3B: Standalone VeOmni SFT (`8xB200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | **SFT** | [RL](rl.md).
Exact `6N` MFU / `8N` HFU methodology lives in [Benchmarks Overview](../README.md#4-exact-6n-mfu-vs-8n-hfu-accounting);
reproduction CLI commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).

Section 1 records the latest `release baseline 2348c5c` `8xB200` sweep; Sections 2–4 below executed on `8x NVIDIA B200` (`FSDP=8`, `EP=1`, `grad_ckpt=True`,
`async_act_offload=False`, `opt_step=False`, `seed=42`, `bench=3`, except the single-step
breakdown `/tmp/q35_256k_inv_profile.json` with `bench=1`). Section 5 records the historical
9-topology `FSDP={2,4,8} × EP={1..FSDP}` (`seq_len=4096`, `4K..131K`, `warmup=2, bench=5`)
pre-opt vs post-opt (`cdb57c3`) scaling matrix, Section 6 records the historical `256K`
high-HBM (`FSDP={4,8}`, `seq_len={8K..64K}`) and `--no-grad-ckpt` (`EP={1,4,8}`) suite,
and Section 7 records the historical `a8f2089` FP8 W8A8 sweep.

- **Revisions compared:**
  - `native_veomni`: untouched VeOmni `0.1.12` native FSDP2 baseline.
  - `invariant_veomni (pre-fusion)`: prior to `0-ULP` training glue fusions (`f1c1cfe`).
  - `invariant_veomni (post-glue 7aca006)`: after `0-ULP` glue fusions (`chunked_output`, GDN/Attn splits, residual+RMSNorm, MoE router/shared VJP).
  - `invariant_veomni (+conv1d e9729f4)`: `--suite long` adding SM100 CuTe DSL `0-ULP` `causal_conv1d` forward + fused sliding-window backward (`3277f29`).
  - **`invariant_veomni (Causal-WY C=64 8f683b8)`**: replaces `CPR` GDN with `C=64` SM100 Causal-WY forward (`tcgen05`) and CuTe backward on top of Wave 1–7 FA4/MoE/RMSNorm optimizations (`warmup=2, bench=3`).

---

## 1. Latest `8×B200` `quick` + `long` (`native` vs BF16 vs FP8, `release baseline 2348c5c`, `2026-12-07`)

Measured on `8x NVIDIA B200` (`FSDP=8, EP=1, grad_ckpt=True, reshard=all, opt_step=False, async_act_offload=False`; archived in [`experiments/2026-12-08_five_model_2348c5c_closeout/report.md`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/summary.json)):

| `(seq_len, tok/GPU)` | Arm (`2348c5c`, `--suite long`) | fwd_ms | bwd_ms | step_ms | tok/s/GPU | vs Native | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Resv (GiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `(4096, 65536)` | `native_veomni` | `1,315.11` | `2,834.47` | `4,138.20` | `15,836.84` | — | `13.32% / 16.65%` | `17.76% / 22.20%` | `56.56 / 78.25` |
| `(4096, 65536)` | `invariant_veomni` | `704.84` | `1,856.14` | `2,559.09` | `25,609.13` | `+61.71%` | `21.53% / 26.92%` | `28.71% / 35.89%` | **`49.81 / 70.76`** |
| `(4096, 65536)` | **`invariant_veomni_fp8`** | `727.30` | `1,816.56` | **`2,541.20`** | **`25,789.39`** | **`+62.84%`** | **`21.69% / 27.11%`** | **`28.92% / 36.14%`** | `50.83 / 73.32` |
| `(32768, 65536)` | `native_veomni` | `1,433.23` | `3,409.13` | `4,837.09` | `13,548.65` | — | `15.64% / 19.55%` | `20.85% / 26.06%` | `56.56 / 78.15` |
| `(32768, 65536)` | `invariant_veomni` | `844.50` | `2,465.66` | `3,304.24` | `19,833.88` | `+46.39%` | `22.89% / 28.61%` | `30.52% / 38.15%` | **`49.81 / 70.81`** |
| `(32768, 65536)` | **`invariant_veomni_fp8`** | `837.63` | `2,421.41` | **`3,254.46`** | **`20,137.30`** | **`+48.63%`** | **`23.24% / 29.05%`** | **`30.99% / 38.73%`** | `50.83 / 71.68` |
| `(65536, 262144)` | `native_veomni` | `5,673.93` | `15,762.14` | `21,398.56` | `12,250.55` | — | `18.52% / 23.15%` | `24.70% / 30.87%` | `122.78 / 147.74` |
| `(65536, 262144)` | `invariant_veomni` | `3,282.71` | `11,248.01` | `14,505.98` | `18,071.44` | `+47.52%` | `27.32% / 34.15%` | `36.43% / 45.54%` | **`98.66 / 128.53`** |
| `(65536, 262144)` | **`invariant_veomni_fp8`** | `3,275.04` | `11,133.01` | **`14,400.15`** | **`18,204.25`** | **`+48.60%`** | **`27.52% / 34.41%`** | **`36.70% / 45.87%`** | `101.01 / 128.03` |
| `(131072, 262144)` | `native_veomni` | `6,670.07` | `20,637.78` | `27,262.41` | `9,615.59` | — | `21.42% / 26.78%` | `28.56% / 35.70%` | `122.78 / 147.74` |
| `(131072, 262144)` | `invariant_veomni` | `4,304.42` | `16,241.39` | `20,529.09` | `12,769.39` | `+32.80%` | `28.45% / 35.56%` | `37.93% / 47.41%` | **`98.66 / 128.53`** |
| `(131072, 262144)` | **`invariant_veomni_fp8`** | `4,322.43` | `16,156.60` | **`20,469.11`** | **`12,806.81`** | **`+33.19%`** | **`28.53% / 35.66%`** | **`38.04% / 47.55%`** | `101.02 / 128.03` |
| `(262144, 262144)` | `native_veomni` | `8,784.62` | `30,694.42` | `39,366.45` | `6,659.07` | — | `24.37% / 30.46%` | `32.49% / 40.61%` | `122.78 / 147.74` |
| `(262144, 262144)` | `invariant_veomni` | `6,438.34` | `26,241.98` | `32,624.82` | `8,035.11` | `+20.66%` | `29.40% / 36.76%` | `39.21% / 49.01%` | **`98.67 / 128.53`** |
| `(262144, 262144)` | **`invariant_veomni_fp8`** | `6,526.90` | `26,104.85` | **`32,570.33`** | **`8,048.55`** | **`+20.87%`** | **`29.45% / 36.82%`** | **`39.27% / 49.09%`** | `101.02 / 128.03` |

- **FP8 reverses `a8f2089` deficit and sets new `256K` record:** Whereas `invariant_veomni_fp8` trailed BF16 by `5.6%` at `a8f2089` (Section 7), on `2348c5c` FP8 **beats BF16 across all 5 lengths (`4K..256K`)** with `0` anomalies (standalone `--suite quick` also confirms `4K@64K` `2,540.53 ms` / `25,796.15 tok/s/GPU` and `32K@64K` `3,250.59 ms` / `20,161.23 tok/s/GPU`), reaching **`29.45% / 36.82%` `6N` MFU** (`39.27% / 49.09%` `8N` HFU) at `256K@256K` while saving `-21.76 GiB` alloc HBM vs `native_veomni` (`-24.11 GiB` for BF16).
- *Methodological note:* The single-node `2348c5c` SFT sweep above ran pre-`38d30f2` with `dataset_path=None` (synthetic tokens, `opt_step=False`); real DAPO-Math-17k parquet (`--dataset-path ./data/dapo17k`, `opt_step=True`) was used for the 32-GPU GLM-5.3 744B closeout run (`sft_glm5_32gpu_fp8.json`) and is the default for all subsequent Stage 3A/3B benchmarks.

---

## 2. `seq_len=4096` Scaling Sweep (`native_veomni` vs Pre-Glue vs Post-Glue vs Historical `+conv1d` / `8f683b8`)

| Arm & Revision | `tok/GPU` | Seqs | fwd_ms | bwd_ms | step_ms | tok/s/GPU | Total tok/s | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Res (GiB) | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `native_veomni` | `4096` | 1 | `348.52` | `476.36` | `823.72` | `4,972.6` | `39,780.6` | `4.18% / 5.23%` | `5.58% / 6.97%` | `42.90 / 55.92` | `/tmp/q35_nat_ep1.json` |
| `native_veomni` | `8192` | 2 | `371.24` | `622.11` | `991.41` | `8,263.0` | `66,104.0` | `6.95% / 8.69%` | `9.26% / 11.58%` | `43.81 / 57.03` | `/tmp/q35_nat_ep1.json` |
| `native_veomni` | `16384` | 4 | `481.10` | `923.66` | `1,403.48` | `11,673.9` | `93,390.8` | `9.82% / 12.27%` | `13.09% / 16.36%` | `45.63 / 60.70` | `/tmp/q35_nat_ep1.json` |
| `native_veomni` | `32768` | 8 | `751.35` | `1,551.55` | `2,298.09` | `14,258.8` | `114,070.1` | `11.99% / 14.99%` | `15.99% / 19.98%` | `49.27 / 66.12` | `/tmp/q35_nat_ep1.json` |
| `native_veomni` | `65536` | 16 | `1,309.07` | `2,828.47` | `4,134.44` | `15,851.2` | `126,809.8` | `13.33% / 16.66%` | `17.77% / 22.22%` | `56.56 / 78.28` | `/tmp/q35_nat_ep1.json` |
| `invariant_veomni` (pre-fusion) | `4096` | 1 | `425.61` | `556.95` | `981.58` | `4,172.9` | `33,382.9` | `3.51% / 4.39%` | `4.68% / 5.85%` | `42.47 / 54.99` | `/tmp/q35_inv_ep1.json` |
| `invariant_veomni` (pre-fusion) | `8192` | 2 | `427.29` | `617.26` | `1,045.19` | `7,837.8` | `62,702.6` | `6.59% / 8.24%` | `8.79% / 10.98%` | `42.97 / 56.06` | `/tmp/q35_inv_ep1.json` |
| `invariant_veomni` (pre-fusion) | `16384` | 4 | `487.15` | `861.90` | `1,349.99` | `12,136.4` | `97,091.4` | `10.21% / 12.76%` | `13.61% / 17.01%` | `43.93 / 59.13` | `/tmp/q35_inv_ep1.json` |
| `invariant_veomni` (pre-fusion) | `32768` | 8 | `642.02` | `1,406.30` | `2,044.92` | `16,024.1` | `128,192.5` | `13.47% / 16.84%` | `17.97% / 22.46%` | `45.84 / 61.43` | `/tmp/q35_inv_ep1.json` |
| `invariant_veomni` (pre-fusion) | `65536` | 16 | `1,081.15` | `2,514.89` | `3,591.30` | `18,248.5` | `145,988.3` | `15.35% / 19.18%` | `20.46% / 25.58%` | `50.66 / 71.29` | `/tmp/q35_inv_ep1.json` |
| `invariant_veomni` (post-glue `7aca006`) | `65536` | 16 | `900.33` | `2,143.32` | `3,038.53` | `21,568.3` | `172,546.6` | `18.14% / 22.67%` | `24.18% / 30.23%` | `49.81 / 70.76` | `/tmp/q35_post_inv_4k.json` |
| `invariant_veomni` (post-glue `7aca006`) | `131072` | 32 | `1,656.73` | `4,011.91` | `5,659.35` | `23,160.3` | `185,282.1` | `19.48% / 24.34%` | `25.97% / 32.46%` | `62.57 / 85.31` | `/tmp/q35_post_inv_4k.json` |
| `invariant_veomni` (`+conv1d e9729f4`) | `65536` | 16 | `893.22` | `2,032.27` | `2,921.26` | `22,434.1` | `179,473.0` | `18.86% / 23.58%` | `25.15% / 31.44%` | `49.80 / 63.06` | `/tmp/q35_v2_inv_long.json` |
| **`invariant_veomni` (`Causal-WY 8f683b8`)** | `65536` | 16 | **`694.36`** | **`1,842.86`** | **`2,529.64`** | **`25,907.2`** | **`207,258.0`** | **`21.79% / 27.23%`** | **`29.05% / 36.31%`** | `49.81 / 71.01` | `/tmp/sft_20261203_q35_long_cwy.json` |

- At `4K@64K`, `invariant_veomni` (`Causal-WY 8f683b8`) reaches **`25,907.2 tok/s/GPU`** (**`207,258.0` cluster tok/s**, **`+63.44%`** faster than untouched `native_veomni` `15,851.2 tok/s/GPU`, `-38.82%` step time, and `-391.62 ms` / `+15.48%` faster than `+conv1d e9729f4`), lifting `6N` MFU to **`21.79% / 27.23%`** (`29.05% / 36.31%` `8N` HFU). Prior to Causal-WY, `+conv1d` (`e9729f4`) reached `22,434.1 tok/s/GPU` (`+41.53%` vs native, `-6.76 GiB` allocated / `-15.22 GiB` reserved HBM) and cut `-117.27 ms` beyond `7aca006`.
- `Elementwise/Copy` dropped from `791.73 ms` (`20.28%` of wall, `5,324` calls — warning anomaly pre-fusion) to `297.52 ms` (`5.04%` of wall at `128K`, `0` anomalies post-fusion; `native_veomni` at `4K@64K` spent `1,728.72 ms` / `38.56%` of wall in `Elementwise/Copy`).

---

## 3. Multi-`seq_len` Scaling (`4K -> 32K -> 64K -> 128K -> 256K`)

| `(seq_len, tok/GPU)` | Seqs | GFLOPs/tok (`6N/8N`) | Arm & Revision | fwd_ms | bwd_ms | step_ms | tok/s/GPU | vs Native | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Res (GiB) | Artifact |
| --- | ---: | ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `(4096, 65536)` | 16 | `18.92 / 25.23` | `native_veomni` | `1,309.07` | `2,828.47` | `4,134.44` | `15,851.2` | — | `13.33% / 16.66%` | `17.77% / 22.22%` | `56.56 / 78.28` | `/tmp/q35_nat_ep1.json` |
| `(4096, 65536)` | 16 | `18.92 / 25.23` | `invariant` (`7aca006`) | `900.33` | `2,143.32` | `3,038.53` | `21,568.3` | `+36.07%` | `18.14% / 22.67%` | `24.18% / 30.23%` | `49.81 / 70.76` | `/tmp/q35_post_inv_4k.json` |
| `(4096, 65536)` | 16 | `18.92 / 25.23` | **`invariant` (`+conv1d`)** | `893.22` | `2,032.27` | **`2,921.26`** | **`22,434.1`** | **`+41.53%`** | **`18.86% / 23.58%`** | **`25.15% / 31.44%`** | **`49.80 / 63.06`** | `/tmp/q35_v2_inv_long.json` |
| `(32768, 32768)` | 1 | `25.97 / 34.62` | `native_veomni` | `817.58` | `1,865.65` | `2,679.52` | `12,229.1` | — | `14.11% / 17.64%` | `18.82% / 23.52%` | `49.27 / 65.59` | `/tmp/q35_post_nat_32k.json` |
| `(32768, 32768)` | 1 | `25.97 / 34.62` | `invariant` (`7aca006`) | `607.36` | `1,550.98` | `2,156.33` | `15,196.2` | `+24.26%` | `17.54% / 21.92%` | `23.38% / 29.23%` | `45.46 / 61.27` | `/tmp/q35_post_inv_32k.json` |
| `(32768, 65536)` | 2 | `25.97 / 34.62` | `native_veomni` | `1,422.42` | `3,390.95` | `4,806.85` | `13,633.9` | — | `15.73% / 19.67%` | `20.98% / 26.22%` | `56.56 / 78.15` | `/tmp/q35_post_nat_32k.json` |
| `(32768, 65536)` | 2 | `25.97 / 34.62` | `invariant` (`7aca006`) | `1,034.62` | `2,757.02` | `3,785.08` | `17,314.3` | `+26.99%` | `19.98% / 24.98%` | `26.64% / 33.30%` | `49.80 / 70.82` | `/tmp/q35_post_inv_32k.json` |
| `(32768, 65536)` | 2 | `25.97 / 34.62` | **`invariant` (`+conv1d`)** | `1,023.66` | `2,646.16` | **`3,663.16`** | **`17,890.6`** | **`+31.22%`** | **`20.65% / 25.81%`** | **`27.53% / 34.41%`** | **`49.80 / 63.53`** | `/tmp/q35_v2_inv_long.json` |
| `(65536, 262144)` | 4 | `34.02 / 45.36` | `invariant` (`7aca006`) | `4,350.26` | `12,720.48` | `17,047.08` | `15,377.6` | — | `23.25% / 29.06%` | `31.00% / 38.75%` | `98.65 / 122.86` | `/tmp/q35_256k_inv_s64k.json` |
| `(65536, 262144)` | 4 | `34.02 / 45.36` | **`invariant` (`+conv1d`)** | `4,282.61` | `12,294.52` | **`16,543.61`** | **`15,845.6`** | — | **`23.96% / 29.95%`** | **`31.94% / 39.93%`** | **`98.65 / 119.98`** | `/tmp/q35_v2_inv_long.json` |
| `(131072, 262144)` | 2 | `50.13 / 66.83` | `invariant` (`7aca006`) | `5,519.25` | `17,974.16` | `23,461.14` | `11,173.5` | — | `24.89% / 31.12%` | `33.19% / 41.49%` | `98.65 / 122.86` | `/tmp/q35_256k_inv_s128k.json` |
| `(131072, 262144)` | 2 | `50.13 / 66.83` | **`invariant` (`+conv1d`)** | `5,479.06` | `17,456.31` | **`22,908.35`** | **`11,443.2`** | — | **`25.49% / 31.87%`** | **`33.99% / 42.49%`** | **`98.65 / 119.99`** | `/tmp/q35_v2_inv_long.json` |
| `(262144, 262144)` | 1 | `82.34 / 109.78` | `native_veomni` | `8,610.31` | `30,651.14` | `39,204.70` | `6,686.6` | — | `24.47% / 30.59%` | `32.63% / 40.78%` | `122.78 / 147.86` | `/tmp/q35_256k_nat_s256k.json` |
| `(262144, 262144)` | 1 | `82.34 / 109.78` | `invariant` (`7aca006`) | `7,889.33` | `28,212.42` | `36,067.59` | `7,268.1` | `+8.70%` | `26.60% / 33.25%` | `35.46% / 44.33%` | `98.65 / 128.43` | `/tmp/q35_256k_inv_s256k.json` |
| `(262144, 262144)` | 1 | `82.34 / 109.78` | `invariant` (`+conv1d e9729f4`) | `7,824.68` | `27,687.69` | `35,476.05` | `7,389.3` | `+10.51%` | `27.04% / 33.80%` | `36.05% / 45.07%` | `98.66 / 120.50` | `/tmp/q35_v2_inv_long.json` |
| `(4096, 65536)` | 16 | `18.92 / 25.23` | **`invariant` (`c964c66`, FA4-v2)** | `885.67` | `2,031.45` | **`2,913.39`** | **`22,494.7`** | **`+41.91%`** | **`18.92% / 23.64%`** | **`25.22% / 31.53%`** | `49.81 / 70.76` | `/tmp/q35_20261126_sft_long.json` |
| `(32768, 65536)` | 2 | `25.97 / 34.62` | **`invariant` (`c964c66`, FA4-v2)** | `1,016.10` | `2,646.07` | **`3,655.19`** | **`17,929.6`** | **`+31.51%`** | **`20.69% / 25.87%`** | **`27.59% / 34.49%`** | `49.81 / 70.84` | `/tmp/q35_20261126_sft_long.json` |
| `(65536, 262144)` | 4 | `34.02 / 45.36` | **`invariant` (`c964c66`, FA4-v2)** | `4,157.44` | `12,086.53` | **`16,238.94`** | **`16,142.9`** | — | **`24.41% / 30.51%`** | **`32.54% / 40.68%`** | `98.65 / 123.05` | `/tmp/q35_20261126_sft_long.json` |
| `(131072, 262144)` | 2 | `50.13 / 66.83` | **`invariant` (`c964c66`, FA4-v2)** | `5,198.84` | `17,158.04` | **`22,334.68`** | **`11,737.1`** | — | **`26.15% / 32.69%`** | **`34.86% / 43.58%`** | `98.65 / 123.06` | `/tmp/q35_20261126_sft_long.json` |
| `(262144, 262144)` | 1 | `82.34 / 109.78` | **`invariant` (`c964c66`, FA4-v2)** | `7,320.06` | `27,142.25` | `34,422.43` | `7,615.5` | `+13.89%` | `27.87% / 34.84%` | `37.16% / 46.45%` | `98.66 / 128.44` | `/tmp/q35_20261126_sft_long.json` |
| `(262144, 262144)` | 1 | `82.34 / 109.78` | `invariant` (`0d3e6f4`, post-Waves-1–7) | `7,288.00` | `27,146.10` | `34,395.96` | `7,621.4` | `+13.98%` | `27.89% / 34.86%` | `37.19% / 46.48%` | `98.66 / 128.44` | `/tmp/q35_20261127_sft_long.json` |
| `(4096, 65536)` | 16 | `18.92 / 25.23` | **`invariant` (`Causal-WY 8f683b8`)** | **`694.36`** | **`1,842.86`** | **`2,529.64`** | **`25,907.2`** | **`+63.44%`** | **`21.79% / 27.23%`** | **`29.05% / 36.31%`** | `49.81 / 71.01` | `/tmp/sft_20261203_q35_long_cwy.json` |
| `(32768, 65536)` | 2 | `25.97 / 34.62` | **`invariant` (`Causal-WY 8f683b8`)** | **`824.50`** | **`2,452.62`** | **`3,264.59`** | **`20,074.8`** | **`+47.24%`** | **`23.17% / 28.96%`** | **`30.89% / 38.61%`** | `49.81 / 70.93` | `/tmp/sft_20261203_q35_long_cwy.json` |
| `(65536, 262144)` | 4 | `34.02 / 45.36` | **`invariant` (`Causal-WY 8f683b8`)** | **`3,246.84`** | **`11,214.66`** | **`14,445.62`** | **`18,147.0`** | — | **`27.44% / 34.30%`** | **`36.58% / 45.73%`** | `98.65 / 123.53` | `/tmp/sft_20261203_q35_long_cwy.json` |
| `(131072, 262144)` | 2 | `50.13 / 66.83` | **`invariant` (`Causal-WY 8f683b8`)** | **`4,271.52`** | **`16,290.19`** | **`20,534.27`** | **`12,766.2`** | — | **`28.44% / 35.55%`** | **`37.92% / 47.40%`** | `98.66 / 123.53` | `/tmp/sft_20261203_q35_long_cwy.json` |
| `(262144, 262144)` | 1 | `82.34 / 109.78` | **`invariant` (`Causal-WY 8f683b8`)** | **`6,556.89`** | **`26,361.79`** | **`32,890.61`** | **`7,970.2`** | **`+19.20%`** | **`29.17% / 36.46%`** | **`38.89% / 48.61%`** | `98.66 / 128.78` | `/tmp/sft_20261203_q35_long_cwy.json` |

- **`2026-12-03 @ 8f683b8` Causal-WY (`C=64`) `--suite long` (`/tmp/sft_20261203_q35_long_cwy.json`):** Beats pre-Causal-WY (`0d3e6f4`) across all 5 points (`4K@64K` **`-387.80 ms`**, `32K@64K` **`-387.03 ms`**, `64K@256K` **`-1,783.82 ms`**, `128K@256K` **`-1,834.65 ms`**, `256K@256K` **`-1,505.35 ms`**), reaching **`29.17% / 36.46%` `6N` MFU** and **`38.89% / 48.61%` `8N` HFU** at `256K@256K` (**`+19.20%`** faster than untouched `native_veomni`). Pure-GPU `256K@256K` `--profile-breakdown` records `34,727.86 ms` GPU on `33,077.36 ms` wall (**`104.99%`** overlap, `0` anomalies): `FA4/SWA 23,345.57 ms [67.22%]`, `GEMM 4,877.57 ms [14.05%]`, `NCCL/FSDP 2,846.98 ms [8.20%]`, `GDN 2,356.05 ms [6.78%]` (cut **`-31.98%`** from `3,463.90 ms` pre-Causal-WY), `Other 712.05 ms [2.05%]`, and `Elementwise/Copy 518.24 ms [1.49%]`.

- **`2026-11-27 @ 0d3e6f4` post-Waves-1–7 full `--suite long` re-verification (`/tmp/q35_20261127_sft_long.json`):** Zero regressions across all 5 points (`4K@64K` `2,917.44 ms` [`22,463.5 tok/s/GPU`], `32K@64K` `3,651.62 ms` [`17,947.1 tok/s/GPU`], `64K@256K` `16,229.44 ms` [`16,152.4 tok/s/GPU`], `128K@256K` `22,368.92 ms` [`11,719.1 tok/s/GPU`], and **`256K@256K` `34,395.96 ms` [`7,621.4 tok/s/GPU`, `27.89% / 34.86%` 6N MFU, `37.19% / 46.48%` 8N HFU, `0` anomalies]**).

- **`2026-11-26 @ c964c66` (SM100 FA4 Dual-Correction Split-D + `k3v4` + pipelined `virtual_fold`):** Cuts an additional **`-304.7 ms`** at `64K@256K`, **`-573.7 ms`** at `128K@256K`, and **`-1,053.6 ms`** at `256K@256K` (`35,476.05 -> 34,422.43 ms`, **`+13.89%`** faster than untouched `native_veomni`, reaching **`27.87% / 34.84%` 6N MFU** and **`37.16% / 46.45%` 8N HFU**; pure-GPU breakdown `36,211.97 ms` GPU on `34,604.96 ms` wall = `104.6%` overlap, `FA4/SWA 23,400.45 ms [64.6%]`, `GEMM 4,873.52 ms [13.5%]`, `GDN 3,463.90 ms [9.6%]`, `NCCL/FSDP 2,786.37 ms [7.7%]`, `0` anomalies).
- **SM100 `causal_conv1d` impact across the full `long` suite:** Consistently trims `117.3 ms` (`4K@64K`), `121.9 ms` (`32K@64K`), `503.5 ms` (`64K@256K`), `552.8 ms` (`128K@256K`), and **`591.5 ms`** (`256K@256K`), while dropping peak reserved HBM by `2.87–7.93 GiB` across every point (`-27.36 GiB` reserved / `-24.12 GiB` allocated vs `native_veomni` at `256K@256K`).

---

## 4. `256K @ 256K` Pure-GPU Breakdown & Amdahl Scaling Note

From `/tmp/q35_256k_inv_profile.json` (`invariant_veomni` pre-`conv1d` `7aca006`, `seq_len=262144`, `tok/GPU=262144`, `bench=1`, `step_ms=35,984.30 ms`, `MFU 26.66% / HFU 35.55% @2250`, profiled wall `38,567.87 ms`, sum pure GPU kernels `37,312.87 ms`, `96.75%` busy, `0` anomalies):

| GPU Kernel Bucket | GPU ms | % of Pure GPU | % of Wall | Calls | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `FA4/SWA` | `24,465.71` | **`65.57%`** | `63.44%` | `134` | `FlashAttentionBackwardSm100` `15,376.12 ms` (`10` calls) + `FixedRegionForwardSm100` `9,043.04 ms` (`20` calls) |
| `GEMM` | `4,810.99` | `12.89%` | `12.47%` | `3,385` | QuACK / SM100 linear & MoE GEMMs |
| `GDN` | `3,937.38` | `10.55%` | `10.21%` | `1,830` | Includes `causal_conv1d_bwd_kernel` (`522.45 ms`) + `_causal_conv1d_fwd_kernel` (`266.04 ms`) = `788.49 ms` before `3277f29` cut `~591.5 ms` |
| `NCCL/FSDP` | `2,460.31` | `6.59%` | `6.38%` | `267` | AllGather + FP32 ReduceScatter largely hidden at `256K` |
| `Other` | `1,034.70` | `2.77%` | `2.68%` | `4,074` | Aux reductions & metadata kernels |
| `Elementwise/Copy` | `533.35` | `1.43%` | `1.38%` | `2,862` | Well below `15%` anomaly ceiling after `f1c1cfe` glue fusions |
| `MoE non-GEMM` | `63.86` | `0.17%` | `0.17%` | `171` | Sort / SwiGLU / permute |
| `LM Head` | `3.79` | `0.01%` | `0.01%` | `384` | Fused chunked selected-logprob head |
| `Memcpy/Offload` | `2.77` | `0.01%` | `0.01%` | `423` | Zero activation offload stalls |

- **Amdahl scaling across `seq_len` at `256K tok/GPU`:** As quadratic full attention grows from `64K -> 128K -> 256K`, `FA4/SWA` rises cleanly from `33.57%` (`/tmp/q35_256k_inv_s64k.json`) -> `48.10%` (`/tmp/q35_256k_inv_s128k.json`) -> **`65.57%`** (`64.14%` in `/tmp/q35_256k_inv_s256k.json`), pushing latest `+conv1d` effective MFU monotonically from `18.86%` (`4K@64K`) -> `20.65%` (`32K@64K`) -> `23.96%` (`64K@256K`) -> `25.49%` (`128K@256K`) -> **`27.04%`** (`256K@256K`, **`36.05%` HFU `@2250` / `45.07%` HFU `@1800`**).

---

## 5. Full `FSDP={2,4,8} × EP={1..FSDP}` 9-Topology Matrix (`seq_len=4096`, `4K..131K`, Pre-Opt vs Post-Opt `cdb57c3`)

Historical sweeps (superseded by the `2348c5c` closeout in Section 1 and [`experiments/2026-12-08_five_model_2348c5c_closeout/report.md`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/report.md)):
- **Pre-opt baseline (`2026-11-25 @ 2b0de32`):** `90/90` `invariant_veomni` ok; `30/90` `native_veomni` ok (`EP>1` fails with upstream `CheckpointError` under non-reentrant `--grad-ckpt`).
- **Post-opt re-sweep (`2026-11-25 @ cdb57c3`, `120/120` ok):** `8xB200`, `seq_len=4096`, `tokens/GPU=4096..131072`, `grad_ckpt=True`, `opt_step=False`, `warmup=2, bench=5`; includes `9c2dcc8` SM100 EP `SymmP2P v3` 126 MiB L2 pool + `f1c1cfe`/`7aca006` Qwen3.5 `0-ULP` glue fusions & tempered BF16 LM head.

### 5.1 Per-Topology Post-Opt (`cdb57c3`) Peak & Speedup vs Pre-Opt (`2b0de32`)

| Arm | FSDP | EP | Post vs Pre Geomean (All / `>=32K`) | Pre-Opt Peak tok/s (`6N @2250`) | Post-Opt Peak tok/s (`@tok/GPU`) | Post-Opt MFU `6N` (`@2250/@1800`) | Post-Opt HFU `8N` (`@2250/@1800`) | `131K` Peak Alloc (GiB, `d` vs Pre) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`invariant_veomni`** | `4` | `1` | **`1.137x / 1.172x`** | `19,296.6` (`16.23%`) | **`23,078.1`** (`@128K`) | **`19.41% / 24.26%`** | **`25.88% / 32.34%`** | `89.86` (`-1.70`) |
| `invariant_veomni` | `8` | `1` | `1.130x / 1.164x` | `19,071.6` (`16.04%`) | `22,632.0` (`@128K`) | `19.03% / 23.79%` | `25.38% / 31.72%` | `62.59` (`-1.70`) |
| `invariant_veomni` | `2` | `1` | `1.131x / 1.164x` | `19,250.9` (`16.19%`) | `21,770.2` (`@96K`) | `18.31% / 22.88%` | `24.41% / 30.51%` | `152.33` (`-1.70`) |
| `invariant_veomni` | `2` | `2` | `1.112x / 1.139x` | `17,652.2` (`14.84%`) | `20,348.3` (`@96K`) | `17.11% / 21.39%` | `22.81% / 28.52%` | `151.11` (`+4.27`) |
| `invariant_veomni` | `4` | `2` | `1.108x / 1.137x` | `17,391.4` (`14.62%`) | `20,102.3` (`@128K`) | `16.90% / 21.13%` | `22.54% / 28.17%` | `88.39` (`+4.27`) |
| `invariant_veomni` | `8` | `2` | `1.091x / 1.135x` | `17,353.3` (`14.59%`) | `20,041.0` (`@128K`) | `16.85% / 21.07%` | `22.47% / 28.09%` | `61.12` (`+4.27`) |
| **`invariant_veomni`** | `4` | `4` | **`1.153x / 1.197x`** | `16,141.0` (`13.57%`) | `19,645.1` (`@128K`) | `16.52% / 20.65%` | `22.03% / 27.53%` | `87.78` (`+4.69`) |
| `invariant_veomni` | `8` | `4` | `1.135x / 1.178x` | `16,398.8` (`13.79%`) | `19,616.8` (`@128K`) | `16.50% / 20.62%` | `21.99% / 27.49%` | `60.65` (`+4.69`) |
| `invariant_veomni` | `8` | `8` | `1.151x / 1.185x` | `13,658.4` (`11.49%`) | `16,205.1` (`@64K`) | `13.63% / 17.03%` | `18.17% / 22.71%` | `58.75` (`+3.73`) |
| `native_veomni` | `4` | `1` | `0.992x / 0.970x` | `17,219.9` (`14.48%`) | `16,540.4` (`@128K`) | `13.91% / 17.39%` | `18.55% / 23.18%` | `102.39` (`+0.00`) |
| `native_veomni` | `8` | `1` | `0.987x / 0.968x` | `17,095.1` (`14.38%`) | `16,415.3` (`@128K`) | `13.80% / 17.25%` | `18.40% / 23.01%` | `75.12` (`+0.00`) |
| `native_veomni` | `2` | `1` | `0.989x / 0.968x` | `16,244.6` (`13.66%`) | `15,721.8` (`@64K`) | `13.22% / 16.53%` | `17.63% / 22.03%` | `164.86` (`+0.00`) |

### 5.2 Key Post-Opt Findings, Crossovers & 8-GPU `0-ULP` EP Gate

- **Cluster peak (`cdb57c3`):** `invariant_veomni` reaches **`23,078.1 tok/s/GPU`** (**`184,625 cluster tok/s`**) at `(FSDP=4, EP=1, tok/GPU=131,072)` — **`19.41%` 6N MFU / `25.88%` 8N HFU `@2250 TFLOPS`** (**`24.26%` 6N / `32.34%` 8N `@1800 TFLOPS`**), up from pre-opt `16.23%` 6N / `21.64%` 8N `@2250` (`+3.18 pp` 6N MFU).
- **Direct `invariant_veomni` vs `native_veomni` (`EP=1`, `cdb57c3`):** `invariant_veomni` beats `native_veomni` by **`1.395x`** at `(FSDP=4, EP=1, 131K)` (`5,679.50` vs `7,924.37 ms`, **`-12.53 GiB`** peak alloc), **`1.379x`** at `(FSDP=8, EP=1, 131K)` (`5,791.45` vs `7,984.76 ms`, **`-12.53 GiB`**), and up to **`1.488x`** at `(FSDP=2, EP=1, 98K)` (`4,515.53` vs `6,719.07 ms`, `-9.64 GiB`; `1.460x` and `-12.53 GiB` at `131K`).
- **Optimal `(FSDP, EP)` frontier & EP crossovers (`cdb57c3`):** Higher `EP` dominates low `tokens/GPU` (`(8, 8)` wins `4K..8K` up to `9,783.3 tok/s/GPU`; `(4, 4)` wins `12K..24K` up to `16,340.9 tok/s/GPU`), while `EP=1` dominates `>= 32K` (`(4, 1)` at `32K`, `98K`, `131K`; `(2, 1)` at `49K..65K`). Empirical crossovers: `FSDP=8` `EP=8 -> 4` at `11,155`, `EP=2 -> 1` at `21,598`, `EP=4 -> 1` at `29,514`; `FSDP=4` `EP=4 -> 1` at `24,924`; `FSDP=2` `EP=2 -> 1` at `25,109`.
- **8-GPU `0-ULP` EP Gate (`cdb57c3`):** `tests/trainer/test_qwen35_veomni_ep.py -m full` passed **`3 passed, 2 deselected in 161.92s`** (`EP=2, 4, 8` forward + gradient `diff_bits == 0` parity); `native_veomni` `EP=8, FSDP=8` probe at `tokens/GPU=4096` failed as expected (`status="failed"`, `0/1` points, upstream non-reentrant `--grad-ckpt` `CheckpointError`).

---

## 6. High-HBM `256K` Envelope & `--no-grad-ckpt` Ablations (`8×B200`, `cdb57c3`)

Historical 9-run suite (`2026-11-25 @ cdb57c3`, `8xB200` per node across 4 homogeneous nodes, `opt_step=False`, `async_act_offload=False`; superseded by the `2348c5c` `256K` closeout in Section 1 and [`experiments/2026-12-08_five_model_2348c5c_closeout/report.md`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/report.md)).

### 6.1 `FSDP=4, EP=1, seq_len=8192`: `invariant_veomni` vs `native_veomni` up to `262K` (`grad_ckpt=True`)

| `tok/GPU` | `native` step (ms) | `invariant` step (ms) | Speedup | `invariant` tok/s/GPU (Cluster) | `invariant` MFU `6N` (`@2250/@1800`) | `invariant` HFU `8N` (`@2250/@1800`) | Peak Alloc Nat -> Inv (GiB, delta) | Peak Resv Nat -> Inv (GiB) |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `65,536` | `4,320.85` | **`3,187.29`** | **`1.356x`** | **`20,561.7`** (`164,493`) | `18.21% / 22.76%` | `24.28% / 30.35%` | `87.82 -> 81.06` (`-6.76`) | `111.14 -> 103.65` |
| `131,072` | `8,173.20` | **`5,920.56`** | **`1.380x`** | **`22,138.5`** (`177,108`) | `19.61% / 24.51%` | `26.14% / 32.68%` | `102.39 -> 89.85` (`-12.55`) | `127.63 -> 118.16` |
| `196,608` | `12,088.66` | **`8,818.67`** | **`1.371x`** | **`22,294.5`** (`178,356`) | `19.74% / 24.68%` | `26.33% / 32.91%` | `116.98 -> 98.64` (`-18.33`) | `154.13 -> 141.02` |
| `262,144` | `16,981.96` | **`11,708.69`** | **`1.450x`** | **`22,388.8`** (`179,111`) | **`19.83% / 24.79%`** | **`26.44% / 33.05%`** | `139.53 -> 115.41` (**`-24.12`**) | `174.70 -> 155.90` (**`-18.80`**) |

- At `262K`, `native_veomni` rolls over near `174.70 GiB` reserved (`16,263.8 -> 15,436.6 tok/s/GPU`, spending `6,952.98 ms` / `38.8%` pure GPU in `Elementwise/Copy`), whereas `invariant_veomni` scales cleanly (`554.49 ms` / `4.1%` in `Elementwise/Copy`) and widens its lead to **`1.450x`** with **`-24.12 GiB`** less allocated HBM.

### 6.2 `FSDP=8, EP=1, grad_ckpt=True` (`262K` Peak Across `seq_len=8K..64K`) & `--no-grad-ckpt` (`seq=8K`)

| Config (`FSDP=8`, `invariant_veomni`) | `seq_len` | Peak `tok/GPU` | step_ms | tok/s/GPU (Cluster) | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Resv (GiB) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `EP=1, grad_ckpt=True` | `8,192` | `262,144` | `11,187.18` | **`23,432.5`** (`187,460`) | `20.75% / 25.94%` | `27.67% / 34.59%` | `98.66 / 123.06` | Highest cluster tok/s across all Q35 SFT sweeps |
| `EP=1, grad_ckpt=True` | `16,384` | `262,144` | `12,002.87` | `21,840.1` (`174,721`) | `21.30% / 26.62%` | `28.40% / 35.49%` | `98.66 / 123.07` | `21.94 / 29.25` GFLOPs/tok |
| `EP=1, grad_ckpt=True` | `32,768` | `262,144` | `14,015.72` | `18,703.6` (`149,629`) | `21.59% / 26.98%` | `28.78% / 35.98%` | `98.66 / 123.06` | `25.97 / 34.62` GFLOPs/tok |
| `EP=1, grad_ckpt=True` | `65,536` | `262,144` | `17,103.85` | `15,326.6` (`122,613`) | **`23.17% / 28.97%`** | **`30.90% / 38.62%`** | `98.66 / 123.01` | `34.02 / 45.36` GFLOPs/tok (`~80 GiB` HBM headroom) |
| `EP=1, --no-grad-ckpt` | `8,192` | `32,768` | `1,463.20` | **`22,394.7`** (`179,158`) | **`19.83% / 24.79%`** | **`19.83% / 24.79%`** | `132.43 / 160.68` | `8N == 6N`; `49K+` `projected_oom` (`est_alloc=184.90`) |
| `EP=4, --no-grad-ckpt` | `8,192` | `32,768` | `1,485.93` | `22,052.2` (`176,417`) | `19.53% / 24.41%` | `19.53% / 24.41%` | `135.20 / 158.86` | `8N == 6N`; `49K+` `projected_oom` (`est_alloc=192.50`) |
| `EP=8, --no-grad-ckpt` | `8,192` | `16,384` | `959.29` | `17,079.3` (`136,634`) | `15.13% / 18.91%` | `15.13% / 18.91%` | `91.18 / 112.67` | `8N == 6N`; `32K+` `projected_oom` (`est_alloc=162.50`) |

---

## 7. Opt-In FP8 W8A8 (`--suite quick`, `8×B200`, `2026-11-30 @ a8f2089`)

Historical Stage 2B qualification (`2026-11-30 @ a8f2089`, `FSDP=8, EP=1, grad_ckpt=True`, `--profile-breakdown`; superseded by the `2348c5c` FP8 closeout in Section 1 and [`experiments/2026-12-08_five_model_2348c5c_closeout/report.md`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/report.md)):

| Arm | `seq_len` | `tok/GPU` | fwd_ms | bwd_ms | step_ms | tok/s/GPU | Total tok/s | `6N` MFU (`@2250/@1800`) | Peak HBM (GiB) | Anomalies |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `native_veomni` | `4096` | `65536` | `1,306.25` | `2,813.99` | `4,112.63` | `15,935.3` | `127,482.3` | `13.4% / 16.8%` | `56.56` | `[CRITICAL]` Elementwise/Copy `33.8%` |
| `invariant_veomni` | `4096` | `65536` | `693.43` | `1,842.35` | **`2,532.97`** | **`25,873.2`** | **`206,985.5`** | **`21.8% / 27.2%`** | **`49.81`** | None |
| `invariant_veomni_fp8` | `4096` | `65536` | `711.95` | `1,964.02` | **`2,674.91`** (`-35.0%` vs native) | **`24,500.3`** | **`196,002.5`** | `20.6% / 25.8%` | `51.01` | None |
| `native_veomni` | `32768` | `65536` | `1,427.90` | `3,403.04` | `4,826.05` | `13,579.6` | `108,637.1` | `15.7% / 19.6%` | `56.56` | `[CRITICAL]` Elementwise/Copy `33.8%` |
| `invariant_veomni` | `32768` | `65536` | `820.33` | `2,445.10` | **`3,264.32`** | **`20,076.5`** | **`160,611.9`** | **`23.2% / 29.0%`** | **`49.81`** | None |
| `invariant_veomni_fp8` | `32768` | `65536` | `821.41` | `2,567.95` | **`3,385.41`** (`-29.9%` vs native) | **`19,358.3`** | **`154,866.8`** | `22.3% / 27.9%` | `51.02` | None |
