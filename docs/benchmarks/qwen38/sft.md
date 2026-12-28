<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.8-Flash-Next — Stage 3A & 3B: Standalone VeOmni SFT (`8×` & `32×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | **SFT** | [RL](rl.md).
Exact `6N` MFU / `8N` HFU methodology lives in [Benchmarks Overview](../README.md#4-exact-6n-mfu-vs-8n-hfu-accounting);
reproduction CLI commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).

Section 1 records the latest `v0.1.0a0-rc` single-node `8xB200` `EP=8` sweep; Sections 2–4 below executed on single-node `8x NVIDIA B200` (`FSDP=8`, `seq_len=4096`,
`41.7337` eff / `55.6753` hw GFLOPs/tok, `grad_ckpt=True`, `ple_cpu_offload=True`,
`opt_step=False`, `seed=42`, `bench=3`). Section 5 records the 4-node `32xB200`
(`4 × 8 × B200`, `400 Gb/s` RoCEv2, `seq_len=8192`, `41.9667` eff / `55.9902` hw GFLOPs/tok)
`FSDP={32,16,8} × EP={1..FSDP}` scaling study, Wave 2 ablations, and DeepEP-style
2-level hierarchical `0-ULP` cross-node EP A/B.

- **Pre-opt:** Prior to Wave 1 SFT optimizations (`async_act_offload=True`).
- **Post-Wave-1:** After `QsaClassifyBlocksSm100` + `QsaSparseWarpMmaSm100D256` forward, `126 MiB` L2-resident SymmP2P EP pool v3, `0-ULP` glue fusions, and default `async_act_offload=False`.
- **Latest QSA-v2 + `conv1d`:** Adds SM100 QSA Backward v2 (`pre-release` + `_Q_SLAB_MAX=8192` in `pre-release`), SM100 CuTe DSL `0-ULP` `causal_conv1d` fwd + fused bwd, and clean allocator settings (no `expandable_segments:True` near B200's `178.35 GiB` HBM ceiling).

---

## 1. Latest Single-Node `8×B200` `EP=8` SFT (BF16 & FP8 + `65K` Offload, `v0.1.0a0-rc`, `2026-12-07`)

Executed on `8x NVIDIA B200` (`FSDP=8, EP=8, grad_ckpt=True, reshard=all, ple_cpu_offload=True, opt_step=False`; archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json)):

| Arm & Suite (`v0.1.0a0-rc`, `EP=8`) | `(seq_len, tok/GPU)` | fwd_ms | bwd_ms | step_ms | tok/s/GPU | Total tok/s | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Resv (GiB) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `native_veomni` (`quick`) | `(4096, 16K/32K)` | — | — | — | — | — | — | — | OOM | CUDA OOM (`12 GiB` / `96 GiB`) |
| `invariant_veomni` (`long`) | `(4096, 16384)` | `708.65` | `1,523.54` | **`2,240.68`** | **`7,312.06`** | `58,496.48` | **`13.56% / 16.95%`** | `18.09% / 22.62%` | `137.96 / 167.69` | `[WARN] EP P2P 29.33%` |
| **`invariant_veomni_fp8` (`quick`)** | `(4096, 16384)` | `697.87` | `1,518.90` | **`2,228.01`** | **`7,353.64`** | `58,829.10` | **`13.64% / 17.05%`** | `18.20% / 22.75%` | `138.08 / 168.71` | `[WARN] EP P2P 29.55%` (`long`: `2,230.80 ms`) |
| **`invariant_veomni` (`long`)** | `(4096, 32768)` | `1,492.78` | `3,046.31` | **`4,532.65`** | **`7,229.33`** | `57,834.61` | **`13.41% / 16.76%`** | `17.89% / 22.36%` | `145.08 / 175.67` | **`-6.4%`** vs `pre-release 2026-12-03` (`4,843.17 ms`) |
| **`invariant_veomni_fp8` (`quick`)** | `(4096, 32768)` | `1,501.45` | `3,027.52` | **`4,527.57`** | **`7,237.44`** | `57,899.48` | **`13.42% / 16.78%`** | `17.91% / 22.39%` | `146.45 / 175.67` | **`-6.5%`** vs `pre-release 2026-12-03`, clears `>=13%` gate (`long`: `4,573.12 ms`) |
| `invariant_veomni` (`act_offload`) | `(4096, 65536)` | `4,540.01` | `6,532.49` | `11,167.07` | `5,868.68` | `46,949.48` | `10.89% / 13.61%` | `14.52% / 18.15%` | `158.70 / 175.57` | `-12.0%` vs the earlier pre-release build (`12,694.09 ms`) |
| **`invariant_veomni_fp8` (`act_offload`)** | `(4096, 65536)` | `4,665.54` | `6,413.60` | **`11,123.82`** | **`5,891.50`** | `47,132.00` | `10.93% / 13.66%` | `14.58% / 18.22%` | `159.70 / 175.49` | `-12.4%` vs the earlier pre-release build |
| `invariant_veomni` (`act_offload`) | `(32768, 65536)` | `4,826.19` | `7,169.31` | `11,966.43` | `5,476.65` | `43,813.23` | `10.27% / 12.83%` | `13.70% / 17.13%` | `158.69 / 175.57` | **NEW** `32K@65K` offload point |
| **`invariant_veomni_fp8` (`act_offload`)** | `(32768, 65536)` | `4,520.89` | `7,092.06` | **`11,737.63`** | **`5,583.41`** | `44,667.27` | `10.47% / 13.08%` | `13.97% / 17.46%` | `159.69 / 175.44` | **NEW** `32K@65K` offload FP8 |

- **Clears explicit `>= 10.0%` hardware-bound allowlist floor (Decision 0018, 2026-12-28 amendment raising default to `18.0%`) and original `>= 13%` gate at BOTH `16K` and `32K` (`reshard=all`):** `4K@32K` jumped from `4,843.17 ms` (`12.55%` 6N at `pre-release`) to **`4,527.57 ms` (`13.42%` 6N, FP8)** and **`4,532.65 ms` (`13.41%` 6N, BF16)**; `4K@16K` FP8 reaches **`2,228.01 ms` (`13.64%` 6N)**. Without activation offload, `65,536 tok/GPU` OOMs as expected on single-node `8×B200`, while `--async-activation-offload` unlocks both `4K@65K` (`11,123.82 ms`, `-12.4%` vs `pre-release`) and `32K@65K` (`11,737.63 ms`).
- *Methodological note:* The single-node `v0.1.0a0-rc` SFT sweep above ran before real-dataset loading was added, with `dataset_path=None` (synthetic tokens, `opt_step=False`); real DAPO-Math-17k parquet (`--dataset-path ./data/dapo17k`, `opt_step=True`) was used for the 32-GPU GLM-5.3 744B closeout run (`sft_glm5_32gpu_fp8.json`) and is the default for all subsequent Stage 3A/3B benchmarks.

---

## 2. Historical Pre-Opt -> Post-Wave-1 -> `pre-release 2026-12-03` Progression (`EP=8` vs `EP=1`, `seq_len=4096`)

| Config (Revision / EP / Offload) | `tok/GPU` | Seqs | fwd_ms | bwd_ms | step_ms | tok/s/GPU | Total tok/s | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Res (GiB) | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Pre-opt `EP=8` (`offload=True`) | `4096` | 1 | `631.80` | `941.41` | `1,583.67` | `2,586.4` | `20,691.1` | `4.80% / 6.00%` | `6.40% / 8.00%` | `124.68 / 137.99` | `/tmp/q38_sft_inv_ep8.json` |
| Pre-opt `EP=8` (`offload=True`) | `8192` | 2 | `952.73` | `1,374.59` | `2,325.53` | `3,522.6` | `28,181.1` | `6.53% / 8.17%` | `8.72% / 10.90%` | `126.80 / 140.46` | `/tmp/q38_sft_inv_ep8.json` |
| Pre-opt `EP=8` (`offload=True`) | `16384` | 4 | `1,667.21` | `2,363.52` | `4,027.24` | `4,068.3` | `32,546.4` | `7.55% / 9.43%` | `10.07% / 12.58%` | `131.01 / 148.23` | `/tmp/q38_sft_inv_ep8.json` |
| Pre-opt `EP=8` (`offload=True`) | `32768` | 8 | `3,110.10` | `4,544.83` | `7,655.48` | `4,280.3` | `34,242.7` | `7.94% / 9.92%` | `10.59% / 13.24%` | `137.29 / 155.17` | `/tmp/q38_sft_inv_ep8.json` |
| Pre-opt `EP=8` (`offload=True`) | `65536` | 16 | `6,028.94` | `8,884.74` | `14,912.57` | `4,394.7` | `35,157.5` | `8.15% / 10.19%` | `10.87% / 13.59%` | `149.56 / 167.39` | `/tmp/q38_sft_inv_ep8.json` |
| Pre-opt `EP=1` (`offload=True`) | `4096` | 1 | `1,140.68` | `1,737.50` | `2,877.91` | `1,423.3` | `11,386.1` | `2.64% / 3.30%` | `3.52% / 4.40%` | `143.79 / 165.53` | `/tmp/q38_sft_inv_ep1.json` |
| Pre-opt `EP=1` (`offload=True`) | `8192` | 2 | `1,259.86` | `2,065.79` | `3,325.37` | `2,463.5` | `19,707.9` | `4.57% / 5.71%` | `6.10% / 7.62%` | `145.45 / 167.93` | `/tmp/q38_sft_inv_ep1.json` |
| Pre-opt `EP=1` (`offload=True`) | `16384` | 4 | `1,540.69` | `2,768.37` | `4,311.76` | `3,799.8` | `30,398.7` | `7.05% / 8.81%` | `9.40% / 11.75%` | `148.77 / 173.44` | `/tmp/q38_sft_inv_ep1.json` |
| Pre-opt `EP=1` (`offload=True`) | `32768` | 8 | `2,762.32` | `4,848.30` | `7,610.23` | `4,305.8` | `34,446.2` | `7.99% / 9.98%` | `10.65% / 13.32%` | `155.41 / 175.91` | `/tmp/q38_sft_inv_ep1.json` |
| Pre-opt `EP=1` (`offload=True`) | `65536` | 16 | `5,224.97` | `8,129.41` | `13,457.25` | `4,869.9` | `38,959.5` | `9.03% / 11.29%` | `12.05% / 15.06%` | `168.69 / 175.73` | `/tmp/q38_sft_inv_ep1.json` |
| Post-Wave-1 `EP=1` (`offload=False`) | `4096` | 1 | `1,083.18` | `1,672.77` | `2,755.56` | `1,486.5` | `11,891.6` | `2.76% / 3.45%` | `3.68% / 4.60%` | `143.79 / 169.75` | `/tmp/q38_post_inv_ep1.json` |
| Post-Wave-1 `EP=1` (`offload=False`) | `8192` | 2 | `1,172.68` | `1,960.42` | `3,131.39` | `2,616.1` | `20,928.7` | `4.85% / 6.07%` | `6.47% / 8.09%` | `145.45 / 175.93` | `/tmp/q38_post_inv_ep1.json` |
| Post-Wave-1 `EP=1` (`offload=False`) | `16384` | 4 | `1,242.60` | `3,182.09` | `4,421.09` | `3,705.9` | `29,647.0` | `6.87% / 8.59%` | `9.17% / 11.46%` | `148.77 / 175.38` | `/tmp/q38_post_inv_ep1.json` |
| Post-Wave-1 `EP=1` (`offload=False`) | `32768` | 8 | `1,862.90` | `4,243.09` | `6,083.85` | `5,386.1` | `43,088.5` | `9.99% / 12.49%` | `13.33% / 16.66%` | `155.41 / 176.05` | `/tmp/q38_post_inv_ep1.json` |
| Post-Wave-1 `EP=8` (`offload=False`) | `4096` | 1 | `544.00` | `833.21` | `1,374.52` | `2,979.9` | `23,839.6` | `5.53% / 6.91%` | `7.37% / 9.22%` | `124.92 / 140.96` | `/tmp/q38_post_inv_ep8.json` |
| Post-Wave-1 `EP=8` (`offload=False`) | `8192` | 2 | `561.41` | `1,147.80` | `1,709.05` | `4,793.3` | `38,346.4` | `8.89% / 11.11%` | `11.86% / 14.83%` | `128.94 / 150.97` | `/tmp/q38_post_inv_ep8.json` |
| Post-Wave-1 `EP=8` (`offload=False`) | `16384` | 4 | `856.85` | `1,977.42` | `2,833.82` | `5,781.6` | `46,252.7` | `10.72% / 13.40%` | `14.31% / 17.88%` | `137.92 / 167.14` | `/tmp/q38_post_inv_ep8.json` |
| Post-Wave-1 `EP=8` (`offload=False`) | `32768` | 8 | `1,529.69` | `4,287.91` | `5,835.80` | `5,615.0` | `44,920.0` | `10.41% / 13.02%` | `13.89% / 17.37%` | `145.00 / 175.44` | `/tmp/q38_post_inv_ep8.json` |
| **Latest QSA-v2+`conv1d` `EP=8` (`offload=False`)** | `16384` | 4 | `855.71` | `1,747.43` | `2,602.63` | `6,295.2` | `50,361.3` | `11.68% / 14.60%` | `15.58% / 19.47%` | `137.92 / 167.06` | `/tmp/q38_v2_inv_ep8_quick_noexp.json` |
| **Latest QSA-v2+`conv1d` `EP=8` (`offload=False`)** | `32768` | 8 | `1,499.40` | `3,825.23` | `5,482.54` | `5,976.8` | `47,814.3` | `11.09% / 13.86%` | `14.79% / 18.49%` | `145.00 / 175.66` | `/tmp/q38_v2_inv_ep8_quick_noexp.json` |
| **`pre-release 2026-11-26` `EP=8` (`reshard=all`, GR+EP overlap)** | `16384` | 4 | `831.05` | `1,682.06` | `2,513.62` | `6,518.1` | `52,144.7` | `12.09% / 15.11%` | `16.13% / 20.16%` | `137.95 / 167.71` | `/tmp/q38_20261126_sft_ep8_16k_all.json` |
| **`pre-release 2026-11-26` `EP=8` (`reshard=experts_only`)** | `16384` | 4 | `828.33` | `1,673.54` | **`2,501.11`** | **`6,550.7`** | **`52,405.6`** | **`12.15% / 15.19%`** | **`16.21% / 20.26%`** | `137.95 / 173.96` | `/tmp/q38_20261126_sft_ep8_16k_experts_only.json` |
| `pre-release 2026-11-26` `EP=8` (`reshard=none`, GC pressure) | `16384` | 4 | `1,159.45` | `1,880.86` | `3,038.66` | `5,391.9` | `43,134.9` | `10.00% / 12.50%` | `13.34% / 16.68%` | `138.54 / 175.54` | `/tmp/q38_20261126_sft_ep8_16k_none.json` |
| **`pre-release 2026-11-26` `EP=8` (`reshard=all`, GR+EP overlap)** | `32768` | 8 | `1,491.96` | `3,779.02` | `5,296.65` | `6,186.6` | `49,492.5` | `11.48% / 14.34%` | `15.31% / 19.14%` | `145.04 / 175.58` | `/tmp/q38_20261126_sft_ep8_32k_all.json` |
| **`pre-release 2026-11-26` `EP=8` (`reshard=experts_only`)** | `32768` | 8 | `1,783.90` | `3,368.45` | `5,151.15` | `6,361.3` | `50,890.3` | `11.80% / 14.75%` | `15.74% / 19.68%` | **`145.04 / 174.61`** | `/tmp/q38_20261126_sft_ep8_32k_experts_only.json` |
| **`pre-release 2026-11-27` `EP=8` (`experts_only`, SymmP2P v4 overlap)** | `16384` | 4 | `818.81` | `1,618.75` | **`2,436.88`** | **`6,723.3`** | **`53,786.7`** | **`12.47% / 15.59%`** | **`16.64% / 20.80%`** | `137.95 / 173.96` | `/tmp/q38_20261127_sft_ep8_opt.json` |
| **`pre-release 2026-11-27` `EP=8` (`experts_only`, SymmP2P v4 overlap)** | `32768` | 8 | `1,679.60` | `3,217.58` | `4,926.10` | `6,651.9` | `53,215.3` | `12.34% / 15.42%` | `16.46% / 20.57%` | `145.08 / 175.09` | `/tmp/q38_20261127_sft_ep8_32k.json` |
| **`pre-release 2026-11-27` `EP=8` (`reshard=all`, SymmP2P v4 overlap)** | `32768` | 8 | `1,685.25` | `3,208.18` | **`4,879.05`** | **`6,716.1`** | **`53,728.5`** | **`12.46% / 15.57%`** | **`16.62% / 20.77%`** | `145.08 / 175.75` | `/tmp/q38_20261127_sft_ep8_32k_all.json` |
| `pre-release 2026-11-27` `EP=8` (`experts_only`, post-Waves-1–7) | `16384` | 4 | `822.43` | `1,619.66` | `2,440.18` | `6,714.3` | `53,714.1` | `12.45% / 15.57%` | `16.61% / 20.77%` | `137.95 / 173.96` | `/tmp/q38_20261127_sft_ep8_16k_experts_only.json` |
| `pre-release 2026-12-03` `EP=8` (`experts_only`, Causal-WY `C=64` + GEMM tails) | `16384` | 4 | **`716.51`** | **`1,532.05`** | **`2,247.72`** | **`7,289.2`** | **`58,313.4`** | **`13.52% / 16.90%`** | **`18.03% / 22.54%`** | `137.96` alloc | `/tmp/sft_20261130_q38_ep8_seq4k.json` |
| **`pre-release 2026-12-03` `EP=8` (`reshard=all`, Causal-WY `C=64` + GEMM tails)** | `16384` | 4 | `722.90` | `1,535.76` | `2,258.05` | `7,255.8` | `58,046.6` | `13.46% / 16.82%` | `17.95% / 22.44%` | `137.96 / 167.94` | `/tmp/sft_20261203_q38_ep8_quick_all_cwy.json` |
| **`pre-release 2026-12-03` `EP=8` (`reshard=all`, Causal-WY `C=64` + GEMM tails)** | `32768` | 8 | **`1,661.95`** | **`3,182.38`** | **`4,843.17`** | **`6,765.8`** | **`54,126.6`** | **`12.55% / 15.69%`** | **`16.74% / 20.93%`** | `145.08 / 175.30` | `/tmp/sft_20261203_q38_ep8_32k_all_cwy.json` |

### Key Gains

- **`2026-12-03` / `pre-release 2026-12-03` (`Causal-WY C=64` GDN + small-M SM100 GEMM tails):**
  - `16K tok/GPU`: `experts_only` cuts `2,440.18 ->` **`2,247.72 ms`** (`-192.46 ms` / `-7.89%`, **`7,289.2 tok/s/GPU`**, `13.52% / 16.90%` `6N` MFU, `18.03% / 22.54%` `8N` HFU); `reshard=all` reaches **`2,258.05 ms`** (`7,255.8 tok/s/GPU`, `-10.17%` vs `pre-release 2026-11-26` `2,513.62 ms`, `137.96 / 167.94 GiB`).
  - `32K tok/GPU` (`reshard=all`): `4,879.05 ->` **`4,843.17 ms`** (`-35.88 ms` vs `pre-release 2026-11-27`, `-453.48 ms` vs `pre-release 2026-11-26` `5,296.65 ms`, **`+58.07%`** throughput vs pre-opt `4,280.3 tok/s/GPU`, **`6,765.8 tok/s/GPU`**, `12.55% / 15.69%` `6N` MFU, `16.74% / 20.93%` `8N` HFU, `145.08 / 175.30 GiB`). Pure-GPU `--profile-breakdown` (`4,662.99 ms` wall, `4,753.06 ms` GPU = `101.93%` busy, `1` warning: `EP P2P` `28.12%` wall): `GEMM 2,002.96 ms (42.14%)`, `EP P2P 1,311.09 ms (27.58%)`, `Other 312.18 ms (6.57%)`, `QSA 295.16 ms (6.21%)`, `Elementwise/Copy 293.12 ms (6.17%)`, **`GDN 283.98 ms (5.97%` — down `-51.0%` from `579.5 ms` at `pre-release 2026-11-26`)**, `NCCL/FSDP 158.33 ms (3.33%)`. Note: `tokens_per_gpu=32768` (`reshard=all`) was executed as a single-point `--suite custom` run because `--suite quick` lacked an `8192` point and `steady_base_alloc_gib` originally omitted post-backward sharded gradients before `zero_grad()`, causing its `0 -> 16384` slope to over-extrapolate `217.01 GiB` (`steady_base_alloc_gib` post-backward accounting has since been fixed in `tools/bench_veomni_train_standalone.py`).

- **`2026-11-27` (`sm100_ep_stream_p2p_v4` + device-bounded `recv_sort` + zero-extra-pool `comm_stream` double-buffered overlap):**
  - `16K tok/GPU`: `2,501.11 ->` **`2,436.88 ms`** (`-64.23 ms`, **`6,723.3 tok/s/GPU`**, `12.47% / 15.59%` 6N MFU, `16.64% / 20.80%` 8N HFU, identical `137.95 / 173.96 GiB`; `EP P2P 567.23 ms` = `21.8%` pure GPU).
  - `32K tok/GPU`: `5,151.15 ->` **`4,926.10 ms`** (**`-225.05 ms` / `+4.57%`**, breaking under `5s`, **`6,651.9 tok/s/GPU`**, `12.34% / 15.42%` 6N MFU, `16.46% / 20.57%` 8N HFU, `145.08 / 175.09 GiB`; pure GPU `5,102.75 ms` on `5,085.46 ms` profiled wall = **`100.3%` overlap** vs `92.8%` at `pre-release 2026-11-26`).
- **`2026-11-26` (Gated Residual fusions + async `shared_expert` overlap + `--reshard-after-forward experts_only`):**
  - `16K tok/GPU`: `2,602.63 -> 2,513.62 ms` (`all`) -> **`2,501.11 ms` (`6,550.7 tok/s/GPU`, `12.15% / 15.19%` 6N MFU, `16.21% / 20.26%` 8N HFU, `+61.0%` over pre-opt)** with `experts_only`. (`reshard=none` hits allocator GC near `175.54 GiB` reserved and slows to `3,038.66 ms`.)
  - `32K tok/GPU`: `5,482.54 -> 5,296.65 ms` (`all`) -> **`5,151.15 ms` (`6,361.3 tok/s/GPU`, `11.80% / 14.75%` 6N MFU, `-331.39 ms` / `+6.43%` over `pre-release`, `-145.50 ms` faster than `all` with LOWER reserved HBM `174.61` vs `175.58 GiB`)** with `experts_only`.
  - Pure-GPU `--profile-breakdown` at `32K` (`5,192.83 ms` wall, `4,816.13 ms` pure GPU = `92.8%` busy, `1` warning anomaly: `EP P2P 1,156.65 ms = 22.27%` of wall `> 15%`): `GEMM 1,927.2 ms (40.0%)`, **`EP P2P 1,156.7 ms (24.0%)`** (#1 non-GEMM target), `GDN 579.5 ms (12.0%)`, `Other 357.5 ms (7.4%)`, `QSA 287.2 ms (6.0%)`, `Elementwise/Copy 286.7 ms (6.0%, -83.7 ms vs the previous pre-release run)`, `NCCL/FSDP 140.8 ms (2.9%)`.

- **Latest QSA-v2 + `conv1d` vs Post-Wave-1 and Pre-opt (`EP=8`):**
  - `16K tok/GPU` (saturation knee): `4,027.24 -> 2,833.82 ->` **`2,602.63 ms`** (`4,068.3 -> 5,781.6 ->` **`6,295.2 tok/s/GPU`**, **`+8.88%`** over Wave 1 and **`+54.74%`** cumulative over pre-opt, `11.68%` 6N MFU / `15.58%` 8N HFU `@2250`, `14.60%` / `19.47%` `@1800`).
  - `32K tok/GPU`: `7,655.48 -> 5,835.80 ->` **`5,482.54 ms`** (`4,280.3 -> 5,615.0 ->` **`5,976.8 tok/s/GPU`**, **`+6.44%`** over Wave 1 and **`+39.64%`** cumulative over pre-opt, `-353.26 ms/step`).
- **`EP=8` vs `EP=1`:** `EP=8` outperforms `EP=1` at every point (`2.005x` at `4K`, `1.832x` at `8K`, `1.560x` at `16K`, `1.043x` at `32K` already at Wave 1, widening to `1.110x` at `32K` on `pre-release`) while saving **`10.41–18.87 GiB`** peak allocated HBM (`NCCL/FSDP` drops `5.74x`: `2,384.44 -> 415.45 ms`).

---

## 3. `async_activation_offload` Off vs On (`EP=8`, `seq_len=4096`)

| `async_act_offload` & Revision | `tok/GPU` | Seqs | fwd_ms | bwd_ms | step_ms | tok/s/GPU | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Res (GiB) | Status & Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `False` (default) | `32768` | 8 | `1,499.40` | `3,825.23` | **`5,482.54`** | **`5,976.8`** | **`11.09% / 13.86%`** | **`14.79% / 18.49%`** | `145.00 / 175.66` | `ok` (`/tmp/q38_v2_inv_ep8_quick_noexp.json`) |
| `False` (default) | `32768` | 8 | `1,529.69` | `4,287.91` | `5,835.80` | `5,615.0` | `10.41% / 13.02%` | `13.89% / 17.37%` | `145.00 / 175.44` | `ok` (`/tmp/q38_post_inv_ep8.json`) |
| `True` (`warmup=2, bench=3`) | `32768` | 8 | `2,637.00` | `3,907.95` | `6,540.94` | `5,009.7` | `9.29% / 11.62%` | `12.40% / 15.50%` | `144.97 / 155.97` | `ok` (`/tmp/q38_post_inv_ep8_offload_128k.json`) |
| `True` (`warmup=2, bench=3`) | `65536` | 16 | `5,051.89` | `7,646.40` | `12,694.09` | `5,162.7` | `9.58% / 11.97%` | `12.77% / 15.97%` | `157.96 / 170.73` | `ok` (`/tmp/q38_post_inv_ep8_offload_128k.json`) |
| `True` (`warmup=2, bench=3`) | `131072` | 32 | — | — | — | — | — | — | OOM (`169.49` alloc / `178.35`) | `oom` (`/tmp/q38_post_inv_ep8_offload_128k.json`) |

- At `32K tok/GPU`, keeping `async_activation_offload=False` avoids `+1,107.31 ms` (`+72.4%`) of forward PCIe D2H stalls at virtually identical allocated HBM (`145.00` vs `144.97 GiB`). At `64K tok/GPU`, `--async-activation-offload` is required to fit inside `178.35 GiB` (`157.96 / 170.73 GiB`, `+17.48%` faster than pre-opt `64K`'s `14,912.57 ms`). `128K tok/GPU` OOMs even with offload (`Tried to allocate 6.25 GiB`).

---

## 4. Pure-GPU Breakdown (`32K EP=8`) & Allocator Trap Note

Comparing pure-GPU `--profile-breakdown` buckets at `32K EP=8` between Wave 1 (`/tmp/q38_post_inv_ep8.json`, pure GPU `5,457.72 ms`) and QSA-v2 + `conv1d` (`/tmp/q38_v2_inv_ep8_quick.json`, pure GPU `5,845.08 ms`):

| GPU Kernel Bucket | Post-Wave-1 `pre-release` (ms / `%GPU`) | v2 QSA+`conv1d` (ms / `%GPU`) | Delta & Notes |
| --- | ---: | ---: | --- |
| `QSA` | `649.41` (`11.90%`, warning) | **`274.88`** (`4.70%`, `0` warning) | **`-374.53 ms` (`2.36x`)**: 12L `QsaBackwardSm100D256` (`474.86 ms`) replaced by v2 (`QsaBwdDkvKvOuterSm100` `48.62 ms`) |
| `GDN` | `671.80` (`12.31%`) | **`567.56`** (`9.71%`) | **`-104.24 ms`**: SM100 CuTe `causal_conv1d` eliminates `77.44 ms` FLA bwd + vLLM fwd overhead |
| `GEMM` | `1,719.81` (`31.51%`) | `1,707.52` (`29.21%`) | Steady compute core |
| `Elementwise/Copy` | `388.68` (`7.12%`) | `370.40` (`6.34%`) | `0` anomaly |
| `EP P2P` | `1,160.50` (`21.26%`, warning) | `1,809.00` (`30.95%`*) | *Inflated by rank skew during `expandable_segments:True` host stalls in that profiled run |
| `NCCL/FSDP` | `415.45` (`7.61%`) | `665.30` (`11.38%`*) | *Same cross-rank barrier skew under `expandable_segments:True` |

> [!WARNING]
> **Never export `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` near B200's `178.35 GiB` HBM ceiling.**
> At `32K EP=8` (`175.66 GiB` reserved / `178.35 GiB` total), `expandable_segments:True` triggered `20 MiB` virtual-segment map OOM-retries that stalled host dispatch by **`+11.2s`** (`5,482.54 -> 16,716.07 ms` in `/tmp/q38_v2_inv_ep8_quick.json` and `17,160.31 ms` in `/tmp/q38_v2_inv_ep8_quick_slab8k.json` while GPU kernels stayed `5,845.08 ms` / `40.52%` busy). Removing `expandable_segments:True` together with `_Q_SLAB_MAX=8192` (`pre-release`, capping QSA v2 CSR scratch `<= 50 MiB`) immediately restored full speed (`5,482.54 ms`, `/tmp/q38_v2_inv_ep8_quick_noexp.json`). See operational notes.

---

## 5. Multi-Node `32×B200` (4-Node) `FSDP × EP` Scaling & Cross-Node Hierarchical EP A/B

Archived full report & raw structured JSON:
`experiments/2026-11-25_qwen38_32gpu_sft_ep_fsdp_mfu/summary.md`
(`4 × 8 × NVIDIA B200`, `400 Gb/s` RoCEv2 cross-node IB + NVLink 5 intra-node, `seq_len=8192`,
`41.9667` eff `6N` / `55.9902` hw `8N` GFLOPs/tok, `grad_ckpt=True` with scoped `_QsaCachingTorchDispatchMode` for `ep_fsdp > 1`, `ple_cpu_offload=True`, `async_act_offload=False`, `opt_step=False`, `warmup=2, bench=3`).

### 5.1 Primary 4-Node `FSDP={32, 16, 8} × EP={1..FSDP}` Frontier (`invariant_veomni` vs `native_veomni`)

| Arm & Topology | EP Transport | Max OK `tok/GPU` | Peak `tok/GPU` | Peak step (ms) | Peak tok/s/GPU | Cluster tok/s (`32×`) | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Resv (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`invariant` `(FSDP=32, EP=2)`** | Intra-node NVLink 5 (`SymmP2P v3`) | `81,920` | **`65,536`** | **`10,242.0`** | **`6,398.8`** | **`204,760`** | **`11.93% / 14.92%`** | **`15.92% / 19.90%`** | `120.29 / 159.14` |
| `invariant` `(FSDP=32, EP=4)` | Intra-node NVLink 5 (`SymmP2P v3`) | `81,920` | `81,920` | `13,038.4` | `6,283.0` | `201,055` | `11.72% / 14.65%` | `15.63% / 19.54%` | `137.58 / 169.40` |
| `invariant` `(FSDP=32, EP=1)` | None (`EP=1`) | `65,536` | `65,536` | `10,613.1` | `6,175.0` | `197,601` | `11.52% / 14.40%` | `15.37% / 19.21%` | `127.29 / 172.66` |
| `invariant` `(FSDP=16, EP=4)` | Intra-node NVLink 5 (`SymmP2P v3`) | `65,536` | `49,152` | `8,093.0` | `6,073.4` | `194,349` | `11.33% / 14.16%` | `15.11% / 18.89%` | `109.66 / 157.23` |
| `invariant` `(FSDP=32, EP=8)` | Intra-node NVLink 5 (`SymmP2P v3`) | `98,304` | `65,536` | `11,443.2` | `5,727.1` | `183,266` | `10.68% / 13.35%` | `14.25% / 17.81%` | `117.53 / 148.21` |
| `invariant` `(FSDP=16, EP=8)` | Intra-node NVLink 5 (`SymmP2P v3`) | `65,536` | `49,152` | `8,748.7` | `5,618.2` | `179,783` | `10.48% / 13.10%` | `13.98% / 17.48%` | `111.17 / 148.49` |
| `invariant` `(FSDP=16, EP=1)` | None (`EP=1`) | `49,152` | `49,152` | `8,857.4` | `5,549.3` | `177,576` | `10.35% / 12.94%` | `13.81% / 17.26%` | `121.13 / 170.38` |
| `invariant` `(FSDP=32, EP=16)` flat | Cross-node RoCEv2 flat NCCL | `32,768` | `32,768` | `17,419.7` | `1,881.1` | `60,195` | `3.51% / 4.39%` | `4.68% / 5.85%` | `93.72 / 170.18` |
| `invariant` `(FSDP=16, EP=16)` flat | Cross-node RoCEv2 flat NCCL | `32,768` | `32,768` | `17,424.0` | `1,880.6` | `60,180` | `3.51% / 4.38%` | `4.68% / 5.85%` | `108.71 / 174.07` |
| `invariant` `(FSDP=32, EP=32)` flat | Cross-node RoCEv2 flat NCCL | `32,768` | `32,768` | `31,526.5` | `1,039.4` | `33,260` | `1.94% / 2.42%` | `2.59% / 3.23%` | `119.00 / 174.66` |
| `native` `(FSDP=32, EP=1)` | None (`EP=1`, OOM `>8K`) | `8,192` | `8,192` | `5,863.1` | `1,397.2` | `44,711` | `2.61% / 3.26%` | `3.48% / 4.35%` | `81.62 / 116.36` |
| `native` `(FSDP=16, EP=1)` | None (`EP=1`, OOM `>8K`) | `8,192` | `8,192` | `5,856.9` | `1,398.7` | `44,759` | `2.61% / 3.26%` | `3.48% / 4.35%` | `109.55 / 145.32` |

- **`invariant_veomni` vs `native_veomni` (`EP=1`, matched `8K tok/GPU`):** `FSDP=32` runs `5,863.06 -> 4,871.75 ms` (**`1.203x`**, **`-21.88 GiB`** alloc: `81.62 -> 59.74 GiB`), `FSDP=16` runs `5,856.85 -> 5,532.88 ms` (**`1.059x`**, **`-21.28 GiB`** alloc: `109.55 -> 88.28 GiB`); `native_veomni` OOMed above `8K` on `EP=1` and failed (`rc=1`) on `EP=8, 16` probes under non-reentrant `--grad-ckpt`.
- **4-Node Wave 2 ablations (`FSDP=32, EP=8`):**
  - `--include-optimizer-step` `@32K`: `4,949.7 tok/s/GPU` (`6,620.17 ms`, `opt=49.51 ms`, `9.23%/11.54%` 6N, `12.32%/15.40%` 8N, `104.47 GiB`).
  - `seq_len` sweep (`@65K`): `4K` `5,831.5` (`10.82%` 6N) -> `8K` `5,727.1` (`10.68%`) -> `16K` `5,626.9` (`10.53%`) -> `32K` `5,561.9` (`10.43%`) -> `64K` `5,396.8 tok/s/GPU` (`10.13%` 6N).
  - `--async-activation-offload`: fits `65K..196K` at `4,624.6..4,535.3 tok/s/GPU` (`72.85..117.10 GiB` HBM, saving `-44.68 GiB` at `65K`); `262K` triggered Ray host-RAM OOM (`3,712.96 / 3,904.83 GiB = 95.1%`, `~378–405 GiB`/rank across 8 ranks). `--no-ple-cpu-offload` OOMed on all `16K..131K` points.

### 5.2 Cross-Node 2-Level Hierarchical `0-ULP` EP SFT A/B (`pre-release`: `EP=16` & `EP=32`)

Auto-dispatched DeepEP-style 2-level hierarchical `0-ULP` EP ([`ep_hier_all2all.py`](../../../src/invariant_kernel/kernels/common/moe/ep_hier_all2all.py)) vs flat RoCEv2 NCCL `dist.all_to_all_single` (`seq_len=8192`, `grad_ckpt=True`, `ple_cpu_offload=True`):

| Topology | `tok/GPU` | Flat Step (ms) | Hier Step (ms) | Speedup | Flat tok/s/GPU | Hier tok/s/GPU (Cluster) | Hier MFU `6N` (`@2250/@1800`) | Hier HFU `8N` (`@2250/@1800`) | Alloc Flat -> Hier (GiB, delta) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `FSDP=32, EP=16` | `8,192` | `6,344.98` | **`4,256.36`** | **`1.491x`** | `1,291.1` | **`1,924.7`** (`61,589`) | `3.59% / 4.49%` | `4.79% / 5.99%` | `41.84 -> 39.15` (`-2.69`) |
| `FSDP=32, EP=16` | `16,384` | `9,020.15` | **`4,833.11`** | **`1.866x`** | `1,816.4` | **`3,389.9`** (`108,478`) | `6.32% / 7.90%` | `8.44% / 10.54%` | `57.14 -> 47.61` (`-9.53`) |
| `FSDP=32, EP=16` | `32,768` | `17,419.67` | **`8,735.40`** | **`1.994x`** | `1,881.1` | **`3,751.2`** (`120,038`) | `7.00% / 8.75%` | `9.33% / 11.67%` | `93.72 -> 68.88` (**`-24.84`**) |
| `FSDP=32, EP=16` | `81,920` | OOM/skip | **`21,132.53`** | **unlocked (`2.061x` pk)** | — | **`3,876.5`** (`124,048`) | **`7.23% / 9.04%`** | **`9.65% / 12.06%`** | `— -> 129.84` (`170.97` resv) |
| `FSDP=32, EP=32` | `8,192` | `8,596.25` | **`3,709.97`** | **`2.317x`** | `953.0` | **`2,208.1`** (`70,659`) | `4.12% / 5.15%` | `5.49% / 6.87%` | `46.94 -> 41.72` (`-5.22`) |
| `FSDP=32, EP=32` | `16,384` | `16,045.89` | **`6,509.16`** | **`2.465x`** | `1,021.1` | **`2,517.1`** (`80,546`) | `4.69% / 5.87%` | `6.26% / 7.83%` | `69.22 -> 50.26` (`-18.96`) |
| `FSDP=32, EP=32` | `32,768` | `31,526.53` | **`12,777.09`** | **`2.467x`** | `1,039.4` | **`2,564.6`** (`82,067`) | `4.78% / 5.98%` | `6.38% / 7.98%` | `119.00 -> 73.35` (**`-45.65`**) |
| `FSDP=32, EP=32` | `65,536` | OOM/skip | **`24,871.44`** | **unlocked (`2.535x` pk)** | — | **`2,635.0`** (`84,320`) | **`4.91% / 6.14%`** | **`6.56% / 8.20%`** | `— -> 115.81` (`162.84` resv) |
| `FSDP=16, EP=16` | `8,192` | `5,125.83` | **`2,878.83`** | **`1.781x`** | `1,598.2` | **`2,845.6`** (`91,059`) | `5.31% / 6.63%` | `7.08% / 8.85%` | `68.54 -> 67.42` (`-1.13`) |
| `FSDP=16, EP=16` | `16,384` | `8,972.84` | **`4,657.64`** | **`1.926x`** | `1,826.0` | **`3,517.7`** (`112,565`) | `6.56% / 8.20%` | `8.75% / 10.94%` | `78.42 -> 72.66` (`-5.76`) |
| `FSDP=16, EP=16` | `32,768` | `17,424.01` | **`8,630.58`** | **`2.019x`** | `1,880.6` | **`3,796.7`** (`121,495`) | `7.08% / 8.85%` | `9.45% / 11.81%` | `108.71 -> 83.87` (**`-24.84`**) |
| `FSDP=16, EP=16` | `65,536` | OOM/skip | **`16,918.27`** | **unlocked (`2.060x` pk)** | — | **`3,873.7`** (`123,958`) | **`7.23% / 9.03%`** | **`9.64% / 12.05%`** | `— -> 123.57` (`173.35` resv) |

- **Pure-GPU `--profile-breakdown` shift:** On `FSDP=32, EP=16`, flat NCCL at `32K` spent `14,882.93 ms` (**`77.5%`** GPU) in `NCCL/FSDP` (`8.7%` `GEMM`), whereas hierarchical EP even at **`2.5x` larger `81K`** cut `NCCL/FSDP` to `7,086.46 ms` (**`31.9%`** GPU) + `5,194.18 ms` (`23.4%`) intra-node `EP P2P`, more than doubling `GEMM` share (`8.7% -> 18.9%`). On `FSDP=32, EP=32`, flat `@32K` spent `27,506.41 ms` (`87.4%` GPU) in `NCCL/FSDP` vs hierarchical `@81K` `13,191.29 ms` (`41.9%`) `NCCL/FSDP` + `9,090.97 ms` (`28.9%`) `EP P2P` (`GEMM` `4.6% -> 11.6%`). On `FSDP=16, EP=16`, flat `@32K` spent `14,077.69 ms` (`76.7%`) in `NCCL/FSDP` vs hierarchical `@65K` `5,302.20 ms` (`30.6%`) `NCCL/FSDP` + `4,168.90 ms` (`24.1%`) `EP P2P` (`GEMM` `9.0% -> 19.3%`).
- **Topology takeaway:** On 4-node `32xB200`, intra-node `EP <= 8` (`(FSDP=32, EP=2)` `6,398.8 tok/s/GPU` and `(FSDP=32, EP=4)` `6,283.0 tok/s/GPU`) remains fastest because NVLink 5 (`900 GB/s`) outpaces cross-node 400 Gb/s RoCEv2 (`50 GB/s/NIC`) by `18x`; when cross-node `EP=16/32` is required for expert capacity, 2-level hierarchical `0-ULP` EP recovers **`2.06x–2.54x`** SFT throughput and **`24.8–45.7 GiB`** peak HBM with `diff_bits == 0`.
- **Pending 4-node `32×B200` `experts_only` + larger-batch validation:** Requires a 4-node `32×B200` cluster (`--fsdp-size 32 --ep-sizes 2,4,8 --reshard-after-forward experts_only`); see [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md) for standardized `--suite` and multi-node `torchrun` reproduction CLI commands.
