<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Gemma 4 26B-A4B-it — Stage 3A & 3B: Standalone VeOmni SFT (`8xB200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | **SFT** | [RL](rl.md).
Exact `6N` MFU / `8N` HFU methodology lives in [Benchmarks Overview](../README.md#4-exact-6n-mfu-vs-8n-hfu-accounting);
reproduction CLI commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).

---

## 1. Latest `8×B200` `invariant_veomni` vs `native_veomni` (`release baseline 2348c5c`, `2026-12-07`)

Executed on `8x NVIDIA B200` (`FSDP=8, EP=1, grad_ckpt=True, reshard=all, opt_step=False`, native SM100 varlen `use_remove_padding=True`; archived in [`experiments/2026-12-08_five_model_2348c5c_closeout/report.md`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/summary.json)):

| Arm & Suite (`2348c5c`) | `(seq_len, tok/GPU)` | fwd_ms | bwd_ms | step_ms | tok/s/GPU | Total tok/s | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Resv (GiB) | Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `native_veomni` (`quick`) | `(4096, 32768)` | `1,378.50` | `5,219.10` | `6,586.61` | `4,974.94` | `39,799.50` | `5.54% / 6.92%` | `7.38% / 9.23%` | `149.62 / 169.80` | `[CRIT] Elem/Copy 32.68%` |
| `native_veomni` (`quick` / `32k`) | `(4K/32K, 65536)` | — | — | — | — | — | — | — | OOM | `projected_oom` (`275.3 GiB`) / CUDA OOM (`64 GiB`) |
| **`invariant_veomni` (`quick`)** | `(4096, 32768)` | `339.89` | `1,237.20` | **`1,579.71`** | **`20,743.05`** | `165,944.41` | **`23.08% / 28.85%`** | `30.78% / 38.47%` | **`41.07 / 57.72`** | **`4.17×` vs native, `-108.55 GiB` alloc** |
| **`invariant_veomni` (`quick`)** | `(4096, 65536)` | `633.10` | `2,293.39` | **`2,917.60`** | **`22,462.27`** | `179,698.17` | **`25.00% / 31.25%`** | `33.33% / 41.66%` | `47.22 / 66.14` | `0` anomalies |
| **`invariant_veomni` (`32k`)** | `(32768, 65536)` | `819.37` | `3,269.54` | **`4,082.51`** | **`16,052.87`** | `128,422.97` | `22.99% / 28.74%` | `30.65% / 38.32%` | `47.22 / 66.08` | `0` anomalies |
| `invariant_veomni` (`long`) | `(4096, 65536)` | `640.82` | `2,318.84` | `2,950.68` | `22,210.50` | `177,684.00` | `24.72% / 30.90%` | `32.96% / 41.19%` | `47.22 / 66.08` | `0` anomalies |
| `invariant_veomni` (`long`) | `(32768, 65536)` | `827.10` | `3,317.29` | `4,132.89` | `15,857.18` | `126,857.46` | `22.71% / 28.39%` | `30.28% / 37.85%` | `47.22 / 66.08` | `0` anomalies |
| **`invariant_veomni` (`long`)** | `(65536, 131072)` | `2,030.68` | `8,584.83` | **`10,594.51`** | **`12,371.69`** | `98,973.55` | `22.15% / 27.69%` | `29.54% / 36.92%` | **`65.61 / 93.48`** | `0` anomalies |

- **First matched non-OOM `native_veomni` baseline (`4K@32K`):** `invariant_veomni` achieves **`4.17×` (`+316.95%`)** higher throughput (`20,743.05` vs `4,974.94 tok/s/GPU`, `0.2398x` step time) while cutting peak allocated HBM by **`-108.55 GiB`** (`41.07` vs `149.62 GiB`), while `native_veomni` OOMs at all `65,536 tok/GPU` points.
- *Methodological note:* The single-node `2348c5c` SFT sweep above ran pre-`38d30f2` with `dataset_path=None` (synthetic tokens, `opt_step=False`); real DAPO-Math-17k parquet (`--dataset-path ./data/dapo17k`, `opt_step=True`) was used for the 32-GPU GLM-5.3 744B closeout run (`sft_glm5_32gpu_fp8.json`) and is the default for all subsequent Stage 3A/3B benchmarks.

---

## 2. Historical `8×B200` SFT Progression (`467ff3d` / `f2cd787` / `9ad6cf7`) & Active FLOPs Envelope

- **Unblock status (`2026-11-27 @ 9ad6cf7`):** Fixed Gemma 4 `invariant_veomni` initialization in [`tools/bench_veomni_train_standalone.py`](../../../tools/bench_veomni_train_standalone.py) (`no_init_weights() + init_empty_weights()` keeping parameters on `meta` and buffers on CPU, materializing `_gemma4_vllm_identity_weight`, and restoring `bfloat16` `router._gemma4_root_size_bf16` after `module.float()`), unblocking **`2/2` `--suite quick`** and **`3/3` `--suite long`** on `8xB200` (`EP=1, FSDP=8, grad_ckpt=True, reshard=all, opt_step=False`).
- **`0-ULP` SFT Glue Fusions + Narrow CuTe RMSNorm (`2026-11-28 @ f2cd787`):** Eliminated silent eager broadcast-RoPE fallback (`cos/sin` `(1, S, D)`), VeOmni no-autocast `_FusedHead` fallback, and 30-layer post-attn/FFN-MoE tail elementwise glue (`kernels/gemma4/sft_glue.py`) + SM100 CuTe narrow `D=256/512` RMSNorm backward (`kernels/common/rms_norm_cute_bwd.py`), cutting `Elementwise/Copy` **`3.81x–4.40x`** (`0` anomalies!) and lifting `4K@64K` **`6N` MFU `19.86% -> 25.13%` (`@2250`) / `31.41%` (`@1800`)** (**`-21.0%` step time**, `1.265x` speedup) and `64K@131K` **`-12.8%`** (`-1.546 s/step`, **`-1.14 GiB`** allocated HBM).
- **`native_veomni` comparison (`194dd48`, `/tmp/g4_20261125_sft_both_long.{log,json}`):** All three `--suite long` points (`(4096, 65536)`, `(32768, 65536)`, `(65536, 131072)`) OOMed (`0/3`) with `CUDA out of memory. Tried to allocate 64.00 GiB` because VeOmni's unchunked logits path materializes `[65536, 262144]` FP32 logits (`64.00 GiB`) on top of `137.30–169.27 GiB` already allocated, whereas `invariant_veomni`'s chunked selected-logprob head fits `64K@131K` at **`65.21 GiB` allocated (`92.88 GiB` reserved)**.

| Suite & Rev | `(seq_len, tok/GPU)` | Seqs | GFLOPs/tok (`6N/8N`) | fwd_ms | bwd_ms | step_ms | tok/s/GPU | Total tok/s | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Resv (GiB) | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `quick` (`9ad6cf7`) | `(4096, 32768)` | 8 | `25.04 / 33.39` | `441.11` | `1,501.48` | `1,940.10` | `16,889.8` | `135,118.5` | `18.80% / 23.49%` | `25.06% / 31.33%` | `41.32 / 56.87` | `/tmp/g4_20261127_sft_inv_quick.json` |
| `quick` (`9ad6cf7`) | `(4096, 65536)` | 16 | `25.04 / 33.39` | `835.54` | `2,844.69` | `3,671.91` | `17,847.9` | `142,783.4` | `19.86% / 24.83%` | `26.48% / 33.10%` | `47.51 / 65.81` | `/tmp/g4_20261127_sft_inv_quick.json` |
| `long` (`9ad6cf7`) | `(32768, 65536)` | 2 | `32.22 / 42.96` | `1,027.91` | `3,856.84` | `4,877.99` | `13,435.0` | `107,480.4` | `19.24% / 24.05%` | `25.65% / 32.07%` | `47.60 / 65.81` | `/tmp/g4_20261127_sft_inv_long.json` |
| `long` (`9ad6cf7`) | `(65536, 131072)` | 2 | `40.29 / 53.71` | `2,439.27` | `9,664.75` | `12,083.87` | `10,846.9` | `86,774.8` | `19.42% / 24.28%` | `25.89% / 32.37%` | `66.35 / 89.03` | `/tmp/g4_20261127_sft_inv_long.json` |
| **`quick` (`f2cd787`)** | `(4096, 32768)` | 8 | `25.04 / 33.39` | `339.05` | `1,244.16` | **`1,581.51`** | **`20,719.5`** | **`165,756.0`** | **`23.06% / 28.82%`** | **`30.74% / 38.43%`** | **`40.98 / 57.23`** | `/tmp/g4_20261128_sft_inv_quick.json` |
| **`quick` (`f2cd787`)** | `(4096, 65536)` | 16 | `25.04 / 33.39` | `630.80` | `2,281.11` | **`2,907.82`** | **`22,537.9`** | **`180,303.0`** | **`25.08% / 31.35%`** | **`33.44% / 41.80%`** | **`46.84 / 65.61`** | `/tmp/g4_20261128_sft_inv_quick.json` |
| **`long` (`f2cd787`)** | `(4096, 65536)` | 16 | `25.04 / 33.39` | `631.57` | `2,278.76` | **`2,902.43`** | **`22,579.7`** | **`180,637.4`** | **`25.13% / 31.41%`** | **`33.50% / 41.88%`** | **`46.84 / 65.70`** | `/tmp/g4_20261128_sft_inv_long.json` |
| **`long` (`f2cd787`)** | `(32768, 65536)` | 2 | `32.22 / 42.96` | `823.50` | `3,270.41` | **`4,087.33`** | **`16,033.9`** | **`128,271.4`** | **`22.96% / 28.70%`** | **`30.62% / 38.27%`** | **`47.02 / 65.35`** | `/tmp/g4_20261128_sft_inv_long.json` |
| **`long` (`f2cd787`, dense)** | `(65536, 131072)` | 2 | `40.29 / 53.71` | `2,016.82` | `8,547.03` | `10,537.86` | `12,438.2` | `99,505.6` | `22.27% / 27.84%` | `29.69% / 37.12%` | `65.21 / 92.88` | `/tmp/g4_20261128_sft_inv_long.json` |
| **`quick` (`467ff3d`, varlen)** | `(4096, 32768)` | 8 | `25.04 / 33.39` | `338.67` | `1,235.41` | **`1,568.11`** | **`20,896.6`** | **`167,172.5`** | **`23.25% / 29.07%`** | **`31.01% / 38.76%`** | `41.07 / 57.72` | `/tmp/g4_20261129_varlen_sft_quick.json` |
| **`long` (`467ff3d`, varlen)** | `(4096, 65536)` | 16 | `25.04 / 33.39` | `630.90` | `2,288.05` | `2,911.20` | `22,511.7` | `180,093.8` | `25.05% / 31.32%` | `33.40% / 41.75%` | `47.22 / 66.08` | `/tmp/g4_20261129_varlen_sft_long.json` |
| **`long` (`467ff3d`, varlen)** | `(32768, 65536)` | 2 | `32.22 / 42.96` | `822.59` | `3,273.02` | **`4,082.64`** | **`16,052.4`** | **`128,419.0`** | **`22.99% / 28.74%`** | **`30.65% / 38.32%`** | `47.22 / 66.08` | `/tmp/g4_20261129_varlen_sft_long.json` |
| **`long` (`467ff3d`, varlen)** | `(65536, 131072)` | 2 | `40.29 / 53.71` | `2,033.70` | `8,579.94` | `10,585.40` | `12,382.3` | `99,058.7` | `22.17% / 27.71%` | `29.56% / 36.95%` | `65.61 / 93.48` | `/tmp/g4_20261129_varlen_sft_long.json` |

- **Native SM100 Varlen Sequence Packing (`2026-11-29 @ 467ff3d`, `use_remove_padding=True`, `--fail-on-anomalies` PASS):** Switched Gemma 4 `invariant_veomni` training to packed `[1, total_tokens]` + `cu_seq_lens_q/k` across all 4 native SM100 varlen attention kernels (Full D=512 fwd/bwd + SWA D=256 W=1024 fwd/bwd), cutting `FA4/SWA` launches nearly `2x` (`285 -> 145` calls), beating dense at `4K@32K` (`1,581.5 -> 1,568.1 ms`, `20,896.6 tok/s/GPU`) and `32K@64K` (`4,087.3 -> 4,082.6 ms`, `16,052.4 tok/s/GPU`), with `0` anomalies across both `quick` and `long` (`Elementwise/Copy`: `10.5%` wall at `4K@64K`, `5.1%` wall at `64K@131K`).
- **Pure-GPU `--profile-breakdown` (`9ad6cf7 -> f2cd787` / `467ff3d`):**
  - `4K@64K`: Wall `3,928.60 ->` **`3,051.59 ms`** (`119.0%` GPU overlap); **`Elementwise/Copy`: `1,203.49 ms` (`30.6%` wall, `7,218` calls, CRITICAL) -> `321.76 ms` (`10.5%` wall, `1,842` calls, `0` anomalies)** (`-881.7 ms`, `3.74x` drop); `GEMM 2,006.6 ms (55.3%)`, `NCCL/FSDP 736.7 ms (20.3%)`, `FA4/SWA 328.0 ms (9.0%, 145 calls)`, `Other 195.5 ms (5.4%, 874 calls)`.
  - `64K@131K`: Wall `12,446.74 ->` **`10,755.53 ms`** (`115.0%` GPU overlap); **`Elementwise/Copy`: `2,366.48 ms` (`19.0%` wall, `10,228` calls, WARNING) -> `544.82 ms` (`5.1%` wall, `1,962` calls, `0` anomalies)** (`-1,821.7 ms`, `4.34x` drop); `GEMM 7,303.0 ms (59.0%)`, `FA4/SWA 2,294.7 ms (18.6%, 145 calls)`, `NCCL/FSDP 1,844.3 ms (14.9%)`.
- **Batch contract:** Native varlen sequence packing (`use_remove_padding=True`, `[1, total_tokens]` + `cu_seq_lens_q/k`, matching Qwen3.5 & Qwen3.8; dense `[B, seq_len]` backward-compatible), default `EP=1`, `FSDP=8`, `grad_ckpt=True`.
- **Active parameters (excl. embeddings):** `3.8218 B` (`3,821,830,144`), `25 SWA (W=1024) + 5 Full` layers:
  - `seq_len=4096`: `25.0390` eff (`6N`) / `33.3854` hw (`8N`) GFLOPs/tok (`22.931` linear / `2.108` attn)
  - `seq_len=32768`: `32.2229` eff (`6N`) / `42.9639` hw (`8N`) GFLOPs/tok (`22.931` linear / `9.292` attn)
  - `seq_len=65536`: `40.2858` eff (`6N`) / `53.7144` hw (`8N`) GFLOPs/tok (`22.931` linear / `17.355` attn)

---

## 3. Reproduction

Standardized `--suite quick` / `--suite long` matrices and exact `tools/bench_veomni_train_standalone.py` reproduction CLI commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).
