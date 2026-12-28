<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen4-35B-A3B — Stage 3: Standalone Full-40L VeOmni SFT (`1×8×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | **SFT** | [RL](rl.md).
Exact `6N` MFU / `8N` HFU methodology lives in [Benchmarks Overview](../README.md#4-exact-6n-mfu-vs-8n-hfu-accounting);
reproduction CLI commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).

---

## 1. Latest `v0.1.0a0-rc` `1×8×B200` SFT Refresh (`opt_step=False`, `2026-12-06`)

Executed on `8× NVIDIA B200` (`FSDP=8, 65,536 tok/GPU, grad_ckpt=True, reshard=all, ple_cpu_offload=True, opt_step=False`; archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json); note `opt_step=False` yields lower alloc HBM `85.56 GiB` than the `opt_step=True` `pre-release` sweep below at `118.16 GiB`):

| Arm & Precision (`v0.1.0a0-rc`) | Topology | `seq_len` | `tok/GPU` | fwd_ms | bwd_ms | step_ms | tok/s/GPU | Total tok/s | MFU `6N` (`@2250/@1800`) | HFU `8N` (`@2250/@1800`) | Peak Alloc / Resv (GiB) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `native_veomni` (BF16) | `FSDP=8, EP=1` | `4K/32K` | `65,536` | — | — | — | — | — | — | — | OOM (`128 GiB` alloc) |
| **`invariant_veomni` (BF16)** | **`FSDP=8, EP=1`** | `4096` | `65,536` | `999.97` | `2,479.32` | **`3,476.90`** | **`18,848.98`** | `150,791.84` | **`17.49% / 21.87%`** | `23.34% / 29.18%` | `85.56 / 111.90` |
| `invariant_veomni` (BF16) | `FSDP=8, EP=1` | `32768` | `65,536` | `1,200.67` | `2,974.19` | `4,161.87` | `15,746.75` | `125,974.02` | `14.79% / 18.49%` | `19.76% / 24.70%` | `85.56 / 112.43` |
| `invariant_veomni_fp8` (FP8) | `FSDP=8, EP=1` | `4096` | `65,536` | `1,008.21` | `2,495.46` | `3,499.04` | `18,729.70` | `149,837.58` | `17.38% / 21.73%` | `23.19% / 28.99%` | `85.56 / 112.72` |
| **`invariant_veomni_fp8` (FP8)** | **`FSDP=8, EP=1`** | `32768` | `65,536` | `1,137.32` | `2,969.12` | **`4,099.89`** | **`15,984.84`** | `127,878.69` | **`15.02% / 18.77%`** | `20.05% / 25.07%` | `85.56 / 112.17` |
| `invariant_veomni` (BF16) | `FSDP=8, EP=8` | `4096` | `65,536` | `1,256.67` | `3,058.93` | `4,313.40` | `15,193.57` | `121,548.54` | `14.10% / 17.63%` | `18.81% / 23.52%` | `86.03 / 110.80` |
| `invariant_veomni` (BF16) | `FSDP=8, EP=8` | `32768` | `65,536` | `1,399.79` | `3,581.87` | `4,976.15` | `13,170.01` | `105,360.10` | `12.37% / 15.47%` | `16.52% / 20.65%` | `86.03 / 111.36` |
| `invariant_veomni_fp8` (FP8) | `FSDP=8, EP=8` | `4096` | `65,536` | `1,233.21` | `3,029.20` | `4,257.05` | `15,394.69` | `123,157.55` | `14.29% / 17.86%` | `19.06% / 23.83%` | `86.03 / 111.04` |
| `invariant_veomni_fp8` (FP8) | `FSDP=8, EP=8` | `32768` | `65,536` | `1,380.60` | `3,567.96` | `4,946.12` | `13,249.97` | `105,999.79` | `12.45% / 15.56%` | `16.62% / 20.78%` | `86.03 / 110.65` |

- Re-confirms `EP=1` beats `EP=8` by **`+24.06%`** (`4K`) and **`+19.57%`** (`32K`) at slightly lower alloc HBM (`-0.47 GiB`), with `native_veomni` OOMing at both `4K` and `32K`.
- *Methodological note:* The single-node `v0.1.0a0-rc` SFT sweep above ran before real-dataset loading was added, with `dataset_path=None` (synthetic tokens, `opt_step=False`); real DAPO-Math-17k parquet (`--dataset-path ./data/dapo17k`, `opt_step=True`) was used for the 32-GPU GLM-5.3 744B closeout run (`sft_glm5_32gpu_fp8.json`) and is the default for all subsequent Stage 3A/3B benchmarks.

---

## 2. Full-40L `1×8×B200` SFT Topology Sweep (`opt_step=True`, Merged Stage 3A/3B)

Per Decision 0019, Stage 3A and Stage 3B
merge (`--merge-3a-3b`) into full-40L single-node `1×8×B200` SFT (`FSDP=8`, `65,536 tok/GPU`,
`--ple-cpu-offload`, `--optimizer-state-offload none`, `grad_ckpt=True`, `opt_step=True`).
Active linear/conv parameters: **`3.3227B`** (`6N = 20.88 GFLOPs/tok @4K`, `21.14 GFLOPs/tok @32K`).

| Arm & Precision | Topology | `seq_len` | `tok/GPU` | tok/s/GPU | Total tok/s (`8×`) | MFU `6N` (`@2250 / @1800`) | HFU `8N` (`@2250 / @1800`) | Peak HBM (GiB) | Notes |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `native_veomni` (BF16) | `FSDP=8, EP=1` | `4096` | `65,536` | — | — | — | — | OOM | Attempted `128 GiB` allocation |
| **`invariant_veomni` (BF16, winner)** | **`FSDP=8, EP=1`** | `4096` | `65,536` | **`18,420.5`** | **`147.4K`** | **`17.1% / 21.4%`** | **`22.8% / 28.5%`** | **`118.16`** | Optimal BF16 topology |
| **`invariant_veomni` (BF16, winner)** | **`FSDP=8, EP=1`** | `32768` | `65,536` | **`16,062.5`** | **`128.5K`** | **`15.1% / 18.9%`** | — | `118.16` | Optimal BF16 long-context |
| **`invariant_veomni_fp8` (FP8 W8A8)** | **`FSDP=8, EP=1`** | `4096` | `65,536` | **`18,607.8`** | **`148.9K`** | **`17.3% / 21.6%`** | **`23.0% / 28.8%`** | **`118.16`** | Highest overall throughput |
| **`invariant_veomni_fp8` (FP8 W8A8)** | **`FSDP=8, EP=1`** | `32768` | `65,536` | **`16,118.9`** | **`129.0K`** | **`15.1% / 18.9%`** | — | `118.16` | Matches/beats BF16 at 32K |
| `invariant_veomni` (BF16) | `FSDP=8, EP=4` | `4096` | `65,536` | `16,845.5` | — | `15.6%` (`@2250`) | — | `117.86` | `ep_tree_leaves=0` routed EP |
| `invariant_veomni` (BF16) | `FSDP=8, EP=4` | `32768` | `65,536` | `14,596.0` | — | `13.7%` (`@2250`) | — | — | EP P2P `909 ms` (`18.3%`) |
| `invariant_veomni` (BF16) | `FSDP=8, EP=8` | `4096` | `65,536` | `14,903.7` | — | `13.8%` (`@2250`) | — | `118.64` | `ep_tree_leaves=0` routed EP |
| `invariant_veomni` (BF16) | `FSDP=8, EP=8` | `32768` | `65,536` | `13,007.1` | — | `12.2%` (`@2250`) | — | — | EP P2P `1,572 ms` (`28.8%`) |
| `invariant_veomni` (BF16) | `FSDP=8, EP=1` | `4096` | `131,072` | — | — | — | — | OOM | Confirms `65,536` HBM saturation knee |

---

## 3. Gate Verdict & Topology Conclusions

- **Stage 3B Hard Gate (`>= 14.5%` hardware-bound allowlist floor under the `>= 18.0%` default `6N` MFU `@2250` gate in Decision 0018, 2026-12-28 amendment): PASS.**
  - Single-node `8×B200` `FSDP=8, EP=1` is FSDP + GDN-SIMT-bound and clears its explicit `>= 14.5%` allowlist floor across both BF16 (**`17.1%`** at `4K`, **`15.1%`** at `32K`) and FP8 W8A8 (**`17.3%–17.38%`** at `4K`, **`15.02%–15.1%`** at `32K`) with `85.56–118.16 GiB` peak HBM (`~60+ GiB` headroom under B200's `178.35 GiB` HBM).
- **`EP=1` wins decisively on `E=256, I=512`:** Unlike 180B Qwen3.8 (`E=512, I=640`), Qwen4-35B-A3B's expert tables fit cleanly under `FSDP=8, EP=1` (`118.16 GiB` vs `117.86 GiB` at `EP=4` and `118.64 GiB` at `EP=8`), so sharding experts via `EP=4/8` saves zero HBM while adding `909 ms` (`18.3%`) to `1,572 ms` (`28.8%`) of EP P2P dispatch/combine overhead. `configs/rl/models/qwen4_35b.yaml` therefore defaults to `expert_parallel_size: 1`.
- **HBM Saturation Knee:** `65,536 tok/GPU` is the optimal saturation point on `1×8×B200` (`native_veomni` OOMs at `65,536 tok/GPU` attempting a `128 GiB` allocation, while `invariant_veomni` fits in `118.16 GiB` and only OOMs when doubled to `131,072 tok/GPU`).
