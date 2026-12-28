<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Inkling-2-Small — Stage 3A & 3B: Standalone VeOmni FP8 SFT (`8×` & `32×B200`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | [Inference](inference.md) | **SFT** | [RL](rl.md).
Exact `6N` MFU / `8N` HFU methodology lives in [Benchmarks Overview](../README.md#4-exact-6n-mfu-vs-8n-hfu-accounting);
reproduction CLI commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md);
retained kernel and FSDP2 offload optimizations live in [`docs/optimizations/attention.md`](../../optimizations/attention.md),
[`docs/optimizations/norms_rope_head.md`](../../optimizations/norms_rope_head.md), and
[`docs/optimizations/runtime_and_system.md`](../../optimizations/runtime_and_system.md).

---

## 1. Stage 3A — Tier-B 6L (`76.16B`) Standalone VeOmni FP8 SFT (`1×8×B200`)

Measured on `1×8×B200` (`rl_v35_inkling2`, authentic MXFP8 UE8M0 Tier-B 6L checkpoint, `FSDP=8, EP=8`,
`ep_fsdp=1`, `seq_len=4096`, `use_remove_padding=True`, `grad_ckpt=True`, `reshard_after_forward=all`).
Active linear/conv parameters (`compute_active_flops_per_token`, excl. embed & frozen ViT):
**`3.9767B`** (`3,976,713,216`; `5` SWA + `1` Full), **`6N = 24.3417 GFLOPs/tok`** (`23.860` lin + `0.481` attn),
**`8N = 32.4555 GFLOPs/tok`** (`1.3333x`).

### 1.1 Stage 3A Progression (`invariant_veomni_fp8`, `FSDP=8, EP=8`, `seq_len=4096`)

| Run & Code State | Offload / Optimizer | `tok/GPU` | `fwd_ms` | `bwd_ms` | `opt_ms` | `step_ms` | `tok/s/GPU` (`8×` total) | MFU `6N` (`@2250 / @1800`) | HFU `8N` (`@2250 / @1800`) | Peak HBM (`alloc / resv`) | Loss / Status |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `v2` (pre-Opt123) | `none`, GPU AdamW (`opt_step=True`) | `32,768` | — | — | — | — | — | — | — | `161.97 GiB` alloc (OOM) | `oom` (needed `+3.80 GiB`) |
| `v3` (pre-Opt123) | `SwapAdamW` (`opt_step=True`) | `32,768` | `460.82` | `2,037.45` | `4,872.49` | `7,364.35` | `4,449.5` (`35,596`) | `4.81% / 6.02%` | `6.42% / 8.02%` | `110.67 / 144.19 GiB` | `13.1218` (`ok`, PCIe-bound) |
| `opt123` | `FSDP2-CPU-AdamW` (`fwdpipe`, `opt_step=True`) | `32,768` | `7,200.98` | `3,840.19` | `4.81` | `11,041.24` | `2,967.8` (`23,742`) | `3.21% / 4.01%` | `4.28% / 5.35%` | **`48.68 / 79.49 GiB`** | `13.1216` (`ok`) |
| `opt123` | `FSDP2-CPU-AdamW` (`fwdpipe`, `opt_step=True`) | `65,536` | `7,553.84` | `4,927.22` | **`2.59`** | `12,481.55` | `5,250.6` (`42,005`) | `5.68% / 7.10%` | `7.57% / 9.47%` | **`62.28 / 96.41 GiB`** | `13.1173` (`ok`) |
| `pure_gpu` | `none` (`--no-include-optimizer-step`) | `32,768` | `378.82` | `1,316.26` | `0.00` | `1,692.56` | `19,360.1` (`154,880`) | `20.94% / 26.18%` | `27.93% / 34.91%` | `110.67 / 147.74 GiB` | `13.1213` (`ok`, `-32.3%` vs `v3` fwd+bwd) |
| `pure_gpu` | `none` (`--no-include-optimizer-step`) | `65,536` | `750.65` | `2,509.51` | `0.00` | `3,253.97` | `20,140.3` (`161,123`) | `21.79% / 27.24%` | `29.05% / 36.31%` | `122.30 / 165.59 GiB` | `13.1208` (`ok`, `0` anomalies) |
| **`pure_fp8_offload`** | `FSDP2-FP8-AG + bwd-overlapped BF16 CPU AdamW` (`opt_step=True`) | `32,768` | **`732.93`** | **`1,803.07`** | `3,706.78` | **`6,215.28`** | **`5,272.2`** (`42,177`) | **`5.70% / 7.13%`** | **`7.60% / 9.51%`** | **`55.29 / 72.39 GiB`** | `13.1230` (`ok`, **`1.78×`** vs `opt123`, `bf16_rs_fp32=0`) |
| **`pure_fp8_offload`** | `FSDP2-FP8-AG + bwd-overlapped BF16 CPU AdamW` (`opt_step=True`) | `65,536` | **`1,087.57`** | **`2,467.42`** | `3,769.51` | **`7,292.02`** | **`8,987.4`** (**`71,899`**) | **`9.72% / 12.15%`** | **`12.96% / 16.20%`** | **`71.97 / 89.25 GiB`** | `13.1187` (`ok`, **`1.71×` / `-41.6%`** vs `opt123`, `120/120` L2 hits) |
| **`pure_fp8_gpu`** | `none` (`--no-include-optimizer-step`, Pure-FP8 MoE bwd) | `32,768` | **`373.05`** | **`1,191.52`** | `0.00` | **`1,559.88`** | **`21,006.8`** (`168,054`) | **`22.73% / 28.41%`** | **`30.30% / 37.88%`** | `115.26 / 142.49 GiB` | `13.1229` (`ok`, `-7.8%` vs `pre-release`) |
| **`pure_fp8_gpu`** | `none` (`--no-include-optimizer-step`, Pure-FP8 MoE bwd) | `65,536` | **`740.09`** | **`2,283.77`** | `0.00` | **`3,013.07`** | **`21,750.6`** (**`174,005`**) | **`23.53% / 29.41%`** | **`31.37% / 39.22%`** | **`130.82 / 158.48 GiB`** | `13.1227` (`ok`, **`1.08×` / `-7.4%`**, **`0` anomalies**) |

### 1.2 Pure-GPU Device Kernel Breakdown (`pure_gpu`, `65, 536 tok/GPU`)

Step wall = **`3,438.33 ms`** | Sum pure GPU kernels = **`3,573.34 ms`** (`103.9%` of wall, `excluded_cpu_events=24`, **`0` SFT-layer anomalies**):

| Bucket | GPU ms | % of GPU | % of Wall | Calls | Notes |
| --- | ---: | ---: | ---: | ---: | --- |
| `GEMM` | `1,439.96` | `40.3%` | `41.9%` | `621` | QuACK BF16 (`371.75 ms`), Lean SM100 (`349.43 ms`), DeepGEMM FP8 (`140.83 ms`), cuBLASLt (`95.92 ms`); **`0.000 ms` SM80 `align2`** (down from `399.61 ms` in `v3`) |
| `Inkling2 Attn` | `1,178.82` | `33.0%` | `34.3%` | `116` | CuTe Fwd `Inkling2PrefillSm100` (`426.78 ms`), CuTe Bwd `Inkling2BwdDQSm100` (`410.02 ms`) + `Inkling2BwdDKVSm100` (`194.80 ms` = `604.82 ms` @64K vs `615.39 ms` Triton @32K = **`2.03×`** live speedup) |
| `EP P2P` | `307.03` | `8.6%` | `8.9%` | `426` | Intra-node NVLink 5 `Sm100EpStreamP2pKernel` (`260.51 ms`) |
| `ShortConv/AttnRes` | `203.98` | `5.7%` | `5.9%` | `155` | Includes `_inkling2_attn_res_bwd_stage1_kernel` (`86.14 ms`) |
| `NCCL/FSDP` | `151.59` | `4.2%` | `4.4%` | `101` | `ncclDevKernel_ReduceScatter_Sum_f32` (`125.68 ms`) |
| `Elementwise/Copy` | `81.72` | `2.3%` | `2.4%` | `486` | Clean; zero FSDP2 view warnings (`16 -> 0` via `_ZeroCopyNonViewFn`) |
| `LM Head` | `72.81` | `2.0%` | `2.1%` | `256` | Opt1 aligned `V=200,064` fused softcap-30 VJP (`0-ULP` preserved) |
| `Other` | `67.74` | `1.9%` | `2.0%` | `425` | Routing, casts, metadata |
| `MoE non-GEMM` | `40.80` | `1.1%` | `1.2%` | `195` | SiTU activation & pure CuTe `dSiTU` backward |
| `Memcpy/Offload` | `28.90` | `0.8%` | `0.8%` | `177` | Negligible on pure-GPU path |

- **Opt1–Opt3 & Pure-FP8 MoE Fwd+Bwd Attribution:**
  1. **Opt1 (Aligned `V=200,064` LM-Head VJP):** Eliminated `cutlass_80_tensorop_bf16_*_align2` completely (`399.61 ms -> 0.000 ms`).
  2. **Opt2 (SM100 CuTe Attention Backward):** Cut live SFT attention backward **`2.03×`** (`615.39 ms` @32K Triton -> `604.82 ms` @64K CuTe) and total `fwd+bwd` at `32K` by **`-32.3%`** (`2,498.27 -> 1,692.56 ms`).
  3. **Opt3 (`fwdpipe` FSDP2 CPU Offload + `_ZeroCopyNonViewFn`):** Overlapped CPU AdamW into forward (`opt_ms = 2.59 ms` at `64K`), cut peak allocated HBM to **`48.68 / 62.28 GiB`** (`32K / 64K`), and eliminated all `16` FSDP2 view-alias warnings (`16 -> 0`).
  4. **Pure-FP8 MoE Fwd+Bwd + FSDP2 FP8 AllGather + Backward-Overlapped AVX-512 BF16 CPU AdamW:** Replacing BF16 STE MoE backward with DeepGEMM `1D1D` FP8 dgrad/wgrad (`dSiTU`, `fc1` reuse, `1e-12` bwd floor, FP8/INT8 EP P2P) cuts pure-GPU `@65,536` `bwd_ms` **`-9.0%`** (`2,509.51 -> 2,283.77 ms`), `step_ms` **`-7.4%` (`1.08×`)** (`3,253.97 -> 3,013.07 ms`), and `GEMM` GPU time **`-14.1%`** (`1,439.96 -> 1,236.84 ms`), lifting throughput to **`21,750.6 tok/s/GPU` (`174,005` total, `23.53% / 29.41%` 6N MFU, `31.37% / 39.22%` 8N HFU, `529.45 eff / 705.93 hw TF/s/GPU`, `0` anomalies)**. Under `--fsdp-cpu-offload`, FSDP2 FP8 AllGather (`12` params, `8.54 GiB` GPU L2 slab, **`120/120` L2 hits, `0` misses**), `bf16_rs_fp32_groups=0` (`36` BF16 RS groups), and backward-overlapped AVX-512 BF16 CPU AdamW cut `@65,536` `fwd_ms` **`-85.6%`** (`7,553.84 -> 1,087.57 ms`), `bwd_ms` **`-49.9%`** (`4,927.22 -> 2,467.42 ms`), `Memcpy/Offload` **`-73.1%`** (`4,017.5 -> 1,080.75 ms`), and full `step_ms` **`1.71×` (`-41.6%`)** (`12,481.55 -> 7,292.02 ms`, `8,987.4 tok/s/GPU`, `9.72% / 12.15%` 6N MFU) while lowering peak reserved HBM (`96.41 -> 89.25 GiB`).

### 1.3 Pure-FP8 Device Kernel Breakdown (`65, 536 tok/GPU`)

- **Run B2 (`pure_fp8_gpu`, `no-opt-step`):** Step wall = **`3,114.53 ms`** | Sum pure GPU kernels = **`3,375.19 ms`** (`108.37%` GPU busy, `excluded_cpu_events=24`, **`0` SFT-layer anomalies**).
- **Run B1 (`pure_fp8_offload`, `--fsdp-cpu-offload`):** Step wall (profiled fwd+bwd) = **`3,776.78 ms`** | Sum pure GPU kernels = **`4,349.20 ms`** (`115.16%` GPU busy, `120/120` GPU L2 FP8 cache hits, `0` misses; `Memcpy/Offload` cut `-73.1%` vs `pre-release` `opt123`).

| Bucket | B2 Pure-GPU ms (`% GPU / % Wall`) | B2 Calls | B1 Offload ms (`% GPU / % Wall`) | B1 Calls | Delta vs `pre-release` `pure_gpu` |
| --- | ---: | ---: | ---: | ---: | --- |
| `GEMM` | **`1,236.84`** (`36.65% / 39.71%`) | `681` | `1,240.15` (`28.51% / 32.84%`) | `681` | **`-14.1%`** (`1,439.96 -> 1,236.84 ms`; DeepGEMM FP8 `1D1D` dgrad/wgrad) |
| `Inkling2 Attn` | `1,150.67` (`34.09% / 36.95%`) | `116` | `1,149.02` (`26.42% / 30.42%`) | `116` | `-2.4%` (`Inkling2PrefillSm100` `421.93` + `BwdDQ` `388.62` + `BwdDKV` `194.81 ms`) |
| `EP P2P` | **`269.12`** (`7.97% / 8.64%`) | `492` | `262.12` (`6.03% / 6.94%`) | `492` | **`-12.3%`** (`307.03 -> 269.12 ms`; FP8/INT8 backward EP P2P traffic) |
| `NCCL/FSDP` | `244.41` (`7.24% / 7.85%`) | `101` | `199.90` (`4.60% / 5.29%`) | `101` | `bf16_rs_fp32_groups=0` (`36` BF16 RS groups) |
| `ShortConv/AttnRes` | `192.41` (`5.70% / 6.18%`) | `155` | `193.56` (`4.45% / 5.12%`) | `155` | `-5.7%` |
| `Elementwise/Copy` | `95.93` (`2.84% / 3.08%`) | `541` | `71.56` (`1.65% / 1.89%`) | `681` | Includes FP8 backward quant/transpose |
| `LM Head` | `72.40` (`2.15% / 2.32%`) | `256` | `72.22` (`1.66% / 1.91%`) | `256` | Opt1 aligned `V=200,064` fused softcap-30 (`0.000 ms` SM80 `align2`) |
| `Other` | `55.92` (`1.66% / 1.80%`) | `605` | `57.14` (`1.31% / 1.51%`) | `605` | `-17.5%` |
| `MoE non-GEMM` | `42.06` (`1.25% / 1.35%`) | `219` | `22.77` (`0.52% / 0.60%`) | `219` | Pure-FP8 `dSiTU` + `fc1` reuse |
| `Memcpy/Offload` | `15.44` (`0.46% / 0.50%`) | `225` | **`1,080.75`** (`24.85% / 28.62%`) | `528` | B1 offload `-73.1%` vs `pre-release` `opt123` (`4,017.5 -> 1,080.75 ms`) |

---

## 2. Stage 3B — Full 48L (`594.05B`) `32×B200` Official Real-Weight SFT (DAPO-Math-17k Certified)

Full 48L active linear/conv params (`compute_active_flops_per_token`): **`18.8764B`** (`18,876,404,736`; `40` SWA + `8` Full),
`6N = 117.1095 / 118.5060 / 125.8952 / 135.5824 GFLOPs/tok` at `seq_len = 4K / 8K / 32K / 64K` (`8N = 1.3333x`).
At `32×B200` (`4` nodes, `18.554B params/GPU`), `offload=none` is physically infeasible (`270–309 GiB > 178.35 GiB` HBM).

### 2.1 Official Checkpoint + Real DAPO-Math-17k Results (`32×B200`, `FSDP=32, EP=8`, `invariant_veomni_fp8`)

Certified on official `Inkling-2-Small` (`366.48 GiB`, 24 NVFP4+MXFP8 shards streamed via `ep_sharded_stream_load` at `11.6 GiB/rank`, `0` missing/unexpected) with real tokenized **DAPO-Math-17k** (`./data/dapo17k/deduplicated-mirror.parquet`, `17,398` docs / `2,246,776` tokens, `--fsdp-cpu-offload --include-optimizer-step --profile-breakdown`, `reshard_after_forward=all`, `grad_ckpt=True`, `warmup=1`, `bench=3`, `seed=42`):

| Workload (`seq @ tok/GPU`) | Dataset / Weights / Code State | `fwd_ms` | `bwd_ms` | `opt_ms` | `step_ms` | `tok/s/GPU` | `total tok/s` | **6N MFU (`@2250/@1800`)** | **8N HFU (`@2250/@1800`)** | Peak HBM Alloc / Resv | **SFT Loss** | `EP P2P` (% Wall) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | :---: | :---: | :---: | ---: | ---: |
| **`32K @ 131K`** (`4` seqs, `GA=1`) | **DAPO-Math-17k + Official (Wave-2 OTF `pre-release`)** | **`6,894.0`** | `24,597.4` | `17.8` | **`31,492.3`** | **`4,162.0`** | **`133,185.0`** | **`23.29% / 29.11%`** | **`31.05% / 38.81%`** | **`147.86 / 151.63 GiB`** *(r0; `161.87` max)* | `0.5059` | `11,980.7 ms` (`37.3%`) |
| **`4K @ 65K`** (`16` seqs) | **DAPO-Math-17k + Official (Wave-2 OTF `pre-release`)** | **`3,590.6`** | **`11,513.8`** | `21.3` | **`15,114.1`** | **`4,336.1`** | **`138,755.1`** | **`22.57% / 28.21%`** | **`30.09% / 37.61%`** | **`116.36 / 124.11 GiB`** *(r0; `127.50` max)* | `0.5457` | `6,738.7 ms` (`42.9%`) |
| **`32K @ 65K`** (`2` seqs) | **DAPO-Math-17k + Official (Wave-2 OTF `pre-release`)** | **`3,874.2`** | `12,185.9` | `19.2` | **`16,049.3`** | **`4,083.4`** | **`130,669.0`** | **`22.85% / 28.56%`** | **`30.46% / 38.08%`** | **`116.36 / 124.11 GiB`** *(r0; `127.50` max)* | `0.5218` | `6,582.0 ms` (`40.0%`) |
| **`4K @ 131K`** (`32` seqs) | **DAPO-Math-17k + Official (Wave-1 `pre-release`)** | `6,899.8` | `22,822.2` | `19.2` | `29,778.6` | **`4,401.6`** | **`140,849.6`** | **`22.91% / 28.64%`** | **`30.55% / 38.18%`** | `159.86 / 174.86 GiB` | `0.5416` | `11,997.9 ms` (`39.6%`) |
| **`32K @ 131K`** (`4` seqs) | **DAPO-Math-17k + Official (Wave-1 `pre-release`)** | `7,419.4` | `24,454.9` | `18.7` | `31,885.7` | **`4,110.7`** | **`131,542.0`** | **`23.00% / 28.75%`** | **`30.67% / 38.34%`** | `159.86 / 174.86 GiB` | `0.5059` | `11,976.5 ms` (`37.0%`) |
| **`4K @ 65K`** (`16` seqs) | **DAPO-Math-17k + Official (Wave-1)** | **`3,848.5`** | **`11,570.4`** | `19.9` | **`15,439.5`** (`1.28×`) | **`4,244.7`** | **`135,830.3`** | **`22.10% / 27.62%`** | **`29.46% / 36.83%`** | `122.36 / 137.41 GiB` | **`0.5456`** | `6,721.6 ms` (`42.4%`) |
| **`32K @ 65K`** (`2` seqs) | **DAPO-Math-17k + Official (Wave-1)** | **`4,122.5`** | **`12,090.7`** | `26.4` | **`16,220.7`** (`1.33×`) | **`4,040.3`** | **`129,288.4`** | **`22.61% / 28.26%`** | **`30.14% / 37.68%`** | `122.36 / 137.41 GiB` | **`0.5219`** | `6,537.5 ms` (`39.7%`) |
| `4K @ 65K` (`16` seqs) | DAPO-Math-17k + Official (Baseline `pre-release`) | `5,235.6` | `14,520.2` | `18.6` | `19,753.5` | `3,317.7` | `106,166.1` | `17.27% / 21.59%` | `23.02% / 28.78%` | `111.89 / 126.23 GiB` | `0.5457` | `5,879.6 ms` (`29.3%`) |
| `32K @ 65K` (`2` seqs) | DAPO-Math-17k + Official (Baseline `pre-release`) | `5,479.8` | `16,103.8` | `40.9` | `21,623.3` | `3,030.8` | `96,985.9` | `16.96% / 21.20%` | `22.61% / 28.26%` | `111.89 / 126.23 GiB` | `0.5218` | `5,950.5 ms` (`26.9%`) |
| *`32K @ 65K` (prior synthetic ref)* | *Synthetic random + Official* | *`6,021.1`* | *`18,795.9`* | *`17.9`* | *`24,850.3`* | *`2,637.2`* | *`84,391.5`* | *`14.76% / 18.45%`* | *`19.67% / 24.59%`* | *`111.89 / 126.23 GiB`* | *`11.5280`* | *`9,042.2 ms` (`36.0%`)* |

- **Wave-2 SM100 `tcgen05` `K=16` OTF `mRel`/`mDRel` Fusion (`pre-release`, artifacts `stage3b_32gpu_48l_wave2_otf_dapo_real_20261208/sft_48l_32gpu_wave2_otf_dapo_real_{32k_65k,4k_65k,32k_131k}.{json,md}`):** Defaulting SM100 BF16 attention to zero-materialization OTF `r_eff @ rel_proj` across both forward and backward eliminates all `48` `_inkling2_rel_logits_gemm_kernel` launches (`Inkling2 Attn` calls `928 -> 880`) and removes `mRel`/`mDRel` from HBM completely (`0.00 GiB` at peak):
  - **`32K @ 131K` (`GA=1`):** `fwd_ms` drops **`-525.4 ms`** (`7,419.4 -> 6,894.0 ms`), `step_ms` drops **`-393.3 ms`** (`31,885.7 -> 31,492.3 ms`), lifting throughput to **`4,162.0 tok/s/GPU` (`133,185 total`)** and **`23.3% / 29.1%` 6N MFU (`31.1%` 8N HFU)** while slashing peak HBM by **`-12.00 GiB` allocated** (`159.86 -> 147.86 GiB`) and **`-23.23 GiB` rank-0 profiled reserved** (`174.86 -> 151.63 GiB`, `161.87 GiB` 32-rank max) — restoring **`+26.7 GiB` rank-0 (`+16.5 GiB` 32-rank max) HBM headroom** below B200's `178.35 GiB` ceiling with **`0` allocator retries and `0` OOMs** (`loss = 0.5059`).
  - **`4K @ 65K` & `32K @ 65K`:** `4K@65K` drops **`-325.5 ms`** (`15,439.5 -> 15,114.1 ms`, `4,336.1 tok/s/GPU` / `138,755 total`, `22.6% / 28.2%` 6N MFU, `loss = 0.5457`) and `32K@65K` drops **`-171.4 ms`** (`16,220.7 -> 16,049.3 ms`, `4,083.4 tok/s/GPU` / `130,669 total`, `22.9% / 28.6%` 6N MFU, `30.5%` 8N HFU, `loss = 0.5218`), both cutting peak allocated HBM by **`-6.00 GiB`** (`122.36 -> 116.36 GiB` alloc, `124.11 GiB` rank-0 profiled resv / `127.50 GiB` 32-rank max, `0` retries / `0` OOMs).
- **Wave-1 SM100 Roofline SOL Push (zero config changes):** Across 7 parallel kernel & FSDP2/EP optimizations (`attention_cute_sm100.py`, `attention_bwd_cute_sm100.py`, `attn_res.py`, `sconv.py`, `router.py`, `ep_all2all.py`, `fp8_all_gather.py`, `fsdp2_cpu_offload_opt.py`, and dense BF16 dispatch), **`32K@65K`** dropped from `21.62 s` to **`16.22 s`** (**`1.333×`**, **`-5.40 s/step`**, **`+5.65 pp` 6N MFU `@2250`** `16.96% -> 22.61%`, **`+7.06 pp` `@1800`** `21.20% -> 28.26%`, **`129.3K total tok/s`**) and **`4K@65K`** dropped from `19.75 s` to **`15.44 s`** (**`1.279×`**, **`-4.31 s/step`**, **`+4.83 pp`** `17.27% -> 22.10%`, **`135.8K total tok/s`**) with identical real DAPO convergence (`loss = 0.5219 / 0.5456`). Pure-GPU concurrent duty cycle climbed to **`187.9%`** (`32K`) and **`206.3%`** (`4K`), proving compute kernels are now largely hidden behind the `4`-node IB wall (`NCCL/FSDP = 11.81–13.99 s`, `71.7%–88.2%` of step wall, down from `388 -> 244` collectives with `ReduceScatter_f32` `49 -> 1`, `CatArrayBatchedCopy` `96 -> 0`, and `Memcpy` `2,951 -> 633` calls).
- **Why DAPO-Math-17k matters for MoE SFT MFU:** Feeding synthetic random token IDs (`loss=11.5280`) into the trained `384E/8K` router triggered artificial out-of-distribution expert collapse (`EP P2P = 9,042.2 ms / 36.0%` wall). Switching to real DAPO-Math-17k text (`loss=0.5218–0.5457`) cut `EP P2P` by **`-34.2%`** (`9,042.2 -> 5,950.5 ms`), sped up `32K@65K` by **`+14.9%`** (`24.85s -> 21.62s`), and lifted real-weight `6N` MFU from `14.76%` to **`16.96%`** before Wave-1 pushed it to **`22.61%`** and Wave-2 OTF reached **`23.29%`** (`32K@131K`) / **`22.85%`** (`32K@65K`) — well above the **`>= 18.0%` 6N MFU `@2250`** Stage 3B hard gate (Decision 0018, 2026-12-28 amendment).

### 2.2 Pure-GPU Kernel Breakdown (`32×B200`, Official Weights + DAPO-Math-17k, Wave-1 vs Baseline)

- **Wave-1 `4K@65K`:** Step wall = `15,863.2 ms` | Sum pure GPU kernels = `32,733.8 ms` (**`206.3%`** GPU duty cycle, `excluded_cpu_events=23`).
- **Wave-1 `32K@65K`:** Step wall = `16,471.3 ms` | Sum pure GPU kernels = `30,958.3 ms` (**`187.9%`** GPU duty cycle, `excluded_cpu_events=23`).

| Bucket | Baseline `32K` ms (`calls`) | Wave-1 `32K` ms (`calls`) | Wave-1 `4K` ms (`calls`) | Key Delta |
| --- | ---: | ---: | ---: | --- |
| `NCCL/FSDP` | `12,529.8` (`388`) | **`11,806.6`** (`244`) | `13,988.4` (`244`) | `-144` collectives (`ReduceScatter_f32` `49 -> 1`, `-48` bwd dense AG); now `71.7–88.2%` of wall (IB floor) |
| `Inkling2 Attn` | `6,822.6` (`928`) | **`3,263.8`** (`928`) | **`2,222.0`** (`928`) | **`2.09×` (`-3,559 ms`)** at `32K` (`2.13×` at `4K`): SWA `3.3×`, Full `1.8–2.2×`, Bwd `2.1–3.3×` |
| `GEMM` *(incl. CuTe AttnRes)* | `6,291.1` (`5,539`) | `6,364.8` (`6,834`) | `6,784.7` (`6,834`) | Includes `465 ms` new CuTe AttnRes (`275 ms` Bwd + `190 ms` Fwd); `LeanSm100Gemm` `398 ms -> 0` |
| `EP P2P` | `5,950.5` (`3,936`) | `6,537.5` (`3,936`) | `6,721.6` (`3,936`) | Straggler wait under real DAPO routing skew; compact SM splits + `I=2304` skew-safe `fc1` cap |
| `Memcpy/Offload` | `1,989.7` (`2,951`) | `1,982.4` (`633`) | `2,020.4` (`633`) | **`4.66×` fewer DMA launches** (`HtoD 2,160 -> 257`, `DtoH 662 -> 343`), overlapped on `d2h_stream` |
| `ShortConv/AttnRes` | `1,891.5` (`1,247`) | *(in `GEMM`/CuTe)* | *(in `GEMM`/CuTe)* | AttnRes Bwd `922 -> 275 ms` (**`3.35×`**); ShortConv `~970 -> <185 ms` (**`5×+`**) |
| `Elementwise/Copy` | `859.9` (`5,412`) | **`573.6`** (`3,684`) | **`571.9`** (`3,684`) | **`CatArrayBatchedCopy` `96 -> 0`** (`Shard(1)` zero-temp `complex128` copy at `82–85%` HBM3e) |
| `Other` + `MoE non-GEMM` + `LM Head` | `520.5` (`5,751`) | **`429.6`** (`5,511`) | **`424.7`** (`5,511`) | Zero-SMEM `redux.sync` Top-8 router (`4.91×`) + fused BF16 `bwd_dlogits` (`3.16×`) |

- **Remaining Physical Floor (Wave-1):** `NCCL/FSDP` (`71.7–88.2%` wall across 4-node 50 GB/s IB) + `EP P2P` straggler wait (`39.7–42.4%` wall under real DAPO routing skew) + `_inkling2_rel_logits_gemm_kernel` (`590 ms` untouched Triton `mRel` materializer — eliminated in Wave-2 below).

### 2.3 Wave-2 OTF Pure-GPU Kernel Breakdown & Rank-0 HBM Memory Profile (`32×B200`)

Measured with `--profile-breakdown --profile-memory` on `32×B200` (`stage3b_32gpu_48l_wave2_otf_dapo_real_20261208`; note pre-release history subsequently moved rank-0 `_snapshot` after `wall_ms` + `dist.barrier` for future runs):
- **Wave-2 `32K@65K`:** Profiled step wall = `16,436.3 ms` | Sum pure GPU kernels = `30,934.9 ms` (`188.2%` GPU duty cycle, `excluded_cpu_events=23`).
- **Wave-2 `4K@65K`:** Profiled step wall = `15,698.8 ms` | Sum pure GPU kernels = `29,803.6 ms` (`189.8%` GPU duty cycle, `excluded_cpu_events=23`).
- **Wave-2 `32K@131K` (`GA=1`):** Profiled step wall = `32,139.2 ms` | Sum pure GPU kernels = `49,574.2 ms` (`154.2%` GPU duty cycle, `excluded_cpu_events=23`).

| Bucket | Wave-2 `32K@65K` ms (`calls`) | Wave-2 `4K@65K` ms (`calls`) | Wave-2 `32K@131K` ms (`calls`) | Key Wave-2 Delta vs Wave-1 |
| --- | ---: | ---: | ---: | --- |
| `NCCL/FSDP` | `11,903.6` (`244`) | `11,754.0` (`244`) | `14,659.1` (`244`) | 4-node IB floor (`72.4% / 74.9% / 45.6%` of wall) |
| `EP P2P` | `6,582.0` (`3,936`) | `6,738.7` (`3,936`) | `11,980.7` (`7,824`) | Real DAPO routing-skew straggler wait (`40.0% / 42.9% / 37.3%` wall) |
| `GEMM` *(incl. CuTe AttnRes)* | `6,288.4` (`6,546`) | `6,268.1` (`6,546`) | `12,816.3` (`9,074`) | `-288` (`65K`) / `-432` (`131K`) GEMM calls (rel bwd GEMMs fused into OTF) |
| `Inkling2 Attn` | `3,266.9` (`880`) | `2,046.8` (`880`) | `6,637.3` (`880`) | `-48` launches (`928 -> 880`, `_inkling2_rel_logits_gemm_kernel` eliminated); `-175 ms` at `4K@65K` |
| `Memcpy/Offload` | `1,988.4` (`633`) | `2,093.3` (`633`) | `1,927.7` (`780`) | Overlapped FSDP2 CPU offload (`12.1% / 13.3% / 6.0%` wall) |
| `Elementwise/Copy` | `483.7` (`3,636`) | `480.8` (`3,636`) | `744.6` (`3,244`) | `-90 ms` (`65K`) / `-171 ms` (`131K`) fewer rel-tensor copies |
| `Other` + `MoE non-GEMM` + `LM Head` | `421.9` (`5,511`) | `421.9` (`5,511`) | `808.4` (`11,047`) | Steady (`0.5%` LM Head) |

#### Rank-0 HBM Phase Timeline & Peak Snapshot Attribution (`--profile-memory`)

| Phase | `32K@65K` / `4K@65K` Alloc / Resv (GiB) | `32K@131K` Alloc / Resv (GiB) | Notes |
| --- | ---: | ---: | --- |
| Pre-Forward (baseline) | `17.153 / 26.246` | `17.155 / 27.627` | Weights + L2 cache + compact dense |
| Post-Forward (saved ckpts) | `58.478` (`+41.326`) | `87.165` (`+70.010`) | 48L `grad_ckpt` saved activations |
| Peak Forward | `90.616 / 94.740` | `124.794 / 130.100` | Max during forward pass |
| **Peak Backward** | **`116.363 / 124.113`** (`+57.884` trans) | **`147.858 / 151.627`** (`+60.693` trans) | **`0` retries, `0` OOMs** (`4K@65K` resv `124.111`) |
| Post-Backward / Post-Opt | `17.153 / 124.113` | `17.155 / 151.627` | Clean post-step drain (`0` leaks) |

- **Rank-0 Peak Snapshot Attribution (`118.051 GiB` @ `65K` [`1,211` live blocks] / `147.852 GiB` @ `131K` [`1,177` live blocks]):**
  - **`mRel` / `mDRel` = `0.00 GiB`:** Attention total at the peak instant is only **`0.75 GiB`** (`65K`, `attention.py:2326`) and **`3.00 GiB`** (`131K`, `attention.py:2326,2335` = `1.50 + 1.50 GiB`).
  - **48L `grad_ckpt` boundary (`sconv.py:3551` `_launch_static_sconv_varlen_fwd`):** **`26.69 GiB`** (`49 × 0.5625 GiB`) @ `65K` / **`53.38 GiB`** (`49 × 1.125 GiB`) @ `131K`.
  - **MoE recompute peak (`ep_all2all.py`):** `sorted_out_pool_box` (`:9310`, `2 × 9.05 = 18.11 GiB` @ `65K` / `2 × 10.34 = 20.68 GiB` @ `131K`) + `a1_pool_box` (`:9297`, `4.53 GiB` @ `65K` / `5.17 GiB` @ `131K`) + `fc1_saved` (`:9547`, `8.60 GiB` @ `65K`) + `a2_fp8`/dispatch/`y_back_view`/`out_buf` (`5.67 GiB` @ `65K` / `3.71 GiB` @ `131K`).
  - **FSDP2 & Baseline:** FSDP2 unsharded/collective storage **`20.48 GiB`** (`_fsdp_param.py:1303` `13.89 GiB` + `_fsdp_collectives.py:59` `6.60 GiB`) and pre-forward baseline **`17.15 GiB`** (within `22.22 / 27.28 GiB` `<pre-existing / unattributed>`).
- **Remaining Physical Floor (Wave-2):** `NCCL/FSDP` (`45.6–74.9%` wall across 4-node 50 GB/s IB) + `EP P2P` straggler wait (`37.3–42.9%` wall under real DAPO routing skew); next HBM target (if pushing beyond `131K` `GA=1`) is MoE recompute `sorted_out_pool_box` / `a1_pool_box` / `fc1_saved` pooling in `ep_all2all.py` and 48L `grad_ckpt` boundary activations.
- **Status:** Stage 3A (`8×B200` Tier-B 6L, **`23.53%`** 6N MFU) and **Stage 3B Wave-2 OTF (`32×B200` Full 48L Official Weights + DAPO-Math-17k, `23.29%` @ `32K@131K` / `22.85%` @ `32K@65K` / `22.57%` @ `4K@65K` 6N MFU `@2250`, `29.11% / 28.56% / 28.21%` `@1800`, `133.2K / 130.7K / 138.8K total tok/s`, `-12.00 GiB` alloc / `-23.23 GiB` rank-0 resv @ `131K`, `0` retries/OOMs, `loss=0.5059 / 0.5218 / 0.5457`)** both **PASSED**.
