<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Inkling-2-Small Wave-2 SM100 OTF `mRel/mDRel` SFT & 32×B200 Geo3K Multimodal 10-Step `0-ULP` RL

- **Model:** Inkling-2-Small (48L = 40L SWA + 8L Global Full, `594.05B` total / `19B` active, `E=384, K=8` MXFP8 SiTU MoE, Block AttnRes, ShortConv, frozen 23L Perception Encoder ViT) — real 48L release weights.
- **Hardware:** `4×8 = 32×` NVIDIA B200 (180 GB HBM3e, 400G RoCEv2).
- **Commits:** `pre-release` (Wave-2 SM100 `tcgen05` `K=16` OTF `mRel/mDRel` forward + backward + Rank-0 HBM profiling), `pre-release` (multimodal `0-ULP` RL fixes: vLLM `IMAGE_PAD_ID` dedup + ATen `F.gelu` ViT).
- **Structured Data:** [`metrics.json`](metrics.json), [`receipts.json`](receipts.json).

---

## 1. Wave-2 SM100 `tcgen05` `K=16` OTF `mRel/mDRel` Kernel Summary

- **0-ULP Equivalence:** Single-step `K=16` BF16 MMA is bitwise identical (`0 / 1,048,576` bit diffs) across `tcgen05.mma`, `mma.sync.m16n8k16`, Triton `tl.dot`, and `cuBLASLt`. Full `F_otf == F_mat(tl.dot) == P_otf == D_single == D_split == D_cluster4` matrix: **`0 / 31,947,264` BF16 `out` diffs**, **`0 / 249,588` FP32 `lse` diffs**; backward `dQ/dK/dV cos = 1.000000`, `dr_eff/drel_proj cos >= 0.999998`, bitwise deterministic `44/44`.
- **Cold-L2 B200 ABBA (`48Q/8KV D=128`):**
  - Forward SWA `32K / 65K`: **`3.551 / 7.103 ms`** vs Mat total `5.899 / 11.778 ms` (**`1.66×`**).
  - Forward Full `32K / 65K`: **`16.253 / 60.641 ms`** vs Mat total `19.007 / 65.688 ms` (**`1.17× / 1.08×`**).
  - Backward SWA `32K / 65K`: **`6.63 / 13.44 ms`** vs Mat total `7.39 / 14.79 ms` (**`1.11× / 1.10×`**).
  - Backward Full `32K / 65K`: **`41.38 / 160.12 ms`** vs Mat total `45.19 / 171.27 ms` (**`1.09× / 1.07×`**).
  - Decode CG: `Full_KV32K 192.36 us (+0.35%)`, `SWA_KV16K 20.51 us (-0.84%)`; `LOCAL: 0`.

---

## 2. 32×B200 Real-Weight DAPO-Math-17k SFT & Rank-0 CUDA Memory Profiling

`FSDP=32 × EP=8`, `enable_fsdp_offload=true`, Pure-FP8 Fwd+Bwd, real DAPO-Math-17k text (`--profile-memory` with `torch.cuda.memory._snapshot()` peak-instant attribution):

| Config (`seq@tok/GPU`) | Wave-1 Step (ms) | Wave-2 OTF Step (ms) | `tok/s/GPU` (`cluster`) | 6N MFU (`@2250 / @1800`) | 8N HFU (`@2250`) | Wave-1 Peak HBM Alloc / Resv | Wave-2 Peak HBM Alloc / Resv | HBM Delta | Loss |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`32K@65K`** (`GA=1`) | `16,220.7` | **`16,049.3`** (`-171.4 ms`) | **`4,083.4`** (`130.7K`) | **`22.9% / 28.6%`** | `30.5%` | `122.36 / 132.45 GiB` | **`116.36 / 124.11 GiB`** | **`-6.00 / -8.34 GiB`** | `0.5218` |
| **`4K@65K`** (`GA=1`) | `15,439.5` | **`15,114.1`** (`-325.5 ms`) | **`4,336.1`** (`138.8K`) | **`22.6% / 28.2%`** | `30.1%` | `122.36 / 132.45 GiB` | **`116.36 / 124.11 GiB`** | **`-6.00 / -8.34 GiB`** | `0.5457` |
| **`32K@131K`** (`GA=1`) | `31,908.0` | **`31,492.3`** (`fwd -525.4 ms`) | **`4,162.0`** (`133.2K`) | **`23.3% / 29.1%`** | `31.1%` | `159.86 / 174.86 GiB` | **`147.86 / 151.63 GiB`** | **`-12.00 / -23.23 GiB`** | `0.5059` |

- **Ground-Truth Rank-0 Peak Snapshot Attribution:** Materialized `mRel/mDRel = 0.00 GiB` (down from `12.00 GiB` at `65K` / `24.00 GiB` at `131K` before OTF; total live attention activation footprint is only `0.75 GiB` @ `65K` and `3.00 GiB` @ `131K`). Peak HBM now sits during MoE backward recompute (`ep_all2all.py` `sorted_out_pool_box` `2×9.05 = 18.1 GiB` @ `65K` / `2×10.34 = 20.68 GiB` @ `131K` + `a1_pool_box` + `fc1_saved`), 48L `grad_ckpt` boundary (`sconv.py:3551`, `26.69 / 53.38 GiB`), FSDP2 (`20.48 GiB`), and baseline (`17.15 GiB`), leaving `+26.8 GiB` reserved headroom at `131K GA=1` with `0` retries and `0` OOMs.

---

## 3. 32×B200 Full 48L Geo3K Multimodal 10-Step `0-ULP` RL

Recipe: [`configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml`](../../configs/rl/recipes/inkling2_small_geo3k_fp8_32gpu.yaml) (`FSDP32 × EP8`, `enable_fsdp_offload=true`, `4× vLLM TP=8 + EP=8`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `freeze_vision_tower=true`, `trainer.test_freq=10`, wall `37m12s`, `exit_code=0`).

- **Step-0 Gate 1 (`gate1_step0.json`):** **`gate1_passed: true`**, **`624,006 / 624,006` bitwise equal** (`0` mismatches, `first_mismatch: null`, shape `[512, 2048]` FP32, identical SHA-256 `9eb52caa1bf4cf96910d90bdbf71f4994bcad25a37a15cd4cb1842a3e3b66f36`).
- **Two Multimodal `0-ULP` Root Causes Fixed:**
  1. `Inkling2InvariantMultiModalProcessor`: VeRL passes HF-expanded `[200005] + [200054]*N` directly to vLLM without deduplicating Inkling-2's `IMAGE_PAD_ID`, causing `target=[200005]` to double-expand (`70 -> 119` tokens). Fixed by collapsing consecutive `200054` runs in `_apply_prompt_updates` and matching ordered targets `[200005, 200054] -> [200005] -> [200054]`.
  2. `inkling2_vit_bias_gelu_exact`: vLLM sets `TRITON_LIBDEVICE_PATH=/usr/local/cuda/nvvm/libdevice/libdevice.10.bc` while VeOmni uses Triton's bundled `libdevice.10.bc`, creating a `1-ULP` `__nv_erff` mismatch in `x in [-5, -3]` (`1,055` BF16 diffs in `proj_g` -> `102` diffs in `pooler` -> MoE routing flips). Fixed by switching to ATen `F.gelu(val, approximate="none").to(torch.bfloat16)`.

| Step | Tokens | `probs_diff_max` | `kl` | `grad_norm` | `pg_loss` | `resp_len` | `gen` (s) | `old_lp` (s) | `update_actor` (s) | `refit` (s) | `step` (s) | Peak HBM Alloc / Resv (GiB) | Reward |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **1** | `719,638` | `0.0` | `0.0` | `0.208` | `0.0348` | `1,218.8` | `84.5` | `26.1` | `100.7` | `28.5` | `254.7` | `48.60 / 73.85` | `0.7193` |
| **2** | `687,954` | `0.0` | `0.0` | `0.140` | `0.0050` | `1,154.6` | `69.5` | `12.0` | `63.1` | `29.3` | `174.2` | `49.43 / 73.85` | `0.7256` |
| **3** | `791,850` | `0.0` | `0.0` | `0.126` | `0.0082` | `1,371.1` | `67.5` | `14.4` | `54.1` | `29.3` | `165.6` | `52.94 / 73.85` | `0.6676` |
| **4** | `761,790` | `0.0` | `0.0` | `0.162` | `0.0156` | `1,303.9` | `75.5` | `3.9` | `50.5` | `29.0` | `159.3` | `52.94 / 73.85` | `0.6572` |
| **5** | `760,107` | `0.0` | `0.0` | `0.154` | `0.0175` | `1,313.6` | `71.5` | `6.3` | `47.4` | `29.1` | `155.4` | `52.94 / 73.85` | `0.6799` |
| **6** | `736,579` | `0.0` | `0.0` | `0.097` | `0.0003` | `1,265.8` | `57.5` | `3.8` | `42.4` | `29.1` | `133.2` | `52.94 / 73.85` | `0.7314` |
| **7** | `613,234` | `0.0` | `0.0` | `0.102` | `0.0142` | `1,015.5` | `51.9` | `3.8` | `44.6` | `29.4` | `130.1` | `52.94 / 73.85` | `0.8166` |
| **8** | `699,465` | `0.0` | `0.0` | `0.131` | `-0.0135` | `1,185.6` | `63.5` | `3.8` | `46.4` | `29.4` | `143.4` | `52.94 / 73.85` | `0.7709` |
| **9** | `581,686` | `0.0` | `0.0` | `0.093` | `0.0054` | `954.4` | `55.5` | `6.4` | `44.6` | `29.4` | `136.4` | `52.94 / 73.85` | `0.8744` |
| **10** | `628,762` | `0.0` | `0.0` | `0.120` | `0.0177` | `1,057.9` | `53.5` | `11.3` | `51.9` | `29.3` | `146.5` | `52.94 / 73.85` | `0.7672` |

- **Step-10 Geo3K Test Validation (`601` samples, `56.6s`):** `val-core/acc@1 = 85.36%`, `val-aux/reward@1 = 0.8592`, `val-aux/format@1 = 91.01%`.
