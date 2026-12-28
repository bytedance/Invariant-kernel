<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Inkling-2-Small — Stage 1: Kernel vs OSS & SM100 Qualification

Per-stage navigation: [Overview](../README.md) | **Kernel** | [Inference](inference.md) | [SFT](sft.md) | [RL](rl.md).
Implementation contract lives in [`docs/implementation/inkling2.md`](../../implementation/inkling2.md)
and Decision 0021;
campaign methodology lives in [`docs/runbooks/kernel-benchmark-campaign.md`](../../runbooks/kernel-benchmark-campaign.md)
and [`docs/runbooks/sm100-roofline-stopping-criteria.md`](../../runbooks/sm100-roofline-stopping-criteria.md).

---

## 1. Model Geometry & SM100 Gate 1 / Gate 2 Qualification (`B200 SM100`, Route B)

`Inkling-2-Small` (`model_type="inkling2"`, `Inkling2ForConditionalGeneration`, slug `inkling2`)
targets `NVIDIA B200 (SM100)` on the isolated Route B runtime (`transformers==5.25.1`,
`vllm==0.35.0rc1+batchinvariant1`, `torch==2.14.0`, `nvidia-cutlass-dsl==4.8.0`,
`deep-gemm==2.6.1+local`) in both BF16 (`invariant_veomni`) and primary FP8 W8A8 UE8M0
(`invariant_veomni_fp8`, MXFP8 expert weights, BF16 KV cache, BF16 STE backward):

- **Full 48L geometry (`594.05B`):** `48` decoder layers (`40` local SWA `W=1024` + `8` global full at `layer_idx % 6 == 5`), `48Q / 8KV` (`GQA=6`, `D=128`, `d_rel=16`, `rel_extent=1024`, per-token sink + gated output, log-scaling `n_floor=8192, alpha=0.1` on global layers), `H=4608`, static/dynamic `k=4` ShortConv (`k/v/attn/mlp_sconv`), Block Attention Residuals (`n_layers_per_attn_res_block=6`, `N <= 9`), MoE (`E=384, K=8, I=2304, 0` shared, SiTU `gate_cap=4.0 / up_cap=25.0`, `route_scale=8.0`), `V_unpadded=200058 / V=201024` with FP32 `softcap=30.0`, and frozen `23`-layer `0.328B` Perception Encoder ViT (`H=1024, 16H, D=64, 2x2` merge). Active linear/conv params (excl. embed & frozen ViT): **`18.8764B`** (`18,876,404,736`).
- **Tier-B 6L shallow geometry (`76.16B`, authentic MXFP8 UE8M0):** `6` decoder layers (`5` local SWA + `1` global full = `1` complete AttnRes block), same hidden/head/expert widths, active linear/conv params **`3.9767B`** (`3,976,713,216`).

### GPU Unit, Cross-Stack & Realism Qualification Suites

| Suite / Boundary | Test Target / Scope | Result | Verified Contract |
| --- | --- | ---: | --- |
| Wave-2 SM100 `tcgen05` OTF `mRel`/`mDRel` Fwd+Bwd & Wiring | [`tests/kernels/test_inkling2_attention.py`](../../../tests/kernels/test_inkling2_attention.py), [`tests/contracts/test_inkling2_wave2_otf_wiring_contracts.py`](../../../tests/contracts/test_inkling2_wave2_otf_wiring_contracts.py) | **`81/81` GPU + `44/44` Bwd + CPU PASS** | Exact `0-ULP` forward (`0 / 31,947,264` BF16 `out`, `0 / 249,588` FP32 `lse` diffs across `F_otf == F_mat(tl.dot) == P_otf == D`, `page_size in {16, 32, 64, 128, 256}`, `+1` lengths); `cos=1.000000` across all 5 backward grads, bitwise deterministic repeated runs, `LOCAL:0` across all **`68`** AOT binaries (`54` fwd + `14` bwd [`4` mat + `10` OTF] across `page_sizes=(16, 64, 256)`), `sEpi->sRelProj` alias & vLLM `refresh_runtime_buffers` contracts |
| SM100 CuTe Attention Fwd/Decode | [`tests/kernels/test_inkling2_attention.py`](../../../tests/kernels/test_inkling2_attention.py) | **`69/69` PASS** | Exact `0-ULP` `F == P == P_chunked == D_single == D_split == ref` across `24` `+1` lengths (`1..2049`), CUDA Graph dynamic `seqused_k`, and on-the-fly `r_eff @ rel_proj` (`page_size in {16, 32, 64, 128}`) |
| SM100 CuTe Attention Backward | [`tests/kernels/test_inkling2_attention.py`](../../../tests/kernels/test_inkling2_attention.py) | **`10/10` PASS** | Native SM100 CuTe `Inkling2BwdDQSm100` / `Inkling2BwdDKVSm100` route (`LOCAL:0`, `40` AOT fwd+bwd `.o`), `cos > 0.9999` vs Triton and `cos > 0.997` vs FP32 oracle |
| Static & Dynamic `k=4` ShortConv + Block AttnRes | [`tests/kernels/test_inkling2_sconv_attnres.py`](../../../tests/kernels/test_inkling2_sconv_attnres.py) | **`73/73` PASS** | `0-ULP` `TP=8 == TP=1` dynamic tap proj, paged vs packed varlen `P == D == F`, fixed 5-slice AttnRes (`N <= 9, Q in {1, 3}`), CUDA Graph replay, `int64` boundary |
| Router, SiTU MoE (`BF16`/`FP8`), Selected Head & Opt1 VJP | [`tests/kernels/test_inkling2_moe_head.py`](../../../tests/kernels/test_inkling2_moe_head.py) | **`23/23` + `13/13` PASS** | `0-ULP` FP32 router, SiTU BF16 & FP8 W8A8 MoE (`ep_tree_leaves=8`), `V=200058` softcap-30 logprob, Opt1 aligned `V=200,064` fused LM-head VJP, `RMSNorm H=128/4608` |
| Shared SM100 CuTe `H=4608` RMSNorm | [`tests/kernels/test_sm100_rms_norm_shared.py`](../../../tests/kernels/test_sm100_rms_norm_shared.py) | **`19/19` PASS** | `0-ULP` 5-group `cp.async` (`REG:35-40, LOCAL:0`), CUDA Graph zero-sync, `int64` 320K addressing |
| Frozen Perception Encoder ViT | [`tests/kernels/test_inkling2_vision.py`](../../../tests/kernels/test_inkling2_vision.py) + cross-stack probe | **`10/10` PASS** | **`0` bit diffs** (`max_abs=0.0`) HF vs vLLM across RGB/RGBA mixed resolutions, `B=1` vs packed `B=3/4`, and `sleep`/`wake_up` restore (`36/36` params) |
| `+1` Eligibility & Skewed MoE Realism | [`tests/contracts/test_plus1_eligibility_contracts.py`](../../../tests/contracts/test_plus1_eligibility_contracts.py), [`tests/contracts/test_kernel_realism_contracts.py`](../../../tests/contracts/test_kernel_realism_contracts.py) | **`27/27` PASS** | Zero silent fallbacks on `+1`/prime lengths (`1025`, `2049`, prime ViT grids); bounded latency under skewed and empty-expert routing (`E_local=48, K=8, H=4608, I=2304`) |
| Multi-GPU `EP=2` SiTU `0-ULP` (`2×B200`) | `EP=2` BF16 & FP8 W8A8 full-width probe | **PASS** | **`0` bit diffs** (`0/786,944`, `0/299,520`, `0/152,064`) across `E=64` and `E=96` (`48/rank`) |
| Tier-A 6L Full-Model Cross-Stack | `HF/VeOmni(F)` vs `vLLM(P)` vs `vLLM(D)` (`S=17 +1`) | **PASS** | **`0 / 3,400,986`** bit diffs (`max_abs=0.0`, `cos=1.00000000`) in both BF16 & FP8 W8A8 UE8M0; `134/134` finite nonzero text grads, `0` ViT grads (`plain` & `grad_ckpt`) |

---

## 2. SM100 CuTe L0 Microbenchmarks & Speedups (`B200 SM100`)

### 2.1 Text Attention Forward, Backward & Paged Decode (`48Q/8KV D=128`, Gated + RelLogits)

Measured on `1× NVIDIA B200` (Cold-L2 for Prefill/Training Forward & Backward; Hot-L2 for `TP=8` `6Q/1KV, page=64` Paged Decode; comparing SM100 CuTe `src/invariant_kernel/kernels/inkling2/attention_cute_sm100.py` + `src/invariant_kernel/kernels/inkling2/attention_bwd_cute_sm100.py` against the Stage 1A Triton baseline):

| Regime & Shape | Stage 1A Triton Baseline | SM100 CuTe | Achieved SOL | Speedup vs Triton |
| --- | ---: | ---: | ---: | ---: |
| Full Prefill (`R=512`, `T=2048`) | `1,730.1 us` (`29.8 TF/s`) | **`1,089.6 us`** | **`47.3 TF/s`** | **`1.59×`** |
| Full Prefill (`R=512`, `T=8192`) | `15,378.7 us` (`53.6 TF/s`) | **`5,252.1 us`** | **`157.0 TF/s`** | **`2.93×`** |
| **Full Prefill (`R=512`, `T=32768`)** | `193,970.0 us` (`68.0 TF/s`) | **`35,057.4 us`** *(35,082.8 at `pre-release`)* | **`376.4 TF/s`** | **`5.53×`** |
| SWA Prefill (`W=1024`, `T=2048`) | `1,432.6 us` (`27.0 TF/s`) | **`1,084.4 us`** | **`35.7 TF/s`** | **`1.32×`** |
| SWA Prefill (`W=1024`, `T=8192`) | `6,150.2 us` (`31.4 TF/s`) | **`4,471.3 us`** | **`43.2 TF/s`** | **`1.38×`** |
| **SWA Prefill (`W=1024`, `T=32768`)** | `25,252.0 us` (`32.1 TF/s`) | **`18,012.4 us`** | **`45.1 TF/s`** | **`1.40×`** |
| Full Backward (`R=512`, `T=2048`) | `6,661.0 us` (`19.4 TF/s`) | **`3,457.1 us`** | **`37.3 TF/s`** | **`1.93×`** |
| Full Backward (`R=512`, `T=8192`) | `47,808.0 us` (`43.1 TF/s`) | **`17,329.9 us`** | **`119.0 TF/s`** | **`2.76×`** |
| **Full Backward (`R=512`, `T=32768`)** | `549,442.2 us` (`60.0 TF/s`) | **`124,003.1 us`** | **`266.0 TF/s`** | **`4.43×`** |
| SWA Backward (`W=1024`, `T=2048`) | `6,194.8 us` (`15.6 TF/s`) | **`3,345.5 us`** | **`28.9 TF/s`** | **`1.85×`** |
| SWA Backward (`W=1024`, `T=8192`) | `25,520.1 us` (`18.9 TF/s`) | **`13,659.5 us`** | **`35.4 TF/s`** | **`1.87×`** |
| **SWA Backward (`W=1024`, `T=32768`)** | `104,202.0 us` (`19.5 TF/s`) | **`53,474.7 us`** | **`38.0 TF/s`** | **`1.95×`** |
| Full Paged Decode (`B=32, KV=32768`) | `1,466.5 us` (`366.5 GB/s`) | **`213.0 us`** *(218.3 at `pre-release`)* | **`2,523.2 GB/s`** | **`6.88×`** |
| Full Paged Decode (`B=64, KV=16384`) | `1,458.3 us` (`368.9 GB/s`) | **`207.6 us`** *(210.4 at `pre-release`)* | **`2,591.5 GB/s`** | **`7.02×`** |
| **Full Paged Decode (`B=64, KV=32768`)** | `2,819.6 us` (`381.2 GB/s`) | **`351.6–353.1 us`** | **`3,044–3,057 GB/s`** | **`8.02×`** |
| SWA Paged Decode (`B=64, KV=16384`) | `169.8 us` (`204.0 GB/s`) | **`67.2–71.4 us`** | **`485–515 GB/s`** | **`2.38–2.53×`** |

- **Prologue (`48Q/8KV D=128`, Cold-L2, `T=32768`):** Local `4,822.5 us` (`901.0 GB/s`) fwd / `2,476.4 us` bwd; Full `4,859.6 us` (`894.2 GB/s`) fwd / `2,472.1 us` bwd (`8,499.5 MiB` peak).

### 2.2 Wave-2 SM100 `tcgen05` `K=16` OTF `mRel`/`mDRel` Fusion vs Wave-1 Materialized Total

Measured on `1× NVIDIA B200` (Cold-L2 ABBA, `48Q/8KV, D=128` for Prefill & Backward; Cold-L2 CUDA Graph `TP=8` `6Q/1KV, B=64, page=64` with zero-copy col-major `rel_proj` for Paged Decode). Single-step `K=16` BF16->FP32->BF16 MMA is bitwise `0-ULP` identical (`0 / 1,048,576` bit diffs) across `tcgen05.mma`, `mma.sync.m16n8k16`, Triton `tl.dot`, and `cuBLASLt`; all **`68`** AOT `.o` binaries (`54` fwd + `14` bwd [`4` mat + `10` OTF] across `page_sizes=(16, 64, 256)`) compile with **`LOCAL: 0`**:

| Regime & Shape | Wave-1 Materialized Total | Wave-2 SM100 `tcgen05` OTF | Speedup vs Materialized Total | Notes |
| --- | ---: | ---: | ---: | --- |
| **Forward `SWA 32K`** | `5.899 ms` (`3.017` attn + `2.882` GEMM) | **`3.551 ms`** | **`1.66×`** | `384T` `Inkling2PrefillSm100` (`REG:168, STACK:0, LOCAL:0`) |
| **Forward `SWA 65K`** | `11.778 ms` (`6.034` attn + `5.744` GEMM) | **`7.103 ms`** | **`1.66×`** | `sEpi` aliased onto `sRelProj` (`>= 72 KiB`, `pre-release`) |
| **Forward `Full 32K`** | `19.007 ms` (`16.123` attn + `2.884` GEMM) | **`16.253 ms`** | **`1.17×`** | `512T` `Inkling2PrefillDualQSm100` (`REG:128, STACK:0, LOCAL:0`) |
| **Forward `Full 65K`** | `65.688 ms` (`59.919` attn + `5.769` GEMM) | **`60.641 ms`** | **`1.08×`** | `>= 94%` non-rel tiles untouched (`-5.05 ms` total) |
| **Decode CG `Full_KV32K`** (`TP=8, B=64`) | `191.68 us` | **`192.36 us`** | `+0.35%` | `128T` split-KV + PDL Merge, vectorized `_mma_m16n8k16_bf16` |
| **Decode CG `SWA_KV16K`** (`TP=8, B=64`) | `20.68 us` | **`20.51 us`** | **`-0.84%`** | `cluster=4` DSMEM fold, `0` HBM scratch |
| **Backward `SWA 32K`** | `7.39 ms` (`3.83 + 2.52 + 1.09`) | **`6.63 ms`** (`dQ 3.32 [red 0.073] + dKV 3.28`) | **`1.11×`** | `cos=1.000000` across all 5 grads, bitwise deterministic |
| **Backward `SWA 65K`** | `14.79 ms` (`7.68 + 5.25 + 2.08`) | **`13.44 ms`** (`dQ 6.61 [red 0.073] + dKV 6.52`) | **`1.10×`** | `REG <= 168, LOCAL:0, PRED_EX2:0` across all 10 OTF bwd CUBINs |
| **Backward `Full 32K`** | `45.19 ms` (`18.81 + 24.74 + 1.13`) | **`41.38 ms`** (`dQ 17.82 [red 0.083] + dKV 24.13`) | **`1.09×`** | Phase-1 Full interior untouched Wave-1 v9 |
| **Backward `Full 65K`** | `171.27 ms` (`67.99 + 97.73 + 2.11`) | **`160.12 ms`** (`dQ 66.96 [red 0.085] + dKV 93.32`) | **`1.07×`** | `-11.15 ms` vs Wave-1 materialized total |

- **Single-Layer Peak HBM (`48Q/8KV, D=128`, E2E Autograd):**
  - `T = 32K`: **`8.57 -> 3.55–3.58 GiB`** (**`-5.0 GiB`**).
  - `T = 65K`: **`17.15 -> 6.72–7.09 GiB`** (**`-10.1–10.4 GiB`**).
  - Backward scratch: only **`9.25 MiB`** (`mDRelProjPart [148, 1024, 16]` FP32) vs `6.00 / 12.00 GiB` materialized `mRel + mDRel`.
- **Standalone Cold-L2 ABBA RMSNorm `H=4608` (`src/invariant_kernel/kernels/common/rms_norm.py`):** Geomean across `L=1K..512K` (`7` shapes) is **`0.8995x` vs `quack_rms`**, **`0.5686x` vs `liger_rms`**, and **`1.242×`** faster than legacy Triton (peaking at **`6,865.8 GB/s`** / `1,407.52 us` / `0.7959x` vs QuACK at `L=524,288`).
- **Opt1 Aligned `V=200,064` Fused LM-Head + Softcap-30 VJP:** Eliminates `cutlass_80_tensorop_bf16_*_align2` fallback (`399.61 ms -> 0.000 ms` in live `8×B200` Tier-B SFT) while preserving exact `0-ULP` stride invariance on unpadded `V=200,058` via `do_not_specialize=["logits_stride"]`.

---

## 3. Official Kernel Benchmark Campaign (`--tier fast` + `--canary-plus1`)

Configured in [`tools/kernel_benchmark/campaigns/inkling2.toml`](../../../tools/kernel_benchmark/campaigns/inkling2.toml):

| Family | Baseline(s) | Complete (Failed) | Gate Summary | `+1` Canary (`<= 1.25x`) | Regime Highlights |
| --- | --- | ---: | --- | --- | --- |
| `inkling2_rms_norm` (`H=4608`) | `liger_rms` (`liger-kernel 0.8.5`) | **`48/48`** (`0`) | Latency acceptable **`44/48` (`91.67%`)**; Peak mem **`48/48` (`100.00%`)** | **`6/6` PASS** (`max_ratio=1.0238x`) | Overall geomean **`0.7124x`** (`F_inference` prefill **`0.6366x`**, `F_training` prefill **`0.6363x`**, `B` **`0.7041x`**, `F+B` **`0.6816x`**, down to **`0.5646x`** at `393K–524K`); only `4` decode cells (`M=1..256`, `3.32–3.63 us`) sit above `1.015x` due to CuTe launch floor. |
| `inkling2_rms_norm` (`H=4608`) | `quack_rms` (`quack-kernels 0.6.5`) | **`48/48`** (`0`) | Latency acceptable **`20/48` (`41.67%`)**; Peak mem **`48/48` (`100.00%`)** | Covered above | **`F_training` prefill geomean `1.0047x`** (beats `quack_rms` on all `64K..512K` shapes **`0.9891x–0.9950x`**); **`F_inference` prefill geomean `1.0164x`** (**`0.9917x–0.9995x`** at `64K..512K`); `B` prefill (`1.3686x`) & `F+B` (`1.2507x`) use Triton 2-pass backward pending an SM100 CuTe `H=4608` backward kernel. |

- **Aggregate (`inkling2_rms_norm`):** **`96/96` complete (`0` failed, `0` partial validation)**, **`96/96` (`100.00%`)** peak memory acceptable, **`64/96` (`66.67%`)** dual-gate acceptable, `cos=1.000000` across all `96` cells.
- **Custom Inkling-2 families (`enabled = false` in `inkling2.toml`):** `inkling2_swa_attention`, `inkling2_full_attention`, `inkling2_sconv`, `inkling2_attn_res`, `inkling2_moe_route`, `inkling2_moe`, `inkling2_linear`, `inkling2_vision`, and `inkling2_selected_head` remain disabled in the campaign TOML pending dedicated OSS adapter registration and are qualified via the SM100 unit and L0 suites in Sections 1–2.
