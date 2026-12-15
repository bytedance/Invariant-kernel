<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.5-35B-A3B — Stage 1: Kernel vs OSS & SM100 Roofline

Per-stage navigation: [Overview](../README.md) | **Kernel** | [Inference](inference.md) | [SFT](sft.md) | [RL](rl.md).
Full campaign methodology and standing protocol live in
[`docs/runbooks/kernel-benchmark-campaign.md`](../../runbooks/kernel-benchmark-campaign.md)
and [`docs/runbooks/sm100-roofline-stopping-criteria.md`](../../runbooks/sm100-roofline-stopping-criteria.md).

---

## 1. Latest `--tier fast` + `--canary-plus1` 9-Family Campaign (`release baseline 2348c5c`, `2026-12-06..08`)

Executed across all **`9/9`** enabled Qwen3.5 families (archived in [`experiments/2026-12-08_five_model_2348c5c_closeout/report.md`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/summary.json); `ratio = T_invariant / T_baseline` `< 1.0` faster; 1-round L0 `--tier fast` diagnostics, not `--tier full` release certification):
**`1,230/1,230`** runnable cells `diagnostic_complete` (`0` failed, `0` missing, `87` declared NA -> `1,317` required):
**`1,156/1,230 (93.98%)`** `lat_ok` (`<= 1.015` / `+0.30 us`), **`1,150/1,230 (93.50%)`** NI (`<= 1.015`), **`1,086/1,230 (88.29%)`** strict `<= 1.00`, **`1,228/1,230 (99.84%)`** `mem_ok` (`1,158/1,230 = 94.15%` strict `<= 1.00`), **`140/140 (100.00%)`** tail `max_M`, **`1,156/1,230 (93.98%)`** dual-gate (`68` cells `> 1.03x`).
All **`3/3`** `+1` cliff canaries (`<= 1.25x`) **PASSED (`21/21` pairs)**: `qwen35_attention` `9/9` (`max 1.0743x`), `qwen35_gdn` `6/6` (`max 1.1004x`), `qwen35_moe` `6/6` (`max 1.0453x`).

| Family (`2348c5c`, `--tier fast`) | Baseline(s) | Done (`NA`) | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.30 us`) | Peak Mem OK | Dual OK | `> 1.03x` | Ratio `min / med / gm / max` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen35_fused_add_norm` | Liger (`30/30`) / QuACK (`30/30`) | `60` (`6`) | `60/60` (`100.0%`) | **`60/60` (`100.0%`)** | `60/60` (`100.0%`) | `60/60` (`100.0%`) | `0` | `0.4612 / 0.7197 / 0.7828 / 1.0010` |
| `qwen35_moe_route` | QuACK `topk` | `52` (`4`) | `52/52` (`100.0%`) | **`52/52` (`100.0%`)** | `52/52` (`100.0%`) | `52/52` (`100.0%`) | `0` | `0.2443 / 0.3895 / 0.4011 / 0.7993` |
| `qwen35_moe` | SonicMoE (`7396f3e6`) + public | `128` (`0`) | `124/128` (`96.9%`) | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | `0` | `0.2103 / 0.9671 / 0.8679 / 1.0144` |
| `qwen35_rms_norm` | Liger (`236/240`) / QuACK (`232/240`) | `480` (`10`) | `440/480` (`91.7%`) | **`468/480` (`97.5%`)** | `480/480` (`100.0%`) | `468/480` (`97.5%`) | `13` | `0.1422 / 0.7762 / 0.5294 / 1.1454` |
| `qwen35_linear` | cuBLAS (`torch 2.13.0`) | `263` (`42`) | `226/263` (`85.9%`) | `247/263` (`93.9%`) | `263/263` (`100.0%`) | `247/263` (`93.9%`) | `14` | `0.5525 / 0.9922 / 0.9665 / 1.1410` |
| `qwen35_gdn_gated_norm` | FLA `0.5.2` | `48` (`5`) | `38/48` (`79.2%`) | `45/48` (`93.8%`) | `48/48` (`100.0%`) | `45/48` (`93.8%`) | `2` | `0.3443 / 0.9352 / 0.7229 / 1.0392` |
| `qwen35_attention` | FA4 (`24/24` dec, `24/33` pre/tr) / FlashInfer (`22/24`) | `81` (`14`) | `64/81` (`79.0%`) | **`70/81` (`86.4%`)** | `81/81` (`100.0%`) | `70/81` (`86.4%`) | `13` | `0.0457 / 0.9514 / 0.6839 / 1.0825` |
| `qwen35_moe_infer` | FlashInfer `0.7.0` `trtllm_moe` | `22` (`0`) | `16/22` (`72.7%`) | `19/22` (`86.4%`) | `22/22` (`100.0%`) | `19/22` (`86.4%`) | `2` | `0.7183 / 0.9737 / 0.9004 / 1.0887` |
| `qwen35_gdn` (Causal-WY) | `fla_gdn` (`47/48`) / `vllm_gdn` (`3/4`) / `flash_qla_gdn` (`17/44`) | `96` (`6`) | `66/96` (`68.8%`) | `67/96` (`69.8%`) | `94/96` (`97.9%`) | `67/96` (`69.8%`) | `24` | `0.1940 / 0.8085 / 0.6926 / 2.8304` |
| **Total (`9/9` families)** | — | **`1,230` (`87`)** | **`1,086/1,230` (`88.29%`)** | **`1,156/1,230` (`93.98%`)** | **`1,228/1,230` (`99.84%`)** | **`1,156/1,230` (`93.98%`)** | **`68`** | — |

- **Key delta vs `194dd48` (`2026-11-25`):** Overall `lat_ok` jumped `87.0% ->` **`93.98%`**, `mem_ok` `93.8% ->` **`99.84%`** (`140/140` tail `max_M`). `qwen35_attention` jumped `49/81 (60.5%, max 1.229x)` / `62/81 (76.5%)` -> **`70/81 (86.4%, max 1.0825x)`**; `qwen35_gdn` (Causal-WY) jumped from `39.6%` CPR to **`97.9%` vs `fla_gdn`** (`med 0.4853x`, only `decode-1` `2.8304x` launch floor), **`3/4` vs `vllm_gdn`** (`c>=8` `0.606–0.936x`), and `17/44` vs TileLang `flash_qla_gdn` (`max 1.3559x`); `qwen35_moe` hits **`128/128 (100%)`** dual-gate with `0` cells `> 1.03x`.

---

## 2. Historical `--tier fast` Campaign (`1K..512K`, `2026-11-25 @ 194dd48`) & Intermediate Upgrades

Completed on `8x NVIDIA B200` (`Torch 2.13.0+cu130`, `CUDA 13.0`, revision `194dd48`, raw artifacts `/tmp/kbench_20261125_summary.json` & `/tmp/kbench_20261125_qwen35_fast.log`) across all **9** enabled families in [`tools/kernel_benchmark/campaigns/qwen35.toml`](../../../tools/kernel_benchmark/campaigns/qwen35.toml):

- **Fast L0 matrix (`1K..512K` + decode `1/8/128/256`):** **`960/960`** runnable cells `diagnostic_complete` (`0` errors, `0` missing, `87` declared `NA` -> `1,047` required): **`835/960` (`87.0%`)** latency acceptable (`<= 1.015` / `+0.30 us`), **`777/960` (`80.9%`)** strict `<= 1.00`, **`900/960` (`93.8%`)** peak memory acceptable, **`794/960` (`82.7%`)** dual-gate acceptable (`114` cells `> 1.03x`, of which `58` are GDN CPR `0-ULP` physics-floor cells).
- **`2026-11-26 @ c964c66` targeted re-sweep (`/tmp/kbench_20261126/qwen35/`):**
  - `qwen35_attention` (`81/81`): `lat_ok` jumped **`49/81 (60.5%) -> 62/81 (76.5%)`** (`strict <= 1.00`: `41/81 -> 51/81 [63.0%]`, `mem_ok`: `81/81 [100%]`), driving `-1,053.6 ms` on `256K@256K` SFT. Remaining tails: `M=256` rollout `1.171x`, `M=65K` `1.199x`, `M=524K` `1.090x`.
  - `qwen35_linear` (`263/263`): `lat_ok` improved **`240/263 (91.3%) -> 245/263 (93.2%)`** (`strict <= 1.00`: `218/263`, `mem_ok`: `263/263 [100%]`).
  - `qwen35_moe_infer` (`22/22`): `M=4096` skewed improved `1.124x (439.7 us) -> 1.083x (422.5 us)` (`lat_ok`: `18/22`).
  - `qwen35_gdn_gated_norm` (`48/48`): improved `44/48 (91.7%) -> 45/48 (93.8%)` `lat_ok`, `100%` `mem_ok`.
  - `qwen35_moe` (`128/128`): `c964c66` dipped `128/128 -> 118/128 (92.2%)` `lat_ok` strictly at `M=8K/16K` (`1.023x–1.076x` vs `sonic_moe`) because `dbc5dfd`'s L2 pre-gather fired at `Out=256–512 MiB > 126 MiB` L2; fixed in `f2dcc5f` (`_PREGATHER_Q35_MAX_OUT_BYTES = 136 MiB`), verified on `2026-11-27 @ 661807f` (`/tmp/kbench_20261127/qwen35/results/moe/report.md`): **`128/128 (100.00%)` `lat_ok`**, **`127/128 (99.22%)` strict `<= 1.00`** (`0` cells `> 1.03x`, max `1.0092`, geomean `0.8636`), `116/128 (90.62%)` `mem_ok`.
  - `qwen35_fused_add_norm` (`30/30`: `100%` `lat_ok`/`mem_ok`) and `qwen35_moe_route` (`52/52`: `100%` strict `<= 1.00` & `mem_ok`) held clean.
- **`2026-11-28 @ f2cd787` SM100 CuTe Narrow-Width (`D=256/512`) RMSNorm Backward + QuACK Dual-Baseline Verification (`/tmp/kbench_rms_opt/qwen35/`, `/tmp/kbench_20261127_quack/qwen35/`):**
  - `qwen35_fused_add_norm` (`60/60`, `6` NA): vs `liger_add_norm` **`30/30 (100.00%)`** `lat_ok` & `mem_ok`; vs `quack_add_norm` **`30/30 (100.00%)`** `lat_ok` & `mem_ok` (`30/30` strict `<= 1.00`, geomean **`0.7596x`**, med `0.7164x`, max `0.9969x`).
  - `qwen35_rms_norm` (`480/480`, `10` NA): vs `quack_rms` `lat_ok` jumped **`166/240 (69.17%) -> 232/240 (96.67%)`** (+27.50 pp, **B/F+B `lat_fail`: `67 -> 0` [100% pass]**, `strict <= 1.00`: `62.9% -> 90.0%`, `gm=0.7824x -> 0.6333x`, med `0.8361x`, max `1.6631x -> 1.1640x`, `mem_ok`: `240/240 [100%]`); vs `liger_rms` held **`236/240 (98.33%)`** `lat_ok` (`gm=0.5474x -> 0.4424x`, `mem_ok` `88.75% -> 97.08%`). `--canary-plus1`: `6/6` PASS (`max=1.0236x`).
- **SM100 Causal-WY (`C=64`) GDN + Stage 2 V-Split (`784ef4d`):** Supersedes the legacy CPR FP32-SIMT floor below on SM100. `qwen35_gdn` vs `fla_gdn`: **`46/48 (95.83%)` `lat_ok`**, `48/48 (100%)` `mem_ok` (`F_training` `0.928x–0.849x`, `F+B` `0.686x–0.392x`, `vllm_gdn` decode `conc=8/128/256` `0.636x / 0.924x / 0.936x`, `--canary-plus1` `6/6 PASS`). With Stage 2 V-split (`BV=32/64/128`) & mixed fused-`y`, `262K` `causal_wy_prefill_varlen` dropped `17.238 -> 12.668 ms` (`0.735x`), lifting full `96/96` `qwen35_gdn` `<=1.015x` pass rate `58/96 (60.4%) -> 71/96 (74.0%)` (`262K F_train` `0.4854x` / `0.135x` HBM vs `fla_gdn`, `B` `0.812–0.937x` vs `flash_qla_gdn` at `16K–524K`).
- **Opt-in FP8 W8A8 (`2026-11-30 @ a8f2089`; latest Stage 1–4 FP8 results in [Inference](inference.md), [SFT](sft.md), [RL](rl.md), and [`experiments/2026-12-08_five_model_2348c5c_closeout/report.md`](../../../experiments/2026-12-08_five_model_2348c5c_closeout/report.md)):** SM100 CuTe AOT + PDL FP8 Linear (`qkv_proj` CUDA Graph `10.66–230.88 us` vs vLLM `11.52–247.38 us`) and FP8 MoE (`E=256, H=2048, I=512, top_k=8`, Routed CG `57.70–558.05 us` vs vLLM `72.98–688.62 us`, Complete CG `2S` `71.02–556.10 us`, `0-ULP` across all 21 GPU tests).
- **`--canary-plus1` (`<= 1.25x` cliff check, `09e6500`):** All enabled families **PASS (`0` FAILs)**.

| Family | Primary Baseline(s) | Done (`NA`) | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.3us`) | Peak Mem OK | `> 1.03x` | Ratio min / med / max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen35_fused_add_norm` | Liger `0.8.5` | `30` (`6`) | `30/30` (`100.0%`) | **`30/30` (`100.0%`)** | `30/30` (`100.0%`) | `0` | `0.5462 / 0.8180 / 1.0033` |
| `qwen35_moe_route` | QuACK `0.6.4` `topk_fwd` | `52` (`4`) | `52/52` (`100.0%`) | **`52/52` (`100.0%`)** | `52/52` (`100.0%`) | `0` | `0.2444 / 0.3974 / 0.8123` |
| `qwen35_moe` | SonicMoE `0.1.2.post1` | `128` (`0`) | `125/128` (`97.7%`) | **`128/128` (`100.0%`)** | `116/128` (`90.6%`) | `0` | `0.2191 / 0.9635 / 1.0152` |
| `qwen35_rms_norm` | Liger `0.8.5` | `240` (`10`) | `222/240` (`92.5%`) | **`236/240` (`98.3%`)** | `213/240` (`88.8%`) | `4` | `0.2086 / 0.5131 / 1.0350` |
| `qwen35_gdn_gated_norm` | FLA `0.5.2` | `48` (`5`) | `39/48` (`81.2%`) | `44/48` (`91.7%`) | `48/48` (`100.0%`) | `1` | `0.3433 / 0.9342 / 1.0313` |
| `qwen35_linear` | cuBLAS (`torch 2.13.0`) | `263` (`42`) | `215/263` (`81.7%`) | `240/263` (`91.3%`) | `263/263` (`100.0%`) | `22` | `0.5445 / 0.9933 / 1.1402` |
| `qwen35_moe_infer` | FlashInfer `0.7.0` `trtllm_moe` | `22` (`0`) | `16/22` (`72.7%`) | `18/22` (`81.8%`) | `20/22` (`90.9%`) | `2` | `0.7028 / 0.9702 / 1.1238` |
| `qwen35_attention` | FA4 `4.0.0b39` / FlashInfer `0.7.0` | `81` (`14`) | `41/81` (`50.6%`) | `49/81` (`60.5%`) | `81/81` (`100.0%`) | `27` | `0.0461 / 1.0099 / 1.2293` |
| `qwen35_gdn` *(historical CPR)* | FLA `0.5.2` / `flash_qla_gdn` / vLLM | `96` (`6`) | `37/96` (`38.5%`) | `38/96` (`39.6%`) | `77/96` (`80.2%`) | `58` | `0.1895 / 1.6576 / 4.6286` |
| **Total (9 families)** | — | **`960` (`87`)** | **`777/960` (`80.9%`)** | **`835/960` (`87.0%`)** | **`900/960` (`93.8%`)** | **`114`** | — |

### Top `> 1.03x` Roofline Bottlenecks (`2026-11-25 @ 194dd48`)

1. **`qwen35_attention` (`FixedRegionForwardSm100` vs FA4 `4.0.0b39`, `27` cells `> 1.03x`) — Priority #1 SFT target:** Long-context causal prefill/train forward runs **`1.197x–1.229x`** vs FA4 `4.0.0b39` across `65K–327K` (`65K`: `26.08 vs 21.32 ms` [`1.223x`] rollout, `24.78 vs 20.37 ms` [`1.216x`] train; `131K`: `110.44 vs 89.84 ms` [`1.229x`]; **`262K`: `443.1 vs 370.1 ms` [`1.197x`]**; `327K`: `692.1 vs 577.6 ms` [`1.198x`]). Closing this gap cuts `~1.4–1.5 s/step` on `256K@256K` SFT (`20` calls/step with grad-ckpt). Meanwhile decode vs `flashinfer_decode_gated` is `23/24` (`95.8%`) `lat_ok` and `100%` `mem_ok`.
2. **`qwen35_linear` (`M=128/256` high-concurrency decode, `22` cells `> 1.03x`):** Worst cells are `n2048k512` `M=256` (`1.140x`, `2.56 vs 2.25 us`), `n12352k2048` `M=128` (`1.139x`, `11.86 vs 10.41 us`), `n4096k2048` `M=256` (`1.126x`, `6.42 vs 5.71 us`), and `n256k2048` router prefill `M=8192` (`1.115x`, `12.10 vs 10.85 us`). Directly drives part of `bs96` short-gen rollout overhead.
3. **`qwen35_moe_infer` (`2` cells `> 1.03x`):** Only `M=4096` prefill vs `trtllm_moe` (`1.124x` skewed `439.7 vs 391.3 us`; `1.045x` uniform `394.2 vs 377.1 us`); decode (`M=1..256`) and large prefill meet or beat `trtllm_moe`.
4. **`qwen35_rms_norm` (`4` cells `> 1.03x`) & `qwen35_gdn_gated_norm` (`1` cell `> 1.03x`):** Minor `1.030x–1.035x` tail on `q_norm_train` (`W=256`, `262K–524K`, `647 vs 625 us` at `262K`) and `gdn_gated_norm` `1.031x` (`48.0 vs 46.5 us`).
5. **`qwen35_gdn` (`58` cells `> 1.03x` — historical CPR floor, superseded on SM100):** At `194dd48`, CPR forward scan vs non-invariant BF16-TC chunked `flash_qla_gdn` (`4.52x–4.63x` across `131K–524K`) sat at `82.3%` of B200 FP32 SIMT peak, and was subsequently superseded on SM100 by TensorCore Causal-WY (`C=64`, `46/48` vs `fla_gdn`, `71/96` full pass after Stage 2 V-split). Shared SM100 CuTe zero-spill backward (`6c910e2`) beats both `fla_gdn` (`5.07x`, `11.12 vs 57.21 ms` at `262K`) and `flash_qla_gdn` (`0.780x`, `11.12 vs 14.25 ms`, `-2.02 GiB`). Prior upgrades (`1ae9100` `layer_batched_resync`, `f8d2ea3` `scalar_gate+mul`, `e36ebe0` FA4 `512K`) remain active.

*(Fast tier is a 1-round L0 development signal, not `tier="full"` release certification. See [`kernel-benchmark-campaign.md`](../../runbooks/kernel-benchmark-campaign.md) for the complete family ledger.)*

---

## 3. SM100 CuTe DSL `causal_conv1d` 0-ULP Forward & Fused Backward ABBA Roofline (`3277f29`)

Implemented in [`src/invariant_kernel/kernels/gdn/causal_conv1d_sm100.py`](../../../src/invariant_kernel/kernels/gdn/causal_conv1d_sm100.py), wired into `ops.py:_GdnNativeConvAutograd.forward` (`sm100_causal_conv1d_fwd`, exact `0-ULP` bit-identical to vLLM `causal_conv1d_fn` and step-by-step `causal_conv1d_update`) and `integrations/transformers/qwen3_5/native_backward.py:native_conv_vjp` (`sm100_causal_conv1d_bwd`, single-pass sliding-window `Sm100Conv1dBwd2ChBatch` with zero `[T, D]` activation buffer, zero per-token atomics, deterministic PDL Stage 2, and `Int64` row addressing up to `320K+`).

- **Protocol:** B200 GPU 3, Cold-L2 (`265 MB` L2 flush), ABBA. Baselines = production vLLM `causal_conv1d_fn` + `packed_meta_cache` (fwd) and pinned FLA `causal_conv1d_bwd` (bwd).
- **B200 Roofline floors** (`8.0 TB/s` HBM3e, `69.3 TFLOP/s` FP32, ridge `8.66 FLOP/B`):
  - **FWD (`W=4, BF16`):** `4 B/elem` HBM, `12 FLOPs/elem` (`silu`, AI `3.0 F/B`) / `8` (`None`, AI `2.0`) -> HBM-bound (`0-ULP div.full.f32` adds SFU floor `~1.56 ms` at Q35 `262K`).
  - **BWD (`W=4, BF16`):** `6 B/elem` HBM, `33 FLOPs/elem` (`silu`, AI `5.5 F/B`) / `17` (`None`, AI `2.83`) -> HBM-bound (`5.5 < 8.66`).

| Shape (`T, D=8192, W=4`) | Fwd Floor | Fwd Base -> New (Speedup) | Fwd TB/s (`%Rf`) | `0-ULP` Diffs | Bwd Floor | Bwd Base -> New (Speedup) | Bwd TB/s (`%Rf`) | Extra HBM (Base -> New) | `dx / dw` cos |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| `Q35_8x4096` (`32K, 8K`) | `0.134 ms` | `0.488 -> 0.214 ms` (**`2.28x`**) | `5.02` (`62.7%`) | `0` | `0.201 ms` | `2.223 -> 0.313 ms` (**`7.09x`**) | `5.14` (`64.3%`) | `1,104 -> 518 MiB` | `0.9999988 / 90` |
| `Q35_16x4096` (`65K, 8K`) | `0.268 ms` | `0.947 -> 0.418 ms` (**`2.27x`**) | `5.14` (`64.3%`) | `0` | `0.403 ms` | `4.299 -> 0.571 ms` (**`7.52x`**) | `5.64` (`70.5%`) | `2,368 -> 1,030 MiB` | `0.9999989 / 90` |
| `Q35_32x4096` (`131K, 8K`) | `0.537 ms` | `1.896 -> 0.807 ms` (**`2.35x`**) | `5.32` (`66.5%`) | `0` | `0.805 ms` | `8.529 -> 1.079 ms` (**`7.90x`**) | `5.97` (`74.6%`) | `4,576 -> 2,054 MiB` | `0.9999989 / 90` |
| `Q35_1x131072` (`131K, 8K`) | `0.537 ms` | `1.892 -> 0.806 ms` (**`2.35x`**) | `5.33` (`66.6%`) | `0` | `0.805 ms` | `8.530 -> 1.071 ms` (**`7.96x`**) | `6.01` (`75.2%`) | `4,576 -> 2,054 MiB` | `0.9999989 / 90` |
| `Q35_64x4096` (`262K, 8K`) | `1.074 ms` | `3.788 -> 1.588 ms` (**`2.38x`**) | `5.41` (`67.6%`) | `0` | `1.611 ms` | `16.750 -> 2.079 ms` (**`8.06x`**) | `6.20` (**`77.5%`**) | `8,992 -> 4,102 MiB` | `0.9999990 / 88` |
| `Q35_1x262144` (`262K, 8K`) | `1.074 ms` | `3.789 -> 1.578 ms` (**`2.40x`**) | `5.44` (**`68.1%`**) | `0` | `1.611 ms` | `16.779 -> 2.076 ms` (**`8.08x`**) | `6.21` (**`77.6%`**) | `8,992 -> 4,102 MiB` | `0.9999989 / 90` |
| `Q35_262K_nb` (no bias) | `1.074 ms` | `3.774 -> 1.525 ms` (**`2.48x`**) | `5.63` (`70.4%`) | `0` | `1.611 ms` | `15.264 -> 2.067 ms` (**`7.38x`**) | `6.23` (`77.9%`) | `8,864 -> 4,101 MiB` | `0.9999990 / 90` |
| `Q35_262K_noact` (`None`) | `1.074 ms` | `3.439 -> 1.340 ms` (**`2.57x`**) | `6.41` (**`80.1%`**) | `0` | `1.611 ms` | `10.771 -> 2.057 ms` (**`5.24x`**) | `6.26` (**`78.3%`**) | `4,896 -> 4,102 MiB` | `1.0000000 / 99` |
| `P1_1025_8k` (`+1`) | `0.004 ms` | `0.062 -> 0.023 ms` (**`2.77x`**) | `1.49` (`18.6%`) | `0` | `0.006 ms` | `0.246 -> 0.048 ms` (**`5.11x`**) | `1.05` (`13.1%`) | `35 -> 19 MiB` | `0.9999989 / 90` |
| `P1_8193_8k` (`+1`) | `0.034 ms` | `0.159 -> 0.062 ms` (**`2.54x`**) | `4.30` (`53.7%`) | `0` | `0.050 ms` | `0.669 -> 0.121 ms` (**`5.53x`**) | `3.33` (`41.6%`) | `276 -> 134 MiB` | `0.9999989 / 89` |

- **`+1` cliff check (`<= 1.25x`):** `1025/1024` FWD `1.048x` / BWD `0.903x`; `8193/8192` FWD `0.999x` / BWD `1.036x`.
- **Parity & contracts:** Exhaustive `65,536/65,536` BF16 bit-pattern `0-ULP` forward parity vs BOTH vLLM `causal_conv1d_fn` and step-by-step `causal_conv1d_update`; packed-vs-split `dx` `0-ULP`, changed-input & changed-`cu_seqlens` CUDA Graph replay `0-ULP`, `int64` addressing verified at `262144 x 10240 > 2^31` in [`tests/kernels/test_gdn_causal_conv1d_sm100.py`](../../../tests/kernels/test_gdn_causal_conv1d_sm100.py).
- **Realized 8×B200 SFT impact:** Saves **`591.5 ms/step`** at `256K@256K` (`36,067.59 -> 35,476.05 ms`, cutting reserved HBM `-7.93 GiB`: `128.43 -> 120.50 GiB`; see [qwen35/sft.md](sft.md)).
