<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.8-Flash-Next — Stage 1: Kernel vs OSS & SM100 Roofline

Per-stage navigation: [Overview](../README.md) | **Kernel** | [Inference](inference.md) | [SFT](sft.md) | [RL](rl.md).
Full campaign methodology and standing protocol live in
[`docs/runbooks/kernel-benchmark-campaign.md`](../../runbooks/kernel-benchmark-campaign.md)
and [`docs/runbooks/sm100-roofline-stopping-criteria.md`](../../runbooks/sm100-roofline-stopping-criteria.md).

---

## 1. Latest `--tier fast` + `--canary-plus1` 11-Family Campaign (`v0.1.0a0-rc`, `2026-12-06..08`)

Executed across all **`11/11`** enabled Qwen3.8 families (archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json); `ratio = T_invariant / T_baseline` `< 1.0` faster; 1-round L0 `--tier fast` diagnostics, not `--tier full` release certification):
**`1,345/1,345`** runnable cells `diagnostic_complete` (`0` failed, `0` missing, `112` declared NA -> `1,457` required):
**`1,255/1,345 (93.31%)`** `lat_ok` (`<= 1.015` / `+0.30 us`), **`1,242/1,345 (92.34%)`** NI (`<= 1.015`), **`1,155/1,345 (85.87%)`** strict `<= 1.00`, **`1,304/1,345 (96.95%)`** `mem_ok` (`1,182/1,345 = 87.88%` strict `<= 1.00`), **`156/158 (98.73%)`** tail `max_M`, **`1,216/1,345 (90.41%)`** dual-gate (`100` cells `> 1.03x`).
All **`3/3`** `+1` cliff canaries (`<= 1.25x`) **PASSED (`21/21` pairs)**: `qwen38_qsa` `9/9` (`max 1.0574x`), `qwen38_gdn` `6/6` (`max 1.0884x`), `qwen38_moe` `6/6` (`max 1.0071x`).

| Family (`v0.1.0a0-rc`, `--tier fast`) | Baseline(s) | Done (`NA`) | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.30 us`) | Peak Mem OK | Dual OK | `> 1.03x` | Ratio `min / med / gm / max` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen38_qsa` | `flex_qsa` (`44/44`) / FlashInfer (`25/25`) | `69` (`17`) | **`69/69` (`100.0%`)** | **`69/69` (`100.0%`)** | `45/69` (`65.2%`)* | `45/69` (`65.2%`) | `0` | `0.0961 / 0.8030 / 0.4646 / 0.9887` |
| `qwen38_moe_route` | vLLM `0.32.0` `vllm_route` | `26` (`2`) | `26/26` (`100.0%`) | **`26/26` (`100.0%`)** | `26/26` (`100.0%`) | `26/26` (`100.0%`) | `0` | `0.1612 / 0.1880 / 0.2084 / 0.3560` |
| `qwen38_rope` | PyTorch `torch_qwen38_qk_gate` | `26` (`2`) | `26/26` (`100.0%`) | **`26/26` (`100.0%`)** | `26/26` (`100.0%`) | `26/26` (`100.0%`) | `0` | `0.0271 / 0.0713 / 0.0661 / 0.0900` |
| `qwen38_rms_norm` | Liger (`144/144`) / QuACK (`138/144`, `0` B/FB fails) | `288` (`0`) | `258/288` (`89.6%`) | **`282/288` (`97.9%`)** | `288/288` (`100.0%`) | `282/288` (`97.9%`) | `8` | `0.1215 / 0.8455 / 0.6664 / 1.1974` |
| `qwen38_selected_head` | Liger (`48/48`) / QuACK (`44/48`) | `96` (`0`) | `88/96` (`91.7%`) | **`92/96` (`95.8%`)** | `81/96` (`84.4%`) | `77/96` (`80.2%`) | `8` | `0.0180 / 0.9815 / 0.6873 / 1.1223` |
| `qwen38_moe` | SonicMoE (`53/56`) + public (`54/56`) | `112` (`0`) | `101/112` (`90.2%`) | `107/112` (`95.5%`) | **`112/112` (`100.0%`)** | `107/112` (`95.5%`) | `2` | `0.2240 / 0.9457 / 0.8570 / 1.0762` |
| `qwen38_linear` | cuBLAS (`torch 2.13.0`) | `371` (`62`) | `320/371` (`86.3%`) | **`351/371` (`94.6%`)** | `371/371` (`100.0%`) | `351/371` (`94.6%`) | `27` | `0.5802 / 0.9865 / 0.9695 / 1.1590` |
| `qwen38_gated_residual` | PyTorch (`144/156`) / QuACK (`48/48`) | `204` (`12`) | `172/204` (`84.3%`) | **`192/204` (`94.1%`)** | `204/204` (`100.0%`) | `192/204` (`94.1%`) | `13` | `0.0835 / 0.9147 / 0.6867 / 1.1283` |
| `qwen38_o_projection` | cuBLAS (`attn_o_4leaf`, `N=2560, K=6144`) | `37` (`1`) | `24/37` (`64.9%`) | **`34/37` (`91.9%`)** | `37/37` (`100.0%`) | `34/37` (`91.9%`) | `4` | `0.9398 / 0.9990 / 0.9957 / 1.0899` |
| `qwen38_gdn` (Causal-WY) | `fla_gdn` (`45/48`) / `vllm_gdn` (`3/4`) / `flash_qla_gdn` (`18/44`) | `96` (`16`) | `63/96` (`65.6%`) | `66/96` (`68.8%`) | `94/96` (`97.9%`) | `66/96` (`68.8%`) | `30` | `0.1961 / 0.8313 / 0.7245 / 2.7482` |
| `qwen38_moe_infer` | FlashInfer `0.7.0` `trtllm_moe` | `20` (`0`) | `8/20` (`40.0%`) | `10/20` (`50.0%`) | `20/20` (`100.0%`) | `10/20` (`50.0%`) | `8` | `0.7476 / 1.0170 / 0.9670 / 1.0813` |
| **Total (`11/11` families)** | — | **`1,345` (`112`)** | **`1,155/1,345` (`85.87%`)** | **`1,255/1,345` (`93.31%`)** | **`1,304/1,345` (`96.95%`)** | **`1,216/1,345` (`90.41%`)** | **`100`** | — |

*\*`qwen38_qsa` `strict mem <= 1.00` and legacy `active <= 1.015` remain **`69/69 (100.0%)`** (`24` `flex_qsa` transient cells fall outside the stricter dual-gate transient cap).*

- **Key delta vs `pre-release 2026-11-25`:** Overall `lat_ok` rose `89.4% ->` **`93.31%`** and `mem_ok` `93.1% ->` **`96.95%`**. `qwen38_qsa` holds **`69/69 (100%) <= 1.00`**, `qwen38_linear` rose `92.2% -> 94.6%` (`max 1.675x -> 1.159x`), `qwen38_gated_residual` rose `90.2% -> 94.1%` (`max 1.383x -> 1.128x`, `quack_hc_norm 48/48`), `qwen38_o_projection` rose `83.8% -> 91.9%` (`max 1.803x -> 1.090x`), `qwen38_selected_head` vs QuACK improved `43/48 -> 44/48`, and `qwen38_gdn` (Causal-WY) jumped from `40.6%` CPR to **`93.8%` vs `fla_gdn`** (`med 0.4825x`, `100%` mem) with `flash_qla_gdn` TP4 rollout prefill (`max 2.2476x`) remaining the primary GDN target. `qwen38_moe` `5` slower cells are all at `L=8192 uniform` (`1.0235–1.0762x`).

---

## 2. Historical Kernel vs OSS Campaign Summary (`tier = "fast"`, `1K..512K`, `2026-11-25`)

Completed on `8x NVIDIA B200` (`Torch 2.13.0+cu130`, `CUDA 13.0`, snapshot `pre-release`, raw artifacts `/tmp/kbench_20261125_summary.json` & `/tmp/kbench_20261125_qwen38_fast.log`) across all **11** enabled families in [`tools/kernel_benchmark/campaigns/qwen38.toml`](../../../tools/kernel_benchmark/campaigns/qwen38.toml) (incorporating QSA Backward SM100 v2 `pre-release`, SM100 CuTe DSL `causal_conv1d` `pre-release`, and `126 MiB` L2-resident EP SymmP2P v3):

- **Fast L0 matrix (`1K..512K` + decode `1/8/128/256`):** **`1,153/1,153`** runnable cells `diagnostic_complete` (`0` errors, `0` missing, `112` declared `NA` -> `1,265` required): **`1,031/1,153` (`89.4%`)** latency acceptable (`<= 1.015` / `+0.30 us`), **`955/1,153` (`82.8%`)** strict `<= 1.00`, **`1,073/1,153` (`93.1%`)** peak memory acceptable, **`972/1,153` (`84.3%`)** dual-gate acceptable (`117` cells `> 1.03x`, of which `57` are GDN CPR `0-ULP` physics-floor cells).
- **`2026-11-26` targeted re-sweep (`/tmp/kbench_20261126/qwen38/`):**
  - `qwen38_o_projection` (`37/37`): **`M=256` decode cut `1.803x (20.56 us) -> 1.069x (11.91 us)` (`-42%`)**; remaining top cell is `M=1024` `F_inference` `1.162x` (`26.92 vs 23.17 us`).
  - `qwen38_gated_residual` (`203/204`): max ratio cut **`1.383x -> 1.190x`** (`strict <= 1.00` `79.9% -> 81.8%`, `mem_ok` `96.6%`); remaining top cells are `gr_up_n10240k320` `M=128/256` (`1.190x/1.173x`, `3.13/4.05 us`).
  - `qwen38_moe_infer` (`20/20`): `M=4096` skewed cut **`1.163x (1,146.0 us) -> 1.058x (1,041.2 us)`** and `M=8192` skewed **`1.113x (1,512.5 us) -> 0.994x (1,345.4 us)`** (beats `trtllm_moe` across `M=8K..64K` down to `0.749x`).
  - `qwen38_linear` (`344/345` ran): max ratio cut **`1.675x -> 1.179x`** (`lat_ok 313/344 [91.0%]`); `qwen38_moe` (`100/101` ran): `96/100 (96.0%)` `lat_ok` (`2` `M=8K` uniform cells `1.07x–1.08x`).
  - `qwen38_rms_norm` (`144/144` `100%` `lat_ok`) held clean.
- **`2026-11-27` / `pre-release 2026-11-27` `qwen38_qsa` `69/69 (100%)` closure & QuACK SM100 dual baselines (`/tmp/kbench_20261127/qwen38/`, `/tmp/kbench_20261127_quack/qwen38/`):**
  - `qwen38_qsa` (`69/69`): Eliminated the sole `> 1.00x` cell (`rollout` `F_inference` prefill `M=1024, L=1024`: **`2.30x (132.23 us) -> 0.8503x (48.95 vs 57.57 us)`** on fast-tier; `49.96 vs 57.52 us = 0.8687x` on 4-round isolated AB/BA). Re-verified on `pre-release 2026-11-27`: **`69/69 (100.0%)` strict `<= 1.00`** (`0.0746 / 0.8009 / 0.9880`), **`69/69 (100.0%)` peak memory `<= 1.00`**, and `--canary-plus1` **`9/9` PASS**.
  - `qwen38_moe` (`112/112` on `pre-release 2026-11-27`): **`109/112 (97.32%)`** `lat_ok` (`102/112 = 91.07%` strict `<= 1.00`, `100/112 = 89.29%` `mem_ok`, geomean `0.8536x`, max `1.0689x`).
  - `qwen38_selected_head` (`96/96` on `pre-release 2026-11-27`): vs `liger_fused_ce` **`48/48 (100.00%)`** `lat_ok` (`gm=0.4730x`, med `0.8884x`); vs `quack_fused_ce` **`43/48 (89.58%)`** `lat_ok` (**`gm=0.9989x`**, med `0.9948x`, max `1.1407x`, **`48/48 (100.00%)`** `mem_ok`).
  - `qwen38_rms_norm` (`288/288` on `2026-11-28`, `/tmp/kbench_rms_opt/qwen38/`): vs `quack_rms` `lat_ok` jumped **`99/144 (68.75%) -> 141/144 (97.92%)`** (+29.17 pp, **B/F+B `lat_fail`: `40 -> 0` [100% pass]**, `strict <= 1.00`: `59.7% -> 86.8%`, `gm=1.0192x -> 0.8624x`, med `0.8890x`, max `1.5453x -> 1.2241x`, `mem_ok`: `144/144 [100%]`); vs `liger_rms` held **`144/144 (100.00%)`** `lat_ok` (`gm=0.6068x -> 0.5137x`, `mem_ok` `90.28% -> 96.53%`). `--canary-plus1`: `6/6` PASS (`max=1.0239x`).
- **SM100 Causal-WY (`C=64`) GDN (Decision 0016) + Stage 2 V-Split:** Supersedes the pre-0016 CPR FP32-SIMT floor below on SM100. `qwen38_gdn` vs `fla_gdn`: **`44/48 (91.67%)` `lat_ok`**, `48/48 (100%)` `mem_ok` (`F_training` `0.867x–0.721x`, `F+B` `0.592x–0.347x`, `vllm_gdn` decode `conc=128/256` `0.639x / 0.860x`, `--canary-plus1` `6/6 PASS`); Stage 2 V-split + mixed fused-`y` cut `262K` `causal_wy_prefill_varlen` `20.012 -> 17.309 ms` (`0.865x`), lifting full `96/96` `qwen38_gdn` `<=1.015x` pass rate `55/96 (57.3%) -> 78/96 (81.2%)` (all `F+B` `1K–524K` faster than `flash_qla_gdn` at `0.877–0.976x` and `0.688x` HBM at `262K`).
- **`--canary-plus1` (`<= 1.25x` cliff check):** **`11/11` families PASS (`0` FAILs)**.

| Family | Primary Baseline(s) | Done (`NA`) | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.3us`) | Peak Mem OK | `> 1.03x` | Ratio min / med / max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen38_moe_route` | vLLM `0.32.0` `topk_softmax` | `26` (`2`) | `26/26` (`100.0%`) | **`26/26` (`100.0%`)** | `26/26` (`100.0%`) | `0` | `0.1615 / 0.1910 / 0.6680` |
| `qwen38_rope` | PyTorch `qk_gate` + RoPE-64 | `26` (`2`) | `26/26` (`100.0%`) | **`26/26` (`100.0%`)** | `26/26` (`100.0%`) | `0` | `0.0274 / 0.0711 / 0.0922` |
| `qwen38_selected_head` | Liger `0.8.5` `fused_ce` | `48` (`0`) | `47/48` (`97.9%`) | **`48/48` (`100.0%`)** | `24/48` (`50.0%`) | `0` | `0.0179 / 0.8818 / 1.0249` |
| `qwen38_moe` | SonicMoE `0.1.2.post1` | `112` (`0`) | `105/112` (`93.8%`) | **`112/112` (`100.0%`)** | `100/112` (`89.3%`) | `1` | `0.2340 / 0.9588 / 1.0346` |
| `qwen38_rms_norm` | Liger `0.8.5` | `144` (`0`) | `131/144` (`91.0%`) | **`144/144` (`100.0%`)** | `130/144` (`90.3%`) | `0` | `0.2586 / 0.7210 / 1.0069` |
| `qwen38_qsa` (closed at `pre-release 2026-11-27`) | PyTorch `flex_qsa` / FlashInfer `0.7.0` | `69` (`17`) | **`68/69` (`98.6%`)** | **`68/69` (`98.6%`)** | **`69/69` (`100.0%`)** | `1` | `0.0962 / 0.8035 / 2.2935` |
| `qwen38_linear` | cuBLAS (`torch 2.13.0`) | `371` (`62`) | `315/371` (`84.9%`) | `342/371` (`92.2%`) | `371/371` (`100.0%`) | `30` | `0.5634 / 0.9876 / 1.6752` |
| `qwen38_gated_residual` | QuACK `0.6.4` / PyTorch / cuBLAS | `204` (`12`) | `163/204` (`79.9%`) | `184/204` (`90.2%`) | `197/204` (`96.6%`) | `16` | `0.0787 / 0.9275 / 1.3826` |
| `qwen38_o_projection` | cuBLAS (`torch 2.13.0`, 4-leaf `K=6144`) | `37` (`1`) | `25/37` (`67.6%`) | `31/37` (`83.8%`) | `37/37` (`100.0%`) | `4` | `0.9334 / 0.9923 / 1.8034` |
| `qwen38_moe_infer` | FlashInfer `0.7.0` `trtllm_moe` | `20` (`0`) | `10/20` (`50.0%`) | `11/20` (`55.0%`) | `18/20` (`90.0%`) | `8` | `0.7478 / 1.0028 / 1.1633` |
| `qwen38_gdn` *(historical pre-0016 CPR)* | FLA `0.5.2` / `flash_qla_gdn` / vLLM | `96` (`16`) | `39/96` (`40.6%`) | `39/96` (`40.6%`) | `75/96` (`78.1%`) | `57` | `0.1928 / 1.4537 / 5.4410` |
| **Total (11 families)** | — | **`1,153` (`112`)** | **`955/1,153` (`82.8%`)** | **`1,031/1,153` (`89.4%`)** | **`1,073/1,153` (`93.1%`)** | **`117`** | — |

### Top `> 1.03x` Roofline Bottlenecks (`2026-11-25`)

1. **High-concurrency `M=128/256` decode GEMMs (`o_projection` + `linear` + `gated_residual`, `50` cells `> 1.03x` combined) — Priority #2 rollout target:**
   - `qwen38_o_projection`: **`1.803x`** at `M=256` decode (`20.56 vs 11.40 us`, `attn_o_4leaf` `N=2560, K=6144`), plus `1.148x` at `M=1024` `F_inference` prefill (`26.81 vs 23.35 us`).
   - `qwen38_linear`: **`1.675x`** at `M=256` decode on `n2560k160` (`3.54 vs 2.11 us`, `1.184x` at `M=128`), `1.263x` on `n2560k1536` (`5.09 vs 4.03 us`), and `1.205x` on `n2560k2560` (`6.70 vs 5.56 us`).
   - `qwen38_gated_residual`: **`1.383x`** at `M=256` decode on `gr_down_n320k10240` (`11.20 vs 8.10 us`), `1.317x` on `gr_merged_n336k10240` (`11.23 vs 8.53 us`), and `1.216x` / `1.176x` on `gr_up_n10240k320` at `M=128/256`.
   - Together these directly explain Qwen3.8's `+15.7%` `bs96_p256_g256` vLLM decode gap.
2. **`qwen38_moe_infer` (`8` cells `> 1.03x`) — Priority #3 paired rollout target:** Skewed prefill vs `trtllm_moe` at **`M=4096` (`1.163x`, `1,146.0 vs 985.1 us`)** and **`M=8192` (`1.113x`, `1,512.5 vs 1,359.6 us`)**, plus `M=1024` (`1.044x–1.050x`) and `M=1` uniform (`1.040x`, `21.56 vs 20.72 us`).
3. **`qwen38_qsa` (`68/69 = 98.6% <= 1.00`, `69/69 = 100.0%` `mem_ok`):** After QSA Backward SM100 v2, only **`1`** tiny cell exceeds `1.00x`: rollout paged prefill at `L=1024` vs `flex_qsa` (`2.294x`, `132.1 vs 57.6 us`, where `L <= 2048` is dense and below the sparse budget crossover).
4. **`qwen38_gdn` (`57` cells `> 1.03x` — historical pre-0016 CPR floor, superseded on SM100):** At `pre-release`, CPR forward scan vs non-invariant BF16-TC `flash_qla_gdn` (`5.16x–5.44x` on `scan_rollout_tp4` across `131K–524K`) sat at the `0-ULP` FP32-SIMT floor per Decision 0012, and was subsequently superseded on SM100 by TensorCore Causal-WY (`C=64`, `44/48` vs `fla_gdn`, `78/96` full pass after Stage 2 V-split) per Decision 0016.

---

## 3. QSA Backward SM100 v2 ABBA Roofline

Split-pass SM100 v2 QSA backward in [`src/invariant_kernel/kernels/qwen38/qsa/backward/_qsa_d256.py`](../../../src/invariant_kernel/kernels/qwen38/qsa/backward/_qsa_d256.py) and [`_bridge.py`](../../../src/invariant_kernel/kernels/qwen38/qsa/backward/_bridge.py) replaces the 1-query-per-CTA atomic-bottlenecked baseline (`QsaBackwardSm100D256`, which hit B200's `red.v4.f32` ceiling at `6.71 TB/s` L2 / `3.10 TB/s` HBM) with:

1. `QsaBwdLseOdOSm100`: fused head-major `[24, S, 2]` FP32 `(scaled_lse, -sum(O*dO))`.
2. **Deterministic Query-Outer `dQ` (`dq_diff_bits == 0`, zero cross-CTA atomics, zero host sync):** GPU-predicated dual dispatch (`QsaBwdQOuterCsrBuilderSm100` -> `QsaBwdDqDenseTileSm100` on block-dense routes or `QsaBwdDqSparseSm100` on ultra-sparse routes inside the same CUDA Graph).
3. **K-Split Sub-Tile Pipelined KV-Outer `dKV` (`QsaBwdKvCsrBuilderSm100` + `QsaBwdDkvKvOuterSm100` + `QsaBwdConvertDkvSm100`):** 4 independent 32 KB half-D pipelines (`227 KB` SMEM, `REG:128 STACK:0`) over L2-resident Q-slabs (`_Q_SLAB_MAX=8192` in `pre-release` keeping CSR scratch `<= 50 MiB` at `32K`), cutting FP32 global atomics **`128x–171x`** and reaching **`72.32%` SM Compute SOL**, **`70.26%` L1/TEX SOL**, **`95.05%` L2 hit rate**, `0` spills on NCU (`1x32768_het`).

- **Protocol:** B200 GPU 0, `256 MB` L2 flush for Cold-L2 (`8.0 TB/s` HBM, `2,250 TFLOP/s` BF16 TC, `14.8 TB/s` L2 gather, `6.71 / 3.10 TB/s` L2/HBM `red.v4.f32`).
- **Roofline floors:** HBM min activation+grad (`2.02–16.13 GB` @ `8 TB/s`: `0.25–2.02 ms`), algorithmic 5-GEMM TC (`61,440 * pairs / 2250 TF/s`, AI `1,534–2,038 F/B`), baseline `red.v4.f32` ceiling (`30.7 / 39.7 / 90.9 / 301.7 / 707.2 ms` for `8x4K / 32K / 65K / 131K / 262K`), and KV-outer `B_kv=64` L2 `Q+dO` / 4-GEMM TC floor (`1.8 / 11.1 / 31.6 / 79.2 / 182.2 ms`).

| Shape | Pairs | Algo TF | HBM / TC Floor | Base Hot / Cold | V2 Hot / Cold | Speedup | Base -> V2 TF/s (`%2250 TC`) | KV-Outer `%B200 SOL` | `dQ / dK / dV` cos vs Base |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `packed_8x4096_het` (SFT) | `50.36M` | `3.09` | `0.25 / 1.38 ms` | `38.54 / 38.55 ms` | **`8.76 / 8.76 ms`** | **`4.40x` (`-77.3%`)** | `80.3 (3.6%) ->` **`353.4 (15.7%)`** | `~70%` SM / `45%` L2 | `0.999999 / 98 / 1.0000` |
| `packed_8x4096_hom` | `50.34M` | `3.09` | `0.25 / 1.37 ms` | `38.00 / 38.01 ms` | **`7.27 / 7.26 ms`** | **`5.23x` (`-80.9%`)** | `81.4 (3.6%) ->` **`425.9 (18.9%)`** | `~72%` SM | `0.999999 / 98 / 1.0000` |
| `batch_8x4096_het` (`B=8`) | `50.36M` | `3.09` | `0.25 / 1.38 ms` | `39.55 / 39.55 ms` | **`8.89 / 8.89 ms`** | **`4.45x` (`-77.5%`)** | `78.2 (3.5%) ->` **`348.2 (15.5%)`** | `~70%` SM | `0.999999 / 98 / 1.0000` |
| `1x1025_het` (`+1`) | `0.53M` | `0.03` | `0.01 / 0.01 ms` | `0.57 / 0.58 ms` | **`0.38 / 0.43 ms`** | **`1.34x` (`-25.6%`)** | `56.0 (2.5%) ->` **`75.2 (3.3%)`** | launch-bound | `0.999998 / 98 / 1.0000` |
| `1x8193_het` (`+1`) | `14.69M` | `0.90` | `0.06 / 0.40 ms` | `11.24 / 11.25 ms` | **`4.06 / 4.05 ms`** | **`2.78x` (`-64.0%`)** | `80.2 (3.6%) ->` **`222.7 (9.9%)`** | `~68%` SM | `0.999999 / 98 / 1.0000` |
| `1x32768_het` (IID rand) | `65.06M` | `4.00` | `0.25 / 1.78 ms` | `49.19 / 49.19 ms` | **`35.03 / 35.19 ms`** | **`1.40x` (`-28.5%`)** | `81.3 (3.6%) ->` **`113.6 (5.1%)`** | **`72.3%` SM / `52%` L2** | `0.999999 / 99 / 1.0000` |
| `1x32768_hom` | `65.01M` | `3.99` | `0.25 / 1.78 ms` | `48.14 / 48.14 ms` | **`8.69 / 8.69 ms`** | **`5.54x` (`-81.9%`)** | `83.0 (3.7%) ->` **`459.5 (20.4%)`** | `~74%` SM | `0.999999 / 99 / 1.0000` |
| `1x35841_het` (`+1`) | `71.36M` | `4.38` | `0.28 / 1.95 ms` | `53.77 / 53.77 ms` | **`39.68 / 39.89 ms`** | **`1.35x` (`-25.8%`)** | `81.5 (3.6%) ->` **`109.9 (4.9%)`** | `~72%` SM | `0.999999 / 99 / 1.0000` |
| `1x65536_het` (IID rand) | `132.22M` | `8.12` | `0.50 / 3.61 ms` | `110.11 / 110.10 ms` | **`90.81 / 90.92 ms`** | **`1.21x` (`-17.4%`)** | `73.8 (3.3%) ->` **`89.3 (4.0%)`** | `~71%` SM / `51%` L2 | `0.999999 / 99 / 1.0000` |
| `1x131072_het` (IID rand) | `266.53M` | `16.38` | `1.01 / 7.28 ms` | `290.76 / 290.80 ms` | **`219.36 / 219.92 ms`** | **`1.32x` (`-24.4%`)** | `56.3 (2.5%) ->` **`74.5 (3.3%)`** | `~70%` SM / `50%` L2 | `0.999999 / 99 / 1.0000` |
| `1x262144_het` (IID rand) | `535.16M` | `32.88` | `2.02 / 14.61 ms` | `690.64 / 690.71 ms` | **`513.89 / 513.41 ms`** | **`1.35x` (`-25.7%`)** | `47.6 (2.1%) ->` **`64.0 (2.9%)`** | `~69%` SM / `48%` L2 | `0.999999 / 99 / 1.0000` |

- **`+1` cliff check (`<= 1.25x`):** `1025/1024 = 1.007x`, `8193/8192 = 1.012x`, `35841/35840 = 1.007x`.
- **Gate 2 fidelity & CUDA Graph determinism:** On `S=513_het` vs FP32 reference, `dQ/dK/dV cos = 0.99999702 / 0.99999720 / 0.99999750` (strictly `>=` baseline `0.99999636 / 0.99999654 / 0.99999744`). Changed-input CUDA Graph replay switching `8x4096_het -> 1x32768_het` inside the same graph achieved **`dq_diff_bits == 0`** (`dK/dV cos = 1.00000000`) with zero host sync; `512K` `Int64` closure passed in [`tests/kernels/test_qwen38_qsa_sm100_opt.py`](../../../tests/kernels/test_qwen38_qsa_sm100_opt.py).

---

## 4. Head-to-Head: QSA SM100 v2 vs `vidi_kernels` cuDNN DSA `1.30.0`

| Shape | QSA v2 Fwd (ms) | cuDNN DSA Fwd (ms) | QSA v2 Bwd (ms) | cuDNN DSA Bwd (ms) | QSA v2 F+B (ms) | cuDNN DSA F+B (ms) | F+B Speedup | Peak HBM (QSA v2 / cuDNN DSA) | HBM Savings |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `1x4096` | **`0.74`** | `2.42` | **`1.31`** | `7.05` | **`2.05`** | `9.47` | **`4.62x`** | **`76` / `541 MB`** | **`7.12x` less** |
| `1x8192` | **`3.28`** | `5.02` | **`3.46`** | `15.26` | **`6.75`** | `20.27` | **`3.00x`** | **`158` / `1,083 MB`** | **`6.85x` less** |
| `1x32768` (het) | **`16.45`** | `20.64` | **`38.20`** | `64.73` | **`54.65`** | `85.38` | **`1.56x`** | **`774` / `4,331 MB`** | **`5.60x` less** |
| `1x65536` (het) | **`34.53`** | `41.81` | `133.22` | `132.36` | **`167.75`** | `174.16` | **`1.04x`** | **`1,932` / `8,662 MB`** | **`4.48x` less** |

---

## 5. SM100 CuTe DSL `causal_conv1d` Qwen3.8 (`D=10240, W=4`)

B200 GPU 3 Cold-L2 (`265 MB` L2 flush) ABBA against production vLLM `causal_conv1d_fn` (fwd) and pinned FLA `causal_conv1d_bwd` (bwd):

| Shape (`T, D=10240, W=4`) | Fwd Floor | Fwd Base -> New (Speedup) | Fwd TB/s (`%Rf`) | `0-ULP` Diffs | Bwd Floor | Bwd Base -> New (Speedup) | Bwd TB/s (`%Rf`) | Extra HBM (Base -> New) | `dx / dw` cos |
| --- | ---: | --- | ---: | ---: | ---: | --- | ---: | --- | --- |
| `Q38_4x4096` (`16K, 10K`) | `0.084 ms` | `0.325 -> 0.141 ms` (**`2.31x`**) | `4.77` (`59.7%`) | `0` | `0.126 ms` | `1.451 -> 0.228 ms` (**`6.36x`**) | `4.41` (`55.1%`) | `690 -> 327 MiB` | `0.9999989 / 90` |
| `Q38_8x4096` (`32K, 10K`) | `0.168 ms` | `0.596 -> 0.273 ms` (**`2.18x`**) | `4.91` (`61.4%`) | `0` | `0.252 ms` | `2.779 -> 0.379 ms` (**`7.33x`**) | `5.31` (`66.4%`) | `1,380 -> 647 MiB` | `0.9999989 / 91` |
| `Q38_1x32768` (`32K, 10K`) | `0.168 ms` | `0.602 -> 0.267 ms` (**`2.25x`**) | `5.02` (`62.8%`) | `0` | `0.252 ms` | `2.771 -> 0.378 ms` (**`7.33x`**) | `5.33` (`66.6%`) | `1,380 -> 647 MiB` | `0.9999990 / 90` |
| `Q38_16x4096` (`65K, 10K`) | `0.336 ms` | `1.160 -> 0.512 ms` (**`2.27x`**) | `5.24` (`65.6%`) | `0` | `0.503 ms` | `5.395 -> 0.691 ms` (**`7.80x`**) | `5.82` (`72.8%`) | `2,920 -> 1,287 MiB` | `0.9999989 / 90` |
| `Q38_1x131072` (`131K, 10K`) | `0.671 ms` | `2.355 -> 0.996 ms` (**`2.36x`**) | `5.39` (`67.3%`) | `0` | `1.007 ms` | `10.619 -> 1.306 ms` (**`8.13x`**) | `6.17` (**`77.1%`**) | `5,680 -> 2,567 MiB` | `0.9999989 / 90` |
| `Q38_1x262144` (`262K, 10K`) | `1.342 ms` | `4.689 -> 1.972 ms` (**`2.38x`**) | `5.44` (**`68.1%`**) | `0` | `2.013 ms` | `21.155 -> 2.544 ms` (**`8.32x`**) | `6.33` (**`79.2%`**) | `11,200 -> 5,127 MiB` | `0.9999989 / 89` |
| `P1_35841_10k` (`+1`) | `0.184 ms` | `0.643 -> 0.284 ms` (**`2.27x`**) | `5.17` (`64.7%`) | `0` | `0.275 ms` | `3.033 -> 0.407 ms` (**`7.46x`**) | `5.42` (`67.7%`) | `1,510 -> 708 MiB` | `0.9999990 / 90` |

- **`+1` cliff check (`<= 1.25x`):** `35841/35840` FWD `0.997x` / BWD `1.000x`.
- **Realized 8×B200 SFT impact (combined with QSA Backward v2):** Cuts 12-layer QSA GPU time `649.41 -> 274.88 ms` (`-374.53 ms`, `0` QSA anomalies) and 36-layer GDN GPU time `671.80 -> 567.56 ms` (`-104.24 ms`) at `32K EP=8` (see [qwen38/sft.md](sft.md)).

---

## 6. Cross-Node 2-Level Hierarchical `0-ULP` EP All-to-All (`EP=16/32`, `32×B200`)

Measured on `4 × 8 × NVIDIA B200` (`400 Gb/s` RoCEv2 cross-node IB + NVLink 5 intra-node, `E=512, H=2560, I=640, K=10`, archived in `experiments/2026-11-25_qwen38_32gpu_sft_ep_fsdp_mfu/summary.md`) for [`src/invariant_kernel/kernels/common/moe/ep_hier_all2all.py`](../../../src/invariant_kernel/kernels/common/moe/ep_hier_all2all.py) against flat cross-node NCCL `dist.all_to_all_single`:

- **`0-ULP` Forward & Gate 2 Backward Parity (6/6 suites PASS):** All `EP in {16, 32} × ep_tree_leaves in {4, 8, 0}` suites matched `EP=1` reference bit-for-bit (`m=512` & `m=4096` `fwd_diff_bits_max == 0`, `dshared_diff_bits_max == 0`) with backward cosine similarity `cos_dx >= 0.9999951`, `cos_droute >= 0.9999999999999996`, `cos_dw13 >= 0.999999999449`, `cos_dw2 >= 0.999999999388`.
- **Raw IB rail deduplication (`m=32768`):** `flat_ep16_10x` `18.302 ms` (`1,600 MiB`, `91.67 GB/s`) -> `rail2_dedup_5x` `10.694 ms` (`800 MiB`, `78.44 GB/s`, **`1.71x`**); `flat_ep32_10x` `30.379 ms` (`1,600 MiB`, `55.23 GB/s`) -> `rail4_dedup_2p5x` `7.184 ms` (`400 MiB`, `58.38 GB/s`, **`4.23x`**). PyTorch NVSHMEM probe confirmed `is_nvshmem_available=True` (`intra_ep8`, `cross_rail4`, `cross_world32` rendezvous all `ok=True`), while `ep_hier_all2all.py` uses rail-aligned NCCL IB + intra-node `SymmetricMemory` NVLink 5 to preserve exact `0-ULP` without external NVSHMEM build coupling.

| `m_local` | Config (`ep_tree_leaves`) | Flat NCCL F+B (ms) | Hier 0-ULP F+B (ms) | F+B Speedup | Fwd Flat -> Hier (ms, speedup) | Bwd Flat -> Hier (ms, speedup) | Peak HBM Flat -> Hier (GiB) |
| ---: | --- | ---: | ---: | ---: | ---: | ---: | ---: |
| `4,096` | `EP=16 (L=4)` | `12.897` | **`6.935`** | **`1.860x`** | `6.641 -> 4.187` (`1.586x`) | `6.260 -> 2.827` (`2.214x`) | `6.451 -> 6.391` |
| `4,096` | `EP=32 (L=4)` | `19.287` | **`10.016`** | **`1.926x`** | `10.013 -> 5.370` (`1.865x`) | `9.386 -> 4.730` (`1.984x`) | `6.358 -> 6.358` |
| `16,384` | `EP=16 (L=4)` | `46.484` | **`21.980`** | **`2.115x`** | `22.556 -> 11.352` (`1.987x`) | `24.060 -> 10.611` (`2.267x`) | `10.138 -> 9.496` |
| `16,384` | `EP=32 (L=4)` | `68.892` | **`34.008`** | **`2.026x`** | `34.035 -> 16.406` (`2.075x`) | `35.239 -> 17.642` (`1.997x`) | `10.090 -> 9.804` |
| `16,384` | `EP=16 (L=0)` | `44.362` | **`27.657`** | **`1.604x`** | `21.591 -> 17.213` (`1.254x`) | `22.968 -> 10.677` (`2.151x`) | `9.513 -> 8.881` |
| `16,384` | `EP=32 (L=0)` | `69.174` | **`43.300`** | **`1.598x`** | `34.055 -> 25.781` (`1.321x`) | `35.601 -> 17.692` (`2.012x`) | `9.465 -> 9.249` |
| `32,768` | `EP=16 (L=4)` | `88.958` | **`41.194`** | **`2.159x`** | `42.434 -> 20.825` (`2.038x`) | `46.512 -> 20.661` (`2.251x`) | `15.115 -> 11.959` (**`-3.16`**) |
| `32,768` | `EP=32 (L=4)` | `134.914` | **`68.307`** | **`1.975x`** | `66.252 -> 31.145` (`2.127x`) | `69.188 -> 37.294` (`1.855x`) | `15.075 -> 12.009` (**`-3.07`**) |

- Same-run intra-node reference anchors (`L=4`): `m=4,096` (`EP1_local=4.029 ms / 10.222 GiB`, `EP8_SymmP2P=3.032 ms / 9.028 GiB`), `m=16,384` (`EP1_local=8.505 ms / 11.661 GiB`, `EP8_SymmP2P=9.460 ms / 19.181 GiB`), `m=32,768` (`EP1_local=14.544 ms / 13.580 GiB`, `EP8_SymmP2P=19.158 ms / 21.746 GiB`). Realized 32×B200 SFT impact: **`2.06x–2.54x`** faster & **`-24.84 to -45.65 GiB`** HBM (see [qwen38/sft.md](sft.md#52-cross-node-2-level-hierarchical-0-ulp-ep-sft-ab-pre-release-ep16--ep32)).
