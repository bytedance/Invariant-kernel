<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Gemma 4 26B-A4B-it — Stage 1: Kernel vs OSS & SM100 Roofline

Per-stage navigation: [Overview](../README.md) | **Kernel** | [Inference](inference.md) | [SFT](sft.md) | [RL](rl.md).
Full campaign methodology and standing protocol live in
[`docs/runbooks/kernel-benchmark-campaign.md`](../../runbooks/kernel-benchmark-campaign.md)
and [`docs/runbooks/sm100-roofline-stopping-criteria.md`](../../runbooks/sm100-roofline-stopping-criteria.md).

---

## 1. Latest `--tier fast` + `--canary-plus1` 11-Family Campaign (`release baseline 2348c5c`, `2026-12-07/08`)

Executed across all **`11/11`** enabled Gemma 4 families (archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json); `ratio = T_invariant / T_baseline` `< 1.0` faster; 1-round L0 `--tier fast` diagnostics, distinct from `--tier full` release certification below):
**`1,784/1,786`** runnable cells `diagnostic_complete` (`87` declared NA, `2` pre-existing `gemma4_rms_norm` `524288 F+B` `partial_validation` over `max_output_bytes = 16 GiB`, `0` missing, `0` timeouts — all 524K `gemma4_attention` SDPA cells completed cleanly):
**`1,758/1,784 (98.54%)`** `lat_ok` (`<= 1.015` / `+0.30 us`), **`1,734/1,784 (97.20%)`** NI (`<= 1.015`), **`1,684/1,784 (94.39%)`** strict `<= 1.00`, **`1,643/1,784 (92.10%)`** `mem_ok` (`1,475/1,784 = 82.68%` strict `<= 1.00`), **`187/198 (94.44%)`** tail `max_M`, **`1,620/1,784 (90.81%)`** dual-gate (`49` cells `> 1.03x`).
All **`3/3`** `+1` cliff canaries (`<= 1.25x`) **PASSED (`24/24` pairs)**: `gemma4_attention` `9/9` (`max 1.0994x`), `gemma4_moe` `6/6` (`max 1.0290x`), `gemma4_sliding_attention` `9/9` (`max 1.0735x`).

| Family (`2348c5c`, `--tier fast`) | Baseline(s) | Done (`Fail/NA`) | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.30 us`) | Peak Mem OK | Dual OK | `> 1.03x` | Ratio `min / med / gm / max` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gemma4_fused_add_norm` | Liger / QuACK | `60` (`0/6`) | `60/60` (`100.0%`) | **`60/60` (`100.0%`)** | `60/60` (`100.0%`) | `60/60` (`100.0%`) | `0` | `0.1899 / 0.2959 / 0.2969 / 0.4312` |
| `gemma4_gated_gelu` | Liger `0.8.5` | `48` (`0/0`) | `48/48` (`100.0%`) | **`48/48` (`100.0%`)** | **`48/48` (`100.0%`)** | `48/48` (`100.0%`) | `0` | `0.5801 / 0.6632 / 0.6625 / 0.8275` |
| `gemma4_moe` | SonicMoE (`7396f3e6`) + public | `128` (`0/0`) | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | `2` | `0.4186 / 0.9718 / 0.9180 / 1.0536` |
| `gemma4_moe_infer` | FlashInfer `0.7.0` `cutlass_moe` | `22` (`0/0`) | `21/22` (`95.5%`) | **`22/22` (`100.0%`)** | `22/22` (`100.0%`) | `22/22` (`100.0%`) | `0` | `0.5769 / 0.6690 / 0.7225 / 1.0062` |
| `gemma4_moe_route` | QuACK / `Gemma4Router` | `74` (`0/2`) | `74/74` (`100.0%`) | **`74/74` (`100.0%`)** | `74/74` (`100.0%`) | `74/74` (`100.0%`) | `0` | `0.1427 / 0.3822 / 0.4148 / 0.8955` |
| `gemma4_selected_head` | Liger `0.8.5` `fused_ce` | `48` (`0/0`) | `48/48` (`100.0%`) | **`48/48` (`100.0%`)** | `23/48` (`47.9%`) | `23/48` (`47.9%`) | `0` | `0.0175 / 0.8559 / 0.4848 / 1.0016` |
| `gemma4_rms_norm` | Liger (`381/383`) / QuACK (`380/383`) | `766` (`2 pv/0`) | `719/766` (`93.9%`) | **`761/766` (`99.3%`)** | `766/766` (`100.0%`) | `761/766` (`99.3%`) | `21` | `0.0824 / 0.8267 / 0.6271 / 1.1159` |
| `gemma4_linear` | cuBLAS (`torch 2.13.0`) | `329` (`0/36`) | `307/329` (`93.3%`) | **`325/329` (`98.8%`)** | `329/329` (`100.0%`) | `325/329` (`98.8%`) | `12` | `0.5350 / 0.9865 / 0.9710 / 1.0561` |
| `gemma4_rope` | Liger (`96/96`) / QuACK (`93/96`) | `192` (`0/10`) | `184/192` (`95.8%`) | **`189/192` (`98.4%`)** | `104/192` (`54.2%`) | `104/192` (`54.2%`) | `1` | `0.2000 / 0.4537 / 0.4497 / 1.0745` |
| `gemma4_attention` | FlashInfer (`11/11` pre, `12/15` dec) / SDPA (`33/33`) | `59` (`0/22`) | `56/59` (`94.9%`) | **`56/59` (`94.9%`)** | `53/59` (`89.8%`) | `50/59` (`84.7%`) | `4` | `0.1014 / 0.2339 / 0.3323 / 1.0812` |
| `gemma4_sliding_attention` | cuDNN (`11/11`) / `flex` (`22/22`) / FlashInfer | `58` (`0/11`) | `39/58` (`67.2%`) | `47/58` (`81.0%`) | `36/58` (`62.1%`) | `25/58` (`43.1%`) | `9` | `0.1434 / 0.7967 / 0.5240 / 1.1675` |
| **Total (`11/11` families)** | — | **`1,784` (`2/87`)** | **`1,684/1,784` (`94.39%`)** | **`1,758/1,784` (`98.54%`)** | **`1,643/1,784` (`92.10%`)** | **`1,620/1,784` (`90.81%`)** | **`49`** | — |

- **Key delta vs `194dd48` (`2026-11-25`):** `gemma4_linear` jumped `314/329 (95.4%, max 2.0163x)` -> **`325/329 (98.8%, max 1.0561x, 0 decode fails)`**; `gemma4_attention` closed all 11 prior SDPA timeouts (`48 -> 59/59`, `524K ftrain 0.1698x, b 0.1196x, fb 0.1268x`, `94.9% lat_ok`); `gemma4_gated_gelu` `mem_ok` jumped `54.2% -> 100.0%`; `gemma4_sliding_attention` improved `44/58 (75.9%) -> 47/58 (81.0%)` (with rollout prefill stopped at the `KV=32 / R=128` `0-ULP` floor); `gemma4_moe` held **`128/128 (100%)`** dual-gate.

---

## 2. Historical Release Certification: `tier = "full"` 11-Family Summary (`2026-11-18 @ 1a9cb4f`)

All 11 Gemma 4 families in [`tools/kernel_benchmark/campaigns/gemma4.toml`](../../../tools/kernel_benchmark/campaigns/gemma4.toml)
completed full release certification on `8x NVIDIA B200` (`Torch 2.13.0+cu130`, `CUDA 13.0`,
git `1a9cb4f+dirty`): **`1,470/1,470`** runnable cells `diagnostic_complete` with
`full_output_round0` validation (`0` failed, `0` missing, `11/11` `coverage` `complete=True`,
all `62` controls passing).

| Family | Baseline | Done (NA) | Strict `<= 1.00` | `<= 1.015` (`aa_band`) | Ratio min / med / max |
| --- | --- | ---: | ---: | ---: | --- |
| `gemma4_fused_add_norm` | Liger `0.8.5` | `42` (`6`) | `42/42` (`100.00%`) | **`42/42` (`100.00%`)** | `0.2165 / 0.2873 / 0.4304` |
| `gemma4_gated_gelu` | Liger `0.8.5` | `51` (`0`) | `51/51` (`100.00%`) | **`51/51` (`100.00%`)** | `0.5960 / 0.6844 / 0.8294` |
| `gemma4_rope` | Liger `0.8.5` | `102` (`10`) | `102/102` (`100.00%`) | **`102/102` (`100.00%`)** | `0.1635 / 0.2303 / 0.9791` |
| `gemma4_selected_head` | Liger `0.8.5` | `51` (`0`) | `51/51` (`100.00%`) | **`51/51` (`100.00%`)** | `0.0161 / 0.7588 / 0.9973` |
| `gemma4_moe` | SonicMoE `0.1.2.post1` | `156` (`16`) | `156/156` (`100.00%`) | **`156/156` (`100.00%`)** | `0.3688 / 0.9716 / 1.0120` |
| `gemma4_moe_infer` | FlashInfer `0.6.16.post3` | `36` (`4`) | `36/36` (`100.00%`) | **`36/36` (`100.00%`)** | `0.5180 / 0.8077 / 0.9974` |
| `gemma4_linear` | cuBLAS (`torch 2.13.0`) | `374` (`33`) | `345/374` (`92.25%`) | **`361/374` (`96.52%`)** | `0.6400 / 0.9831 / 1.1428` |
| `gemma4_moe_route` | PyTorch `Gemma4Router` | `82` (`2`) | `78/82` (`95.12%`) | **`78/82` (`95.12%`)** | `0.0759 / 0.3189 / 1.2029` |
| `gemma4_rms_norm` | Liger `0.8.5` | `408` (`0`) | `379/408` (`92.89%`) | **`385/408` (`94.36%`)** | `0.0973 / 0.7016 / 1.0833` |
| `gemma4_attention` | FlashInfer / PyTorch SDPA | `85` (`37`) | `69/85` (`81.18%`) | **`77/85` (`90.59%`)** | `0.1009 / 0.9511 / 1.0461` |
| `gemma4_sliding_attention` (all `83`) | FlashInfer / `flex_attention` | `83` (`17`) | `62/83` (`74.70%`) | `70/83` (`84.34%`) | `0.3199 / 0.9102 / 1.2644` |
| `gemma4_sliding_attention` (non-waived `73`) | `43` decode + `30` train | `73` | `62/73` (`84.93%`) | **`70/73` (`95.89%`)** | `0.3199..1.1759` (`30/30` train `<= 1.00`) |
| **Grand Total (Raw, 11 families)** | — | **`1,470` (`125`)** | **`1,371/1,470` (`93.27%`)** | **`1,409/1,470` (`95.85%`)** | — |
| **Grand Total (Ex-10 Stopped SWA Prefill)** | — | **`1,460` (`125`)** | **`1,371/1,460` (`93.90%`)** | **`1,409/1,460` (`96.51%`)** | — |

Optimization on the 10 `gemma4_sliding_attention` rollout prefill cells (`KV=32 / R=128`, `< 0.006%` of an RL step) was stopped at the `0-ULP` contract floor.

---

## 3. Historical `tier = "fast"` L0 Matrix (`1K..512K`, `2026-11-25 @ 194dd48`) & Intermediate Upgrades

Completed on `8x NVIDIA B200` (`Torch 2.13.0+cu130`, `CUDA 13.0`, revision `194dd48`, raw artifacts `/tmp/kbench_20261125_summary.json` & `/tmp/kbench_20261125_gemma4_fast.log`) across all **11** enabled families in [`tools/kernel_benchmark/campaigns/gemma4.toml`](../../../tools/kernel_benchmark/campaigns/gemma4.toml):

- **Fast L0 matrix (`1K..512K` + decode `1/8/128/256`):** **`1,264`** `diagnostic_complete` cells (`87` declared `NA`; **`11`** `gemma4_attention` `sdpa` `F+B` cells timed out at `7,200s` due to `524288-sdpa` $O(L^2)$ PyTorch SDPA baseline runtime; **`1`** `gemma4_rms_norm` `524288` `F+B` cell hit `partial_validation` exceeding `max_output_bytes`): **`1,225/1,264` (`96.9%`)** latency acceptable (`<= 1.015` / `+0.30 us`), **`1,193/1,264` (`94.4%`)** strict `<= 1.00`, **`1,106/1,264` (`87.5%`)** peak memory acceptable, **`1,067/1,264` (`84.4%`)** dual-gate acceptable (`37` cells `> 1.03x`).
- **`2026-11-26 @ c964c66` targeted re-sweep (`/tmp/kbench_20261126/gemma4/`):**
  - `gemma4_linear` (`328/329`): **`M=256` `n2816k2112` cut `2.016x (9.27 us) -> 1.235x (5.69 us)`** and `n4224k2816` **`1.594x (11.57 us) -> 1.121x (8.13 us)`** (`lat_ok`: `316/328 [96.3%]`, `mem_ok`: `328/328 [100%]`).
  - `gemma4_moe_route` (`74/74`): **`74/74 (100.0%)`** strict `<= 1.00` AND **`74/74 (100.0%)`** strict peak memory (`M=257` cliff cut `8.00 -> 3.82 us` = `2.09x`, `0.427x` cuBLAS in `c964c66`).
  - `gemma4_moe` (`128/128`): **`128/128 (100.0%)`** strict `<= 1.00` AND `128/128 (100.0%)` `mem_ok` (re-verified on `2026-11-27 @ 661807f` post-Wave-3 W13 unification in `/tmp/kbench_20261127/gemma4/results/moe/report.md`: **`128/128 (100.00%)`** strict `<= 1.00` & `mem_ok`, geomean `0.9167x`).
  - Gemma 4 FA4 (`e434b84`, dual-correction + `sm_stats_ping_pong` + `k2v4/k4v4`): `contig_262K` `1,502.6 -> 1,302.1 ms` (**`1.154x`**, `0.853x` vs FlashInfer `trtllm-gen`, `29/29` exact SHA256 `0-ULP`).
- **`2026-11-27 @ 0d3e6f4` QuACK SM100 + Liger Dual-Baseline Verification (`/tmp/kbench_20261127_quack/gemma4/`):**
  - `gemma4_fused_add_norm` (`60/60`, `6` NA): vs `liger_add_norm` **`30/30 (100.00%)`** `lat_ok` (`gm=0.2998x`); vs `quack_add_norm` **`30/30 (100.00%)`** strict `<= 1.00` & `mem_ok` (**`gm=0.2962x`**, med `0.3026x`, max `0.4351x`).
  - `gemma4_rope` (`192/192`, `10` NA): vs `liger_rope` **`96/96 (100.00%)`** `lat_ok` (`gm=0.2469x`); vs `quack_rope` **`96/96 (100.00%)`** `lat_ok` (**`gm=0.8193x`**, `89/96 = 92.7%` strict `<= 1.00`, `0` cells `> 1.03x`, max `1.0151x`).
  - `gemma4_rms_norm` (`766/768` on `2026-11-28 @ f2cd787`, `/tmp/kbench_rms_opt/gemma4/`, `2` pre-existing `524288` `F+B` `partial_validation` over `max_output_bytes`): vs `quack_rms` `lat_ok` jumped **`302/383 (78.85%) -> 379/383 (98.96%)`** (+20.11 pp, **B/F+B `lat_fail`: `68 -> 0` [100% pass]**, `strict <= 1.00`: `65.6% -> 89.3%`, `gm=0.9586x -> 0.8593x`, med `0.9060x`, max `1.5442x -> 1.1989x`, `mem_ok`: `383/383 [100%]`; `v_norm_global_weightless` `22/22 [100%]` PASS); vs `liger_rms` **`380/383 (99.22%)`** `lat_ok` (`gm=0.5046x -> 0.4540x`, `mem_ok` `93.73% -> 98.69%`). `--canary-plus1`: `6/6` PASS (`max=1.0188x`).
- **`--canary-plus1` (`<= 1.25x` cliff check, `09e6500`):** **`11/11` families PASS (`0` FAILs)**.

| Family | Primary Baseline(s) | Done (`NA`) | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.3us`) | Peak Mem OK | `> 1.03x` | Ratio min / med / max |
| --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| `gemma4_fused_add_norm` | Liger `0.8.5` | `30` (`6`) | `30/30` (`100.0%`) | **`30/30` (`100.0%`)** | `30/30` (`100.0%`) | `0` | `0.2414 / 0.2891 / 0.4261` |
| `gemma4_gated_gelu` | Liger `0.8.5` | `48` (`0`) | `48/48` (`100.0%`) | **`48/48` (`100.0%`)** | `26/48` (`54.2%`) | `0` | `0.5795 / 0.6627 / 0.8297` |
| `gemma4_moe_route` | QuACK `0.6.4` / `Gemma4Router` | `74` (`2`) | `74/74` (`100.0%`) | **`74/74` (`100.0%`)** | `74/74` (`100.0%`) | `0` | `0.1431 / 0.3904 / 0.8761` |
| `gemma4_selected_head` | Liger `0.8.5` `fused_ce` | `48` (`0`) | `48/48` (`100.0%`) | **`48/48` (`100.0%`)** | `24/48` (`50.0%`) | `0` | `0.0176 / 0.9297 / 1.0060` |
| `gemma4_moe` | SonicMoE `0.1.2.post1` | `128` (`0`) | `128/128` (`100.0%`) | **`128/128` (`100.0%`)** | `128/128` (`100.0%`) | `1` | `0.3951 / 0.9605 / 1.0470` |
| `gemma4_moe_infer` | FlashInfer `0.7.0` `cutlass_moe` | `22` (`0`) | `21/22` (`95.5%`) | **`22/22` (`100.0%`)** | `22/22` (`100.0%`) | `0` | `0.5857 / 0.6651 / 1.0058` |
| `gemma4_rope` | Liger `0.8.5` | `96` (`10`) | `95/96` (`99.0%`) | **`96/96` (`100.0%`)** | `30/96` (`31.2%`) | `0` | `0.2012 / 0.2233 / 1.0582` |
| `gemma4_rms_norm` | Liger `0.8.5` | `383` (`0`)* | `373/383` (`97.4%`) | **`379/383` (`99.0%`)** | `359/383` (`93.7%`) | `2` | `0.1051 / 0.5751 / 1.0527` |
| `gemma4_linear` | cuBLAS (`torch 2.13.0`) | `329` (`36`) | `296/329` (`90.0%`) | `314/329` (`95.4%`) | `329/329` (`100.0%`) | `17` | `0.5578 / 0.9866 / 2.0163` |
| `gemma4_attention` | FlashInfer `0.7.0` / PyTorch SDPA | `48` (`22`)* | `42/48` (`87.5%`) | `42/48` (`87.5%`) | `48/48` (`100.0%`) | `5` | `0.1018 / 0.8178 / 1.0745` |
| `gemma4_sliding_attention` | FlashInfer `0.7.0` / cuDNN / `flex` | `58` (`11`) | `38/58` (`65.5%`) | `44/58` (`75.9%`) | `36/58` (`62.1%`) | `12` | `0.1295 / 0.8010 / 1.2020` |
| **Total (11 families)** | — | **`1,264` (`87`)*** | **`1,193/1,264` (`94.4%`)** | **`1,225/1,264` (`96.9%`)** | **`1,106/1,264` (`87.5%`)** | **`37`** | — |

*\*`gemma4_attention` has `11` `sdpa` `F+B` cells (`1K..512K`) that timed out at the `7,200s` per-family budget because `524288-sdpa` executes an $O(L^2)$ PyTorch SDPA baseline (`22/22` completed `sdpa` `F_training`/`B` cells are `100%` `lat_ok` & `mem_ok`). `gemma4_rms_norm` has `1` cell (`q_norm_global` `F+B` `524288`) marked `partial_validation` (`max_output_bytes`).*

### Top `> 1.03x` Roofline Bottlenecks (`2026-11-25 @ 194dd48`) & Recent SM100 Upgrades

- **`gemma4_linear` (`M=256` high-concurrency decode, `17` cells `> 1.03x`) — Priority #2 shared decode GEMM target:** Concentrated strictly at `M=256` decode vs cuBLAS: `n2816k2112` (**`2.016x`**, `9.27 vs 4.60 us`), `n2048k2816` (`1.708x`, `9.02 vs 5.28 us`), `n2816k4096` (`1.665x`, `14.10 vs 8.47 us`), `n2112k2816` (`1.642x`, `9.18 vs 5.59 us`), and `n4224k2816` (`1.594x`, `11.57 vs 7.26 us`).
- **`gemma4_sliding_attention` (`12` cells `> 1.03x`) & `gemma4_attention` (`5` cells `> 1.03x`):** SWA rollout prefill (`1.202x` at `1024`, `1.123x` at `524288`, `1.098x` at `393216`, `1.068x` at `16384`; `1.073x` at `B=256, KV=512` decode) remains within the stopped rollout-prefill envelope; full attention `> 1.03x` is bounded to `1.031x–1.075x` (`B=1, KV=512`: `9.65 vs 8.98 us`; `524288` prefill: `1.055x`).
- **Recent SM100 upgrades preserved on `194dd48`:** SWA 1-CTA coalesced `32 KiB` TMA paged prefill (`f9bd6dc`, `40.59%` B200 BF16 TC active at `64K`, `1024->1025` cliff `1.426x -> 1.036x`), shared SM100 CuTe wide RMSNorm backward (`H=2816`, `84c7ed7`, `75.5–79.5%` HBM3e, `0.277–0.291x` vs Liger), `512K` `Int64` closure (`bc9b807`), and shared FA4 producer (`674693c`, `23/23` CUBIN parity).
