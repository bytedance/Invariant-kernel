<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Release Baseline (`2348c5c` / `v0.1.0a0`) — Complete 5-Model × 4-Stage Benchmark Synthesis

- **Release Baseline:** `2348c5ce29e43cf2ee25a239ed4a4df3ddb0aec9` (`v0.1.0a0`, branch `main`; Gemma 4 zero-arithmetic RL compatibility fixes landed at `4b47d5e`)
- **Campaign Window:** `2026-12-06` through `2026-12-08` (Waves 1 + 2 complete; `32/32` GPUs across all 4 × `8×B200` nodes verified `0 MiB / 0%` idle at closeout)
- **Hardware & Runtime:** `NVIDIA B200` (SM100, `148 SMs`, `178.35 GiB` usable HBM3e/GPU, `2,250 TFLOPS` primary / `1,800 TFLOPS` reference BF16 TC), canonical Python `3.12` `rl_v32` (`vLLM 0.32.0`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `VeRL 0.9.1`, `VeOmni 0.1.12`), plus isolated baseline venvs `sonicmoe` (`sonic-moe @ 7396f3e6`) and `flashqla` (`FlashQLA @ a14dbf34`, `tilelang==0.1.15`, `fla-source @ ebf3a0cf`).
- **Conventions & Boundaries:**
  - **Latency / memory ratio:** `ratio = T_invariant / T_baseline` (`< 1.0` means invariant is faster / uses less memory).
  - **Tier discipline:** Stage 1 kernel numbers below are **`--tier fast` (`1`-round L0) + `--canary-plus1`** diagnostics, NOT `--tier full` release certification.
  - **Claim boundary rule:** Kernel, Inference, SFT, and RL evidence are reported strictly at their own boundary; no lower-stage result upgrades a higher-stage claim.
  - **Structured metrics & sanitized Gate-1 receipts:** [`summary.json`](summary.json) (extracted verbatim from the off-repo `bench_2348c5c` raw capture; raw logs and `.f32le.bin` dumps remain off-repo per [`experiments/README.md`](../README.md)).

---

## Executive Summary & Grand Totals

| Stage | Raw Artifact Scope (`2348c5c`) | Headline Gate & Performance Result | Notable Findings / Open Targets |
| --- | --- | --- | --- |
| **Stage 1 — Kernel (`--tier fast` + `--canary-plus1`)** | **`39 / 39` enabled families** (`5,977` req = `5,558` done + `50` fail + `369` NA, `0` missing) + **`12 / 12` `+1` canaries** (`87/87` pairs) | **`5,186 / 5,558 (93.31%)`** `lat_ok` (`<= 1.015` / `+0.30 us`), **`5,136 / 5,558 (92.41%)`** NI `<= 1.015`, **`4,868 / 5,558 (87.59%)`** strict `<= 1.00`, **`5,337 / 5,558 (96.02%)`** `mem_ok` (`4,859 / 5,558 = 87.42%` strict `<= 1.00`), **`620 / 635 (97.64%)`** tail `max_M`, **`4,975 / 5,558 (89.51%)`** dual-gate; **`12/12` `+1` canaries PASS** (`87/87` pairs `<= 1.25x`, max `1.1097x`). | All `48` hard fails are `glm5_selected_head` vs `quack_fused_ce` — **100% localized to upstream `quack 0.6.5` OOB-warp `-inf - (-inf) = NaN` bug on `V=154880`** (candidate passes `48/48` vs `liger_fused_ce`, `mae <= 1.6e-7`, `cos = 1.0`). Other `2` fails are pre-existing `gemma4_rms_norm` `524288 F+B` `partial_validation` (`max_output_bytes`). New kernel targets: `glm5/rms_norm` `H=6144`, `qwen4_35b/{gated_residual,linear}`, `*_gdn` vs `flash_qla_gdn`. |
| **Stage 2 — Standalone vLLM (`vllm_*.json`)** | **`22` JSON files** across all 5 models (`37` invariant/FP8 case-arm evals) | **`37 / 37` `0-ULP` PASS (`0 / 1,210,368` FP32 logprob bit diffs, `0` token-ID diffs)**. `invariant_fp8` beats stock across `bs96..16K` on Qwen3.5 (`-15.54%..-22.81%` wall, incl. **`32K` flipped to `-15.54%` / `+18.40%` tok/s**), Qwen3.8 (`-14.38%` bs96, `-15.92%` 4K, **`-9.58%` 16K**, `+3.95%` 32K), Qwen4-35B (`-27.71%` bs96, `-22.20%` 4K). First standalone full-744B `GLM-5.3` `TP=8+EP=8` vLLM receipt (`0/1,024`). | Qwen3.8 `long32k` `32K` steady BF16 `+13.42%` / FP8 `+3.95%` (`16K` FP8 beats stock `-9.58%` steady, `+6.75%` ragged). Gemma 4 `long32k` steady within `+0.34%..+2.47%` (`4K..32K`) and beats stock ragged (`-0.21%..-4.38%`). |
| **Stage 3 — Standalone VeOmni SFT (`sft_*.json`)** | **`28` JSON files** (`53` `ok`, `10` `oom` points across all 5 models; `8×` & `32×B200`) | **GLM-5.3 744B `32×B200` FP8 `32K@65K`:** **`45.55s`** (`1,438.65 tok/s/GPU`, **`17.90% / 22.38%` 6N**, `-10.1%` vs prior `50.69s`). **Qwen3.5 FP8** beats BF16 at all 5 lengths (`256K@256K` **`29.45% / 36.82%` 6N**). **Qwen3.8 `EP=8` `4K@32K`** cuts `-6.5%` to **`13.42%` 6N** (clears `>=13%` gate at `32K` too) + new `32K@65K` offload. **Gemma 4** new `native` `4K@32K` proves **`4.17x`** speedup & `-108.55 GiB`. | All planned 1-node SFT + 32-GPU GLM-5.3 SFT sweeps complete (`native_veomni` OOMs as expected on Gemma 4 `>=64K`, Qwen3.8 `16K/32K`, Qwen4-35B `4K/32K`). |
| **Stage 4 — End-to-End RL (`rl_*` & logs)** | **`14` completed RL runs** (+ `1` superseded `19/50` partial) across **all `5/5` models** + **`10` Step-0 Gate 1 SHA-256 receipts** | **`203 / 203` completed invariant RL steps (`222 / 222` incl. partial) EXACT `0-ULP`** (`dmax=0.0, kl=0.0, ppl_ratio=1.0`); **`10 / 10` Step-0 Gate 1 SHA-256 PASS (`21,284,251 / 21,284,251` tokens; `9/9` completed = `19,087,980`)**. **Gemma 4** (`4b47d5e`) **`10/10` `0-ULP`**, **`66.33s/step`**, `90.61/107.39 GiB`, reward `0.5480 -> 0.7969` (pk `0.8768@s9`). **Qwen3.5** full 3-arm 50-step Geo3K: `inv` `79.58s` `last10=0.9037`, `inv_fp8` `74.00s` `last10=0.9046` vs `native` `89.01s` (`kl -> 24.02` collapse, `last10=0.7095`). **Qwen3.8** 30-step FP8 **`61.18s/step`** (`-45.1%` vs prior BF16). **Qwen4-35B** `10/10` BF16 & `10/10` FP8 exact `0-ULP` (closes `(1604,440)` gap). **GLM-5.3 744B** first 32K-response `32×B200` FP8 RL (`3/3` `0-ULP`, **`13.91%`** steady Actor MFU). | All `5/5` models verified end-to-end `0-ULP` in RL. Gemma 4 RL ran on `2348c5c` + zero-arithmetic compat fixes landed in `4b47d5e` (sole supported arm `invariant_hf`; VeOmni 0.1.12 lacks `gemma4`, no `native_hf` arm). `rl_qwen4_35b` omitted `BATCH_INVARIANT_RL_GATE1_ARTIFACT` (verified per-step via VeRL metrics `20/20` `0-ULP`). |
| **Test Gates (CPU + 8-File SM100 GPU)** | CPU `--contract` + 8-file SM100 GPU parity/operator suite (`summary.json`) | CPU `--contract`: **`2,869 passed, 623 skipped, 523 deselected`** (`0` failed, PASS). Targeted 8-file SM100 GPU parity/operator suite: **`99 passed, 5 failed`** (`5/8` files 100% green). | All `5` GPU pytest failures are stale test harnesses (`4` pre-Causal-WY GDN decode/pool helpers + `1` `SimpleNamespace` missing `pad_to_length`); **zero** production `0-ULP` regressions. |

---

## 1. Stage 1 — Kernel Benchmarks (`kbench_*`, `--tier fast` + `--canary-plus1`)

### 1.1 Per-Model Subtotals & Grand Total (`39 / 39` Enabled Families Complete)

All metrics are parsed directly from the 39 `kbench_<model>/results/<family>/report.md` artifacts and archived in [`summary.json`](summary.json) (`ratio = T_invariant / T_baseline`, `< 1.0` faster; `assert len(parsed_rows) == done` verified on all 39 reports).

| Model | Enabled Families | Req | Done | Fail (`pv`) | NA | NI `<= 1.015` | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.30 us`) | Mem OK | Strict Mem `<= 1.00` | Tail `max_M` | Dual OK | `> 1.03x` |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Gemma 4** | `11 / 11` | `1,873` | `1,784` | `2` (`2`) | `87` | `1,734/1,784` (`97.20%`) | `1,684/1,784` (`94.39%`) | **`1,758/1,784` (`98.54%`)** | `1,643/1,784` (`92.10%`) | `1,475/1,784` (`82.68%`) | `187/198` (`94.44%`) | `1,620/1,784` (`90.81%`) | `49` |
| **Qwen3.5** | `9 / 9` | `1,317` | `1,230` | `0` (`0`) | `87` | `1,150/1,230` (`93.50%`) | `1,086/1,230` (`88.29%`) | **`1,156/1,230` (`93.98%`)** | **`1,228/1,230` (`99.84%`)** | `1,158/1,230` (`94.15%`) | **`140/140` (`100.00%`)** | **`1,156/1,230` (`93.98%`)** | `68` |
| **Qwen3.8** | `11 / 11` | `1,457` | `1,345` | `0` (`0`) | `112` | `1,242/1,345` (`92.34%`) | `1,155/1,345` (`85.87%`) | **`1,255/1,345` (`93.31%`)** | `1,304/1,345` (`96.95%`) | `1,182/1,345` (`87.88%`) | `156/158` (`98.73%`) | `1,216/1,345` (`90.41%`) | `100` |
| **Qwen4-35B** | `6 / 6` | `946` | `863` | `0` (`0`) | `83` | `736/863` (`85.28%`) | `685/863` (`79.37%`) | `740/863` (`85.75%`) | `833/863` (`96.52%`) | `796/863` (`92.24%`) | `102/104` (`98.08%`) | `712/863` (`82.50%`) | `122` |
| **GLM-5.3** | `2 / 2`* | `384` | `336` | `48` (`0`) | `0` | `274/336` (`81.55%`) | `258/336` (`76.79%`) | `277/336` (`82.44%`) | `329/336` (`97.92%`) | `248/336` (`73.81%`) | **`35/35` (`100.00%`)** | `271/336` (`80.65%`) | `67` |
| **GRAND TOTAL** | **`39 / 39`** | **`5,977`** | **`5,558`** | **`50` (`2`)** | **`369`** | **`5,136/5,558` (`92.41%`)** | **`4,868/5,558` (`87.59%`)** | **`5,186/5,558` (`93.31%`)** | **`5,337/5,558` (`96.02%`)** | **`4,859/5,558` (`87.42%`)** | **`620/635` (`97.64%`)** | **`4,975/5,558` (`89.51%`)** | **`406`** |

*\*Six custom MLA/DSA families in `tools/kernel_benchmark/campaigns/glm5.toml` (`glm5_indexer`, `glm5_sparse_mla`, `glm5_rope`, `glm5_moe_route`, `glm5_linear`, `glm5_moe`) are explicitly `enabled = false` and outside enabled campaign scope.*

### 1.2 Complete 39-Family Verbatim Breakdown (All Models, Waves 1 + 2)

`[W2]` marks the 8 families completed in Wave 2 (`gemma4_attention`, `4× *_moe` in isolated `sonicmoe` venv, `3× *_gdn` in isolated `flashqla` venv — `843/843` runnable cells + `50` NA = `893/893` required, `0` failed, `100%` Round-0 fidelity PASS).

| Model / Family | Req | Done | Fail (`pv`) | NA | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.30 us`) | Mem OK | Tail `max_M` | Dual OK | `> 1.03x` | Ratio `min / med / gm / max` | Per-Baseline Verbatim (`done; lat_ok; mem_ok; dual_ok; min/med/gm/max`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `gemma4/attention` `[W2]` | 81 | 59 | 0 | 22 | `56/59` (`94.9%`) | **`56/59` (`94.9%`)** | `53/59` (`89.8%`) | `5/5` | `50/59` (`84.7%`) | 4 | `0.1014 / 0.2339 / 0.3323 / 1.0812` | `flashinfer_gemma4_prefill`: `11/11; lat 11/11 (100%); mem 5/11` (`0.7128/0.8977/0.8937/1.0336`); `flashinfer_gemma4_decode`: `15/15; lat 12/15 (80%); mem 15/15` (`0.8121/0.9784/0.9600/1.0812`); `sdpa_gemma4_attn`: `33/33; 100%` (`0.1014/0.1238/0.1475/0.3790`, incl. `524K ftrain 0.1698x, b 0.1196x, fb 0.1268x`) |
| `gemma4/fused_add_norm` | 66 | 60 | 0 | 6 | `60/60` (`100.0%`) | **`60/60` (`100.0%`)** | `60/60` (`100.0%`) | `8/8` | **`60/60` (`100.0%`)** | 0 | `0.1899 / 0.2959 / 0.2969 / 0.4312` | `liger_add_norm`: `30/30; 100%` (`0.2353/0.2888/0.2983/0.4218`); `quack_add_norm`: `30/30; 100%` (`0.1899/0.3022/0.2956/0.4312`) |
| `gemma4/gated_gelu` | 48 | 48 | 0 | 0 | `48/48` (`100.0%`) | **`48/48` (`100.0%`)** | `48/48` (`100.0%`) | `5/5` | **`48/48` (`100.0%`)** | 0 | `0.5801 / 0.6632 / 0.6625 / 0.8275` | `liger_geglu` (`mem strict <=1.00`: `26/48`, `saved 48/48`, `transient 48/48`) |
| `gemma4/linear` | 365 | 329 | 0 | 36 | `307/329` (`93.3%`) | **`325/329` (`98.8%`)** | `329/329` (`100.0%`) | `38/38` | **`325/329` (`98.8%`)** | 12 | `0.5350 / 0.9865 / 0.9710 / 1.0561` | `cublas_linear` (`0` decode fails; max `1.0561x`) |
| `gemma4/moe` `[W2]` | 128 | 128 | 0 | 0 | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | `20/20` | **`128/128` (`100.0%`)** | 2 | `0.4186 / 0.9718 / 0.9180 / 1.0536` | `sonic_moe`: `64/64; 100%` (`0.4384/0.9736/0.9223/1.0536`; `98K F+B` unresolved CI `lo <= 0.957`); `sonic_moe_public`: `64/64; 100%` (`0.4186/0.9703/0.9137/1.0131`) |
| `gemma4/moe_infer` | 22 | 22 | 0 | 0 | `21/22` (`95.5%`) | **`22/22` (`100.0%`)** | `22/22` (`100.0%`) | `4/4` | **`22/22` (`100.0%`)** | 0 | `0.5769 / 0.6690 / 0.7225 / 1.0062` | `flashinfer_cutlass_moe` |
| `gemma4/moe_route` | 76 | 74 | 0 | 2 | `74/74` (`100.0%`) | **`74/74` (`100.0%`)** | `74/74` (`100.0%`) | `8/8` | **`74/74` (`100.0%`)** | 0 | `0.1427 / 0.3822 / 0.4148 / 0.8955` | `quack_topk`: `48/48; 100%` (`0.1427/0.2705/0.3057/0.6442`); `torch_gemma4_route`: `26/26; 100%` (`0.3296/0.8371/0.7288/0.8955`) |
| `gemma4/rms_norm` | 768 | 766 | `2` (`2`) | 0 | `719/766` (`93.9%`) | **`761/766` (`99.3%`)** | `766/766` (`100.0%`) | `80/80` | **`761/766` (`99.3%`)** | 21 | `0.0824 / 0.8267 / 0.6271 / 1.1159` | `liger_rms`: `383/384; lat 381/383 (99.48%); mem 100%` (`0.0824/0.5701/0.4565/1.0728`); `quack_rms`: `383/384; lat 380/383 (99.22%); mem 100%` (`0.4153/0.9104/0.8617/1.1159`) |
| `gemma4/rope` | 202 | 192 | 0 | 10 | `184/192` (`95.8%`) | **`189/192` (`98.4%`)** | `104/192` (`54.2%`) | `12/20` | `104/192` (`54.2%`) | 1 | `0.2000 / 0.4537 / 0.4497 / 1.0745` | `liger_rope`: `96/96; lat 96/96 (100%); mem 52/96` (`0.2000/0.2238/0.2474/1.0745`); `quack_rope`: `96/96; lat 93/96 (96.88%); mem 52/96` (`0.4024/0.8187/0.8178/1.0197`) |
| `gemma4/selected_head` | 48 | 48 | 0 | 0 | `48/48` (`100.0%`) | **`48/48` (`100.0%`)** | `23/48` (`47.9%`) | `4/5` | `23/48` (`47.9%`) | 0 | `0.0175 / 0.8559 / 0.4848 / 1.0016` | `liger_fused_ce` (`saved 48/48`, `transient 26/48`) |
| `gemma4/sliding_attention` | 69 | 58 | 0 | 11 | `39/58` (`67.2%`) | `47/58` (`81.0%`) | `36/58` (`62.1%`) | `3/5` | `25/58` (`43.1%`) | 9 | `0.1434 / 0.7967 / 0.5240 / 1.1675` | `cudnn_swa`: `11/11; 100%`; `flashinfer_swa_decode`: `14/14; lat 12/14; mem 100%`; `flashinfer_swa_prefill`: `11/11; lat 2/11; mem 100%` (fixed-R floor); `flex_swa`: `22/22; lat 100%; mem 0/22` |
| `qwen35/attention` | 95 | 81 | 0 | 14 | `64/81` (`79.0%`) | **`70/81` (`86.4%`)** | `81/81` (`100.0%`) | `5/5` | **`70/81` (`86.4%`)** | 13 | `0.0457 / 0.9514 / 0.6839 / 1.0825` | `fa4_decode_gated`: `24/24; 100%` (`0.0457/0.3539/0.3470/0.9988`); `fa4_gated_attention`: `33/33; lat 24/33 (72.73%); mem 100%` (`0.7873/1.0163/1.0000/1.0825`); `flashinfer_decode_gated`: `24/24; lat 22/24 (91.67%); mem 100%` |
| `qwen35/fused_add_norm` | 66 | 60 | 0 | 6 | `60/60` (`100.0%`) | **`60/60` (`100.0%`)** | `60/60` (`100.0%`) | `8/8` | **`60/60` (`100.0%`)** | 0 | `0.4612 / 0.7197 / 0.7828 / 1.0010` | `liger_add_norm`: `30/30; 100%` (`0.5346/0.8453/0.8089/1.0010`); `quack_add_norm`: `30/30; 100%` (`0.4612/0.7166/0.7574/0.9968`) |
| `qwen35/gdn` `[W2]` | 102 | 96 | 0 | 6 | `66/96` (`68.8%`) | `67/96` (`69.8%`) | `94/96` (`97.9%`) | `10/10` | `67/96` (`69.8%`) | 24 | `0.1940 / 0.8085 / 0.6926 / 2.8304` | `fla_gdn`: **`48/48; lat 47/48 (97.92%); mem 100%`** (`0.1940/0.4853/0.4523/2.8304`); `vllm_gdn`: `4/4; lat 3/4 (75%); mem 100%` (`0.6056/0.9362/1.0088/1.9514`); `flash_qla_gdn`: `44/44; lat 17/44 (38.64%); mem 42/44` (`0.7839/1.0280/1.0655/1.3559`) |
| `qwen35/gdn_gated_norm` | 53 | 48 | 0 | 5 | `38/48` (`79.2%`) | `45/48` (`93.8%`) | `48/48` (`100.0%`) | `5/5` | `45/48` (`93.8%`) | 2 | `0.3443 / 0.9352 / 0.7229 / 1.0392` | `fla_gated_norm` |
| `qwen35/linear` | 305 | 263 | 0 | 42 | `226/263` (`85.9%`) | `247/263` (`93.9%`) | `263/263` (`100.0%`) | `32/32` | `247/263` (`93.9%`) | 14 | `0.5525 / 0.9922 / 0.9665 / 1.1410` | `cublas_linear` |
| `qwen35/moe` `[W2]` | 128 | 128 | 0 | 0 | `124/128` (`96.9%`) | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | `20/20` | **`128/128` (`100.0%`)** | 0 | `0.2103 / 0.9671 / 0.8679 / 1.0144` | `sonic_moe`: `64/64; 100%` (`0.2222/0.9714/0.8714/1.0144`); `sonic_moe_public`: `64/64; 100%` (`0.2103/0.9644/0.8643/1.0014`) |
| `qwen35/moe_infer` | 22 | 22 | 0 | 0 | `16/22` (`72.7%`) | `19/22` (`86.4%`) | `22/22` (`100.0%`) | `4/4` | `19/22` (`86.4%`) | 2 | `0.7183 / 0.9737 / 0.9004 / 1.0887` | `trtllm_moe` |
| `qwen35/moe_route` | 56 | 52 | 0 | 4 | `52/52` (`100.0%`) | **`52/52` (`100.0%`)** | `52/52` (`100.0%`) | `6/6` | **`52/52` (`100.0%`)** | 0 | `0.2443 / 0.3895 / 0.4011 / 0.7993` | `quack_topk` |
| `qwen35/rms_norm` | 490 | 480 | 0 | 10 | `440/480` (`91.7%`) | **`468/480` (`97.5%`)** | `480/480` (`100.0%`) | `50/50` | **`468/480` (`97.5%`)** | 13 | `0.1422 / 0.7762 / 0.5294 / 1.1454` | `liger_rms`: `240/240; lat 236/240 (98.33%); mem 100%` (`0.1422/0.3634/0.4425/1.0342`); `quack_rms`: `240/240; lat 232/240 (96.67%); mem 100%` (`0.2047/0.8349/0.6333/1.1454`) |
| `qwen38/gated_residual` | 216 | 204 | 0 | 12 | `172/204` (`84.3%`) | **`192/204` (`94.1%`)** | `204/204` (`100.0%`) | `23/23` | **`192/204` (`94.1%`)** | 13 | `0.0835 / 0.9147 / 0.6867 / 1.1283` | `pytorch_gr`: `156/156; lat 144/156 (92.31%); mem 100%`; `quack_hc_norm`: `48/48; 100%` (`0.6777/0.8481/0.8555/0.9683`) |
| `qwen38/gdn` `[W2]` | 112 | 96 | 0 | 16 | `63/96` (`65.6%`) | `66/96` (`68.8%`) | `94/96` (`97.9%`) | `10/10` | `66/96` (`68.8%`) | 30 | `0.1961 / 0.8313 / 0.7245 / 2.7482` | `fla_gdn`: **`48/48; lat 45/48 (93.75%); mem 100%`** (`0.1961/0.4825/0.4513/2.7482`); `vllm_gdn`: `4/4; lat 3/4 (75%); mem 100%` (`0.6366/0.9431/1.0483/2.1484`); `flash_qla_gdn`: `44/44; lat 18/44 (40.91%); mem 42/44` (`0.8155/1.0569/1.1741/2.2476`) |
| `qwen38/linear` | 433 | 371 | 0 | 62 | `320/371` (`86.3%`) | **`351/371` (`94.6%`)** | `371/371` (`100.0%`) | `46/46` | **`351/371` (`94.6%`)** | 27 | `0.5802 / 0.9865 / 0.9695 / 1.1590` | `cublas_linear` |
| `qwen38/moe` `[W2]` | 112 | 112 | 0 | 0 | `101/112` (`90.2%`) | `107/112` (`95.5%`) | **`112/112` (`100.0%`)** | `20/20` | `107/112` (`95.5%`) | 2 | `0.2240 / 0.9457 / 0.8570 / 1.0762` | `sonic_moe`: `56/56; lat 53/56 (94.64%); mem 100%` (`0.2240/0.9476/0.8583/1.0762`); `sonic_moe_public`: `56/56; lat 54/56 (96.43%); mem 100%` (`0.2288/0.9440/0.8556/1.0680`; all 5 slower at `L=8192 uniform`) |
| `qwen38/moe_infer` | 20 | 20 | 0 | 0 | `8/20` (`40.0%`) | `10/20` (`50.0%`) | `20/20` (`100.0%`) | `4/4` | `10/20` (`50.0%`) | 8 | `0.7476 / 1.0170 / 0.9670 / 1.0813` | `trtllm_moe` |
| `qwen38/moe_route` | 28 | 26 | 0 | 2 | `26/26` (`100.0%`) | **`26/26` (`100.0%`)** | `26/26` (`100.0%`) | `3/3` | **`26/26` (`100.0%`)** | 0 | `0.1612 / 0.1880 / 0.2084 / 0.3560` | `vllm_route` |
| `qwen38/o_projection` | 38 | 37 | 0 | 1 | `24/37` (`64.9%`) | **`34/37` (`91.9%`)** | `37/37` (`100.0%`) | `4/4` | **`34/37` (`91.9%`)** | 4 | `0.9398 / 0.9990 / 0.9957 / 1.0899` | `cublas_linear` (`attn_o_4leaf`, `N=2560, K=6144`) |
| `qwen38/qsa` | 86 | 69 | 0 | 17 | **`69/69` (`100.0%`)** | **`69/69` (`100.0%`)** | `45/69` (`65.2%`) | `4/5` | `45/69` (`65.2%`) | 0 | `0.0961 / 0.8030 / 0.4646 / 0.9887` | `flashinfer_qsa_decode`: `25/25; 100%` (`0.8594/0.9158/0.9160/0.9887`); `flex_qsa`: `44/44; lat 100%; mem 20/44` (`strict mem <= 1.00`: `69/69 = 100%`) |
| `qwen38/rms_norm` | 288 | 288 | 0 | 0 | `258/288` (`89.6%`) | **`282/288` (`97.9%`)** | `288/288` (`100.0%`) | `30/30` | **`282/288` (`97.9%`)** | 8 | `0.1215 / 0.8455 / 0.6664 / 1.1974` | `liger_rms`: `144/144; 100%` (`0.1215/0.6648/0.5140/1.0074`); `quack_rms`: `144/144; lat 138/144 (95.83%); mem 100%` (`0.3422/0.8889/0.8639/1.1974`, `0` B/F+B fails) |
| `qwen38/rope` | 28 | 26 | 0 | 2 | `26/26` (`100.0%`) | **`26/26` (`100.0%`)** | `26/26` (`100.0%`) | `3/3` | **`26/26` (`100.0%`)** | 0 | `0.0271 / 0.0713 / 0.0661 / 0.0900` | `torch_qwen38_qk_gate` |
| `qwen38/selected_head` | 96 | 96 | 0 | 0 | `88/96` (`91.7%`) | **`92/96` (`95.8%`)** | `81/96` (`84.4%`) | `9/10` | `77/96` (`80.2%`) | 8 | `0.0180 / 0.9815 / 0.6873 / 1.1223` | `liger_fused_ce`: `48/48; lat 100%; mem 33/48` (`0.0180/0.8874/0.4722/1.0259`); `quack_fused_ce`: `48/48; lat 44/48 (91.67%); mem 100%` (`0.8602/0.9983/1.0004/1.1223`) |
| `qwen4_35b/gated_residual` | 216 | 204 | 0 | 12 | `138/204` (`67.6%`) | `146/204` (`71.6%`) | `204/204` (`100.0%`) | `23/23` | `146/204` (`71.6%`) | 58 | `0.0802 / 0.9619 / 0.7204 / 1.1830` | `pytorch_gr`: `156/156; lat 118/156 (75.64%); mem 100%`; `quack_hc_norm`: `48/48; lat 28/48 (58.33%); mem 100%` (`0.6632/0.9654/0.9955/1.1830`) |
| `qwen4_35b/gdn` `[W2]` | 102 | 96 | 0 | 6 | `66/96` (`68.8%`) | `71/96` (`74.0%`) | `94/96` (`97.9%`) | `10/10` | `71/96` (`74.0%`) | 21 | `0.1926 / 0.8037 / 0.6926 / 2.7354` | `fla_gdn`: **`48/48; lat 47/48 (97.92%); mem 100%`** (`0.1926/0.4851/0.4528/2.7354`); `vllm_gdn`: `4/4; lat 3/4 (75%); mem 100%` (`0.6020/0.9345/1.0055/1.9445`); `flash_qla_gdn`: `44/44; lat 21/44 (47.73%); mem 42/44` (`0.7897/1.0228/1.0645/1.3574`) |
| `qwen4_35b/linear` | 392 | 345 | 0 | 47 | `273/345` (`79.1%`) | `311/345` (`90.1%`) | `345/345` (`100.0%`) | `42/42` | `311/345` (`90.1%`) | 38 | `0.6051 / 0.9928 / 0.9758 / 1.6090` | `cublas_linear` |
| `qwen4_35b/moe` `[W2]` | 128 | 128 | 0 | 0 | `127/128` (`99.2%`) | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | `20/20` | **`128/128` (`100.0%`)** | 0 | `0.2293 / 0.9638 / 0.8657 / 1.0066` | `sonic_moe`: `64/64; 100%` (`0.2322/0.9684/0.8685/1.0066`); `sonic_moe_public`: `64/64; 100%` (`0.2293/0.9609/0.8629/0.9945`) |
| `qwen4_35b/moe_infer` | 22 | 22 | 0 | 0 | `16/22` (`72.7%`) | `19/22` (`86.4%`) | `22/22` (`100.0%`) | `4/4` | `19/22` (`86.4%`) | 2 | `0.6986 / 0.9809 / 0.8937 / 1.0833` | `trtllm_moe` |
| `qwen4_35b/qsa` | 86 | 68 | 0 | 18 | `65/68` (`95.6%`) | **`65/68` (`95.6%`)** | `40/68` (`58.8%`) | `3/5` | `37/68` (`54.4%`) | 3 | `0.0805 / 0.5828 / 0.4138 / 1.1756` | `flashinfer_qsa_decode`: `24/24; lat 21/24 (87.50%); mem 100%`; `flex_qsa`: `44/44; lat 100%; mem 16/44` (`strict mem <= 1.00`: `68/68 = 100%`) |
| `glm5/rms_norm` | 288 | 288 | 0 | 0 | `230/288` (`79.9%`) | `246/288` (`85.4%`) | `288/288` (`100.0%`) | `30/30` | `246/288` (`85.4%`) | 46 | `0.1074 / 0.8416 / 0.7197 / 1.3009` | `liger_rms`: `144/144; lat 143/144 (99.31%); mem 100%` (`0.1074/0.6957/0.5557/1.0796`); `quack_rms`: `144/144; lat 103/144 (71.53%); mem 100%` (`0.3695/0.9657/0.9320/1.3009`) |
| `glm5/selected_head` | 96 | 48 | **`48`** | 0 | `28/48` (`58.3%`) | `31/48` (`64.6%`) | `41/48` (`85.4%`) | `5/5` | `25/48` (`52.1%`) | 21 | `0.0659 / 1.0112 / 0.7498 / 1.2171` | `liger_fused_ce`: `48/48; lat 31/48 (64.58%); mem 41/48 (85.42%)` (`0.0659/1.0112/0.7498/1.2171`); **`quack_fused_ce`: `0/48` FAILED (upstream `quack 0.6.5` bug)** |

### 1.3 All 12 `+1` Cliff Canary Reports (`canary_plus1_report.md`, Threshold `t(L+1)/t(L) <= 1.25`)

All **12 / 12** canaries **PASSED (`87 / 87` pairs, `0` failures; worst overall `1.1097x`)**:

| Model / Family | Pairs Passed | Max Ratio | Worst Pair (`base -> plus1 us`) | Verdict |
| --- | ---: | ---: | --- | --- |
| `gemma4/attention` `[W2]` | `9/9` | `1.0994` | `gemma4_attention-prefill-b-1024_vs_1025` (`772.26 -> 849.02 us`) | **PASS** |
| `gemma4/moe` `[W2]` | `6/6` | `1.0290` | `gemma4_moe-prefill-b-16384_vs_16385` (`2921.57 -> 3006.43 us`) | **PASS** |
| `gemma4/sliding_attention` | `9/9` | `1.0735` | `gemma4_sliding_attention-decode-b16-kv8192_vs_8193` (`97.92 -> 105.12 us`) | **PASS** |
| `qwen35/attention` | `9/9` | `1.0743` | `qwen35_attention-prefill-fb-8192_vs_8193` (`2225.18 -> 2390.59 us`) | **PASS** |
| `qwen35/gdn` `[W2]` | `6/6` | `1.1004` | `qwen35_gdn-prefill-b-16384_vs_16385` (`1237.95 -> 1362.21 us`) | **PASS** |
| `qwen35/moe` `[W2]` | `6/6` | `1.0453` | `qwen35_moe-prefill-finf-8192_vs_8193` (`700.32 -> 732.03 us`) | **PASS** |
| `qwen38/gdn` `[W2]` | `6/6` | `1.0884` | `qwen38_gdn-prefill-b-8192_vs_8193` (`1132.61 -> 1232.74 us`) | **PASS** |
| `qwen38/moe` `[W2]` | `6/6` | `1.0071` | `qwen38_moe-prefill-finf-16384_vs_16385` (`2215.14 -> 2230.91 us`) | **PASS** |
| `qwen38/qsa` | `9/9` | `1.0574` | `qwen38_qsa-prefill-b-8192_vs_8193` (`3216.13 -> 3400.83 us`) | **PASS** |
| `qwen4_35b/gdn` `[W2]` | `6/6` | `1.1097` | `qwen4_35b_gdn-prefill-b-16384_vs_16385` (`1227.49 -> 1362.14 us`) | **PASS** |
| `qwen4_35b/moe` `[W2]` | `6/6` | `1.0779` | `qwen4_35b_moe-prefill-finf-8192_vs_8193` (`718.91 -> 774.88 us`) | **PASS** |
| `qwen4_35b/qsa` | `9/9` | `1.0383` | `qwen4_35b_qsa-prefill-b-8192_vs_8193` (`2457.63 -> 2551.71 us`) | **PASS** |
| **TOTAL (12 Canaries)** | **`87/87`** | **`1.1097`** | `0` failed across all 12 families | **12/12 PASS** |

### 1.4 Root-Cause Disposition of All 50 Failed Cells & Key Optimization Targets

1. **`glm5/selected_head` vs `quack_fused_ce` (`48 / 48` failed) — 100% Upstream `quack 0.6.5` Bug:**
   - Verified via 1-GPU probe (`M=1024, H=6144, V=154880, seed=3511`): candidate `glm5_selected_head` matches `liger_fused_ce` on `48/48` cells (`lp` mae `1.53e-7`, max `9.54e-7`, `cos=1.0`; `dx` mae `2.10e-7`, `dw` mae `9.00e-7`, `0` NaNs) and matches FP32 reference identically, whereas `quack_fused_ce` produces **100% NaN** across every output (`lp` `1024/1024`, `dx` `6,291,456/6,291,456`, `dw` `951,582,720/951,582,720`).
   - **Mechanism:** `HeadFamilyBase.run_quack_chunked` (`tools/kernel_benchmark/_bases.py:795,808`) calls `cross_entropy_fwd_out(..., dx=None)`, selecting `online_softmax=True` (`quack/cross_entropy.py:299`). For BF16 `V=154880`, `cluster_n=16`, `threads_per_row=256` (`8` warps), `vecsize=8`, `tiler_mn=(1, 10240)` (`quack/reduction_base.py:47-48`). CTA 15 begins at `15 * 10240 = 153600`, leaving only `1280` valid columns (`< 7 * 256 + 1`), so warps `5–7` of CTA 15 are 100% `-inf`. `online_softmax_reduce` (`quack/reduce.py:282-290`) computes `exp2((-inf) - (-inf)) = NaN` and broadcasts `(-inf, NaN)` into the cluster reduction (`reduce.py:335,360`).
   - **Proof:** `qwen38` (`V=248320`, `tiler_mn=(1, 16384)`, CTA 15 remainder `2560 >= 2048`) has valid elements in all 8 warps and passes `48/48`; exact warp-7 boundary confirmed (`V=155392` rem `1792` -> `4/4 NaN`; `V=155400` rem `1800` -> `0/4 NaN`); calling `cross_entropy_fwd_out` with `dx != None` (`online_softmax=False`, 2-pass max) on `V=154880` yields `0` NaNs and `mae=2.38e-7`, `cos=1.0`.
2. **`gemma4/rms_norm` (`2` `partial_validation` cells):** Pre-existing `q_norm_global F+B 524288` vs `liger_rms` (`0.1220x`) and `quack_rms` (`0.7405x`) — both faster and clean, flagged only because round-0 outputs exceed `max_output_bytes = 16 GiB`.
3. **Top Kernel Optimization Targets Exposed on `2348c5c`:**
   - `glm5/rms_norm` `hidden` (`width=6144`) vs `quack_rms`: `0/40` prefill cells pass (`1.046x–1.301x`, worst `B` `M=327680` `1.3009x`).
   - `qwen4_35b/gated_residual` (`71.6%` `lat_ok`): `hc_norm B/F+B` vs `quack_hc_norm` `0/20` (`1.034x–1.183x`) and `gr_down_n256k8192` (`27` fails, `1.028x–1.147x`).
   - `qwen4_35b/linear` (`90.1%` `lat_ok`): `n640k2048` up to `1.6090x`, `n64k2048` up to `1.5212x`, `n2048k2048` up to `1.2340x`.
   - `*_gdn` vs TileLang `flash_qla_gdn` (`17/44` Qwen3.5, `18/44` Qwen3.8, `21/44` Qwen4-35B; `qwen38` TP4 rollout prefill up to `2.2476x`, `qwen35`/`qwen4_35b` prefill up to `1.3574x`), while beating `fla_gdn` `93.8%–97.9%` (`med 0.48x`) and `vllm_gdn` `3/4` (`c>=8` `0.60–0.94x`).

---

## 2. Stage 2 — Standalone vLLM Inference (`vllm_*.json` — All 22 Files)

**Zero-ULP Grand Total:** **`37 / 37`** invariant / `invariant_fp8` case-arm evaluations **PASSED** with **`0 / 1,210,368`** FP32 logprob bit mismatches and **`0`** token-ID mismatches (`B=1 == B=N`). Wall ratio `= T_invariant / T_stock` (`< 1.0` faster).

| Model / Suite (`TP`) | File | Arm | Case (`B/P/G`) | Steady `wall_s` | Steady `gen tok/s` | Steady `tot tok/s` | Ragged `wall_s` | Ragged `gen tok/s` | Ragged `tot tok/s` | `0-ULP` (`lp_mm / checked`, `tok_mm`) | vs Same-Suite `stock` (Steady `wall %` / `ratio` \| Ragged `wall %` / `ratio`) |
| --- | --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `gemma4` `quick` (`TP=1`) | `vllm_gemma4_stock.json` | `stock` | `bs96_p256_g256` | `2.391` | `10,278.1` | `20,556.2` | `2.014` | `7,624.9` | `14,017.1` | n/a | baseline |
| `gemma4` `quick` (`TP=1`) | `vllm_gemma4_stock.json` | `stock` | `bs64_p512_g4096` | `36.970` | `7,090.8` | `7,977.2` | `30.346` | `5,399.1` | `5,959.7` | n/a | baseline |
| `gemma4` `quick` (`TP=1`) | `vllm_gemma4_invariant.json` | `invariant` | `bs96_p256_g256` | `2.557` | `9,612.9` | `19,225.8` | `2.072` | `7,413.5` | `13,628.7` | **PASS** (`0/1,024`, `0`) | `+6.92%` (`1.0692x`) \| `+2.85%` (`1.0285x`) |
| `gemma4` `quick` (`TP=1`) | `vllm_gemma4_invariant.json` | `invariant` | `bs64_p512_g4096` | `37.970` | `6,904.0` | `7,767.0` | `30.876` | `5,306.5` | `5,857.5` | **PASS** (`0/16,384`, `0`) | `+2.71%` (`1.0271x`) \| `+1.75%` (`1.0175x`) |
| `gemma4` `long32k` (`TP=1`) | `vllm_gemma4_long32k_stock.json` | `stock` | `bs96_p256_g256` | `2.402` | `10,232.5` | `20,465.0` | `2.035` | `7,547.0` | `13,874.1` | n/a | baseline |
| `gemma4` `long32k` (`TP=1`) | `vllm_gemma4_long32k_stock.json` | `stock` | `bs64_p512_g4096` | `37.424` | `7,004.7` | `7,880.3` | `30.101` | `5,442.9` | `6,008.1` | n/a | baseline |
| `gemma4` `long32k` (`TP=1`) | `vllm_gemma4_long32k_stock.json` | `stock` | `bs32_p512_g16384` | `125.433` | `4,179.8` | `4,310.4` | `105.131` | `3,116.9` | `3,195.7` | n/a | baseline |
| `gemma4` `long32k` (`TP=1`) | `vllm_gemma4_long32k_stock.json` | `stock` | `bs16_p512_g32768` | `215.633` | `2,431.4` | `2,469.4` | `186.754` | `1,754.6` | `1,776.6` | n/a | baseline |
| `gemma4` `long32k` (`TP=1`) | `vllm_gemma4_long32k_invariant.json` | `invariant` | `bs96_p256_g256` | `2.544` | `9,662.2` | `19,324.4` | `2.063` | `7,446.1` | `13,688.6` | **PASS** (`0/1,024`, `0`) | `+5.90%` (`1.0590x`) \| `+1.36%` (`1.0136x`) |
| `gemma4` `long32k` (`TP=1`) | `vllm_gemma4_long32k_invariant.json` | `invariant` | `bs64_p512_g4096` | `38.348` | `6,835.9` | `7,690.4` | **`30.038`** | **`5,454.4`** | `6,020.8` | **PASS** (`0/16,384`, `0`) | `+2.47%` (`1.0247x`) \| **`-0.21%` (`0.9979x`)** |
| `gemma4` `long32k` (`TP=1`) | `vllm_gemma4_long32k_invariant.json` | `invariant` | `bs32_p512_g16384` | `125.860` | `4,165.6` | `4,295.8` | **`100.521`** | **`3,259.8`** | `3,342.2` | **PASS** (`0/65,536`, `0`) | `+0.34%` (`1.0034x`) \| **`-4.38%` (`0.9562x`)** |
| `gemma4` `long32k` (`TP=1`) | `vllm_gemma4_long32k_invariant.json` | `invariant` | `bs16_p512_g32768` | `217.764` | `2,407.6` | `2,445.2` | **`180.932`** | **`1,811.1`** | `1,833.8` | **PASS** (`0/131,072`, `0`) | `+0.99%` (`1.0099x`) \| **`-3.12%` (`0.9688x`)** |
| `qwen35` `quick` (`TP=1`) | `vllm_qwen35_stock.json` | `stock` | `bs96_p256_g256` | `2.778` | `8,847.7` | `17,695.5` | `2.339` | `6,566.7` | `12,071.9` | n/a | baseline |
| `qwen35` `quick` (`TP=1`) | `vllm_qwen35_stock.json` | `stock` | `bs64_p512_g4096` | `40.405` | `6,487.9` | `7,298.9` | `31.830` | `5,147.3` | `5,681.7` | n/a | baseline |
| `qwen35` `quick` (`TP=1`) | `vllm_qwen35_invariant.json` | `invariant` | `bs96_p256_g256` | `2.893` | `8,494.0` | `16,988.0` | `2.427` | `6,329.3` | `11,635.5` | **PASS** (`0/1,024`, `0`) | `+4.16%` (`1.0416x`) \| `+3.75%` (`1.0375x`) |
| `qwen35` `quick` (`TP=1`) | `vllm_qwen35_invariant.json` | `invariant` | `bs64_p512_g4096` | `40.709` | `6,439.5` | `7,244.4` | **`31.596`** | **`5,185.4`** | `5,723.8` | **PASS** (`0/16,384`, `0`) | `+0.75%` (`1.0075x`) \| **`-0.74%` (`0.9926x`)** |
| `qwen35` `quick` (`TP=1`) | `vllm_qwen35_invariant_fp8.json` | `invariant_fp8` | `bs96_p256_g256` | **`2.260`** | **`10,874.7`** | `21,749.4` | **`1.892`** | **`8,120.3`** | `14,927.9` | **PASS** (`0/1,024`, `0`) | **`-18.64%` (`0.8136x`)** \| **`-19.13%` (`0.8087x`)** |
| `qwen35` `quick` (`TP=1`) | `vllm_qwen35_invariant_fp8.json` | `invariant_fp8` | `bs64_p512_g4096` | **`31.189`** | **`8,405.0`** | `9,455.6` | **`23.854`** | **`6,868.5`** | `7,581.7` | **PASS** (`0/16,384`, `0`) | **`-22.81%` (`0.7719x`)** \| **`-25.06%` (`0.7494x`)** |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_stock.json` | `stock` | `bs96_p256_g256` | `2.734` | `8,989.3` | `17,978.5` | `2.330` | `6,592.0` | `12,118.3` | n/a | baseline |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_stock.json` | `stock` | `bs64_p512_g4096` | `40.473` | `6,477.0` | `7,286.7` | `31.472` | `5,205.9` | `5,746.4` | n/a | baseline |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_stock.json` | `stock` | `bs32_p512_g16384` | `133.306` | `3,933.0` | `4,055.9` | `103.320` | `3,171.5` | `3,251.7` | n/a | baseline |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_stock.json` | `stock` | `bs16_p512_g32768` | `201.665` | `2,599.8` | `2,640.4` | `166.900` | `1,963.3` | `1,988.0` | n/a | baseline |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_invariant.json` | `invariant` | `bs96_p256_g256` | `2.863` | `8,582.8` | `17,165.7` | `2.439` | `6,296.4` | `11,575.0` | **PASS** (`0/1,024`, `0`) | `+4.74%` (`1.0474x`) \| `+4.69%` (`1.0469x`) |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_invariant.json` | `invariant` | `bs64_p512_g4096` | `40.794` | `6,426.0` | `7,229.3` | `31.635` | `5,179.2` | `5,716.9` | **PASS** (`0/16,384`, `0`) | `+0.79%` (`1.0079x`) \| `+0.52%` (`1.0052x`) |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_invariant.json` | `invariant` | `bs32_p512_g16384` | **`129.650`** | **`4,043.9`** | `4,170.2` | **`101.581`** | **`3,225.8`** | `3,307.3` | **PASS** (`0/65,536`, `0`) | **`-2.74%` (`0.9726x`)** \| **`-1.68%` (`0.9832x`)** |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_invariant.json` | `invariant` | `bs16_p512_g32768` | `202.238` | `2,592.4` | `2,632.9` | `169.841` | `1,929.3` | `1,953.5` | **PASS** (`0/131,072`, `0`) | `+0.28%` (`1.0028x`) \| `+1.76%` (`1.0176x`) |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_invariant_fp8.json` | `invariant_fp8` | `bs96_p256_g256` | **`2.259`** | **`10,877.0`** | `21,753.9` | **`1.904`** | **`8,067.7`** | `14,831.3` | **PASS** (`0/1,024`, `0`) | **`-17.36%` (`0.8264x`)** \| **`-18.29%` (`0.8171x`)** |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_invariant_fp8.json` | `invariant_fp8` | `bs64_p512_g4096` | **`31.303`** | **`8,374.4`** | `9,421.2` | **`23.958`** | **`6,838.7`** | `7,548.8` | **PASS** (`0/16,384`, `0`) | **`-22.66%` (`0.7734x`)** \| **`-23.88%` (`0.7612x`)** |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_invariant_fp8.json` | `invariant_fp8` | `bs32_p512_g16384` | **`105.556`** | **`4,966.9`** | `5,122.1` | **`81.201`** | **`4,035.4`** | `4,137.4` | **PASS** (`0/65,536`, `0`) | **`-20.82%` (`0.7918x`)** \| **`-21.41%` (`0.7859x`)** |
| `qwen35` `long32k` (`TP=1`) | `vllm_qwen35_long32k_invariant_fp8.json` | `invariant_fp8` | `bs16_p512_g32768` | **`170.326`** | **`3,078.1`** | `3,126.2` | **`145.577`** | **`2,250.9`** | `2,279.1` | **PASS** (`0/131,072`, `0`) | **`-15.54%` (`0.8446x`)** \| **`-12.78%` (`0.8722x`)** |
| `qwen38` `quick` (`TP=4`) | `vllm_qwen38_stock.json` | `stock` | `bs96_p256_g256` | `3.746` | `6,559.8` | `13,119.6` | `3.092` | `4,967.0` | `9,131.0` | n/a | baseline |
| `qwen38` `quick` (`TP=4`) | `vllm_qwen38_stock.json` | `stock` | `bs64_p512_g4096` | `50.938` | `5,146.3` | `5,789.6` | `41.432` | `3,954.4` | `4,365.0` | n/a | baseline |
| `qwen38` `quick` (`TP=4`) | `vllm_qwen38_invariant.json` | `invariant` | `bs96_p256_g256` | `3.805` | `6,459.4` | `12,918.9` | `3.121` | `4,921.4` | `9,047.3` | **PASS** (`0/1,024`, `0`) | `+1.55%` (`1.0155x`) \| `+0.93%` (`1.0093x`) |
| `qwen38` `quick` (`TP=4`) | `vllm_qwen38_invariant.json` | `invariant` | `bs64_p512_g4096` | **`49.842`** | **`5,259.5`** | `5,917.0` | `42.824` | `3,825.9` | `4,223.2` | **PASS** (`0/16,384`, `0`) | **`-2.15%` (`0.9785x`)** \| `+3.36%` (`1.0336x`) |
| `qwen38` `quick` (`TP=4`) | `vllm_qwen38_invariant_fp8.json` | `invariant_fp8` | `bs96_p256_g256` | **`3.231`** | **`7,607.4`** | `15,214.9` | **`2.681`** | **`5,728.6`** | `10,531.2` | **PASS** (`0/1,024`, `0`) | **`-13.77%` (`0.8623x`)** \| **`-13.30%` (`0.8670x`)** |
| `qwen38` `quick` (`TP=4`) | `vllm_qwen38_invariant_fp8.json` | `invariant_fp8` | `bs64_p512_g4096` | **`41.112`** | **`6,376.4`** | `7,173.4` | **`36.958`** | **`4,433.1`** | `4,893.4` | **PASS** (`0/16,384`, `0`) | **`-19.29%` (`0.8071x`)** \| **`-10.80%` (`0.8920x`)** |
| `qwen38` `long32k` (`TP=4`) | `vllm_qwen38_long32k_stock.json` | `stock` | `bs96_p256_g256` | `3.768` | `6,521.6` | `13,043.2` | `3.063` | `5,014.6` | `9,218.5` | n/a | baseline |
| `qwen38` `long32k` (`TP=4`) | `vllm_qwen38_long32k_stock.json` | `stock` | `bs64_p512_g4096` | `48.811` | `5,370.6` | `6,041.9` | `40.915` | `4,004.4` | `4,420.2` | n/a | baseline |
| `qwen38` `long32k` (`TP=4`) | `vllm_qwen38_long32k_stock.json` | `stock` | `bs32_p512_g16384` | `154.475` | `3,394.0` | `3,500.1` | `125.122` | `2,618.9` | `2,685.1` | n/a | baseline |
| `qwen38` `long32k` (`TP=4`) | `vllm_qwen38_long32k_stock.json` | `stock` | `bs16_p512_g32768` | `245.349` | `2,136.9` | `2,170.3` | `220.980` | `1,482.8` | `1,501.4` | n/a | baseline |
| `qwen38` `long32k` (`TP=4`) `[W2]` | `vllm_qwen38_long32k_invariant.json` | `invariant` | `bs96_p256_g256` | `3.844` | `6,393.0` | `12,786.1` | `3.122` | `4,919.5` | `9,043.8` | **PASS** (`0/1,024`, `0`) | `+2.01%` (`1.0201x`) \| `+1.93%` (`1.0193x`) |
| `qwen38` `long32k` (`TP=4`) `[W2]` | `vllm_qwen38_long32k_invariant.json` | `invariant` | `bs64_p512_g4096` | `49.983` | `5,244.7` | `5,900.3` | `42.806` | `3,827.5` | `4,224.9` | **PASS** (`0/16,384`, `0`) | `+2.40%` (`1.0240x`) \| `+4.62%` (`1.0462x`) |
| `qwen38` `long32k` (`TP=4`) `[W2]` | `vllm_qwen38_long32k_invariant.json` | `invariant` | `bs32_p512_g16384` | `164.169` | `3,193.6` | `3,293.4` | `142.773` | `2,295.1` | `2,353.1` | **PASS** (`0/65,536`, `0`) | `+6.28%` (`1.0628x`) \| `+14.11%` (`1.1411x`) |
| `qwen38` `long32k` (`TP=4`) `[W2]` | `vllm_qwen38_long32k_invariant.json` | `invariant` | `bs16_p512_g32768` | `278.264` | `1,884.1` | `1,913.6` | `254.427` | `1,287.9` | `1,304.1` | **PASS** (`0/131,072`, `0`) | `+13.42%` (`1.1342x`) \| `+15.14%` (`1.1514x`) |
| `qwen38` `long32k` (`TP=4`) `[W2]` | `vllm_qwen38_long32k_invariant_fp8.json` | `invariant_fp8` | `bs96_p256_g256` | **`3.227`** | **`7,616.6`** | `15,233.2` | **`2.687`** | **`5,715.7`** | `10,507.5` | **PASS** (`0/1,024`, `0`) | **`-14.38%` (`0.8562x`)** \| **`-12.27%` (`0.8773x`)** |
| `qwen38` `long32k` (`TP=4`) `[W2]` | `vllm_qwen38_long32k_invariant_fp8.json` | `invariant_fp8` | `bs64_p512_g4096` | **`41.043`** | **`6,387.1`** | `7,185.5` | **`36.676`** | **`4,467.2`** | `4,931.1` | **PASS** (`0/16,384`, `0`) | **`-15.92%` (`0.8408x`)** \| **`-10.36%` (`0.8964x`)** |
| `qwen38` `long32k` (`TP=4`) `[W2]` | `vllm_qwen38_long32k_invariant_fp8.json` | `invariant_fp8` | `bs32_p512_g16384` | **`139.676`** | **`3,753.6`** | `3,870.9` | `133.564` | `2,453.4` | `2,515.4` | **PASS** (`0/65,536`, `0`) | **`-9.58%` (`0.9042x`)** \| `+6.75%` (`1.0675x`) |
| `qwen38` `long32k` (`TP=4`) `[W2]` | `vllm_qwen38_long32k_invariant_fp8.json` | `invariant_fp8` | `bs16_p512_g32768` | `255.041` | `2,055.7` | `2,087.8` | `243.524` | `1,345.6` | `1,362.4` | **PASS** (`0/131,072`, `0`) | `+3.95%` (`1.0395x`) \| `+10.20%` (`1.1020x`) |
| `qwen4_35b` `quick` (`TP=1`) | `vllm_qwen4_35b_stock.json` | `stock` | `bs96_p256_g256` | `4.047` | `6,073.3` | `12,146.6` | `3.409` | `4,506.2` | `8,283.9` | n/a | baseline |
| `qwen4_35b` `quick` (`TP=1`) | `vllm_qwen4_35b_stock.json` | `stock` | `bs64_p512_g4096` | `48.729` | `5,379.7` | `6,052.1` | `41.790` | `3,920.6` | `4,327.7` | n/a | baseline |
| `qwen4_35b` `quick` (`TP=1`) | `vllm_qwen4_35b_invariant.json` | `invariant` | `bs96_p256_g256` | **`3.755`** | **`6,544.8`** | `13,089.6` | **`3.066`** | **`5,010.3`** | `9,210.7` | **PASS** (`0/1,024`, `0`) | **`-7.20%` (`0.9280x`)** \| **`-10.06%` (`0.8994x`)** |
| `qwen4_35b` `quick` (`TP=1`) | `vllm_qwen4_35b_invariant.json` | `invariant` | `bs64_p512_g4096` | **`46.334`** | **`5,657.7`** | `6,364.9` | **`38.977`** | **`4,203.5`** | `4,640.0` | **PASS** (`0/16,384`, `0`) | **`-4.91%` (`0.9509x`)** \| **`-6.73%` (`0.9327x`)** |
| `qwen4_35b` `quick` (`TP=1`) | `vllm_qwen4_35b_invariant_fp8.json` | `invariant_fp8` | `bs96_p256_g256` | **`2.925`** | **`8,401.7`** | `16,803.5` | **`2.524`** | **`6,084.4`** | `11,185.2` | **PASS** (`0/1,024`, `0`) | **`-27.71%` (`0.7229x`)** \| **`-25.94%` (`0.7406x`)** |
| `qwen4_35b` `quick` (`TP=1`) | `vllm_qwen4_35b_invariant_fp8.json` | `invariant_fp8` | `bs64_p512_g4096` | **`37.909`** | **`6,915.1`** | `7,779.5` | **`33.341`** | **`4,914.0`** | `5,424.3` | **PASS** (`0/16,384`, `0`) | **`-22.20%` (`0.7780x`)** \| **`-20.22%` (`0.7978x`)** |
| `glm5` `tierb` `quick` (`TP=8`) | `vllm_glm5_tierb_stock.json` | `stock` | `bs96_p256_g256` | `0.784` | `31,362.3` | `62,724.6` | `0.702` | `21,895.0` | `40,250.6` | n/a | baseline |
| `glm5` `tierb` `quick` (`TP=8`) | `vllm_glm5_tierb_stock.json` | `stock` | `bs64_p512_g4096` | `10.503` | `24,959.5` | `28,079.4` | `9.151` | `17,904.0` | `19,763.1` | n/a | baseline |
| `glm5` `tierb` `quick` (`TP=8`) | `vllm_glm5_tierb_invariant_fp8.json` | `invariant_fp8` | `bs96_p256_g256` | `0.813` | `30,223.4` | `60,446.8` | **`0.665`** | **`23,106.6`** | `42,477.9` | **PASS** (`0/1,024`, `0`) | `+3.77%` (`1.0377x`) \| **`-5.24%` (`0.9476x`)** |
| `glm5` `tierb` `quick` (`TP=8`) | `vllm_glm5_tierb_invariant_fp8.json` | `invariant_fp8` | `bs64_p512_g4096` | `10.765` | `24,351.5` | `27,395.4` | **`9.024`** | **`18,155.2`** | `20,040.3` | **PASS** (`0/16,384`, `0`) | `+2.50%` (`1.0250x`) \| **`-1.38%` (`0.9862x`)** |
| `glm5` `744B` `single` (`TP=8+EP=8`) | `vllm_glm5_744b_invariant_fp8.json` | `invariant_fp8` | `32/2048/256` (`mml=8192`) | `8.656` | `946.4` | `8,518.0` | `6.358` | `805.3` | `6,003.6` | **PASS** (`0/1,024`, `0`) | **NEW** standalone full-744B receipt (no stock 744B JSON) |

---

## 3. Stage 3 — Standalone VeOmni SFT (`sft_*.json` — All 28 Files)

All 28 files (`53` `ok`, `10` `oom` points; structured in [`summary.json`](summary.json)) ran with `grad_ckpt=True`, `reshard=all`, `opt_step=False`, `fsdp_offload=False` **except** `sft_glm5_32gpu_fp8.json` (`opt_step=True`, `fsdp_offload=True`, real DAPO-Math-17k parquet). `ple_offload=True` on all `qwen38` & `qwen4_35b` runs.

> **Methodological note (`dataset_path` / `opt_step`):** The 27 single-node SFT JSONs (`gemma4`, `qwen35`, `qwen38`, `qwen4_35b`, and `glm5` Tier-B) executed prior to commit `38d30f2` with `dataset_path=None` (synthetic token IDs) and `include_optimizer_step=False`, whereas `sft_glm5_32gpu_fp8.json` (`32×B200` Full 744B) executed on real DAPO-Math-17k parquet (`17,398` docs, `loss_mean=0.5819`) with `include_optimizer_step=True` (`fsdp_cpu_offload=True`).

| Model | File | Arm (`FSDP/EP`, flags) | `seq_len` | `tok/GPU` | `fwd_ms` | `bwd_ms` | `step_ms` | `tok/s/GPU` | `total_tok/s` | `6N MFU` (`@2250 / @1800`) | `8N HFU` (`@2250 / @1800`) | Peak `Alloc / Resv` (GiB) | Status |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `gemma4` | `sft_gemma4_invariant_veomni_quick.json` | `inv` (`8/1`) | `4096` | `32768` | `339.89` | `1,237.20` | `1,579.71` | `20,743.05` | `165,944.41` | `23.08% / 28.85%` | `30.78% / 38.47%` | `41.07 / 57.72` | `ok` |
| `gemma4` | `sft_gemma4_invariant_veomni_quick.json` | `inv` (`8/1`) | `4096` | `65536` | `633.10` | `2,293.39` | **`2,917.60`** | **`22,462.27`** | `179,698.17` | **`25.00% / 31.25%`** | `33.33% / 41.66%` | `47.22 / 66.14` | `ok` |
| `gemma4` | `sft_gemma4_invariant_veomni_32k.json` | `inv` (`8/1`) | `32768` | `65536` | `819.37` | `3,269.54` | **`4,082.51`** | **`16,052.87`** | `128,422.97` | `22.99% / 28.74%` | `30.65% / 38.32%` | `47.22 / 66.08` | `ok` |
| `gemma4` | `sft_gemma4_long_invariant_veomni.json` | `inv` (`8/1`) | `4096` | `65536` | `640.82` | `2,318.84` | `2,950.68` | `22,210.50` | `177,684.00` | `24.72% / 30.90%` | `32.96% / 41.19%` | `47.22 / 66.08` | `ok` |
| `gemma4` | `sft_gemma4_long_invariant_veomni.json` | `inv` (`8/1`) | `32768` | `65536` | `827.10` | `3,317.29` | `4,132.89` | `15,857.18` | `126,857.46` | `22.71% / 28.39%` | `30.28% / 37.85%` | `47.22 / 66.08` | `ok` |
| `gemma4` | `sft_gemma4_long_invariant_veomni.json` | `inv` (`8/1`) | `65536` | `131072` | `2,030.68` | `8,584.83` | `10,594.51` | **`12,371.69`** | `98,973.55` | `22.15% / 27.69%` | `29.54% / 36.92%` | `65.61 / 93.48` | `ok` |
| `gemma4` | `sft_gemma4_native_veomni_quick.json` | `native` (`8/1`) | `4096` | `32768` | `1,378.50` | `5,219.10` | `6,586.61` | `4,974.94` | `39,799.50` | `5.54% / 6.92%` | `7.38% / 9.23%` | `149.62 / 169.80` | `ok` (`Elem/Copy 32.68%`) |
| `gemma4` | `sft_gemma4_native_veomni_quick.json` / `_32k` | `native` (`8/1`) | `4K` / `32K` | `65536` | — | — | — | — | — | — | — | OOM | `oom` (2 pts) |
| `qwen35` | `sft_qwen35_native_veomni.json` | `native` (`8/1`) | `4096` | `65536` | `1,317.45` | `2,829.03` | `4,136.67` | `15,842.68` | `126,741.46` | `13.32% / 16.65%` | `17.76% / 22.20%` | `56.56 / 78.25` | `ok` |
| `qwen35` | `sft_qwen35_native_veomni.json` | `native` (`8/1`) | `32768` | `65536` | `1,437.31` | `3,409.97` | `4,836.02` | `13,551.63` | `108,413.05` | `15.64% / 19.55%` | `20.85% / 26.07%` | `56.56 / 78.15` | `ok` |
| `qwen35` | `sft_qwen35_invariant_veomni.json` | `inv` (`8/1`) | `4096` | `65536` | `723.45` | `1,848.15` | `2,566.42` | `25,535.94` | `204,287.54` | `21.47% / 26.84%` | `28.63% / 35.79%` | `49.81 / 70.76` | `ok` |
| `qwen35` | `sft_qwen35_invariant_veomni.json` | `inv` (`8/1`) | `32768` | `65536` | `836.37` | `2,459.68` | `3,292.75` | `19,903.14` | `159,225.14` | `22.97% / 28.71%` | `30.63% / 38.28%` | `49.81 / 70.81` | `ok` |
| `qwen35` | `sft_qwen35_invariant_veomni_fp8.json` | `fp8` (`8/1`) | `4096` | `65536` | `726.24` | `1,818.10` | **`2,540.53`** | **`25,796.15`** | `206,369.20` | **`21.69% / 27.12%`** | `28.92% / 36.15%` | `50.83 / 73.32` | `ok` |
| `qwen35` | `sft_qwen35_invariant_veomni_fp8.json` | `fp8` (`8/1`) | `32768` | `65536` | `833.19` | `2,421.27` | **`3,250.59`** | **`20,161.23`** | `161,289.85` | **`23.27% / 29.08%`** | `31.02% / 38.78%` | `50.83 / 71.68` | `ok` |
| `qwen35` | `sft_qwen35_long_native_veomni.json` | `native` (`8/1`) | `4K..256K` | `64K..256K` | `1,315.1..8,784.6` | `2,834.5..30,694.4` | `4,138.2..39,366.5` | `15,836.8..6,659.1` | `126,695..53,273` | `13.32%..24.37%` | `17.76%..32.49%` | `56.56..122.78` | `ok` (5 pts) |
| `qwen35` | `sft_qwen35_long_invariant_veomni.json` | `inv` (`8/1`) | `4K..256K` | `64K..256K` | `704.8..6,438.3` | `1,856.1..26,242.0` | `2,559.1..32,624.8` | `25,609.1..8,035.1` | `204,873..64,281` | `21.53%..29.40%` | `28.71%..39.21%` | `49.81..98.67` | `ok` (5 pts) |
| `qwen35` | `sft_qwen35_long_invariant_veomni_fp8.json` | `fp8` (`8/1`) | `4096` | `65536` | `727.30` | `1,816.56` | **`2,541.20`** | **`25,789.39`** | `206,315.11` | `21.69% / 27.11%` | `28.92% / 36.14%` | `50.83 / 73.32` | `ok` |
| `qwen35` | `sft_qwen35_long_invariant_veomni_fp8.json` | `fp8` (`8/1`) | `32768` | `65536` | `837.63` | `2,421.41` | **`3,254.46`** | **`20,137.30`** | `161,098.42` | `23.24% / 29.05%` | `30.99% / 38.73%` | `50.83 / 71.68` | `ok` |
| `qwen35` | `sft_qwen35_long_invariant_veomni_fp8.json` | `fp8` (`8/1`) | `65536` | `262144` | `3,275.04` | `11,133.01` | **`14,400.15`** | **`18,204.25`** | `145,634.01` | `27.52% / 34.41%` | `36.70% / 45.87%` | `101.01 / 128.03` | `ok` |
| `qwen35` | `sft_qwen35_long_invariant_veomni_fp8.json` | `fp8` (`8/1`) | `131072` | `262144` | `4,322.43` | `16,156.60` | **`20,469.11`** | **`12,806.81`** | `102,454.48` | `28.53% / 35.66%` | `38.04% / 47.55%` | `101.02 / 128.03` | `ok` |
| `qwen35` | `sft_qwen35_long_invariant_veomni_fp8.json` | `fp8` (`8/1`) | `262144` | `262144` | `6,526.90` | `26,104.85` | **`32,570.33`** | **`8,048.55`** | `64,388.41` | **`29.45% / 36.82%`** | **`39.27% / 49.09%`** | `101.02 / 128.03` | `ok` |
| `qwen38` | `sft_qwen38_native_veomni.json` | `native` (`8/8`) | `4096` | `16K` / `32K` | — | — | — | — | — | — | — | OOM | `oom` (2 pts) |
| `qwen38` | `sft_qwen38_invariant_veomni.json` | `inv` (`8/8`) | `4096` | `16384` | `1,008.14` | `1,525.68` | `2,537.54` | `6,456.64` | `51,653.15` | `11.98% / 14.97%` | `15.98% / 19.97%` | `137.96 / 167.69` | `ok` |
| `qwen38` | `sft_qwen38_invariant_veomni.json` | `inv` (`8/8`) | `4096` | `32768` | `1,522.73` | `3,077.03` | `4,643.31` | `7,057.03` | `56,456.21` | `13.09% / 16.36%` | `17.46% / 21.83%` | `145.08 / 175.67` | `ok` |
| `qwen38` | `sft_qwen38_invariant_veomni_fp8.json` | `fp8` (`8/8`) | `4096` | `16384` | `697.87` | `1,518.90` | **`2,228.01`** | **`7,353.64`** | `58,829.10` | **`13.64% / 17.05%`** | `18.20% / 22.75%` | `138.08 / 168.71` | `ok` |
| `qwen38` | `sft_qwen38_invariant_veomni_fp8.json` | `fp8` (`8/8`) | `4096` | `32768` | `1,501.45` | `3,027.52` | **`4,527.57`** | **`7,237.44`** | `57,899.48` | **`13.42% / 16.78%`** | `17.91% / 22.39%` | `146.45 / 175.67` | `ok` |
| `qwen38` | `sft_qwen38_long_invariant_veomni.json` | `inv` (`8/8`) | `4096` | `16384` | `708.65` | `1,523.54` | **`2,240.68`** | **`7,312.06`** | `58,496.48` | **`13.56% / 16.95%`** | `18.09% / 22.62%` | `137.96 / 167.69` | `ok` (`64K`: 2 oom) |
| `qwen38` | `sft_qwen38_long_invariant_veomni.json` | `inv` (`8/8`) | `4096` | `32768` | `1,492.78` | `3,046.31` | **`4,532.65`** | **`7,229.33`** | `57,834.61` | **`13.41% / 16.76%`** | `17.89% / 22.36%` | `145.08 / 175.67` | `ok` |
| `qwen38` | `sft_qwen38_long_invariant_veomni_fp8.json` | `fp8` (`8/8`) | `4096` | `16384` | `704.55` | `1,518.68` | **`2,230.80`** | **`7,344.43`** | `58,755.48` | **`13.62% / 17.03%`** | `18.17% / 22.72%` | `138.07 / 168.71` | `ok` (`64K`: 2 oom) |
| `qwen38` | `sft_qwen38_long_invariant_veomni_fp8.json` | `fp8` (`8/8`) | `4096` | `32768` | `1,498.36` | `3,011.98` | `4,573.12` | `7,165.35` | `57,322.76` | `13.29% / 16.61%` | `17.73% / 22.16%` | `146.45 / 175.75` | `ok` |
| `qwen38` | `sft_qwen38_offload_4096_65536_invariant_veomni.json` | `inv` (`8/8, act_off`) | `4096` | `65536` | `4,540.01` | `6,532.49` | `11,167.07` | `5,868.68` | `46,949.48` | `10.89% / 13.61%` | `14.52% / 18.15%` | `158.70 / 175.57` | `ok` |
| `qwen38` | `sft_qwen38_offload_4096_65536_invariant_veomni_fp8.json` | `fp8` (`8/8, act_off`) | `4096` | `65536` | `4,665.54` | `6,413.60` | **`11,123.82`** | **`5,891.50`** | `47,132.00` | `10.93% / 13.66%` | `14.58% / 18.22%` | `159.70 / 175.49` | `ok` |
| `qwen38` | `sft_qwen38_offload_32768_65536_invariant_veomni.json` | `inv` (`8/8, act_off`) | `32768` | `65536` | `4,826.19` | `7,169.31` | `11,966.43` | `5,476.65` | `43,813.23` | `10.27% / 12.83%` | `13.70% / 17.13%` | `158.69 / 175.57` | `ok` |
| `qwen38` | `sft_qwen38_offload_32768_65536_invariant_veomni_fp8.json` | `fp8` (`8/8, act_off`) | `32768` | `65536` | `4,520.89` | `7,092.06` | **`11,737.63`** | **`5,583.41`** | `44,667.27` | `10.47% / 13.08%` | `13.97% / 17.46%` | `159.69 / 175.44` | `ok` |
| `qwen4_35b` | `sft_qwen4_35b_native_veomni.json` | `native` (`8/1`) | `4K` / `32K` | `65536` | — | — | — | — | — | — | — | OOM | `oom` (2 pts) |
| `qwen4_35b` | `sft_qwen4_35b_invariant_veomni.json` | `inv` (`8/1`) | `4096` | `65536` | `999.97` | `2,479.32` | **`3,476.90`** | **`18,848.98`** | `150,791.84` | **`17.49% / 21.87%`** | `23.34% / 29.18%` | `85.56 / 111.90` | `ok` |
| `qwen4_35b` | `sft_qwen4_35b_invariant_veomni.json` | `inv` (`8/1`) | `32768` | `65536` | `1,200.67` | `2,974.19` | `4,161.87` | `15,746.75` | `125,974.02` | `14.79% / 18.49%` | `19.76% / 24.70%` | `85.56 / 112.43` | `ok` |
| `qwen4_35b` | `sft_qwen4_35b_invariant_veomni_fp8.json` | `fp8` (`8/1`) | `4096` | `65536` | `1,008.21` | `2,495.46` | `3,499.04` | `18,729.70` | `149,837.58` | `17.38% / 21.73%` | `23.19% / 28.99%` | `85.56 / 112.72` | `ok` |
| `qwen4_35b` | `sft_qwen4_35b_invariant_veomni_fp8.json` | `fp8` (`8/1`) | `32768` | `65536` | `1,137.32` | `2,969.12` | **`4,099.89`** | **`15,984.84`** | `127,878.69` | **`15.02% / 18.77%`** | `20.05% / 25.07%` | `85.56 / 112.17` | `ok` |
| `qwen4_35b` | `sft_qwen4_35b_invariant_veomni_ep8.json` | `inv` (`8/8`) | `4096` | `65536` | `1,256.67` | `3,058.93` | `4,313.40` | `15,193.57` | `121,548.54` | `14.10% / 17.63%` | `18.81% / 23.52%` | `86.03 / 110.80` | `ok` |
| `qwen4_35b` | `sft_qwen4_35b_invariant_veomni_ep8.json` | `inv` (`8/8`) | `32768` | `65536` | `1,399.79` | `3,581.87` | `4,976.15` | `13,170.01` | `105,360.10` | `12.37% / 15.47%` | `16.52% / 20.65%` | `86.03 / 111.36` | `ok` |
| `qwen4_35b` | `sft_qwen4_35b_invariant_veomni_fp8_ep8.json` | `fp8` (`8/8`) | `4096` | `65536` | `1,233.21` | `3,029.20` | `4,257.05` | `15,394.69` | `123,157.55` | `14.29% / 17.86%` | `19.06% / 23.83%` | `86.03 / 111.04` | `ok` |
| `qwen4_35b` | `sft_qwen4_35b_invariant_veomni_fp8_ep8.json` | `fp8` (`8/8`) | `32768` | `65536` | `1,380.60` | `3,567.96` | `4,946.12` | `13,249.97` | `105,999.79` | `12.45% / 15.56%` | `16.62% / 20.78%` | `86.03 / 110.65` | `ok` |
| `glm5` `tierb` | `sft_glm5_tierb_invariant_veomni.json` | `inv` (`8/8`) | `4096` | `16384` | `192.52` | `691.77` | `886.19` | `18,488.11` | `147,904.85` | `27.01% / 33.77%` | `36.09% / 45.12%` | `78.07 / 115.43` | `ok` |
| `glm5` `tierb` | `sft_glm5_tierb_invariant_veomni.json` | `inv` (`8/8`) | `4096` | `32768` | `364.87` | `1,326.72` | `1,687.32` | `19,420.16` | `155,361.25` | `28.37% / 35.47%` | `37.91% / 47.39%` | `86.64 / 120.65` | `ok` |
| `glm5` `tierb` | `sft_glm5_tierb_invariant_veomni_fp8.json` | `fp8` (`8/8`) | `4096` | `16384` | `160.30` | `654.44` | **`813.28`** | **`20,145.47`** | `161,163.77` | `29.43% / 36.79%` | `39.33% / 49.16%` | `78.39 / 107.57` | `ok` (`+8.96%` vs BF16) |
| `glm5` `tierb` | `sft_glm5_tierb_invariant_veomni_fp8.json` | `fp8` (`8/8`) | `4096` | `32768` | `289.10` | `1,268.57` | **`1,554.79`** | **`21,075.55`** | `168,604.42` | **`30.79% / 38.49%`** | **`41.15% / 51.43%`** | `87.15 / 126.26` | `ok` (`+8.52%` vs BF16) |
| `glm5` `744B` (`32×`) | `sft_glm5_32gpu_fp8.json` | `fp8` (`32/8, fsdp_off, opt`) | `32768` | `65536` | `15,445.74` | `30,056.21` | **`45,553.73`** | **`1,438.65`** | **`46,036.89`** | **`17.90% / 22.38%`** | **`24.00% / 30.00%`** | **`135.22 / 166.24`** | `ok` (`opt=41.36 ms`, `loss=0.5819`) |

---

## 4. Stage 4 — End-to-End RL (`rl_*` & Logs — 14 Completed Runs Across All 5 Models + 10 Gate-1 Receipts)

### 4.1 Step-0 Gate 1 Exact Binary Parity Receipts (`10 / 10` PASS, `21,284,251` Total Tokens)

Every JSON verified `bitwise_mismatch_token_count == 0`, `gate1_passed == true`, and identical `SHA-256` between `.actor.f32le.bin` and `.rollout.f32le.bin` (`19,087,980` tokens across the `9` completed runs; `21,284,251` including the superseded Wave-1 `19/50` partial):

| Model / Run | Gate 1 JSON File | `source_shape` | Bitwise-Equal Tokens | Mismatches | Matching `actor == rollout` SHA-256 (`f32le`) |
| --- | --- | --- | ---: | ---: | --- |
| `gemma4` 10s `invariant_hf` (`4b47d5e`) | `rl_gemma4/invariant_hf_10step_gate1.json` | `[512, 2048]` | **`685,817`** | `0` | `85dc03d1d3c19819c15b7c742eccb57b0c1be9dd77864dc3065c67fce92c885d` |
| `glm5` 32×B200 3s FP8 | `rl_glm5_32gpu_fp8/gate1_step0.json` | `[512, 32768]` | **`8,738,028`** | `0` | `d5cfbd1f6726bada1ce6e16114bf88742f039b4a16db602fabf481e5493ca899` |
| `qwen35` 10s BF16 | `rl_qwen35/invariant_veomni_gate1.json` | `[2048, 2048]` | **`2,190,926`** | `0` | `8e09fd318e86a796a678cc3cccf6d347201f07af17e65156d43c00f291488667` |
| `qwen35` 10s FP8 | `rl_qwen35/invariant_veomni_fp8_gate1.json` | `[2048, 2048]` | **`2,193,477`** | `0` | `81d26ba2ae84c0df52d3d411739c7c01b909a41222e590bde87d8ec23042ce53` |
| `qwen35` 50s FP8 | `rl_qwen35/invariant_veomni_fp8_50step_gate1.json` | `[2048, 2048]` | **`2,187,290`** | `0` | `b45ff38d06aed8fd5a74a7f5242784d84f333c72eaf0e5e4eca1bbbc79e37311` |
| `qwen35` 50s BF16 `[W2]` | `rl_qwen35/invariant_veomni_50step_gate1_v2.json` | `[2048, 2048]` | **`2,190,302`** | `0` | `6018194f8deee1f621b22811c58f4afb2271e81e2eb294e6daeb91198f7b8733` |
| `qwen35` 50s BF16 *(superseded `19/50`)* | `rl_qwen35/invariant_veomni_50step_gate1.json` | `[2048, 2048]` | `2,196,271` | `0` | `c22987a0f95e345f456b9eaac343a1eeb07cf905bbe987e65842d4e951bd82bb` |
| `qwen38` 10s BF16 | `rl_qwen38/invariant_veomni_gate1.json` | `[256, 2048]` | **`305,669`** | `0` | `d7b1703340a70a11ffd1735e38e37c1b9e892597f42128610e5696d9368f3824` |
| `qwen38` 10s FP8 | `rl_qwen38/invariant_veomni_fp8_gate1.json` | `[256, 2048]` | **`307,809`** | `0` | `38757906df574b47c13504d3be015c0c9e11355705d3f00b88e4e13dbd22aad5` |
| `qwen38` 30s FP8 | `rl_qwen38/invariant_veomni_fp8_30step_gate1.json` | `[256, 2048]` | **`288,662`** | `0` | `ef4d96a6ad266a3dc9720ac1c7072a3aa5d7b576c39b5f41801b5ee8fc964640` |
| **TOTAL (`10` JSONs / `9` completed)** | — | — | **`21,284,251`** (`19,087,980`) | **`0`** | **`10 / 10` exact SHA-256 match** |

### 4.2 Complete Stage 4 RL Summary Table (14 Completed Runs Across All 5 Models + 1 Superseded Partial)

| Model & Task | Arm | Steps (`0-ULP`) | Max `dmax` / Max `kl` | `Step 1` (`step / gen / old / act / w`) | Steady `s2..N` MEAN `step_s` (`gen / old_lp / upd_act / upd_w`) | Steady Actor MFU | Peak HBM (`Alloc / Resv` GiB) | Reward `critic/score/mean` (`s1 -> s_end` \| `Last-10` \| Peak) | Capture ID (`summary.json`) |
| --- | --- | ---: | --- | --- | --- | ---: | ---: | --- | --- |
| **Gemma 4** Geo3K **10s** (`4b47d5e`) (`8×B200`, `TP=1`, `bs=64, n=8`) | **`invariant_hf`** | **`10` (`10/10`)** | **`0.0` / `0.0`** | `134.18` (`23.42 / 9.77 / 59.19 / 13.39`) | **`66.33s`** (`19.99 / 8.94 / 16.06 / 14.73`, `ref 6.21s`, `1,095.7 tok/s/GPU`) | `0.00%`* | **`90.61 / 107.39`** | **`0.5480 -> 0.7969`** \| `0.7440` (`s1..10`) \| **`0.8768@s9`** | `gemma4/geo3k_10step/invariant_hf` |
| **Qwen3.5** Geo3K **50s** `[W2]` (`8×B200`, `bs=256, n=8, mb=128`) | `native_veomni` | `50` (`0/50`) | `1.000` / **`24.0209`** *(ppl `1.92e28`)* | `171.96` (`61.17 / 16.57 / 51.89 / 8.15`) | `89.01s` (`38.27 / 9.18 / 22.54 / 7.74`) | `12.39%` | `118.96 / 141.05` | `0.5704 -> 0.6679` \| `0.7095` \| `0.8180@s19` *(collapsed)* | `qwen35/geo3k_50step/native_veomni` |
| **Qwen3.5** Geo3K **50s** `[W2]` | **`invariant_veomni`** | **`50` (`50/50`)** | **`0.0` / `0.0`** | `175.86` (`59.49 / 18.53 / 61.09 / 7.61`) | **`79.58s`** (`38.84 / 7.51 / 16.49 / 7.27`, `-10.6%` vs nat) | **`19.14%`** | **`106.89 / 122.70`** | **`0.6083 -> 0.9110`** \| **`0.9037`** \| **`0.9502@s47`** | `qwen35/geo3k_50step/invariant_veomni` |
| **Qwen3.5** Geo3K **50s** | **`invariant_veomni_fp8`** | **`50` (`50/50`)** | **`0.0` / `0.0`** | `136.22` (`45.44 / 11.49 / 42.76 / 9.06`) | **`74.00s`** (`31.87 / 7.47 / 16.13 / 8.96`, `-16.9%` vs nat) | **`19.14%`** | **`106.30 / 122.47`** | **`0.6015 -> 0.9072`** \| **`0.9046`** \| **`0.9419@s47`** | `qwen35/geo3k_50step/invariant_veomni_fp8` |
| *Qwen3.5 Geo3K 50s (superseded W1)* | *`invariant_veomni`* | *`19/50` (`19/19`)* | *`0.0` / `0.0`* | *`141.69` (`55.69 / 11.30 / 41.26 / 6.84`)* | *`85.70s` (`43.63 / 7.67 / 17.54 / 7.18`)* | *`19.60%`* | *`106.32 / 122.91`* | *`0.6015 -> 0.8815` \| `0.8325` (`s10..19`)* | *`qwen35/geo3k_50step_partial_superseded/invariant_veomni`* |
| **Qwen3.5** Geo3K 10s | `native_veomni` | `10` (`0/10`) | `1.000` / `4.633e-2` | `164.74` (`55.12 / 17.63 / 53.11 / 7.71`) | `111.62s` (`51.66 / 10.73 / 28.56 / 7.81`) | `12.86%` | `118.37 / 138.47` | `0.5701 -> 0.7080` \| — \| `0.7507@s9` | `qwen35/geo3k_10step` |
| **Qwen3.5** Geo3K 10s | **`invariant_veomni`** | **`10` (`10/10`)** | **`0.0` / `0.0`** | `150.69` (`59.44 / 13.85 / 42.48 / 8.32`) | **`91.55s`** (`47.38 / 7.90 / 18.90 / 7.32`) | **`20.32%`** | `105.61 / 119.53` | `0.6090 -> 0.7699` \| — \| `0.7950@s7` | `qwen35/geo3k_10step` |
| **Qwen3.5** Geo3K 10s | **`invariant_veomni_fp8`** | **`10` (`10/10`)** | **`0.0` / `0.0`** | `139.56` (`49.52 / 11.52 / 42.58 / 8.79`) | **`87.59s`** (`41.22 / 8.16 / 18.85 / 8.94`) | **`20.70%`** | `107.10 / 121.30` | `0.6003 -> 0.7567` \| — \| `0.7700@s8` | `qwen35/geo3k_10step` |
| **Qwen3.8** Geo3K 10s (`8×B200`, `EP=8, TP4×2, bs=32, n=8`) | **`invariant_veomni`** | **`10` (`10/10`)** | **`0.0` / `0.0`** | `177.96` (`54.12 / 52.54 / 44.28 / 7.05`) | **`73.65s`** (`28.78 / 6.53 / 31.22 / 6.90`) | `0.00%`* | `138.42 / 157.23` | `0.6574 -> 0.7977` \| — \| `0.8617@s3` | `qwen38/geo3k_10step` |
| **Qwen3.8** Geo3K 10s | **`invariant_veomni_fp8`** | **`10` (`10/10`)** | **`0.0` / `0.0`** | `123.91` (`43.79 / 15.54 / 38.57 / 6.84`) | **`69.71s`** (`28.51 / 5.98 / 28.19 / 6.81`) | `0.00%`* | `137.92 / 157.57` | `0.6676 -> 0.8180` \| — \| `0.8383@s3` | `qwen38/geo3k_10step` |
| **Qwen3.8** Geo3K **30s** | **`invariant_veomni_fp8`** | **`30` (`30/30`)** | **`0.0` / `0.0`** | `98.77` (`26.01 / 15.28 / 31.23 / 6.59`) | **`61.18s`** (`23.41 / 4.97 / 25.57 / 7.00`) | `0.00%`* | `137.53 / 157.77` | **`0.6848 -> 0.8250`** \| **`0.8592`** \| **`0.9395@s19`** | `qwen38/geo3k_30step/invariant_veomni_fp8` |
| **Qwen4-35B** Geo3K 10s (`8×B200`, `bs=256, n=8, mb=128`) | `native_veomni` | `10` (`0/10`) | `1.000` / `1.935e-2` | `277.28` (`56.94 / 26.98 / 141.20 / 9.18`) | `230.49s` (`54.66 / 24.78 / 115.62 / 8.97`) | `0.00%`* | `133.94 / 159.31` | `0.6610 -> 0.6938` \| — \| `0.7647@s7` | `qwen4_35b/geo3k_10step/native_veomni` |
| **Qwen4-35B** Geo3K 10s | **`invariant_veomni`** | **`10` (`10/10`)** | **`0.0` / `0.0`** | `165.94` (`52.76 / 18.98 / 56.44 / 7.36`) | **`104.09s`** (`46.16 / 10.46 / 28.26 / 7.45`, `2.21x` vs nat) | `0.00%`* | `130.76 / 149.86` | `0.6685 -> 0.7251` \| — \| `0.7755@s7` | `qwen4_35b/geo3k_10step/invariant_veomni` |
| **Qwen4-35B** Geo3K 10s | **`invariant_veomni_fp8`** | **`10` (`10/10`)** | **`0.0` / `0.0`** | `157.34` (`44.82 / 16.03 / 57.20 / 9.43`) | **`101.21s`** (`41.32 / 10.27 / 28.64 / 9.13`, `2.28x` vs nat) | `0.00%`* | `132.24 / 149.95` | `0.6411 -> 0.7071` \| — \| `0.7666@s8` | `qwen4_35b/geo3k_10step/invariant_veomni_fp8` |
| **GLM-5.3 744B** DAPO-32K (`32×B200`, `bs=64, n=8, resp=32K`) | **`invariant_veomni_fp8`** | **`3` (`3/3`)** | **`0.0` / `0.0`** | `2,282.13` (`1,869.59 / 65.45 / 299.33 / 29.06`) | **`1,971.96s`** (`1,701.53 / 39.97 / 198.14 / 30.10`) | **`13.91%`** (`s1 11.26%`) | `122.12 / 168.59` | `0.7227 -> 0.7480` \| — \| `0.8002@s2` | `glm5/dapo_32k_3step/invariant_veomni_fp8` |

*\*VeRL's upstream FLOPs estimator lacks `gemma4` / `qwen38` / `qwen4_moe` entries, so `perf/mfu/actor` logs `0.0`.*

---

## 5. Pytest Qualification Gates (CPU `--contract` & 8-File SM100 GPU Suite)

- **CPU Contract Gate (`pytest --contract`):** **`2,869 passed, 623 skipped, 523 deselected, 141 warnings in 878.66s`** — **PASS**.
- **Targeted 8-File SM100 GPU Parity & Operator Suite:** **`99 passed, 5 failed`** (`5/8` files 100% green, **zero** production `0-ULP` regressions):

| GPU | Test File | Result | Wall | Failure Disposition |
| ---: | --- | --- | ---: | --- |
| 0 | `tests/trainer/test_model_plus1_pdf_smoke.py` | `1 passed, 2 failed` | `237.23s` | `gemma4` PASS; `qwen35`/`qwen38` stale pre-Causal-WY `_gdn_prefill_960_and_step_to_plus1` decode helper |
| 1 | `tests/trainer/test_qwen35_sequence_packing.py` | `10 passed, 2 failed` | `146.36s` | All packed/unpacked/4D-MRoPE/FA4 `0-ULP` PASS; 1 stale `SimpleNamespace` missing `pad_to_length` + 1 Causal-WY vs legacy `state_mode="pool"` |
| 2 | `tests/trainer/test_veomni_qwen35_integration.py` | `6 passed, 1 failed` | `111.90s` | VeOmni == HF `0-ULP` PASS; 1 stale `_run_vllm_rollout_decode_tail_on_veomni_weights` helper calling legacy `chunk_boundary_states + cute_decode_fused` |
| 3 | `tests/trainer/test_veomni_qwen38_adapter.py` | **`7 passed`** | `201.06s` | Clean |
| 4 | `tests/trainer/test_gemma4_fused_swa.py` | **`26 passed`** | `37.41s` | Clean |
| 5 | `tests/trainer/test_gemma4_rms_backward.py` | **`30 passed`** | `20.55s` | Clean |
| 6 | `tests/trainer/test_gemma4_fused_mlp_activation.py` | **`9 passed`** | `15.05s` | Clean |
| 7 | `tests/vllm/test_qwen35_v2_runner.py` | **`10 passed`** | `24.40s` | Clean |

---

## 6. Before-vs-After Conclusions vs Pre-`2348c5c` `docs/benchmarks/`

1. **Unified 39/39 Kernel Coverage (`5,558` cells + `12/12` `+1` canaries):** Expands pre-`2348c5c` `194dd48` (`3,377` cells across 31 families, `91.5% lat_ok`, `86.6% strict`, `91.2% mem_ok`) to all **5 models / 39 enabled families (`5,558` done, `93.31% lat_ok`, `87.59% strict`, `96.02% mem_ok`, `89.51% dual-gate`, `87/87` `+1` pairs PASS)**. Major jumps: `gemma4_attention` `48 -> 59/59` (all 524K SDPA cells completed cleanly, `94.9% lat_ok`), `gemma4_linear` `95.4% -> 98.8%` (`max 2.016x -> 1.056x`, `0` decode fails), `qwen35_attention` `60.5%/76.5% -> 86.4%`, `qwen38_{linear,gated_residual,o_projection}` up `+2.4..+8.1 pp`, and `3× *_moe` (`gemma4`, `qwen35`, `qwen4_35b`) hitting **`100%` (`128/128`)** dual-gate vs `sonic_moe` + `sonic_moe_public`.
2. **Qwen3.5 FP8 Reversal Across Stages 2, 3, and 4:**
   - **vLLM:** `32K` `invariant_fp8` flipped from slower than stock (`214.955s` vs `207.330s` at `a8f2089`) to **`-15.54%` faster (`170.326s` vs `201.665s`, `+18.40%` gen tok/s)**, with `-17.36%..-22.81%` wall savings across `bs96..16K` and `0 / 214,016` bit diffs.
   - **SFT:** `invariant_veomni_fp8` flipped from trailing BF16 by `5.6%` (`a8f2089`) to **beating BF16 at all 5 lengths (`4K..256K`)**, setting a new `256K@256K` record **`32,570.33 ms` (`8,048.55 tok/s/GPU`, `29.45% / 36.82%` 6N)**.
   - **RL:** Full 3-arm 50-step Geo3K demonstrates simultaneous stability and speed: `inv_fp8` **`74.00s/step`** (`-16.9%` vs `native` `89.01s`, `last10=0.9046`) and `inv` **`79.58s/step`** (`-10.6%` vs `native`, `last10=0.9037`), both **`50/50` `0-ULP`** while `native` collapses (`kl -> 24.02`, `last10=0.7095`).
3. **Qwen3.8 End-to-End RL (`-45.1%`), SFT `32K` Gate Closure, and First `long32k` BF16+FP8 vLLM:**
   - **RL:** Steady step time dropped from `111.49s` (archived 100s `e37d4d8`) / `122.69s` (`c964c66`) to **`73.65s`** (BF16, `-40.0%`) and **`61.18s`** (30-step FP8, **`-45.1%`**, `last10=0.8592`, peak `0.9395@s19`, `50/50` combined `0-ULP`).
   - **SFT:** `EP=8` `4K@32K` (`reshard=all`) improved `-6.5%` (`4,843.17 -> 4,527.57 ms` FP8 / `4,532.65 ms` BF16, **`13.42% / 13.41%` 6N**, now clearing the `>= 13%` gate at `32K` too), plus `4K@65K` offload cut `-12.4%` (`12,694.1 -> 11,123.8 ms`) and new `32K@65K` offload points.
   - **vLLM:** First full `long32k` (`bs96..32K`) `TP=4` receipts (`8/8` inv/fp8 **`0-ULP` PASS**, `0 / 428,032` diffs): `invariant_fp8` beats stock through `16K` (`-14.38%` bs96, `-15.92%` 4K, **`-9.58%` 16K**) and holds `+3.95%` at `32K`.
4. **GLM-5.3 Full 744B SFT (`-10.1%`), First Full-744B Standalone vLLM, and First 32K-Response 744B RL:**
   - **SFT:** `32×B200` `32K@65K` FP8 dropped **`-5.14s (-10.1%)`** (`50.69s -> 45.55s`, `1,438.65 tok/s/GPU`, **`17.90% / 22.38%` 6N**, `24.00% / 30.00%` 8N); Tier-B `4K@32K` hits **`30.79%` 6N**.
   - **Inference:** Tier-B `TP=8` `4K` steady overhead narrowed `+11.5% -> +2.50%` (ragged beats stock on both `bs96` `-5.24%` and `4K` `-1.38%`), plus first full-744B `TP=8+EP=8` standalone vLLM receipt (`8.656s` steady, `0/1,024`).
   - **RL:** First 32K-response (`max_response_length=32768`) 744B `32×B200` FP8 RL (`3/3` `0-ULP`, `8,738,028` Step-0 tokens, steady Actor MFU **`13.91%`** vs `5.01%` at 4K).
   - **Kernel:** First `kbench_glm5` baseline runs (`rms_norm` `288/288`, `selected_head` `48/48` Liger) + definitive root-cause of upstream `quack 0.6.5` NaN bug on `V=154880`.
5. **Qwen4-35B Full 6-Family Kernel Coverage, Stronger FP8 vLLM, and Full-RL `(1604, 440)` Closure:**
   - **Kernel:** Expanded from 2 families (`0c6becc`) to all `6/6` enabled families (`863` done, `100%` `moe` dual-gate, `97.9%` `gdn` vs `fla_gdn`, new `linear` & `gated_residual` baselines pinpointing optimization targets).
   - **vLLM:** `invariant_fp8` improved to **`-27.71%` (`+38.34%` tok/s)** on `bs96` (`2.925s`) and **`-22.20%` (`+28.54%` tok/s)** on `4K` (`37.909s`).
   - **RL:** Full Geo3K (`bs=256, n=8`) verifies **`10/10` BF16 and `10/10` FP8 exact `0-ULP`** post-`(1604, 440)` fix (`2.21x–2.28x` faster than `native_veomni`), closing the historical `63/100` pre-fix gap.
6. **Gemma 4 `long32k` Ragged Wins, `4.17x` Native SFT Proof, and First `10/10` `0-ULP` End-to-End RL:**
   - **Kernel:** `11/11` families complete (`98.54%` `lat_ok`, `100%` `moe`, `94.9%` `attention` with zero 524K timeouts, `98.8%` `linear`, `100%` `gated_gelu` mem).
   - **vLLM:** Fresh `long32k` stays within `+0.34%..+2.47%` steady (`4K..32K`) and beats stock ragged (`-0.21%` 4K, `-4.38%` 16K, `-3.12%` 32K) with `0 / 214,016` diffs.
   - **SFT:** First non-OOM `native_veomni` `4K@32K` point (`6,586.61 ms`, `5.54%` 6N, `149.62 GiB`) proves **`4.17x`** throughput speedup and **`-108.55 GiB`** alloc HBM savings for `invariant_veomni`.
   - **RL (`4b47d5e`):** First end-to-end 10-step Geo3K `invariant_hf` RL receipt completes **`10/10` steps EXACT `0-ULP`** (`685,817/685,817` Step-0 tokens, `dmax=0.0, kl=0.0, ppl_ratio=1.0`), running **`66.33s/step`** steady (`1,095.7 tok/s/GPU`, `90.61/107.39 GiB` HBM), climbing `0.5480 -> 0.7969` (peak `0.8768@s9`), closing all `5/5` closeout models across all 4 stages.
