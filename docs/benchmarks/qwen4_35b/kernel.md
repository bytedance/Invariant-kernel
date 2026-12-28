<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen4-35B-A3B — Stage 1: Kernel vs OSS & SM100 Qualification

Per-stage navigation: [Overview](../README.md) | **Kernel** | [Inference](inference.md) | [SFT](sft.md) | [RL](rl.md).
Implementation contract lives in [`docs/implementation/qwen38.md`](../../implementation/qwen38.md#qwen4-35b-a3b-in-place-parameterization--zero-upgrade-bridge)
and Decision 0019;
campaign methodology lives in [`docs/runbooks/kernel-benchmark-campaign.md`](../../runbooks/kernel-benchmark-campaign.md)
and [`docs/runbooks/sm100-roofline-stopping-criteria.md`](../../runbooks/sm100-roofline-stopping-criteria.md).

---

## 1. Model Geometry & Operator Qualification (`B200 SM100`)

`Qwen/Qwen4-35B-A3B` (`model_type="qwen4_moe"`, `Qwen4MoeForConditionalGeneration`, slug `qwen4_35b`)
is parameterized in place under `src/invariant_kernel/kernels/qwen38/` via `QWEN4_35B_A3B_SPEC`
([`spec.py`](../../../src/invariant_kernel/kernels/qwen38/spec.py)):

- **Architecture:** `40L` = `30` GDN (`16K/32V D=128`) + `10` QSA (`16Q/2KV D=256`, `indexer_budget=2048`), `H=2048`, GR (`hc=4, hyper=8192, lowrank=256, S8`), PLE (`ple_layer_ids=[2]` -> 0-indexed `layers.1`, `ple_embed_dim=2048`, `20.48B` frozen params / `38.15 GiB` BF16, `split_ngram_parts=128`, `make_ngram_vocab_size_divisible_by=512`), MoE (`E=256, K=8, I=512 + 1 shared`, `ep_tree_leaves=0` at `TP=1`), 27L ViT (`out_hidden_size=2048`), `vocab_size=248320`, active linear/conv params `3.3227B`.
- **Gate 1 & Gate 2 GPU Unit Suites (`0-ULP` P-D-F, BF16 & FP8 W8A8, backward, Qwen3.8 regression):**
  - [`tests/kernels/test_qwen4_35b_qsa.py`](../../../tests/kernels/test_qwen4_35b_qsa.py) + [`tests/kernels/test_qwen4_35b_gr_moe.py`](../../../tests/kernels/test_qwen4_35b_gr_moe.py): **`28/28` PASS**.
- **NVMe CuTe AOT Precompilation (`tools/precompile_kernels.py --model qwen4_35b`):**
  - **`8/8` suites PASS** (`linear`, `moe`, `fp8`, `gdn`, `qsa`, `gr`, `logprob`, `vision`), generating **`+253`** CuTe AOT `.o` files in **`490.4s`**.

---

## 2. Latest `--tier fast` + `--canary-plus1` 6-Family Campaign (`v0.1.0a0-rc`, `2026-12-06..08`)

Executed across all **`6/6`** enabled families in [`tools/kernel_benchmark/campaigns/qwen4_35b.toml`](../../../tools/kernel_benchmark/campaigns/qwen4_35b.toml) (archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json); `ratio = T_invariant / T_baseline` `< 1.0` faster; 1-round L0 `--tier fast` diagnostics, not `--tier full` release certification):
**`863/863`** runnable cells `diagnostic_complete` (`0` failed, `0` missing, `83` declared NA -> `946` required):
**`740/863 (85.75%)`** `lat_ok` (`<= 1.015` / `+0.30 us`), **`736/863 (85.28%)`** NI (`<= 1.015`), **`685/863 (79.37%)`** strict `<= 1.00`, **`833/863 (96.52%)`** `mem_ok` (`796/863 = 92.24%` strict `<= 1.00`), **`102/104 (98.08%)`** tail `max_M`, **`712/863 (82.50%)`** dual-gate (`122` cells `> 1.03x`).
All **`3/3`** `+1` cliff canaries (`<= 1.25x`) **PASSED (`21/21` pairs)**: `qwen4_35b_qsa` `9/9` (`max 1.0383x`), `qwen4_35b_moe` `6/6` (`max 1.0779x`), `qwen4_35b_gdn` `6/6` (`max 1.1097x`).

| Family (`v0.1.0a0-rc`, `--tier fast`) | Baseline(s) | Done (`NA`) | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.30 us`) | Peak Mem OK | Dual OK | `> 1.03x` | Ratio `min / med / gm / max` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `qwen4_35b_moe` | SonicMoE (`64/64`) + public (`64/64`) | `128` (`0`) | `127/128` (`99.2%`) | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | **`128/128` (`100.0%`)** | `0` | `0.2293 / 0.9638 / 0.8657 / 1.0066` |
| `qwen4_35b_qsa` | `flex_qsa` (`44/44`) / FlashInfer (`21/24`) | `68` (`18`) | `65/68` (`95.6%`) | **`65/68` (`95.6%`)** | `40/68` (`58.8%`)* | `37/68` (`54.4%`) | `3` | `0.0805 / 0.5828 / 0.4138 / 1.1756` |
| `qwen4_35b_linear` *(new)* | cuBLAS (`torch 2.13.0`) | `345` (`47`) | `273/345` (`79.1%`) | `311/345` (`90.1%`) | `345/345` (`100.0%`) | `311/345` (`90.1%`) | `38` | `0.6051 / 0.9928 / 0.9758 / 1.6090` |
| `qwen4_35b_moe_infer` | FlashInfer `0.7.0` `trtllm_moe` | `22` (`0`) | `16/22` (`72.7%`) | `19/22` (`86.4%`) | `22/22` (`100.0%`) | `19/22` (`86.4%`) | `2` | `0.6986 / 0.9809 / 0.8937 / 1.0833` |
| `qwen4_35b_gdn` *(new, Causal-WY)* | `fla_gdn` (`47/48`) / `vllm_gdn` (`3/4`) / `flash_qla_gdn` (`21/44`) | `96` (`6`) | `66/96` (`68.8%`) | `71/96` (`74.0%`) | `94/96` (`97.9%`) | `71/96` (`74.0%`) | `21` | `0.1926 / 0.8037 / 0.6926 / 2.7354` |
| `qwen4_35b_gated_residual` *(new)* | PyTorch (`118/156`) / QuACK (`28/48`) | `204` (`12`) | `138/204` (`67.6%`) | `146/204` (`71.6%`) | `204/204` (`100.0%`) | `146/204` (`71.6%`) | `58` | `0.0802 / 0.9619 / 0.7204 / 1.1830` |
| **Total (`6/6` families)** | — | **`863` (`83`)** | **`685/863` (`79.37%`)** | **`740/863` (`85.75%`)** | **`833/863` (`96.52%`)** | **`712/863` (`82.50%`)** | **`122`** | — |

*\*`qwen4_35b_qsa` `strict mem <= 1.00` and legacy `active <= 1.015` remain **`68/68 (100.0%)`**.*

### Key Takeaways & Newly Exposed Optimization Targets (`v0.1.0a0-rc`)

- **Closed families:** `qwen4_35b_moe` achieves **`128/128 (100%)`** dual-gate vs both `sonic_moe` and `sonic_moe_public` (`0` cells `> 1.03x`); `qwen4_35b_gdn` beats `fla_gdn` **`47/48 (97.9%)`** (`med 0.4851x`, `100%` mem) and `vllm_gdn` `3/4` (`c>=8` `0.602–0.935x`); `qwen4_35b_qsa` (`r_q=14` split_mode) holds **`65/68 (95.6%)`** `lat_ok` (`9/9` `+1`, `max 1.0383x`); `qwen4_35b_moe_infer` holds `19/22 (86.4%)` `lat_ok` / `100%` mem.
- **New optimization targets from `linear` & `gated_residual` expansion:**
  - `qwen4_35b_gated_residual` (`58` fails): `hc_norm B/F+B` vs `quack_hc_norm` (`0/20`, `1.034x–1.183x`) and `gr_down_n256k8192` (`27` fails, `1.028x–1.147x`).
  - `qwen4_35b_linear` (`34` fails): `n640k2048` (`indexer.index_qk_proj`) up to `1.6090x`, `n64k2048` (`in_proj_ba`) up to `1.5212x`, and `n2048k2048` (`PLE value_proj`) up to `1.2340x`.
  - `qwen4_35b_gdn` vs TileLang `flash_qla_gdn`: `21/44 (47.7%)` `lat_ok` (`med 1.0228x`, `max 1.3574x`).

---

## 3. Historical 2-Family Qualification

Configured in [`tools/kernel_benchmark/campaigns/qwen4_35b.toml`](../../../tools/kernel_benchmark/campaigns/qwen4_35b.toml):

| Family | Baseline(s) | Complete (Failed) | Gate Summary | `+1` Canary (`<= 1.25x`) | Regime Highlights |
| --- | --- | ---: | --- | --- | --- |
| `qwen4_35b_qsa` | PyTorch `flex_attention` (prefill/train) / FlashInfer `0.7.0` (decode) | **`68/68`** (`0`) | Latency non-inferiority **`65/68` (`95.59%`)** | **`9/9` PASS** (`max_ratio=1.040x`) | Prefill `1K..512K`: **`0.58x–0.88x`** (**`0.14x` `@512K`**) vs `flex_attention`; Training `F` **`0.55x–0.65x`**, `B` **`0.11x–0.35x`** (**6–9× faster**, **`0.77x` mem**), `F+B` **`0.12x–0.39x`**; Decode vs FlashInfer `0.7.0`: `B=1/8/128` **`21/24` faster (`0.80x–0.98x`)**, `B=256` `1.08x–1.17x`. |
| `qwen4_35b_moe_infer` | FlashInfer `0.7.0` TRTLLM BF16 MoE (`trtllm_bf16_routed_moe`) | **`22/22`** (`0`) | Peak memory **`22/22` (`100%`)**, `cos=1.000000` | **`3/3` PASS** (`max_ratio=1.043x`) | Prefill `M=8K..98K` (skewed & uniform): **`0.70x–0.92x`**; Decode `M=1..256`: **`0.97x–1.025x`**. |

### Key Takeaways

- **QSA `16Q/2KV D=256` (`group_size=8`):** Parameterizing `QsaForwardSm100D256` with `r_q=14` in `split_mode` (`sEpiPart=116.5 KiB <= 128 KiB` `sK+sV` SMEM alias; see operational notes) achieves `65/68 (95.59%)` latency non-inferiority across prefill, training, and decode with `0` `+1` cliffs (`max_ratio=1.040x`), beating `flex_attention` `6–9×` on backward (`0.77x` peak memory) and FlashInfer `0.7.0` on `21/24` decode cells at `B=1/8/128`.
- **MoE Inference (`E=256, K=8, H=2048, I=512`):** Completes `22/22` cells (`0` failed, `cos=1.000000`, `100%` peak memory pass, `3/3` `+1` canary pass), beating FlashInfer `0.7.0` TRTLLM BF16 MoE by `0.70x–0.92x` across both uniform and skewed prefill (`M=8K..98K`) and holding `0.97x–1.025x` across decode (`M=1..256`).
