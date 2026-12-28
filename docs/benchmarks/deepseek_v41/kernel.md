<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# DeepSeek-V4.1-Flash — Stage 1: Kernel vs OSS & SM100 Qualification

Per-stage navigation: [Overview](../README.md) | **Kernel** | [Inference](inference.md) | [SFT](sft.md) | [RL](rl.md).
Implementation contract lives in [`docs/implementation/deepseek_v41.md`](../../implementation/deepseek_v41.md)
and onboarding authorization + full-40L Gate-2 verdict in
Decision 0022;
campaign methodology and stopping criteria live in
[`docs/runbooks/kernel-benchmark-campaign.md`](../../runbooks/kernel-benchmark-campaign.md)
and [`docs/runbooks/sm100-roofline-stopping-criteria.md`](../../runbooks/sm100-roofline-stopping-criteria.md).

---

## 1. Model Geometry & SM100 Kernel Scope (`B200 SM100`)

`DeepSeek-V4.1-Flash` (`deepseek-ai/DeepSeek-V4.1-Flash-1214`, slug `deepseek_v41`) targets
`NVIDIA B200 (SM100)` on the unified Python `3.12` vLLM `0.35.0` + VeOmni + TileLang runtime
in both BF16 (`invariant_veomni`) and primary Pure-FP8 W8A8 UE8M0 (`invariant_veomni_fp8`,
`1x128` act / `128x128` weight, BF16 KV cache, SM100 FP8 backward):

- **Full 40L geometry:** `40` decoder layers (`2` SWA-only layers `0..1` + `38` CSA2 compressed +
  SWA layers `2..39`; all `40` layers are MoE with `E=384, K=6, I=2304, swiglu_limit=10.0` routed
  + `1` shared expert `I=2304`), `H=5120`, `V=129,280`, `RMSNorm eps=1e-20` across widths
  `5120` (`hidden`), `1280` (`q_norm`), `512` (`kv_norm`), and `128` (`index_k_norm`),
  4-stream manifold Hyper-Connections (`mHC`, `80` sites, `20`-iter Sinkhorn), `Engram` gated
  memory (layers `1, 14`), Dual Interleaved RoPE-64 + inverse attention-output RoPE, Softmax-Gated
  Compressor (`ratio=2`/`1`), Two-Level Lightning Indexer (`H=32, D=128, topk=512`), CSA2 Sparse
  MQA (`H=64` full / `H=8` `TP=8`, `D=512`, `K_sel=640`/`128`), and frozen 32L 2D-RoPE ViT
  (`D=1024, 16H, head_dim=64`) + trainable Aligner.
- **Stage-1 SM100 GPU Qualification Suites:**
  - [`tests/kernels/test_deepseek_v41_sparse_mqa.py`](../../../tests/kernels/test_deepseek_v41_sparse_mqa.py):
    CSA2 Sparse MQA + SWA (`0-ULP` P/D/F + Pure-FP8 backward + grouped `wo_a` + canonical tree `wo_b`).
  - [`tests/kernels/test_deepseek_v41_indexer.py`](../../../tests/kernels/test_deepseek_v41_indexer.py):
    Two-Level Lightning Indexer (Level-1, Level-2 block-filtered, paged decode, student KL backward) +
    Softmax-Gated Compressor.
  - [`tests/kernels/test_deepseek_v41_mhc_engram_vision.py`](../../../tests/kernels/test_deepseek_v41_mhc_engram_vision.py):
    4-stream `mHC` (`mixes`, `pre_collapse`, `post_expand`), `Engram` signed-sqrt gate, ViT 2D RoPE + Aligner.
  - [`tests/kernels/test_deepseek_v41_moe_router.py`](../../../tests/kernels/test_deepseek_v41_moe_router.py):
    Dual Interleaved RoPE-64 (`fwd` + `inverse` + backward), VL-aware `sqrt(softplus)` Top-6 Router
    (`noaux_tc`, `bias_vl`, CUDA Graph), Pure-FP8 `swiglu_limit=10.0` + `K=6` MoE (`ep_tree_leaves=8`
    and `ep_tree_leaves=0` direct combine — `ep_tree_leaves=0` GPU verified `25.50s`), and real 2-GPU `EP=2` `SymmP2P` `0-ULP` parity (`7/7` PASS).
  - [`tests/contracts/test_kernel_realism_contracts.py`](../../../tests/contracts/test_kernel_realism_contracts.py) (`-m full`):
    Cross-model GPU realism & skewed/empty-expert cliff suite **`10/10` PASS** (`139.18s` on B200).
  - [`src/invariant_kernel/kernels/common/rms_norm.py`](../../../src/invariant_kernel/kernels/common/rms_norm.py):
    Extended `SM100_RMS_NORM_WIDTHS` with `(1280, 5120)` for DeepSeek-V4.1 `q_norm` and `hidden`
    (`0-ULP` forward `m=1, 17, 129, 1025` vs `4097` and FP64 backward `cos >= 0.999998` at `eps=1e-20`).

---

## 2. SM100 Precompile Coverage (`tools/precompile_kernels.py --model deepseek_v41`)

Verified on `1x NVIDIA B200` (`7/7` suites PASS, `242` CuTe AOT `.o` binaries / `23.19 MiB`,
`54` DeepGEMM JIT artifacts, `809` Triton cache entries, `7.98s` warm verification):

| Precompile Suite | Warm Time | Compiled Kernels / Geometry |
| --- | ---: | --- |
| `deepseek_v41.linear` | `4.24 s` | `11` DeepGEMM BF16 shapes (`V=129280`, `TP=8` `16160`, `H=5120`, `wo_b`, shared MLP) + FP8 linear + `96` P2P AllReduce variants |
| `deepseek_v41.moe` | `0.55 s` | `E_local=48, K=6, H=5120, I=2304, swiglu_limit=10.0`, CuTe small-M configs `((8,6),(16,6),(32,5))` + `cluster2 (8,10)` + FP8 backward |
| `deepseek_v41.norm_rope_router` | `0.57 s` | SM100 RMSNorm widths `[5120, 1280, 512, 128]` (`eps=1e-20`), Dual RoPE-64 (`fwd`+`inv`), VL Top-6 Router (`E=384`) |
| `deepseek_v41.sparse_mqa` | `0.16 s` | `23` CuTe AOT kernels (`12` MQA fwd modes, `mqa_merge`, `mqa_bwd_fp8`, `woa_lean_{8..64}`, `woa_quack_*`, `woa_fp8_tquant`, `woa_untranspose`) |
| `deepseek_v41.indexer` | `0.33 s` | `28` CuTe AOT kernels (Level-1, Level-2 filtered, paged decode, student KL backward) + Compressor |
| `deepseek_v41.mhc_engram_vision` | `0.41 s` | 4-stream `mHC` (`mixes`/`pre_collapse`/`post_expand`), `Engram` gate (`H=5120`), ViT (`D=1024, 16H`) + Aligner |
| `deepseek_v41.logprob` | `1.72 s` | `V=129280` split-tile `0-ULP` selected log-prob forward + `selected_logprob_logits_vjp_fast` / `tempered_vjp_fast` / `first_order_vjp` |

---

## 3. Kernel Benchmark Campaign (`--tier fast` & `--canary-plus1` — **9/9 Families Complete on B200**)

Configured in [`tools/kernel_benchmark/campaigns/deepseek_v41.toml`](../../../tools/kernel_benchmark/campaigns/deepseek_v41.toml)
with all **9/9 families enabled** (`rms_norm`, `selected_head`, `sparse_mqa`, `indexer`, `mhc`,
`engram`, `rope`, `moe_route`, `moe`). Both `--tier fast` (`786/786` runnable `diagnostic_complete`,
`0` failed, `+20` declared `not_applicable` = `806/806` full coverage) and `--canary-plus1`
(`9/9` families, `60/60` pairs `<= 1.0751x` vs `1.25x` gate) passed on `NVIDIA B200 (SM100)`.

> **Scope & convention:** `ratio = T_invariant / T_baseline` (`< 1.0` means faster). All metrics
> below are transcribed verbatim from immutable raw `report.json` / `canary_plus1_report.json`
> artifacts (1-round L0 `--tier fast` synthetic kernel diagnostics, not E2E or Gate 1/2 evidence;
> no A/A or known-2x controls run in L0 fast-probe).

### 3.1 Complete 9/9 Families Scorecard (`B200 SM100`, `--tier fast`, Controls: None in L0 Fast-Probe)

| Family (`--tier fast`) | Baseline (`package`) | Coverage (`Done/Req`, `Fail`, `NA`) | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.30 us`) | Peak Mem OK | Dual OK | `> 1.03x` | Ratio `min / med / gm / max` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `deepseek_v41_rms_norm` | `liger_rms` (`liger-kernel 0.8.5`) | `144/144` (`0`, `0`) | `137/144` (`95.14%`) | **`144/144` (`100.00%`)** | **`144/144` (`100.00%`)** | **`144/144` (`100.00%`)** | `6` | `0.1135 / 0.8108 / 0.6365 / 1.0851` |
| `deepseek_v41_rms_norm` | `quack_rms` (`quack-kernels 0.6.5`) | `144/144` (`0`, `0`) | `80/144` (`55.56%`) | `85/144` (`59.03%`) | **`144/144` (`100.00%`)** | `85/144` (`59.03%`) | `60` | `0.3472 / 1.0041 / 0.9937 / 1.7282` |
| `deepseek_v41_selected_head` | `liger_fused_ce` (`liger-kernel 0.8.5`) | `32/32` (`0`, `0`) | `25/32` (`78.12%`) | `27/32` (`84.38%`) | `25/32` (`78.12%`) | `20/32` (`62.50%`) | `9` | `0.1001 / 0.9531 / 0.6380 / 1.4754` |
| `deepseek_v41_selected_head` | `quack_fused_ce` (`quack-kernels 0.6.5`) | `32/32` (`0`, `0`) | `7/32` (`21.88%`) | `10/32` (`31.25%`) | **`32/32` (`100.00%`)** | `10/32` (`31.25%`) | `28` | `0.8806 / 1.0909 / 1.1183 / 1.5904` |
| `deepseek_v41_sparse_mqa` | `veomni_tilelang_sparse_mqa` (`tilelang 0.1.12`) | `72/72` (`0`, `6`) | **`72/72` (`100.00%`)** | **`72/72` (`100.00%`)** | **`72/72` (`100.00%`)** | **`72/72` (`100.00%`)** | **`0`** | `0.1791 / 0.4037 / 0.3935 / 0.8609` |
| `deepseek_v41_indexer` | `veomni_tilelang_indexer` (`tilelang 0.1.12`) | `66/66` (`0`, `12`) | **`66/66` (`100.00%`)** | **`66/66` (`100.00%`)** | `61/66` (`92.42%`) | `61/66` (`92.42%`) | **`0`** | `0.0002 / 0.1124 / 0.0380 / 0.6095` |
| `deepseek_v41_mhc` | `veomni_triton_mhc` (`triton 3.8.0`) | `84/84` (`0`, `0`) | **`81/84` (`96.43%`)** | **`83/84` (`98.81%`)** | **`84/84` (`100.00%`)** | **`83/84` (`98.81%`)** | `1` | `0.1755 / 0.3198 / 0.3863 / 1.4609` |
| `deepseek_v41_engram` | `torch_dsv41_engram` (`torch 2.14.0`) | `28/28` (`0`, `0`) | **`28/28` (`100.00%`)** | **`28/28` (`100.00%`)** | **`28/28` (`100.00%`)** | **`28/28` (`100.00%`)** | **`0`** | `0.0562 / 0.0765 / 0.0802 / 0.1961` |
| `deepseek_v41_rope` | `torch_dsv41_rope` (`torch 2.14.0`) | `72/72` (`0`, `0`) | **`72/72` (`100.00%`)** | **`72/72` (`100.00%`)** | **`72/72` (`100.00%`)** | **`72/72` (`100.00%`)** | **`0`** | `0.0341 / 0.0480 / 0.0540 / 0.1377` |
| `deepseek_v41_moe_route` | `torch_dsv41_route` (`torch 2.14.0`) | `56/56` (`0`, `2`) | **`56/56` (`100.00%`)** | **`56/56` (`100.00%`)** | **`56/56` (`100.00%`)** | **`56/56` (`100.00%`)** | **`0`** | `0.0474 / 0.1631 / 0.1501 / 0.6553` |
| `deepseek_v41_moe` | `dsv41_fp8_moe_unclamped` (`swiglu_limit=0.0`) | `56/56` (`0`, `0`) | `44/56` (`78.57%`) | **`56/56` (`100.00%`)** | **`56/56` (`100.00%`)** | **`56/56` (`100.00%`)** | `3` | `0.9750 / 1.0023 / 1.0033 / 1.0569` |
| **Primary Baselines (`9/9`, excl. QuACK)** | — | **`610/610` (`0` fail, `20` NA)** | **`581/610` (`95.25%`)** | **`604/610` (`99.02%`)** | **`598/610` (`98.03%`)** | **`592/610` (`97.05%`)** | `19` | — |
| **Grand Total (`9/9` families, all baselines)** | — | **`786/786` (`0` fail, `20` NA)** | **`668/786` (`84.99%`)** | **`699/786` (`88.93%`)** | **`774/786` (`98.47%`)** | **`687/786` (`87.40%`)** | `107` | — |

### 3.2 Complete 9/9 `+1` Eligibility Canary (`--canary-plus1`, Gate `<= 1.25x`)

Zero silent fallback cliffs across arbitrary non-128-aligned / `+1` lengths on every family (**`9/9` PASS, `60/60` pairs, overall `max = 1.0751x`**):

| Family (`--canary-plus1`) | Pairs Passed | Max `+1 / Base` Ratio | Gate (`<= 1.25x`) |
| --- | ---: | ---: | --- |
| `deepseek_v41_rms_norm` | `6/6` | `1.0353x` | **PASS** |
| `deepseek_v41_selected_head` | `6/6` | `1.0259x` | **PASS** |
| `deepseek_v41_sparse_mqa` | `9/9` | `1.0267x` | **PASS** |
| `deepseek_v41_indexer` | `9/9` | `1.0751x` | **PASS** |
| `deepseek_v41_mhc` | `6/6` | `1.0239x` | **PASS** |
| `deepseek_v41_engram` | `6/6` | `1.0133x` | **PASS** |
| `deepseek_v41_rope` | `6/6` | `1.0469x` | **PASS** |
| `deepseek_v41_moe_route` | `6/6` | `1.0325x` | **PASS** |
| `deepseek_v41_moe` | `6/6` | `1.0033x` | **PASS** |
| **Total (`9/9` families)** | **`60/60`** | **`1.0751x`** | **PASS** |

### 3.3 Per-Instance Breakdown & `candidate_slower` Clusters

- **`deepseek_v41_sparse_mqa` (`72/72` `diagnostic_complete`, `0` slower cells, `100.00%` dual-gate vs VeOmni TileLang):**
  - Beats VeOmni TileLang by **`2.54x` geomean** (`0.3935x`) across all 3 instances with `0` regressions:
    - `csa2_k640` prefill (`24` cells): geomean **`0.2892x`** (**`3.46x` faster**, `0.1791x–0.4180x`; at `L=65536`: `F_inference` `11.10 ms` vs `26.93 ms` [`0.4120x`], `B` `26.88 ms` vs `132.77 ms` [`0.2025x`, **`4.94x` faster**], `F+B` `37.63 ms` vs `159.70 ms` [`0.2356x`, **`4.24x` faster**]).
    - `swa_k128` prefill (`24` cells): geomean **`0.4634x`** (**`2.16x` faster**, `0.3612x–0.6281x`; `F+B L=65536`: `15.55 ms` vs `38.48 ms` [`0.4041x`]).
    - `decode_tp8` (`24` cells, `H_local=8, KV=512..65536`): geomean **`0.4547x`** (**`2.20x` faster**, `0.2616x–0.8609x`; `KV=65536`: `12.03–88.03 us` vs `41.24–102.26 us`).
- **`deepseek_v41_indexer` (`66/66` `diagnostic_complete`, `0` slower cells, `100.00%` strict latency vs VeOmni TileLang):**
  - Beats VeOmni TileLang by **`26.3x` geomean** (`0.0380x`) across all 4 instances:
    - `l1_source` (`12` cells): geomean **`0.1251x`** (**`7.99x` faster**; `L=65536`: `31.61 ms` vs `268.61 ms` [`0.1177x`], `874.8 MiB` vs `1,280.0 MiB`).
    - `l2_filtered` (`12` cells): geomean **`0.2008x`** (**`4.98x` faster**; `L=65536`: `39.35 ms` vs `240.36 ms` [`0.1637x`], `337.2 MiB` vs `656.1 MiB`).
    - `student` (`18` cells): geomean **`0.1600x`** (**`6.25x` faster**; `B L=65536`: `9.18 ms` vs `15.49 ms` [`0.5924x`], `F+B L=65536`: `10.53 ms` vs `56.73 ms` [`0.1857x`] at `696 MiB` vs `38,176 MiB` — **`54.9x` less HBM**).
    - `decode_paged` (`24` cells): geomean **`0.0031x`** (`B=256, KV=65536`: `705.4 us` vs `634.0 ms`, `64.5 MiB` vs `4,192.2 MiB`).
  - Peak-memory note (`61/66` decomposed gate, **`66/66` (`100.00%`)** strict active peak `<= 1.00`): the `5` `student B` cells (`L=4K..65K`) report `saved_state = 8..128 MiB` vs `0 MiB` because candidate exercises autograd `saved_state` while the TileLang `batched_indexer_bwd` baseline is a stateless backward call, yet candidate's total active peak HBM is `0.51x` (`696 MiB` vs `1,360 MiB` at `L=65536`).
- **`deepseek_v41_mhc` (`84/84` `diagnostic_complete`, `cos >= 0.999995` on all outputs & grads):**
  - Beats VeOmni `triton_mhc` by **`2.59x` geomean** (`0.3863x`) across all 3 instances with **`84/84` (`100.00%`)** Peak Memory pass:
    - `mixes` (`28` cells): geomean **`0.3398x`** (`2.94x` faster; `F_inference` `L=65536`: `684.15 us` vs `3,723.68 us` [`0.1837x`, **`5.44x` faster**] at **`12.25 MiB` vs `5,136.00 MiB`** — `419x` lower peak HBM; `F+B` `L=65536`: `2,908.64 us` vs `11,036.90 us` [`0.2635x`] at `2,625 MiB` vs `10,254 MiB`).
    - `post_expand` (`28` cells): geomean **`0.2619x`** (**`3.82x` faster**, `0.2179x–0.3380x`, `28/28` wins).
    - `pre_collapse` (`28` cells): geomean **`0.6475x`** (**`1.54x` faster**, `0.4211x–1.0121x`, `28/28` within `<= 1.015x`).
  - Sole `candidate_slower` cell (`1/84`): `mixes / F_inference / decode / B=1` (`22.57 us` vs `15.45 us`, `+7.12 us`, `1.4609x`); `B=8..256` decode all win (`0.9306x` down to `0.6506x`).
- **`deepseek_v41_engram` (`28/28` `diagnostic_complete`, `100.00%` dual-gate):**
  - Beats PyTorch reference by **`12.5x` geomean** (`0.0802x`, `0.0562x–0.1961x`; prefill `0.0735x`, decode `0.1356x`), `0` regressions.
  - Also uncovered and fixed a universal RL P0 in `src/invariant_kernel/kernels/common/dummy_buf.py` (`get_dummy_out_buf` now exits `torch.inference_mode(False)` and guards `buf.is_inference()` so rollout never taints `_DUMMY_OUT_BUF_CACHE` for subsequent autograd `save_for_backward`).
- **`deepseek_v41_rope` (`72/72` `diagnostic_complete`, `100.00%` dual-gate):**
  - Beats PyTorch FP32 reference by **`18.5x` geomean** (`0.0540x`, `0.0341x–0.1377x`; `fwd` prefill `0.0501x` / decode `0.1155x`; `inv` prefill `0.0486x` / decode `0.1056x`), `0` regressions.
- **`deepseek_v41_moe_route` (`56/56` `diagnostic_complete`, `100.00%` dual-gate):**
  - Beats PyTorch FP32 VL router by **`6.66x` geomean** (`0.1501x`, `0.0474x–0.6553x`; `full_router` prefill `0.1191x` / decode `0.4420x`; `topk` prefill `0.1808x` / decode `0.1536x`), `0` regressions.
- **`deepseek_v41_moe` (`56/56` `diagnostic_complete`, `100.00%` dual-gate):**
  - Isolates `swiglu_limit=10.0` vs `swiglu_limit=0.0` (`E_local=48, K=6, H=5120, I=2304`, Pure-FP8 UE8M0): geomean **`1.0033x`** (`+0.33%` overhead; decode **`0.9993x`**, prefill **`1.0040x`**). All `3` cells with point ratio `> 1.03x` (`65536 uniform` `F_inference` `1.0367x`, `F_training` `1.0301x`, `F+B` `1.0569x`) have 95% CIs spanning `< 1.00` (`[0.985, 1.091]`, `[0.976, 1.087]`, `[0.906, 1.233]`).
- **`deepseek_v41_rms_norm` (`288/288` `diagnostic_complete`, `cos = 1.000000` on all 288 cells):**
  - vs `liger_rms`: **`144/144` (`100.00%`)** dual-gate pass across all 4 widths (`hidden` `5120` geomean `0.9055x`, `q_norm` `1280` `0.6989x`, `kv_norm` `512` `0.4330x`, `index_k_norm` `128` `0.5990x`; best `0.1135x` on `kv_norm B L=131072`). The `6` cells with `ratio > 1.03x` are sub-microsecond decode rows (`2.09–2.68 us`, delta `+0.12..+0.19 us`, within the `+0.30 us` launch-floor guard).
  - vs `quack_rms`: overall geomean **`0.9937x`** (`kv_norm` `0.8173x`, `index_k_norm` `0.8641x`, `q_norm` `1.0981x`, `hidden` `1.2574x`). The `candidate_slower` cluster (`59/144` latency fails) concentrates on wide `hidden` (`H=5120`) and `q_norm` (`H=1280`) prefill (`1.07–1.27x` fwd, `1.47–1.73x` bwd, worst `hidden B L=262144`: `2,568.77 us` vs `1,486.40 us`, `+1,082.37 us`) where `common/rms_norm.py` dispatches Triton wide kernels rather than a dedicated SM100 CuTe `H=5120` backward schedule.
- **`deepseek_v41_selected_head` (`64/64` `diagnostic_complete`, `cos = 1.000000` on all 64 cells, `V=129,280`):**
  - vs `liger_fused_ce`: geomean **`0.6380x`** (`27/32` [`84.38%`] latency acceptable; wins every `B` / `F+B` cell and `decode B=8..256` down to `0.1001x`). The `5` latency-fail cells are `decode B=1` (`306.53 us` vs `207.77 us`, `+98.76 us`, `1.4754x`) and `F_inference`/`F_training` at `L=32K..131K` (`1.1017x–1.1388x`, where fixed `chunk=2048` `0-ULP` DeepGEMM beats Liger HBM by `2x–4x`: `506.5 MiB` vs `2,021.0 MiB` at `L=131072`). The `7` transient-mem cells at `L=1K..16K` reflect the fixed `506 MiB` `chunk=2048` tile plus `1.26 GiB` saved FP32 head weight in training mode (`100%` `tail max_M` pass).
  - vs `quack_fused_ce`: **`32/32` (`100.00%`)** Peak Memory pass (`0.50x` HBM across `L=4K..131K`), geomean **`1.1183x`** (`10/32` latency acceptable). The `22` `candidate_slower` cells are `decode B=1..256` (`1.2118x–1.5904x`, `+64..+116 us`, fixed DeepGEMM tile vs cuBLAS/QuACK) and `F_inference`/`F_training` prefill (`1.0888x–1.2501x`, worst `L=16384`: `17.69 ms` vs `14.15 ms`, `+3.54 ms`), whereas `B`/`F+B` run near parity (`0.8806x–1.08x`).

### 3.4 Post-Stage-2D Wave-1 / Wave-2 / Lever-2 Re-Verification

Targeted `--tier fast` + `--canary-plus1` re-runs after Wave-1 (`pre-release`: `H=128` RMSNorm `>2048` `0-ULP` fix, unified trailing RoPE, `wo_a` HBM trim) and Wave-2 / Lever 2 (`pre-release`: `V=129,280` `sm100_selected` split-tile dispatch, `mHC` single-consumer + `D`-specialized `LDG.128` backward + single-warp `post_bwd` revert):

| Commit & Family | Coverage (`Done/Req`, `Fail`, `NA`) | Lat OK (`<= 1.015` / `+0.30 us`) | Peak Mem OK | `+1` Canary (`<= 1.25x`) | Verified Delta vs Stage-2D Baseline |
| --- | ---: | ---: | ---: | --- | --- |
| `pre-release` `deepseek_v41_sparse_mqa` | `72/72` (`0`, `6`) | **`72/72` (`100.00%`)** | **`72/72` (`100.00%`)** | `9/9` PASS (`max 1.0150x`) | `100%` dual-gate preserved after `wo_a` HBM trim |
| `pre-release` `deepseek_v41_rope` | `72/72` (`0`, `0`) | **`72/72` (`100.00%`)** | **`72/72` (`100.00%`)** | `6/6` PASS (`max 1.0226x`) | `100%` dual-gate preserved after unified trailing RoPE |
| `pre-release` `deepseek_v41_selected_head` | `64/64` (`0`, `0`) | **`41/64` (`64.06%`)** *(vs `37/64`)* | `57/64` (`89.06%`) | `6/6` PASS (`max 1.0424x`) | `quack_fused_ce` `lat_ok` **`10/32 -> 15/32`** (`+5`); decode `B=1` **`306.53 -> 199.24 us` (`1.54×`, `0.9561x` Liger, `0.9999x` QuACK)**; `sm100_selected` kernel **`123.9 -> 14.3 us` (`8.64×`)** |
| `pre-release` `deepseek_v41_mhc` | `84/84` (`0`, `0`) | **`83/84` (`98.81%`)** | **`84/84` (`100.00%`)** | `6/6` PASS (`max 1.0421x`) | `mixes` bwd `1.04–1.28×` faster; `post_expand` bwd `BLOCK_D=1024, nw=4` regression (`1.195 ms` vs `1.047 ms`) caught and reverted to single-warp `512/1` in `pre-release` |
| `pre-release` `deepseek_v41_rms_norm` | `288/288` (`0`, `0`) | `209/288` (`72.57%`) | **`288/288` (`100.00%`)** | `6/6` PASS (`max 1.0135x`) | `liger_rms` `136/144` (`94.44%`), `quack_rms` `73/144`; `H=128` `rows > 2048` `block_r=8, nw=8` `0-ULP` fix (`+1.77 us @65K` vs prior broken warp-split) |

### 3.5 Lever 2A & 2B Standalone SM100 Microbenchmarks (`T=32768`, `1×B200`)

Verified on `1×B200` across [`tests/kernels/test_deepseek_v41_l2_mhc_shared.py`](../../../tests/kernels/test_deepseek_v41_l2_mhc_shared.py) and [`tests/kernels/test_deepseek_v41_l2_mqa_rope.py`](../../../tests/kernels/test_deepseek_v41_l2_mqa_rope.py) (**`21/21` PASS**, strict `0-ULP` forward parity `max_abs=0.0, diff_bits=0`, Gate 2 backward parity):

| Lever & Operator | Before | After | Speedup | Projected 40L Saving (`@32K`) | Mechanism |
| --- | ---: | ---: | ---: | ---: | --- |
| **L2-1** `_mhc_bwd_dx_pre_accum_kernel` (`T=32768`) | `16.141 ms` *(unspecialized `D`)* | **`1.233 ms`** | **`13.1×`** | *(in L2-1 below)* | `do_not_specialize=["M"]` restores `divisible_by_16` `LDG.128` vectorization |
| **L2-1** 4-stream `mHC` 1L Attn+FFN Fwd+Bwd (`T=32768`) | `11.478 ms` | **`9.374 ms`** | **`1.22×`** | **`-84.2 ms / 40L`** | Single-consumer `mhc_sublayer_prepare` + `mhc_post_expand_with_next_x` + fused Sinkhorn bwd |
| **L2-3** `SharedSwiGLU` Clamped (`40L @32K`, P2+Bwd) | `121.9 ms` | **`14.0 ms`** | **`8.73×`** | **`-107.9 ms / 40L`** | Fused `dsv41_shared_clamped_swiglu_{quant_fwd,bwd}` (`7.12×` P2 fwd, `16.70×` bwd) |
| **L2-6** `wq_a + wkv` Dual FP8 Linear (`T=32768`) | `1.398 ms` | **`1.104 ms`** | **`1.27×`** | **`-15.3 ms / 40L`** | `_Dsv41FusedQaKvFp8Fn` shared input quant + in-place `dx_accum` |
| **L2-2** Grouped SM100 FP8 `wo_a` Backward (`G=8, T=32768`) | `4.871 ms` | **`3.612 ms`** | **`1.35×`** | **`-50.4 ms / 40L`** | Single-launch `m_grouped`/`k_grouped` FP8 (`1,217.6 TF/s`) + strided col-quant |
| **L2-4** In-Place Trailing RoPE Backward (`T=32768`) | `0.733 ms` | **`0.138 ms`** | **`5.30×`** | *(+ fused inv-RoPE hook)* | In-place trailing RoPE bwd + fused `sparse_mqa` `apply_inv_rope_cos_sin` |
| **L2-5** Window/TopK Index Hoist (`40L`) | `80` `win_topk` calls | **`1` call** | **`80×` fewer calls** | *(zero host sync)* | Hoisted `win_topk` + weakref `_LAST_TOPK_ALL_BY_DEV` cache |
