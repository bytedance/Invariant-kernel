<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# GLM-5.3 (744B) — Stage 1: Kernel vs OSS & SM100 Qualification

Per-stage navigation: [Overview](../README.md) | **Kernel** | [Inference](inference.md) | [SFT](sft.md) | [RL](rl.md).
Implementation contract lives in [`docs/implementation/glm5.md`](../../implementation/glm5.md);
retained kernel optimization details live in [`docs/optimizations/attention.md`](../../optimizations/attention.md),
[`docs/optimizations/moe_and_ep.md`](../../optimizations/moe_and_ep.md), and
[`docs/optimizations/norms_rope_head.md`](../../optimizations/norms_rope_head.md);
archived onboarding receipts live in `experiments/2026-12-02_glm53_onboarding_and_rl/report.md`
and certified Pure-FP8 training/RL records live in `experiments/2026-12-06_glm5_pure_fp8/summary.md`.

---

## 1. Model Geometry & Operator Scope (`B200 SM100`)

`GlmMoeDsaForCausalLM` (`model_type="glm_moe_dsa"`, slug `glm5`) targets `NVIDIA B200 (SM100)`
in both BF16 (`invariant_veomni`) and primary FP8 W8A8 (`invariant_veomni_fp8`, `float8_e4m3fn`
`1x128` act / `128x128` weight with packed `INT32` UE8M0 scales, BF16 KV cache, and Pure-FP8 SM100
dense/MoE/Sparse-MLA backward with backward-only `FP8_BWD_SCALE_FLOOR = 1e-12` at `pre-release`):

- **Full 744B geometry:** `78L` (`3` dense MLP + `75` sparse MoE; `21` full Lightning Indexer + `57` shared `IndexShare`), `E=256, K=8` routed + shared expert, `H=6144`, MLA+DSA (`64` query heads, `qk_nope_head_dim=192`, `qk_rope_head_dim=64`, `kv_lora_rank=512`, `v_head_dim=256`, `D_qk=576 / D_v=512`, `topk=2048`), `V=154880`, `rope_theta=8000000`, active linear/conv params **`41.2493B`** (`41,249,341,440` excl. `embed_tokens`).
- **Tier-B 7L geometry (`GLM-5.3-tiny-tierB`, `42.6B`):** `7L` (`4` full Lightning Indexer + `3` shared `IndexShare`), same hidden/head/expert dimensions, active params **`5.1405B`** (`5,140,512,768`).
- **GPU Unit Suites:** [`tests/kernels/test_glm5_common_prereqs.py`](../../../tests/kernels/test_glm5_common_prereqs.py), [`tests/kernels/test_glm5_indexer.py`](../../../tests/kernels/test_glm5_indexer.py), [`tests/kernels/test_glm5_router_rope.py`](../../../tests/kernels/test_glm5_router_rope.py), [`tests/kernels/test_glm5_sparse_mla.py`](../../../tests/kernels/test_glm5_sparse_mla.py), [`tests/kernels/test_fp8_backward_sm100.py`](../../../tests/kernels/test_fp8_backward_sm100.py), [`tests/kernels/test_fp8_moe_backward_sm100.py`](../../../tests/kernels/test_fp8_moe_backward_sm100.py), [`tests/trainer/test_glm5_fp8_ep.py`](../../../tests/trainer/test_glm5_fp8_ep.py), [`tests/trainer/test_glm5_fsdp_fp8_allgather.py`](../../../tests/trainer/test_glm5_fsdp_fp8_allgather.py).

---

## 2. SM100 Kernel Optimization & Roofline Highlights (`2026-12-02` / `2026-12-06`)

| Operator Family | Module | Headline Speedup / Roofline (B200 SM100) | `0-ULP` Parity |
| --- | --- | --- | --- |
| Sparse MLA Forward v5 (`D_qk=576 / D_v=512`, `topk=2048`) | `src/invariant_kernel/kernels/glm5/sparse_mla.py` | **`0.589x`** cuDNN (`T=512`), **`0.798x`** (`T=2048`), **`1.012x`** (`T=4096`, **`5.58x`** vs Triton), **`1.091x`** (`T=8192`); paged decode **`1.15–1.43x`** vs v4 | Exact `0-ULP` |
| Pure-FP8 CuTe Sparse MLA Backward + `uint16` Indexer Skip (`2026-12-06`) | `src/invariant_kernel/kernels/glm5/sparse_mla.py` | **`67 ms/L`** (`87.5%` L2 floor), Pass-2 FP8 recompute + `uint16` `topk_indices` skip cuts `32×B200` `MLA/DSA` GPU time **`-19.6%`** (`12.38s -> 9.96s`) & kernel calls **`-78.6%`** | Forward `0-ULP` (Pass-1 `topk_ids` cached) |
| Fused MLA `absorb_q` / `project_v` | `src/invariant_kernel/kernels/glm5/sparse_mla.py` | **`2.04–3.15x`** (`82–84%` HBM3e SOL, `835–985 TFLOP/s`), **`-1.07 GiB`** backward HBM | Exact `0-ULP` |
| NoAux-TC Router, `weights_proj`, Interleaved RoPE | `src/invariant_kernel/kernels/glm5/router_rope.py` | Router bwd **`20.42x`** (`954 TFLOP/s`), fwd **`5.48x`** (`11.0x` across 75L); `weights_proj` **`7.25x`**; RoPE **`2.33x`** (`88%` HBM3e) | Exact `0-ULP` |
| Lightning Indexer (`IndexShare`, `topk=2048`) | `src/invariant_kernel/kernels/glm5/indexer.py` | Contiguous **`1.75x`** (`1,141 TFLOP/s`), paged decode **`2.11–2.43x`** (`88%` HBM3e) | Exact `0-ULP` |
| Small-M PDL FP8 W8A8 MoE Decode | `src/invariant_kernel/kernels/common/fp8/moe.py`, `src/invariant_kernel/kernels/common/fp8/small_m_cute.py` | **`95.8%`** HBM3e SOL, eliminates DeepGEMM JIT cold spike (`7.3x` steady recovery on `TP=8`) | Exact `0-ULP` |
| Pure-FP8 Dense & MoE Backward (`2026-12-06`, `pre-release`) | `src/invariant_kernel/kernels/common/fp8/backward.py`, `src/invariant_kernel/kernels/common/fp8/moe_backward.py` | Cuts `32×B200` `GEMM` GPU time **`-28.2%`** (`16.63s -> 11.93s`) via zero-transpose NN `dgrad`, fused `dSwiGLU` + `fc1` reuse, and backward-only `FP8_BWD_SCALE_FLOOR = 1e-12` | Forward `0-ULP` untouched (`1e-4`) |
| Canonical `TP=8 + EP=8` Binary-Tree Replay | `src/invariant_kernel/kernels/glm5/ep_tree.py` | **`0 / 227,328`** bit diffs (`max_abs=0.0`) vs 8 independent EP rank shards; Pure-FP8 SM100 bwd on `invariant_veomni_fp8` | Exact `0-ULP` |
| 4-Wave FP8/INT8-`dx` `cluster=(2,1,1)` EP `SymmP2P` + Ray `_PosixVmmSymmHandle` (`2026-12-06`, `pre-release`) | `src/invariant_kernel/kernels/common/moe/ep_all2all.py`, `src/invariant_kernel/kernels/common/dist_p2p.py` | Cuts `32×B200` `EP P2P` GPU time **`-34.6%`** (`15.92s -> 10.41s`); live 8-rank Ray-CVD `EP=8` `T=65,536` steady **`127.75 ms`** (`42.59 GiB`, `0` diff bits); `dx` `Inf`/`NaN` guard | Exact `0-ULP` (`EP=8 == EP=1`) |

---

## 3. Kernel Benchmark Campaign Results (`--tier fast`, `v0.1.0a0-rc`, `2026-12-07`)

Configured in [`tools/kernel_benchmark/campaigns/glm5.toml`](../../../tools/kernel_benchmark/campaigns/glm5.toml)
(unified Python `3.12` `rl_v32` environment; methodology in [`docs/runbooks/kernel-benchmark-campaign.md`](../../runbooks/kernel-benchmark-campaign.md); archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json); `ratio = T_invariant / T_baseline` `< 1.0` faster; 1-round L0 `--tier fast` diagnostics):

| Family (`v0.1.0a0-rc`, `--tier fast`) | Baseline(s) | Done (`Fail/NA`) | Strict `<= 1.00` | Lat OK (`<= 1.015` / `+0.30 us`) | Peak Mem OK | Dual OK | `> 1.03x` | Ratio `min / med / gm / max` |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `glm5_rms_norm` | Liger (`143/144`, `99.3%`) / QuACK (`103/144`, `71.5%`) | `288` (`0/0`) | `230/288` (`79.9%`) | `246/288` (`85.4%`) | **`288/288` (`100.0%`)** | `246/288` (`85.4%`) | `46` | `0.1074 / 0.8416 / 0.7197 / 1.3009` |
| `glm5_selected_head` | Liger (`48/48`) / QuACK (`0/48` upstream bug*) | `48` (`48*/0`) | `28/48` (`58.3%`) | `31/48` (`64.6%`) | `41/48` (`85.4%`) | `25/48` (`52.1%`) | `21` | `0.0659 / 1.0112 / 0.7498 / 1.2171` |
| **Total (`2/2` enabled)** | — | **`336` (`48*/0`)** | **`258/336` (`76.79%`)** | **`277/336` (`82.44%`)** | **`329/336` (`97.92%`)** | **`271/336` (`80.65%`)** | **`67`** | — |

- **\*Root cause of `glm5_selected_head` vs `quack_fused_ce` (`0/48` failed) — 100% upstream `quack 0.6.5` bug:** Candidate `glm5_selected_head` passes full-output fidelity `48/48` against `liger_fused_ce` (`lp` mae `1.53e-7`, `cos = 1.0`, `0` NaNs) and matches FP32 reference identically. Against `quack_fused_ce`, `HeadFamilyBase.run_quack_chunked` calls `cross_entropy_fwd_out(..., dx=None)` (`online_softmax=True`, `quack/cross_entropy.py:299`); on `V=154880` (`cluster_n=16`, `tiler_mn=(1, 10240)`), CTA 15 has only `1,280` valid columns so warps `5–7` are 100% `-inf` and `online_softmax_reduce` (`quack/reduce.py:282-290`) computes `exp2((-inf) - (-inf)) = NaN`, poisoning 100% of `quack_fused_ce` outputs (`dx != None` 2-pass max yields `0` NaNs, `mae = 2.38e-7`, `cos = 1.0`; see operational notes).
- **New optimization targets exposed on `v0.1.0a0-rc`:** `glm5_rms_norm` `hidden` (`width=6144`) vs `quack_rms` misses all `40/40` prefill cells (`1.046x–1.301x`, worst `B` `M=327680` `1.3009x`; `liger_rms` passes `143/144 = 99.31%`), and `glm5_selected_head` vs `liger_fused_ce` has `17` prefill `lat_fail` cells (`1.032x–1.217x`).
- **Standalone FP8 W8A8 adapters:** `tools.kernel_benchmark.fp8_linear` and `tools.kernel_benchmark.fp8_moe` both accept `model="glm5"` shapes.
- **Custom MLA/DSA campaign families** (`glm5_indexer`, `glm5_sparse_mla`, `glm5_rope`, `glm5_moe_route`, `glm5_linear`, `glm5_moe`) remain `enabled = false` in `glm5.toml` pending dedicated campaign adapter registration; kernel-boundary verification for those operators is covered directly by the dedicated GPU unit/roofline suites in Section 2.
