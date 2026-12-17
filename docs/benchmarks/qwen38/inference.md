<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.8-Flash-Next — Stage 2: Standalone vLLM Inference (`TP=4 / EP=4`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | **Inference** | [SFT](sft.md) | [RL](rl.md).
Unified runtime pins live in [`docs/environment.md`](../../environment.md);
CLI reproduction commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).

---

## 1. Latest Standalone vLLM `quick` + `long32k` (BF16 & FP8 W8A8, `TP=4`, `release baseline v0.1.0a0-rc`, `2026-12-07/08`)

Measured on `4x NVIDIA B200` (`rl_v32`, untouched `vLLM 0.32.0`, `TP=4 / EP=4`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `ignore_eos=True`, `--check-zero-ulp`; archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json); wall ratio `= T_invariant / T_stock`, `< 1.0` faster):

| Suite & Case (`B / P / G`) | Stock Steady (`wall_s` / `gen tok/s`) | Inv BF16 Steady (`wall_s` / `gen tok/s` / ratio) | **Inv FP8 Steady (`wall_s` / `gen tok/s` / ratio)** | Ragged `stock` / `inv` / **`inv_fp8`** (`gen tok/s`) | `0-ULP` (`BF16` / `FP8`) |
| --- | ---: | ---: | ---: | ---: | --- |
| `quick` `bs96_p256_g256` | `3.746s` / `6,559.8` | `3.805s` / `6,459.4` (`1.0155x`, `+1.55%`) | **`3.231s` / `7,607.4` (`0.8623x`, `-13.77%`)** | `4,967.0` / `4,921.4` / **`5,728.6`** (`0.8670x`) | **PASS** / **PASS** (`0/1,024`) |
| `quick` `bs64_p512_g4096` | `50.938s` / `5,146.3` | **`49.842s` / `5,259.5` (`0.9785x`, `-2.15%`)** | **`41.112s` / `6,376.4` (`0.8071x`, `-19.29%`)** | `3,954.4` / `3,825.9` / **`4,433.1`** (`0.8920x`) | **PASS** / **PASS** (`0/16,384`) |
| `long32k` `bs96_p256_g256` | `3.768s` / `6,521.6` | `3.844s` / `6,393.0` (`1.0201x`, `+2.01%`) | **`3.227s` / `7,616.6` (`0.8562x`, `-14.38%`)** | `5,014.6` / `4,919.5` / **`5,715.7`** (`0.8773x`) | **PASS** / **PASS** (`0/1,024`) |
| `long32k` `bs64_p512_g4096` | `48.811s` / `5,370.6` | `49.983s` / `5,244.7` (`1.0240x`, `+2.40%`) | **`41.043s` / `6,387.1` (`0.8408x`, `-15.92%`)** | `4,004.4` / `3,827.5` / **`4,467.2`** (`0.8964x`) | **PASS** / **PASS** (`0/16,384`) |
| `long32k` `bs32_p512_g16384` | `154.475s` / `3,394.0` | `164.169s` / `3,193.6` (`1.0628x`, `+6.28%`) | **`139.676s` / `3,753.6` (`0.9042x`, `-9.58%`)** | `2,618.9` / `2,295.1` / `2,453.4` (`1.0675x`) | **PASS** / **PASS** (`0/65,536`) |
| `long32k` `bs16_p512_g32768` | `245.349s` / `2,136.9` | `278.264s` / `1,884.1` (`1.1342x`, `+13.42%`) | `255.041s` / `2,055.7` (`1.0395x`, `+3.95%`) | `1,482.8` / `1,287.9` / `1,345.6` (`1.1020x`) | **PASS** / **PASS** (`0/131,072`) |

- **First full `long32k` `TP=4` receipts (`12/12` quick+long32k cases `0-ULP` PASS, `0 / 462,848` combined bit diffs; `0 / 428,032` on `long32k`):** `invariant_fp8` beats stock native BF16 on steady latency through **`16K`** (`-14.38%` `bs96`, `-15.92%` `4K`, **`-9.58%` `16K`**) and stays within `+3.95%` at `32K` (`quick` `bs96` also improved `3.574s -> 3.231s`, `+15.97%` gen tok/s vs stock; `quick` `4K` `41.778s -> 41.112s`, `+23.90%`). `invariant` BF16 holds within `+1.55%..+2.40%` on `bs96`/`4K` (beating stock `-2.15%` on `quick 4K`) with long-context `16K/32K` decode scaling (`+6.28% / +13.42%` steady) identified as the remaining BF16 vLLM target.

---

## 2. Historical Standalone vLLM `--suite quick` (`4xB200`, `TP=4 / EP=4`, `2026-11-29..12-03`)

Measured on `4x NVIDIA B200` (`rl_v32`, `vLLM 0.32.0`, `VLLM_COMPILE` `mode=3` +
`FULL_AND_PIECEWISE` CUDA Graphs, `ignore_eos=True`, `--suite quick --tensor-parallel-size 4 --check-zero-ulp`,
`invariant` at `pre-release 2026-11-29` `/tmp/vllm_20261129_q38_1a_inv.json` and `pre-release 2026-11-27` `/tmp/vllm_20261127_q38_inv.json` vs `native` at `pre-release 2026-11-25` `/tmp/vllm_20261125_q38_native.json`):

| Case (`B / P / G`) | Native wall (s) | Inv `pre-release 2026-11-27` wall (s) | Inv `pre-release 2026-11-29` wall (s) | Native gen tok/s | Inv `pre-release 2026-11-29` gen tok/s | Overhead % | Ragged Inv `pre-release 2026-11-29` wall / tok/s | `B=1 == B=N` `0-ULP` | Artifacts |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- | --- |
| `bs96_p256_g256` | `3.721` | `4.412` | **`4.376`** | `6,604.6` | **`5,615.9`** | `+17.60%` | `3.543s` / `4,335.1` | **PASS** | `/tmp/vllm_20261129_q38_1a_inv.json` |
| `bs64_p512_g4096` | `50.448` | `52.137` | **`52.078`** | `5,196.3` | **`5,033.7`** | **`+3.23%`** | **`42.743s` / `3,833.2`** (`-1.443s`) | **PASS** | `/tmp/vllm_20261129_q38_1a_inv.json` |
| `bs96_p256_g256` (Causal-WY + batched `need_prev_finals`) | `3.730` | `4.376` (`1a`) | **`4.221`** | `6,588.4` | **`5,822.9`** | `+13.16%` | **`3.376s` / `4,550.3`** (`+9.86%`) | **PASS** | `/tmp/vllm_20261129_q38_batched_prev_inv.json` |
| `bs64_p512_g4096` (Causal-WY + GEMM tails) | `50.040` | `52.078` (`1a`) | `52.177` | `5,238.7` | `5,024.1` | `+4.27%` | `44.326s` / `3,696.2` | **PASS** | `/tmp/vllm_20261129_q38_batched_prev_inv.json` |
| `bs96_p256_g256` (chunked prefill + 3→2 MambaSpec + host fast-path) | `3.730` | `4.221` | **`3.902`** | `6,588.4` | **`6,298.0`** | **`+4.61%`** | **`3.185s` / `4,822.5`** (`+3.64%`) | **PASS** | `/tmp/vllm_20261202_q38_cp_inv.json` |
| `bs64_p512_g4096` (chunked prefill + 3→2 MambaSpec + host fast-path) | `50.040` | `52.177` | **`49.220`** | `5,238.7` | **`5,325.9`** | **`-1.64%`** (`0.9836x`) | **`41.607s` / `3,937.8`** (`+1.76%`) | **PASS** | `/tmp/vllm_20261202_q38_cp_inv.json` |
| `bs96_p256_g256` (`2026-12-03`, V2 shared + 0 `tbik_tree` + 216x sync fix) | `3.730` | `3.902` | **`3.784`** | `6,588.4` | **`6,494.1`** | **`+1.45%`** (`-118 ms`) | **`3.122s` / `4,920.3`** (`-63 ms`) | **PASS** (`0 / 1,024`) | `/tmp/vllm_20261203_q38_v2_clean.json` |
| `bs64_p512_g4096` (`2026-12-03`, V2 shared + 0 `tbik_tree` + 216x sync fix) | `50.040` | `49.220` | **`49.698`** | `5,238.7` | **`5,274.7`** | **`-0.68%`** (`0.9932x`) | `42.795s` / `3,828.5` | **PASS** (`0 / 16,384`) | `/tmp/vllm_20261203_q38_v2_clean.json` |

- **`2026-12-03` (Untouched `vLLM 0.32.0` wheel + V2 shared GDN prefill `step_shared` sync removal):** Retired the C++ `tbik_tree` patch cleanly (`TP=4` runs untouched wheel over `SymmetricMemory` NVLink P2P) and eliminated the `216×` per-layer prefill `cudaStreamSynchronize`, cutting `bs96_p256_g256` by **`-118 ms`** (`3.902s -> 3.784s`, ragged `3.185s -> 3.122s`), narrowing overhead vs stock native to **`+1.45%`**, while `bs64_p512_g4096` remains faster than native (`-0.68%`, `0 / 16,384` `0-ULP`).
- **`2026-11-29` (Single-launch 3-slot pipelined `SymmP2P` `protocol=3` + vectorized 64-bit PLE prefix copy):** Cut `M=16384` TP4 AllReduce **`2.20x`** (`522.7 -> 237.7 us`, `529.4 GB/s`, `1.01x` vs NCCL), PLE prefix copy **`30.2x`** (`2.583 -> 0.085 ms`), TTFT **`-27.6 to -44.2 ms`** (`-4.3%..-4.6%`), and ragged `4K` **`-1.443s` (`-3.3%`)** with `0` extra HBM and `0-ULP PASS`.

---

## 3. Opt-In FP8 W8A8 (`0-ULP`) Standalone vLLM `--suite quick` (`4xB200`, `TP=4 / EP=4`, `2026-12-02`)

Same-commit apples-to-apples comparison on `4x NVIDIA B200` (`feat/qwen38-fp8-w8a8`, `tools/bench_vllm_standalone.py --model-profile qwen38 --suite quick --tensor-parallel-size 4 --check-zero-ulp --gpu-memory-utilization 0.75`):

| Case (`B / P / G`) | `invariant` BF16 Steady (wall / tok/s) | Before-Opt `invariant_fp8` Steady | Wave 1 `invariant_fp8` Steady | **Wave 2 `invariant_fp8` Steady** | vs `invariant` BF16 | vs Native BF16 | Ragged (`Wave 2 FP8` vs `invariant`) | `B=1 == B=N` `0-ULP` |
| --- | --- | --- | --- | --- | ---: | ---: | --- | --- |
| `bs96_p256_g256` | `4.224s` / `5,817.7` | `6.376s` / `3,854.6` | `3.695s` / `6,650.3` | **`3.574s` / `6,876.4`** | **`+18.2%`** | **`+4.1%` faster** (`3.721s`) | **`2.821s` / `5,444.2`** vs `3.356s` (`+19.0%`) | **PASS** (`0 / 1,024`) |
| `bs64_p512_g4096` | `52.260s` / `5,016.1` | `46.126s` / `5,683.2` | `45.477s` / `5,764.3` | **`41.778s` / `6,274.7`** | **`+25.1%`** | **`+20.8%` faster** (`50.448s`) | **`37.277s` / `4,395.2`** vs `44.535s` (`+19.5%`) | **PASS** (`0 / 16,384`) |

- **Rollout HBM & Sleep/Wake Parity (`gpu_memory_utilization=0.6`, `cpu_offload_params=["ngram_embedding"]`):** Single-copy fixed-address FP8 buffers reduced per-replica model weights on GPU to **`32.75 GiB/GPU`** (`31.1s` load) leaving `67.21 GiB/GPU` KV cache; `sleep(level=1)` freed `99.42 GiB`, `wake_up()` took `1.62s`, and `B=1 == B=4` (`192/192` tokens) remained **`0` bit mismatches** (`0-ULP`).
- **4-GPU Operator Speedups (`EP=4 / TP=4` Wave 2 vs Wave 1 & BF16):** Rollout `EP=4` MoE (`+P2P`, CUDA Graph) improved to **`0.131 / 0.140 / 0.162 ms`** at `M=64/96/256` (**`1.59x–1.67x` faster than BF16**, down from `0.161 / 0.172 / 0.192 ms` Wave 1) and `0.432 / 0.570 ms` eager at `M=1024/4096` (**`1.55x / 1.33x`** BF16); Training `EP=4` MoE improved to **`1.152 / 1.492 / 2.046 / 3.354 ms`** fwd and `2.025 / 2.978 / 4.507 / 7.538 ms` F+B at `T/rank=1024/4096/8192/16384` (**`1.065x` fwd BF16 at `16K`**, `2.04x` vs pre-optimization); Training `TP=4` QSA `o_proj` eliminated the `M>6144` cliff (`0.064 / 0.090 / 0.137 / 0.250 ms` fwd at `M=1024/4096/8192/16384` = **`1.15x–1.33x` BF16 at `>=4K`**, `4.82x–7.22x` vs pre-optimization).

---

## 4. Historical Stacked Reference & Bottleneck Diagnosis

Measured in pre-release history (3-protocol PDL `SymmetricMemory` P2P AllReduce v3, 86 calibrated SM100 CuTe/DeepGEMM projections, and `BLNHC` QSA decode):

| Case (`B / P / G`) | Stock wall (s) | Inv wall (s) | Stock gen tok/s | Inv gen tok/s | Overhead % | Ragged Inv gen tok/s | `B=1 == B=N` `0-ULP` | Artifact |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- | --- |
| `bs96_p256_g256` | `3.722` | `4.424` | `6,602.2` | `5,554.7` | `+18.86%` | `4,320.2` | **PASS** (`0 / 1,024`) | `/tmp/bench_qwen38_e2e_stacked_61c4b77.json` |
| `bs64_p512_g4096` | `50.118` | `50.813` | `5,230.5` | `5,159.0` | **`+1.39%`** | `3,848.8` | **PASS** (`0 / 16,384`) | `/tmp/bench_qwen38_e2e_stacked_61c4b77.json` |

### Key Takeaways

- **Exact `0-ULP` parity across `TP=4 / EP=4`:** `0` token-ID mismatches and `0 / 17,408` FP32 logprob bit mismatches (`B=1` vs `B=N`) on `pre-release`, `pre-release 2026-11-25`, and `pre-release 2026-11-26`, matching canonical `TP=1` / `EP=1` training arithmetic without external NVSHMEM.
- **`bs96` short-gen overhead (`+15.68%` on `pre-release 2026-11-25`, `+19.13%` on `pre-release 2026-11-26`, `+18.52%` on `pre-release 2026-11-27`):** Although `M=256` decode GEMMs (`o_projection` `1.803x -> 1.069x`, `gated_residual` max `1.383x -> 1.190x`), `moe_infer` `M=4K/8K`, and `qsa` `L=1024` (`2.30x -> 0.850x` at `pre-release 2026-11-27`) are improved/closed at the kernel boundary ([qwen38/kernel.md](kernel.md)), short-gen `bs96` still carries residual GEMM/MoE tails (`o_projection` `M=1024` `1.162x`, `gr_up` `M=128/256` `1.190x/1.173x`, `moe_infer` `M=1K/4K` `1.04x–1.06x`).
- **RL-regime `4K` throughput (`+3.53%` on `pre-release 2026-11-26`, `+3.26%` on `pre-release 2026-11-25`, `+1.39%` on `pre-release`):** Down from `+19.49%` pre-optimization via `BLNHC` QSA decode, 3-protocol PDL AllReduce v3, and `VLLM_COMPILE` `mode=3` + `FULL_AND_PIECEWISE`.
