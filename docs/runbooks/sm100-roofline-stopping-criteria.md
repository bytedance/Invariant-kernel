<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# B200 (SM100) Kernel Roofline & Stopping-Criteria Guide

When onboarding a new model architecture or custom `0-ULP` operator that has **no open-source baseline** (e.g., GDN `layer_batched_resync`, fused post-attention norm regions, custom QSA/GR glue) — or only a weak unfused PyTorch/Liger baseline — optimizing purely against `cand / base` ratios is misleading. A kernel beating PyTorch by `4.4x` (`ratio = 0.227x`) can still be running at `25%` of B200 HBM3e bandwidth and leaving `3x` wall time on the table, while a kernel trailing a non-invariant baseline at `1.20x` or `3.8x` may already be sitting at `83–88%` of the physical silicon ceiling under its frozen `0-ULP` arithmetic contract.

This runbook establishes **hardware-grounded NVIDIA B200 (SM100) Roofline ceilings, canonical Bytes/FLOPs accounting formulas, and an actionable "When to Stop Optimizing" decision matrix & diagnostic checklist** for zero-baseline and custom-op engineering.

**Evidence scope & provenance.** Reference ceilings and empirical anchors come from B200 benchmark artifacts (`Torch 2.13/2.14+cu130`, `CUDA 13.0/13.1`) under Decision 0006 (cold L2 via `265 MB` FP32 eviction sweep for prefill/training; hot L2 with `>= 4x L2` rotated KV/weight copies for decode). Live per-model kernel measurements live in [`docs/benchmarks/README.md`](../benchmarks/README.md) and [`docs/benchmarks/{gemma4,qwen35,qwen38,qwen4_35b,glm5,inkling2}/kernel.md`](../benchmarks/README.md); campaign protocol lives in [`kernel-benchmark-campaign.md`](kernel-benchmark-campaign.md) and kernel design records live in [`docs/optimizations/`](../optimizations/README.md).

---

## 1. B200 (SM100, 148 SMs) Hardware Roofline Reference

All bandwidth and compute figures in this guide use **decimal SI units** (`1 GB = 10^9 B`, `1 TB/s = 10^12 B/s`, `1 TFLOP/s = 10^12 FLOP/s`) to match NVIDIA B200 hardware specifications and standard Roofline / STREAM reporting.

### 1.1 Hardware Ceilings & Practical Achievable Envelopes

| Hardware Resource | B200 Theoretical Peak | Practical Achievable Ceiling | `% of Peak` Ceiling | Empirical Anchor in `invariant_kernel` |
| --- | ---: | ---: | ---: | --- |
| **HBM3e Memory Bandwidth** | **8.0 TB/s** (`8,000 GB/s`) | **6.8–7.3 TB/s** (STREAM/copy/vectorized) | **85–91%** | Q38 `gr_gate_pdl` `7.12 TB/s` (`89.0%`), Q35 `moe_add_norm` `7.02 TB/s` (`87.8%`), G4 RoPE `7.00 TB/s` (`87.5%`), Q35 Attn Decode `7.18 TB/s` (`89.8%`), Q38 MoE Decode `6.97 TB/s` (`87.1%`) / TRTLLM `7.16 TB/s` (`89.5%`) |
| **BF16 Dense Tensor Core** (`tcgen05` UMMA) | **2,250 TFLOP/s** (`2.25 PFLOP/s`) | **1,500–1,900 TFLOP/s** (large square GEMM)<br>**1,200–1,550 TFLOP/s** (D=256 Full Attn)<br>**1,000–1,300 TFLOP/s** (MoE / LM-Head) | **67–84%** (GEMM)<br>**53–69%** (Attn)<br>**44–58%** (MoE/Head) | Q35 `n2048k4096` `1,703 TFLOP/s` (`75.7%`, cold-L2), G4 `n8192k2816` `1,694 TFLOP/s` (`75.3%`), Q35 Full Attn `32K` `1,385 TFLOP/s` (`61.5%`), G4 MoE `32K` `1,225 TFLOP/s` (`54.4%`) |
| **FP8 W8A8 Dense Tensor Core** (`tcgen05` UMMA, `1x128` UE8M0) | **4,500 TFLOP/s** (`4.50 PFLOP/s`) | **2,700–3,500 TFLOP/s** (large GEMM)<br>**1,800–2,500 TFLOP/s** (large MoE) | **60–78%** (GEMM)<br>**40–56%** (MoE) | DeepGEMM / `_LeanSm100Fp8Gemm` large-M; GLM-5.3 / Q38 `small_m_cute` decode hits `95.8%` HBM3e SOL (`1 B/param`) |
| **FP32 SIMT Compute** (148 SMs, 128 FMA/cyc @ ~1.83 GHz) | **69.3 TFLOP/s** | **55–60 TFLOP/s** (packed `FFMA2`) | **79–87%** | Q35 GDN CPR `f` pass v2 `57.1 TFLOP/s` (`82.3%`, Decision 0012) |
| **BF16 TC Ridge Point** (`Peak_TC / Peak_HBM`) | **281.25 FLOP/Byte** (`~281`) | **~220–265 FLOP/Byte** (practical) | — | Ops with `AI < 281` are **HBM3e bandwidth-bound**; `AI > 281` transition to **BF16 TC compute-bound** |
| **FP8 W8A8 TC Ridge Point** (`Peak_FP8 / Peak_HBM`) | **562.5 FLOP/Byte** (`~563`) | **~420–500 FLOP/Byte** (practical) | — | FP8 halves weight bytes (`1 B/param`), doubling HBM decode throughput while shifting compute-bound transition to `AI >= 563` |
| **FP32 SIMT Ridge Point** (`Peak_FP32 / Peak_HBM`) | **8.66 FLOP/Byte** | **~8.0–8.5 FLOP/Byte** | — | Any FP32 SIMT recurrence with `AI > 9` (e.g., GDN CPR `f` @ `AI ≈ 143`) is **FP32 issue-bound**, `32.5x` below BF16 TC |
| **L2 Cache Capacity** | **126 MB** | Cold-L2 flush: `265 MB` FP32 sweep | — | Hot-L2 decode rotates `>= 4x L2` (`512 MiB`) weight/KV copies (Decision 0006) |
| **NVLink 5.0 P2P Bandwidth** (18 links/GPU) | **900 GB/s** uni / **1,800 GB/s** bi | **350–650 GB/s** uni (fused P2P + sync + HBM) | **39–72%** (uni) | `tp_tree` `TP=4` `32K` `390.4 GB/s` uni (`43.4%`, incl. 32 chunk barriers + local HBM + FP32 tree) vs NCCL `200 GB/s` (`22.2%`) |
| **CUDA Graph Kernel Latency Floor** | — | **1.4–3.5 us** (single simple kernel)<br>**7–25 us** (split-KV Attn / multi-stage MoE)<br>**16–45 us** (`SymmetricMemory` NVLink5 P2P) | — | RMSNorm `1.68 us`, `gr_gate_pdl` `1.04 us`, `scalar_gate+mul` `2.59 us`, GDN decode `2.76–3.12 us`, MoE `M=1` `15–26 us`, `tp_tree` P2P `16–25 us`, `ep_all2all` P2P `34–41 us` |

> [!NOTE]
> **Thermal / 1000W TDP burst droop.** Sustained multi-hundred-millisecond Tensor Core kernels (e.g., `262K` Full Attention running `475–1,631 ms` continuously) experience `~8–15%` TDP clock droop relative to `16K–32K` bursts (`Q35 Full Attn`: `1,385 TFLOP/s` at `32K` vs `1,186 TFLOP/s` at `262K`; `G4 Global Attn D=512`: `962 TFLOP/s` at `16K` vs `690 TFLOP/s` at `262K`). This is why `known_2x_band` is `[0.475, 0.525]` rather than `[0.495, 0.505]` (Decision 0009).

### 1.2 Small-M Latency Floor & Exact Transition Knees (`Bytes_knee`, `FLOP_knee`)

Below the hardware launch/synchronization floor `T_floor`, **reporting `% of Peak Bandwidth` or `% of Peak TFLOP/s` is physically meaningless**. The actual Roofline time bound is the maximum of three regimes:

```text
T_roofline = max( T_floor ,  Bytes / BW_eff ,  FLOPs / Peak_eff )
```

Setting the latency floor equal to the bandwidth or compute bound defines the exact **knee payload** where a kernel transitions from latency-bound to bandwidth- or compute-bound:

1. **HBM3e Memory-Bandwidth Knee (`Bytes_knee = BW_eff * T_floor`, using `BW_eff = 6.8 TB/s`):**
   - **Simple fused elementwise / norm / gate (`T_floor ≈ 1.8–3.5 us`):**
     `Bytes_knee = 6.8 TB/s × (1.8..3.5 us) = 12.2–23.8 MB` (**`~16–24 MB`** rule of thumb).
     - Example: Qwen3.5 `RMSNorm hidden` (`H=2048`, `4*M*H = 8,192 B/tok`) crosses `16 MB` at `M ≈ 2,048` tokens. At `M = 1` (`8.2 KB`), even at `1.69 us` it is physically capped at `0.005 TB/s` (`0.1%` peak); at `M = 128` (`1.05 MB`), it still runs in `1.71 us` (`7.7%` peak); by `M = 32,768` (`268 MB >> Bytes_knee`), it jumps to `5.22 TB/s` (`65.3%`), saturating at `6.69 TB/s` (`83.6%`) at `262K`.
   - **Multi-stage decode kernels — Split-KV Attention / Routed MoE (`T_floor ≈ 8–15 us`):**
     `Bytes_knee = 6.8 TB/s × (8..15 us) = 54–102 MB` (**`~60–100 MB`**).
     - Example: `Q35 MoE Decode M=1` reads `8` experts = `50.3 MB` (`< Bytes_knee`), hitting `15.16 us` (`41.5%` peak); `Q38 MoE Decode M=1` reads `10` experts = `98.3 MB` (`≈ Bytes_knee`), hitting `20.55–22.83 us` (`53.8–59.8%` peak); once `M >= 32` (`1.0–2.4 GB >> Bytes_knee`), both immediately lock onto `80–87%` of HBM3e peak.
     - Example: `Q35 Full Attn Decode B=1, L=512` reads only `1.05 MB` (`11.71 us`, `1.1%` peak); `B=1, L=32K` reads `67.1 MB` (`≈ Bytes_knee`, `15.38 us`, `54.6%`); `B=8, L=32K` reads `537 MB >> Bytes_knee` (`82.00 us`, `81.9%` peak).
2. **BF16 Tensor Core Compute Knee (`FLOP_knee = TC_eff * T_floor`, using `TC_eff = 1,650 TFLOP/s`):**
   - For persistent UMMA/TMA kernels (`T_floor ≈ 10–25 us` for wave ramp-up + TMA prologue/epilogue):
     `FLOP_knee = 1,650 TFLOP/s × (10..25 us) = 16.5–41.3 GFLOP` (**`~20–40 GFLOP`**), AND the kernel must simultaneously satisfy **`AI >= 281 FLOP/Byte`**.
   - Example: `Q35 Linear n12352k2048` at `M = 1024` has `AI = 647` and `51.8 GFLOP` (just past `FLOP_knee` -> `1,207 TFLOP/s`, `53.6%`), saturating at `M >= 16K` (`>= 829 GFLOP` -> `1,647 TFLOP/s`, `73.2%`).
3. **NVLink 5.0 P2P Knee (`Bytes_knee_NVL = BW_nvl_eff * T_p2p_floor`, using `BW_nvl_eff ≈ 450 GB/s` uni):**
   - `T_p2p = N_bar * t_barrier + RX_bytes / BW_nvl_eff` (where small-M `< 15 MB` is barrier/launch-dominated and large-M is `BW_nvl_eff`-dominated).
   - For `SymmetricMemory` CUDA-Graph P2P (`T_p2p_floor ≈ 16–25 us` for 1–2 barrier TP reduce; `34–41 us` for 2-barrier EP dispatch+combine):
     `Bytes_knee_NVL ≈ 450 GB/s × (20..40 us) = 9–18 MB` unidirectional RX per rank (`~15–35 MB` including chunk barriers). Below `~15 MB` (`M <= 256` on `TP=4` or `M <= 128` on `EP=2`), judge strictly by **microsecond P2P latency floor**, never `GB/s`.

```mermaid
flowchart LR
    A["Measure Cand us &<br/>Compute Exact Bytes, FLOPs, AI"] --> B{"Distributed<br/>NVLink5 P2P?"}
    B -- Yes --> B1{"RX Bytes < 15 MB?"}
    B1 -- Yes --> L_P2P["Judge by P2P Latency Floor<br/>(TP <= 25 us, EP <= 45 us Graph)"]
    B1 -- No --> BW_P2P["Judge by NVLink5 Uni BW<br/>(>= 350-450 GB/s = 39-50% Peak)"]
    B -- No --> C{"Bytes < Bytes_knee?<br/>(16-24 MB simple,<br/>60-100 MB Attn/MoE)"}
    C -- Yes --> L_SM["Latency-Floor Regime<br/>(Ignore % Peak; judge us floor)"]
    C -- No --> D{"FP32 SIMT Recurrence<br/>with AI > 9?"}
    D -- Yes --> FP32_R["FP32 SIMT Roofline<br/>(Peak 69.3 TFLOP/s;<br/>Stop >= 75% = 52+ TFLOP/s)"]
    D -- No --> E{"AI >= 281 FLOP/B<br/>AND FLOPs >= 20 GF?"}
    E -- No --> HBM_R["HBM3e Bandwidth Roofline<br/>(Peak 8.0 TB/s;<br/>Stop >= 75% = 6.0+ TB/s)"]
    E -- Yes --> TC_R["BF16 TC Compute Roofline<br/>(Peak 2,250 TFLOP/s;<br/>Stop per op-class ceiling)"]
```

### 1.3 Pre-Coding Structural Checks Beyond Basic Roofline

**Timebox (<= 2 minutes pre-code):** Before writing a **new kernel, new topology, or major schedule rewrite** (skip for minor bug fixes), run only the 4 structural red-line checks below. **Never fabricate pre-code `±15%` ECM latency guesses** or guess compiler/microarch knobs (`regs/CTA` without explicit `setmaxregister`, `STACK` spills, `use_tma_gather`, `swizzle`, instruction interleaving) — compile and settle those via a **30-second `ptxas --verbose` + L0 ABBA** instead.

1. **Wave Quantization & Skewed Makespan (148 SMs):**
   `Waves = ceil(N_CTA / (148 * Occ))`, `eta_wave = N_CTA / (Waves * 148 * Occ)` (`74` pairs for `cluster=(2,1)`). Check `+1`/tail boundaries (`148 -> 149` CTAs) and skewed/ragged makespan (`max_SM_work` vs mean; use LPT scheduling or split-K/H when imbalanced).
2. **126 MB L2 Working Set (Including Materialized Intermediates/Outputs):**
   Ensure reused working set plus materialized intermediates/outputs (e.g., pre-gather `[M*K, H]`, EP staging pools, SWA KV windows) stay `<= 126 MB` (target `<= 100 MB` with headroom); otherwise expect full HBM round-trip traffic and mark read-once streaming tensors `_EVICT_FIRST`.
3. **SM100 Per-SM Resource Ceilings & Residency Walls:**
   `148 SMs`, `227 KiB` max SMEM/CTA, `65,536` 32-bit regs/CTA (`61,440` usable across `768` threads; compute target `reg_cap = floor(65536 / (threads_per_CTA * target_CTAs_per_SM))` or explicit `setmaxregister` sum — treat as a cap, not a compiler prediction), and `512` TMEM cols/CTA (`D=512` forces PV256 split; note `tcgen05.alloc` can pin `1 CTA/SM`, collapsing occupancy when `rows > sm_count`).
4. **Little's Law In-Flight Bytes *(HBM-Streaming Kernels Only)*:**
   Per SM, `~54 GB/s × (400–600 ns) ≈ 22–32 KB/SM`. Verify `active_CTAs/SM * stages * tile_bytes >= 25–32 KB/SM` with 128-bit vectorization (`LDG.128`/TMA). Skip this check on TC-compute-bound or latency-floor kernels.

*Delta-only rules for incremental edits on a measured baseline:* steady-state multi-role balance scales by `max(T_load, T_mma, T_corr)`; PDL overlap is bounded by `Delta_T <= min(T_epilogue_A, T_prologue_B) + T_launch_bubble` and eliminates zero HBM traffic.

---

## 2. Canonical Workload Formulas (Verified Byte & FLOP Equations)

Always compute Bytes from **minimum algorithmic HBM traffic** (inputs read once + outputs written once; 1D parameter vectors `O(H)` are negligible at large `M`) and FLOPs from **exact algorithmic multiply-adds** (`1 MAC = 2 FLOPs`), verified against the actual timed bodies in `tools/kernel_benchmark/`. Never count spilled intermediates or redundant reloads inside the numerator — those belong in efficiency loss!

| Operator Family | Exact Algorithmic Bytes Formula (BF16 = 2 B, FP32 = 4 B) | Exact Algorithmic FLOPs Formula | Typical AI (`FLOP/B`) | Primary Roof |
| --- | --- | --- | ---: | --- |
| **RMSNorm** (`F` / `B`) | `F`: `4 * M * H` (`x` read + `y` write)<br>`B`: `6 * M * H` (`x, dy` read + `dx` write) | `F`: `~4 * M * H`<br>`B`: `~7 * M * H` | `1.0–1.2` | HBM3e |
| **Fused Add+Norm** | Q35 `add_norm`: `8 * M * H` (2R+2W); `moe_add_norm`: `10 * M * H` (3R+2W)<br>G4 `post_attn`: `12 * M * H` (2R+4W); `moe_tail`: `8 * M * H` (3R+1W) | `~5–14 * M * H` | `0.6–1.8` | HBM3e |
| **GDN Gated RMSNorm** | `F`: `6 * T * (HV*D)` (`x, z` read + `y` write)<br>`B`: `10 * T * (HV*D)` (`x, z, dy` read + `dx, dz` write) | `F`: `~8 * T * HV * D`<br>`B`: `~14 * T * HV * D` | `1.3–1.4` | HBM3e |
| **Gated GeLU / SwiGLU** | `F`: `6 * M * I` (`gate, up` read + `y` write)<br>`B`: `10 * M * I` (`gate, up, dy` read + `dgate, dup` write) | `F`: `~10 * M * I`<br>`B`: `~16 * M * I` | `1.6–1.7` | HBM3e |
| **RoPE** (out-of-place `Q, K`) | `4 * M * (Hq + Hkv) * D + 2 * M * D` (full tensor R+W + `cos/sin`) | `3 * M * (Hq + Hkv) * D_rot` | `0.2–0.7` | HBM3e |
| **QSA Fused `qk_gate`** | `4 * M * (2*Hq + Hkv) * D` (`51,200 * M` for Q38 `24Q/2KV, D=256`) | `~6 * M * (Hq + Hkv) * D` | `0.8` | HBM3e |
| **GR Glue (`hc_norm`, `combine_norm`, `gate_pdl`)** | `hc_norm`: `4*M*4H` (`F`) / `6*M*4H` (`B`)<br>`combine_norm`: `(4H + H + 4H + 4H)*2*M = 66,560*M`<br>`gate_pdl`: `(4H + 4H + H)*2*M = 46,080*M` (`H=2560`) | `~4–6 * M * 4H` | `0.9–1.2` | HBM3e |
| **MoE Router Top-K** | `M * (E * sizeof(logit) + 8 * K)` (`+ 4*M*E` if `expanded_logits` FP32 written, as in Q35 `route`) | `~M * E * log2(E)` (bitonic sort + `exp2`) | `1.3–4.2` | HBM3e / Sort ALU |
| **Q35 Scalar Gate + Mul** | Fused: `6 * M * H + 2 * H` (`x, shared` R + `out` W)<br>Standalone: `2 * M * H + 2 * M + 2 * H` | Fused: `3 * M * H`<br>Standalone: `2 * M * H` | `0.5–1.0` | HBM3e |
| **Linear GEMM** `[M,K]@[N,K]^T` | `2 * (M*K + N*K + M*N)` (`+ 2*M*N` if FP32 output, e.g. G4 router proj) | `F`: `2 * M * N * K`<br>`F+B`: `6 * M * N * K` | `1` (`M=1`) to `~2,100` (`M=65K`) | HBM3e (`AI<281`) / BF16 TC |
| **Full Causal Attention** | Prefill `F`: `2*S*((2 or 3)*Hq + 2*Hkv)*D` (`3*Hq` if gated)<br>Decode: `2*B*(2*Hkv*L + (2 or 3)*Hq)*D ≈ 4*B*Hkv*L*D` | Prefill `F`: `4*Hq*(S(S+1)/2)*D ≈ 2*Hq*S^2*D`<br>`B`: `5*Hq*S^2*D`; `F+B`: `7*Hq*S^2*D`<br>Decode: `4*B*Hq*L*D` | Prefill `>10,000`<br>Decode `= Hq/Hkv` (`8.0`) | BF16 TC (Prefill)<br>HBM3e (Decode) |
| **Sliding Window Attention** (causal, window `W`) | Prefill `F`: `2*S*(2*Hq + 2*Hkv)*D`<br>Decode: `4*B*Hkv*min(L,W)*D + 4*B*Hq*D` | Prefill `F`: `4*Hq*W*(S - (W-1)/2)*D ≈ 4*Hq*S*W*D`<br>`B`: `2.5x F`; `F+B`: `3.5x F`<br>Decode: `4*B*Hq*min(L,W)*D` | Prefill `681` (`W=1024`)<br>Decode `= Hq/Hkv` (`2.0`) | BF16 TC (Prefill)<br>HBM3e (Decode) |
| **QSA Sparse Attention** (`top-K_sel`, `K_sel=2048`) | Prefill `F`: `S*(2*(3*Hq+2*Hkv)*D + 4*(K_sel+3))`<br>Decode: `B*(4*Hkv*min(L,K_sel)*D + 6*Hq*D + 4*(K_sel+3))` | Prefill `F`: `4*Hq*K_sel*(S - (K_sel-1)/2)*D`<br>`B`: `2.5x F`; `F+B`: `3.5x F`<br>Decode: `4*B*Hq*min(L,K_sel)*D` | Prefill `680–1,064` (dense equiv.)<br>Decode `= Hq/Hkv` (`6.0`) | Gather/Issue (Prefill)<br>HBM3e (Decode) |
| **MLA Sparse Attention** (`D_qk=576, D_v=512, topk=2048`) | Prefill `F`: `2*S*(Hq*(D_qk+D_v) + (D_qk)) + 4*S*topk`<br>Decode: `B*(2*min(L,topk)*D_qk + 2*Hq*(D_qk+D_v) + 4*topk)` | Prefill `F`: `2*Hq*(D_qk+D_v)*topk*(S - topk/2)`<br>Decode: `2*B*Hq*(D_qk+D_v)*min(L,topk)` | Prefill `> 900`<br>Decode `= Hq` (`8–64`) | BF16 TC (Prefill)<br>HBM3e (Decode) |
| **Fused MLA `absorb_q` / `project_v`** (`Hq, D_nope=192, D_v=256, R_kv=512`) | `2*M*Hq*(D_nope + R_kv) + 2*Hq*D_nope*R_kv` (`absorb_q`); `2*M*Hq*(R_kv + D_v) + 2*Hq*R_kv*D_v` (`project_v`) | `2*M*Hq*D_nope*R_kv` / `2*M*Hq*R_kv*D_v` | `M` (`1–512+`) | HBM3e (`M < 281`) / BF16 TC |
| **DSA Lightning Indexer** (`H_idx=32, D_idx=128, topk=2048`) | Contiguous: `2*S*(H_idx+1)*D_idx + 4*S*topk`<br>Decode: `B*(2*L*D_idx + 2*H_idx*D_idx + 4*topk)` | `2*H_idx*D_idx * S*(S+1)/2` (prefill); `2*B*H_idx*D_idx*L` (decode) | Prefill `> 500`<br>Decode `= H_idx` (`32`) | BF16 TC (Prefill)<br>HBM3e (Decode) |
| **FP8 W8A8 Linear / MoE** (`1 B/elem` + `1x128` UE8M0) | Linear: `(M*K + N*K)*1.03125 + 2*M*N`<br>MoE Decode: `E_act(M)*3*H*I*1.03125 + 4*M*H` | Linear `F`: `2*M*N*K`; MoE `F`: `6*M*K*H*I` | `2x` BF16 AI | HBM3e (`AI<563`) / FP8 TC (`4,500 TF/s`) |
| **GDN** (`K=V=D=128, C=64`) | Decode: `2*B*HV*D^2*4 + B*(2*HQ+2*HV)*D*2` (FP32 state R+W)<br>Resync (`B` reqs): `2*B*HV*D^2*4 + B*C*conv_d*2` | Decode: `7*B*HV*D^2` (FP32)<br>CPR `f`: `180 FFMA2/tok` (`1.54 TF` @ Q35 `262K`)<br>Chunked `B`: `~3*(6*D^2 + 6*C*D)*HV*T` | Decode `0.9`<br>CPR `f` `~143` (FP32)<br>Bwd `~123` | HBM3e (Decode)<br>FP32 SIMT (CPR `f`)<br>TC/Mem (Bwd) |
| **Routed MoE** (`E, K, H, I`) | Decode (`M <= 256`): `E_act(M) * 6*H*I + 4*M*H`<br>(`E_act` uniform `= E*(1-(1-K/E)^M)`; Zipf `s=1.0` via Gumbel top-`K` without replacement)<br>Prefill `F`: `E*6*H*I + M*(4*H + 2*K*(H+I))` | `F`: `6 * M * K * H * I` (`= 2*M*K*3*H*I`)<br>`B`: `12 * M * K * H * I`<br>`F+B`: `18 * M * K * H * I`<br>*(EP4 local `E=128` drops 3/4 of routes -> `K_eff = 2.5`)* | Decode `1.0–8.4`<br>Prefill `430–1,090` | HBM3e (Decode)<br>BF16 TC (Prefill/B) |
| **Selected LM-Head** (`V, H`, chunk `C_h`) | Decode `M=1`: `2*V*H + 2*V`<br>Prefill `F`: `(M/C_h)*2*V*H + 4*M*V` (chunked `W` re-read + logit W/R) | `F`: `2*M*V*H`<br>`B` (recompute+`dX`+`dW`): `6*M*V*H`<br>`F+B` (4 GEMMs): `8*M*V*H` | Decode `1.0`<br>Prefill `975–1,669` | HBM3e (Decode)<br>BF16 TC + Logit BW |
| **NVLink5 P2P** (`tp_tree`, `ep_all2all`) | `tp_tree` RX/rank: `(TP - 1) * M * N * 2`<br>`ep_all2all` RX/rank (disp+comb): `2 * ((EP-1)/EP) * M * K * H * 2` | `~M*N` (tree add) | `~0` | NVLink5 Uni (`900 GB/s`) / P2P Latency |

**Reference Zipf (`s = 1.0`) vs Uniform Expected Active Experts `E_act(M)` (Gumbel top-`K` without replacement, matching `tools/kernel_benchmark/_bases.py`):**

| Model Geometry | `M=1` (U / Z) | `M=8` (U / Z) | `M=32` (U / Z) | `M=64` (U / Z) | `M=96` (U / Z) | `M=128` (U / Z) | `M=256` (U / Z) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3.5** (`E=256, K=8`) | `8.0 / 8.0` | `57.4 / 42.1` | `163.3 / 104.8` | `222.4 / 152.6` | `243.9 / 181.8` | `251.6 / 200.6` | `255.9 / 238.5` |
| **Gemma 4** (`E=128, K=8`) | `8.0 / 8.0` | `51.6 / 37.6` | `111.8 / 82.0` | `125.9 / 105.6` | `127.7 / 116.9` | `128.0 / 122.0` | `128.0 / 127.3` |
| **Qwen3.8 Full** (`E=512, K=10`) | `10.0 / 10.0` | `74.7 / 55.2` | `239.6 / 147.6` | `367.1 / 225.8` | `434.9 / 281.4` | `471.0 / 323.9` | `508.7 / 418.7` |

---

## 3. Empirical Kernel Benchmark & Roofline Ledgers

Point-in-time per-kernel B200 latency, memory, and Roofline measurements are maintained in a single canonical location under [`docs/benchmarks/`](../benchmarks/README.md) rather than duplicated here:

- **Overview & Roofline / MFU methodology:** [`docs/benchmarks/README.md`](../benchmarks/README.md)
- **Gemma 4 26B-A4B-it:** [`docs/benchmarks/gemma4/kernel.md`](../benchmarks/gemma4/kernel.md)
- **Qwen3.5-35B-A3B:** [`docs/benchmarks/qwen35/kernel.md`](../benchmarks/qwen35/kernel.md)
- **Qwen3.8-Flash-Next:** [`docs/benchmarks/qwen38/kernel.md`](../benchmarks/qwen38/kernel.md)
- **Qwen4-35B-A3B:** [`docs/benchmarks/qwen4_35b/kernel.md`](../benchmarks/qwen4_35b/kernel.md)
- **GLM-5.3 (`744B`):** [`docs/benchmarks/glm5/kernel.md`](../benchmarks/glm5/kernel.md)
- **Inkling-2-Small (`594B`):** [`docs/benchmarks/inkling2/kernel.md`](../benchmarks/inkling2/kernel.md)
- **Campaign protocol & optimization records:** [`kernel-benchmark-campaign.md`](kernel-benchmark-campaign.md) and [`docs/optimizations/README.md`](../optimizations/README.md)

---

## 4. Actionable "When to Stop Optimizing" Decision Matrix (Zero-Baseline Playbook)

Use this table whenever qualifying a **new model architecture, custom operator, or candidate-only kernel** where no strong OSS baseline exists. First classify the shape using Section 1.2 (`Bytes_knee`, `FLOP_knee`, `AI = 281`), then compare your measured B200 performance directly against the hardware thresholds below.

### 4.1 Stopping-Criteria Thresholds by Operator Class & Regime

| Operator Class & Regime | Primary Metric | **STOP / SOTA** | **Acceptable** *(Stop if `<2%` step)* | **MUST OPTIMIZE** | Key Caveat / Physical Bound |
| --- | --- | --- | --- | --- | --- |
| **Simple Elementwise / Norm / RoPE / Gate — Small-M Decode** (`Bytes < 16 MB`) | CUDA Graph `us` | **`<= 2.5 us`** (`<= 3.5 us` multi-norm) | `2.5–4.5 us` | **`> 5.0 us`** | Ignore `% Peak`; must be 1 launch with `>= 32` CTAs or persistent 1-burst `cp.async` |
| **Simple Elementwise / Norm / RoPE / Gate — Large-M** (`Bytes >= 64 MB`) | HBM3e `% Peak` (`8.0 TB/s`) | **`>= 75%`** (`>= 6.0 TB/s`) | `60–75%` (`4.8–6.0 TB/s`) | **`< 60%`** (`< 4.8 TB/s`) | Allow `55–65%` for multi-norm / `tanh` SFU / backward recomputing `rstd` |
| **Router Top-K Selection** (`E = 128..512`, Large-M) | HBM3e / Latency | **`<= 45 us` (`E=128`) / `<= 90 us` (`E=256`) / `<= 150 us` (`E=512`)** @ `262K` (`>= 25–60%` BW) | Within `1.3x` of SOTA | **`< 15%` BW** or `> 5 us` @ `M=1` | Bitonic sort + `exp2` is SIMT ALU-bound, not pure HBM-bound |
| **Linear GEMM — Decode** (`M = 1..32`, `2NK >= 50 MB`) | HBM3e `% Peak` | **`>= 55–75%`** (`4.4–6.0 TB/s`; `>= 75%` for `W > 200 MB`) | `45–55%` (`W = 20–50 MB`) | **`< 45%`** (for `W >= 25 MB`) | Below `W = 25 MB`, judge by `<= 5–7 us` latency floor |
| **Linear GEMM — Mid** (`M = 128..1024`, `AI >= 281`, `FLOPs >= 20 GF`) | BF16 TC `% Peak` | **`>= 50–60%`** (`1,125–1,350 TFLOP/s`) | `42–50%` | **`< 42%`** (`< 950 TFLOP/s`) | Watch wave quantization (`M=1024->1025`, `4096`) and narrow-N/K `AI ≈ 300` ridge |
| **Linear GEMM — Large** (`M >= 16K`, `AI >= 1,000`) | BF16 TC `% Peak` | **`>= 68–75%`** (`1,530–1,700 TFLOP/s`) | `60–68%` (`1,350–1,530 TFLOP/s`) | **`< 60%`** (`< 1,350 TFLOP/s`) | Narrow-ridge shapes (`AI ≈ 300`, e.g., `N=320`) cap at `52–60%` TC |
| **Full Causal Attention — Prefill (`D = 128/256`, `S >= 32K`)** | BF16 TC `% Peak` | **`>= 55–65%`** (`1,240–1,460 TFLOP/s`) | `48–55%` (`262K` TDP droop) | **`< 45%`** (`< 1,000 TFLOP/s`) | `F+B` SOTA is **`38–45%`** (`850–1,000 TFLOP/s`) |
| **Full Causal Attention — Prefill (`D = 512`, `S >= 16K`)** | BF16 TC `% Peak` | **`>= 35–43%`** (`790–965 TFLOP/s`) | `30–35%` (`262K` TDP droop) | **`< 28%`** (`< 630 TFLOP/s`) | SM100 512-col TMEM forces PV256 split; `B` SOTA is **`20–24%`** (`450–540 TFLOP/s`) |
| **Sliding Window Attention — Prefill (`W = 512..2048`)** | BF16 TC `% Peak` | **`>= 33–40%`** (`740–900 TFLOP/s`) | `28–33%` | **`< 25%`** (`< 560 TFLOP/s`) | Short window amplifies prologue/mask/rescale; `B` SOTA is **`20–25%`** (`450–560 TFLOP/s`) |
| **Fine-Grained Sparse Attention (`top-2048`, 4-tok blocks)** | BF16 TC `% Peak` | **`>= 10–14%`** (`225–315 TFLOP/s`) | `8–10%` | **`< 7%`** (F) / **`< 3%`** (B) | Indirect 4-tok gather + small GQA (`6–12`) limits reuse; verify against sparse KV gather BW |
| **Attention / SWA / QSA — Decode** (`KV >= 100 MB` active) | HBM3e `% Peak` | **`>= 75–88%`** dense/SWA (`6.0–7.0 TB/s`)<br>**`>= 58–68%`** sparse QSA (`4.6–5.4 TB/s`) | `65–75%` dense/SWA<br>`48–58%` sparse QSA | **`< 60%`** dense/SWA<br>**`< 45%`** sparse QSA | For small KV (`< 60 MB`), judge by **`<= 8–15 us`** latency floor |
| **GDN / Linear-Recurrence — Decode** (`State >= 100 MB`) | HBM3e `% Peak` | **`>= 70–80%`** (`5.6–6.4 TB/s`) | `60–70%` | **`< 55%`** or `> 4 us` @ `B=1` | Register-only, zero-SMEM, zero-barrier schedule required |
| **GDN / Linear-Recurrence — CPR `0-ULP` Prefill `f`** | FP32 SIMT `% Peak` | **`>= 75–85%`** of `69.3 TF/s` (`52–59 TF/s`) | `65–75%` | **`< 60%`** (`< 42 TF/s`) | Never compare CPR FP32 SIMT directly against non-invariant TC chunked GEMM (Decision 0012) |
| **Routed MoE — Prefill / Train** (`M >= 32K`, `AI >= 400`) | BF16 TC `% Peak` | **`>= 45–56%`** (`1,010–1,260 TFLOP/s`) | `38–45%` (`E >= 512` or `F+B`) | **`< 35%`** (`< 790 TFLOP/s`) | Includes sort + gather + SwiGLU/GEGLU + ordered combine + `W` wire cast (`F_train`) |
| **Routed MoE — Inference Decode** (`M = 32..256`, `W_act >= 500 MB`) | HBM3e `% Peak` (active `W`) | **`>= 75–87%`** (`6.0–7.0 TB/s`, CuTe `swap_ab`) | `62–75%` (`5.0–6.0 TB/s`) | **`< 60%`** (`< 4.8 TB/s`) or `> 28 us` @ `M=1` | Use exact `E_act(M)` for Uniform vs Zipf! At `M=1` (`50–100 MB`), stop at `15–25 us` (`40–60%`) |
| **FP8 W8A8 Linear / Routed MoE** (`1x128` UE8M0) | Decode: HBM3e `% Peak`<br>Large-M (`AI >= 563`): FP8 TC `% Peak` (`4,500 TF/s`) | Decode: **`>= 75–90%`** HBM3e (`small_m_cute`)<br>Large GEMM: **`>= 60–75%`** (`2,700–3,375 TF/s`)<br>Large MoE: **`>= 40–52%`** (`1,800–2,340 TF/s`) | Decode: `62–75%`<br>Large GEMM: `50–60%`<br>Large MoE: `32–40%` | Decode: **`< 60%`** HBM3e<br>Large GEMM: **`< 48%`** FP8 TC<br>Large MoE: **`< 30%`** FP8 TC | Includes online `1x128` UE8M0 activation quant + SwiGLU quant + canonical slot combine; never compare FP8 against BF16 ridge `281` |
| **Selected Logprob LM-Head** (`V >= 200K`) | HBM3e (`M=1`) / TC (`M >= 32K`) | `M=1`: **`>= 80%`** HBM (`>= 6.4 TB/s`)<br>`M>=32K`: **`>= 48–56%`** TC (`1,080–1,260 TF/s`) | `M=1`: `70–80%`<br>`M>=32K`: `42–48%` | `M=1`: **`< 65%`**<br>`M>=32K`: **`< 40%`** | Composite ceiling = GEMM + logit W/R + chunk `W` re-reads (+ softcap SFU) |
| **Distributed NVLink 5.0 P2P** (`SymmetricMemory`) | Latency (`<15 MB`) / Uni BW (`>=50 MB`) | Small-M: **`<= 25 us`** (TP) / **`<= 45 us`** (EP)<br>Large-M (`TP=4`): **`>= 38–50%`** (`340–450 GB/s`) | Small-M: `25–45 us` (TP) / `45–70 us` (EP)<br>Large-M: `25–38%` | **`> 80 us`** small-M (NCCL floor!) or **`< 20%`** large-M (`TP>=4`) | Always verify `0` host `.cpu()`/`.tolist()` syncs and CUDA-Graph capturability |

### 4.2 The `0-ULP` Tax Budget (Legitimate Contract Cost vs Schedule Bug)

Bitwise-identical `P == D == F` invariance imposes specific, quantifiable hardware costs. **Never waste time chasing a `0-ULP` contract tax — and never excuse a schedule bug as a `0-ULP` tax.**

| `0-ULP` Invariance Mechanism | Legitimate Hardware Tax Budget | Where It Applies | What Is a Real Schedule Bug Instead |
| --- | --- | --- | --- |
| **Single-chain K accumulation** (no non-deterministic split-K atomics; canonical `4/8`-leaf binary tree) | **`0–3%`** at large `M`; **`3–10%`** at `M = 128..1024` | Dense Linear (`sm100_core`), `qwen38/o_projection_cute`, `tp_tree` | `> 15%` gap at large `M` (wrong tile/cluster/wave schedule or Triton fallback) |
| **Fixed attention regions (`R=512` global, `R=128/KV=32` SWA) + exact hardware `ex2.approx.ftz` (no FMA `ex2_emu`)** | **`2–8%`** on `D=256` Full Attn (`64K–131K`); **`9–20%`** on `W=1024` SWA rollout prefill (4× TMEM rescale ops, Decision 0009) | `qwen35/fa4`, `gemma4/attention/fa4`, `gemma4/swa/fa4` | `> 15%` gap on `D=256` prefill, or ANY `+1` / prime-split cliff (`nc -> 1` collapse) |
| **Canonical slot-ordered MoE combine + unshuffled canonical `[E, 2I, H]` weights** (vs TRTLLM `BlockMajorK` shuffle + non-deterministic atomic combine) | **`0–5%`** on decode `M=32..256` (`80–87%` vs TRTLLM `83–89%`); **`0%`** at `M >= 16K` (beats TRTLLM!) | `common/moe/sm100_swiglu.py`, `sm100_cute_small_m.py` | `< 65%` HBM3e on decode `M >= 32` (indicates unfused Triton small-M or missing `swap_ab` / `evict_w`) |
| **CPR token-by-token FP32 SIMT visible recurrence `f`** (`C=64` boundary resync for `P == D == F`) | **`32.5x`** FP32 SIMT vs BF16 TC peak (`~3.8–4.5x` total prefill vs TileLang `FlashQLA`, Decision 0012) | `gdn/cute_prefill.py` (`F_inf` / `F_train`) | `< 70%` of `69.3 TFLOP/s` FP32 SIMT peak (SMEM bank conflicts, scalar FMA instead of `FFMA2`), or eager multi-launch `layer_resync` (`< 10%` HBM3e!) |
| **Non-atomic deterministic `dW` reduction** (split-M FP32 partials + deterministic Stage 2 reducer) | **`5–15%`** BW vs atomic-free forward (`70–82%` vs `80–85%` HBM3e) | `common/rms_norm_cute_bwd.py`, `common/rms_norm.py`, `gdn/gated_norm_stats.py`, `qwen38/gr/gated_residual.py` | `< 45%` HBM3e in backward (e.g., the earlier `G4 RMSNorm B` was `32.2–33.3%` from `2816 -> 4096` padding waste; resolved to `75.5–79.5%`) |
| **Separate BF16 rounding boundaries** (e.g., `BF16(attn) * BF16(sigmoid(gate))`, `BF16(shared) * BF16(sigmoid(sc))`) | **`0–2%`** when fused into epilogue/adjacent kernel | Q35 Attn/Scalar gate, Q38 QSA/GR | Separate standalone PyTorch elementwise launch adding `5–25 us/layer` (`0.2–1.0 ms/step`) |

### 4.3 End-to-End Amdahl Stop Gate

Before optimizing any kernel already in the **Acceptable** band (or debating a `5–10%` `0-ULP` tax), compute its **real full-model step impact**:

```text
step_delta_ms = (T_cand_us - T_target_us) * num_layers / 1000.0
step_share_%  = 100.0 * step_delta_ms / T_step_ms
```

- **Stop immediately** if `step_share_% < 0.5%` (e.g., Gemma 4 SWA rollout prefill `+1.18–3.35 ms` across 25 layers = `< 0.006%` of an RL step, Decision 0009; `pre-release` further cut that gap by `-47%` to `1.061x` geomean).
- **Prioritize immediately** if `step_share_% >= 2.0%` AND the kernel is below its Roofline stop threshold (e.g., Q35 `scalar_gate+mul` was `12%` of a `bs=32` decode step at `24.4 us/layer` -> `pre-release` lifted it to `2.69 us` / `84.4%` HBM3e, saving `~1.0–1.5 ms/step`; Q35 `layer_resync` was `7.8%` HBM3e causing `8.08 ms` bursts every 64 steps -> `pre-release` fused it `3.53x–3.64x` to `2.29 ms` at `bs=32` and `6.63 ms` at `bs=96`, cutting peak HBM `4.6x–7.9x`).

---

## 5. Diagnostic Checklist: When a New Kernel Falls Below Its Stop Threshold

### 5.0 Measure-vs-Predict Attribution Matrix

After the first L0 run (or `ptxas --verbose`), classify the gap against `T_silicon_floor = max(T_floor, Bytes/BW_peak, FLOPs/Pipe_peak) / eta_wave` and Section 4.1 `T_target`:

| Observation | Classification | Required Action |
|---|---|---|
| `T_meas < T_silicon_floor` (`> 92–100%` peak) | **Measurement / Accounting Bug first** | Verify Decision 0006 `265 MB` cold-L2 flush, rotated decode buffers, exact Section 2 Bytes/FLOPs formula, and non-skipped work. Only if verified clean, log as Model Gap (e.g., unmodeled L2 hit). |
| `T_meas` meets Section 4.1 STOP / OSS target (or Section 4.3 `< 0.5%` Amdahl) | **Stop Eligible** | Stop micro-tuning and lock the configuration. |
| `T_meas` matches pre-code bottleneck, yet `T_meas >> T_target` | **Topology Redesign** | *Never* treat "matched my model" as authorization to stop; change algorithm, tile/cluster topology, or fusion boundary. |
| `T_meas > T_target` with `ptxas`/occupancy violation (`STACK > 0`, `LDG.16`, low `achieved CTAs/SM`, bad `eta_wave`, L2 spill) | **Schedule Bug** | Walk Sections 5.1–5.4 directly to fix the violated resource or pipeline stage. |
| `T_meas > T_target`, yet all §1.3 checks pass and `ptxas`/occupancy are clean | **Model Gap** | Isolate the hidden hardware wall via NCU/ablation, then update **§1.3** above and append an `[Active]` entry to operational notes (and operational notes). |

Walk down the section matching your kernel's active Roofline regime (from Section 1.2):

### 5.1 Latency-Floor Failures (`Bytes < Bytes_knee`, yet `> 3.5 us` simple op or `> 25 us` Attn/MoE)
1. **Tiny Grid / SM Underutilization on 148 SMs:** Check `grid` size! A `grid=(cdiv(M, 16),)` kernel at `M=32` launches only **2 CTAs on 148 SMs** (root cause of the earlier Q35 scalar gate's `24.4 us/layer`). Split along `K` or `H` or drop `BM=1` with multi-warp pipelining to occupy `>= 32–148` CTAs.
2. **Unfused Multi-Launch Chains:** Count kernel launches inside `nsys`. Every separate eager Triton/ATen launch adds `1.5–4 us` even inside CUDA Graphs; fuse `gate + mul`, `add + norm`, or `sort + scatter` and chain residual sequential stages via **PDL** (`griddepcontrol_launch_dependents` + `griddepcontrol_wait` before global loads!).
3. **Host Sync / Dynamic Planning on Hot Path:** Verify `assert_zero_host_sync` (`tests/_shared/numerics.py`) — any `.item()`, `.cpu()`, `torch.equal`, or shape-keyed LRU miss breaks CUDA Graph capture and adds `30–300 us`.
4. **Prime-Split / Small-Batch CTA Collapse:** On split-KV decode, ensure split count uses wave-balanced `select_decode_nc` (`src/invariant_kernel/kernels/common/fa4/phase_host.py`), never exact divisibility that collapses `nc -> 1` on prime split counts (`4x–64x` cliff).

### 5.2 HBM3e Bandwidth-Regime Failures (`Bytes >= 64 MB`, `AI < 281`, yet `< 60%` of `8.0 TB/s`)
1. **Missing 128-bit Vectorization (`LDG.128` / `STG.128` / `v4.u32` / TMA):** Inspect SASS/PTX! Scalar 16-bit BF16 loads/stores cap B200 below `~20–30%` HBM3e peak. Ensure 16-byte alignment, contiguous inner loops, and `tl.int64` row offsets (`209,716 * 10,240 > 2^31 - 1` overflows `int32`).
2. **Non-Power-of-Two Width Padding Waste:** In Triton, `triton.next_power_of_2(2816) = 4096` wastes **`45%` extra width / `31.25%` of lanes** (exact earlier cause of `G4 RMSNorm B` at `32.2–33.3%`!). Tile non-power-of-2 widths as exact sub-tiles (`5 x 512 == 2560` as in Q38 `hc_norm`) or move to a 2-chunk-per-thread `cp.async` CuTe DSL schedule (`ceil(H / 512)` warps in `src/invariant_kernel/kernels/common/rms_norm_cute_bwd.py`, which lifted `G4 RMSNorm B` to `75.5–79.5%`, `Q38` to `79.1%`, and `Q35` to `82.0%`).
3. **Wrong L2 Cache Eviction Policy:** Streaming weights read once (`M <= 320` MoE decode, large linear weights) should use `_EVICT_FIRST` (`evict_w=True`) so they do **not** evict reused activations/KV (`X_pad` or `64 MiB` SWA window, which need normal caching / `_EVICT_LAST`). Conversely, never put `_EVICT_FIRST` on KV in prefill (`+12–16%` regression from destroying L2 KV reuse across Q-tiles!).
4. **Redundant HBM Round-Trips:** Check if the kernel materializes unnecessary intermediates (`rstd`, `expanded_logits`, `routed_x` gather buffers, unfused `sigmoid(gate)` outputs, `torch.zeros_like` memsets before writing `grad_logits`). In backward, recomputing `rstd` in-register beats an extra HBM load+launch when `x` is already in registers.
5. **Strided View Packing Copies:** Check if a baseline or helper calls `.contiguous()` on a 3D packed-QKV view (`q_norm_rollout` stride `9216`, `gdn_gated_norm` stride `12352`). Pass explicit `(token_stride, head_stride)` directly to the kernel.
6. **MoE Decode Tile Aspect Ratio (`swap_ab`):** Standard `M`-major `128x128` GEMM tiles waste `> 90%` compute/padding when each expert only has `1–16` tokens. Switch to swapped-AB `tcgen05` `W @ X^T` with narrow `BN in {8, 16, 32}` (`src/invariant_kernel/kernels/common/moe/sm100_cute_small_m.py`).

### 5.3 BF16 Tensor Core Compute-Regime Failures (`AI >= 281`, `FLOPs >= 40 GF`, yet Below Op-Class Stop)
1. **Silent `+1` / Non-128-Aligned Fallback:** Check the executed route! Falling off SM100 CuTe/QuACK onto Triton or PyTorch on `N = 1025, 8193, 35841` causes `2x–10x` cliffs. Pad/mask natively inside the SM100 kernel and lock routes in `tests/contracts/test_plus1_eligibility_contracts.py`.
2. **Wave Quantization & Power-of-Two Cutoff Cliffs:** On 148 SMs, moving from `148` CTAs (`1` wave) to `149` CTAs (`2` waves) creates a `~1.5x` cliff (`M = 1024 -> 1025` or `16384 -> 16385`). Place schedule cutoffs off powers of two (`6144, 12288, 24576`) and tune `1-CTA` vs `2-CTA` (`cluster=(2,1)`) per wave count.
3. **Register Spills (`STACK > 0`) & CTA Register Pool Overflow:** SM100's CTA register file is **`65,536` 32-bit regs (`61,440` usable across `768` threads = `80` regs/thread avg)**. Exceeding the budget via warp-specialized `setmaxnreg` sums or fused epilogue math (e.g., fusing sigmoid inside QSA forward caused `STACK:104..144`, `+40%` slowdown!) stalls the entire pipeline. Check `ptxas --verbose` / CuTe `REG` & `STACK == 0`.
4. **Unoverlapped MMA <-> Correction / Epilogue Sync:** In FA4/SWA/QSA, waiting on `o_acc` every tile stalls `tcgen05` MMA warps; use lazy `pipeline_o_acc` (wait only when `should_rescale` is true) and overlap `QK(t+2)` with `PV_lo`/`PV_hi`.
5. **TMEM 512-Column Budget & SMEM Bank Conflicts:** On `D=512`, budget TMEM explicitly (`S[256] + O[256] = 512` cols, splitting PV into two 256-col halves, keeping auxiliary metadata in column-major SMEM). On FP32 SIMT recurrences (GDN CPR), pad SMEM rows (`stride-20`) to eliminate bank conflicts and pack `F32x2` (`FFMA2`) to hit `> 80%` of `69.3 TFLOP/s`.
6. **Sparse / Indirect Gather & TMEM Occupancy Bottleneck (`QSA`):** When `b=192/256` drops from `61%` to `25%` HBM3e, check SM100 `tcgen05.alloc` 1-CTA/SM serialization (root cause of the earlier QSA `b > sm_count` cliff, resolved to `>= 77.0%` HBM3e / `0.89–0.92x` vs FI by switching `rows > sm_count` to 3-CTA/SM zero-TMEM `mma.sync.m16n8k16` in `QsaDecodeWarpMmaSm100D256`), alongside hybrid TMA (contiguous 64-page fast path) vs `cp.async` fallback, decoupled K/V pipelines, and `_EVICT_FIRST` when working set exceeds `126 MB` L2.

### 5.4 Distributed NVLink 5.0 P2P Failures (`> 50 us` Small-M or `< 30%` Uni BW at Large-M)
1. **NCCL Launch & Host-Sync Floor (`100–500 us`):** Never use `dist.all_gather` or `dist.all_to_all_single` on intra-node NVLink decode (`M <= 512`); use PyTorch 2.14.0 `torch.distributed._symmetric_memory` (`src/invariant_kernel/kernels/common/dist_p2p.py`, `src/invariant_kernel/kernels/common/linear/tp_tree.py`, `src/invariant_kernel/kernels/common/moe/ep_all2all.py`) with static `-1`-padded slots (`0` `.cpu()` split-count syncs).
2. **Extra Device Barriers:** Double-buffer eager symmetric slots (`SymmSlotRing`: 2 ping-pong slots = **1 barrier/call**, dedicated 3rd slot = 2 barriers for race-free CUDA Graph replay) and fuse the small-M barrier + P2P reduction into a single Triton kernel (`<= 81,920` elems).
3. **Unbounded Comm Scratch:** Bound symmetric staging rings to `<= 40 MiB` (`chunk_rows <= 1024`) for TP and `<= 157 MiB` for EP, falling back cleanly to bounded chunked NCCL (`<= 20 MiB`) above capacity or across nodes.

---

## 6. Offline Proofline Verification Workflow (B200 / SM100)

For rapid symbolic + roofline pre-screening of candidate tile schedules without occupying training/benchmark GPUs, an isolated standalone tool installation of [`proofline`](https://github.com/kongtou20070406/proofline) (`1.4.0`, pinned upstream SHA `d464f10835e85aa7d2cbda86f01fb44db678ee0b`, with `z3-solver==5.4.1.0` / `sympy==1.14.0`) lives outside the pinned repo virtualenvs in `${KBENCH_ROOT}/proofline/` (never add `proofline` to `pyproject.toml`, `uv.lock`, or runtime `provenance/sources.toml`), driven by the repo adapter `tools/proofline/fsdp_offload_roofline.py` (imports `proofline` lazily).

```bash
git clone https://github.com/kongtou20070406/proofline "${KBENCH_ROOT:-/tmp/kbench}/proofline/src" && git -C "${KBENCH_ROOT:-/tmp/kbench}/proofline/src" checkout d464f10835e85aa7d2cbda86f01fb44db678ee0b
python3 -m venv "${KBENCH_ROOT:-/tmp/kbench}/proofline" && "${KBENCH_ROOT:-/tmp/kbench}/proofline/bin/pip" install z3-solver==5.4.1.0 sympy==1.14.0
"${KBENCH_ROOT:-/tmp/kbench}/proofline/bin/pip" install --no-deps -e "${KBENCH_ROOT:-/tmp/kbench}/proofline/src"
```

- **Calibrated host hardware profile** (`${KBENCH_ROOT}/proofline/b200_measured.json`, measured via `proofline.measure_machine` on an idle exclusively claimed B200 GPU): `sm_count=148`, `vram_gb=178.35 GiB`, `F_bf16=1554.7 TFLOP/s`, `F_fp32=63.24 TFLOP/s`, `F_sfu=4.366 TFLOP/s`, `BW=6895.5 GB/s`, `host_bw_gbs=54.66 GB/s`, `tau_graph=0.969 us`, `tau_eager=6.798 us`.
- **SM100 profile loader caveat (`proofline/calibrate.py`)**: `proofline.calibrate.load_profile()` preserves measured compute/memory ceilings and launch overheads (`F`, `F_fp32`, `F_sfu`, `BW`, `sram_bytes`, `sm_count`, `vram_gb`, `tau_eager`, `tau_graph`), **but drops SM100-only topology fields** (`tmem_per_sm_kb -> 0`, `cluster_max_sms -> 1`, `interconnect_bw_gbs -> 0`, `l2_bw_gbs -> None`). Restore SM100 hardware constants (`256 KiB` TMEM/SM, max cluster `8`, `900 GB/s` NVLink, `14.8 TB/s` L2) when scripting against `load_profile()`.
- **`0-ULP` & CuTe physical schedule guardrails**: Proofline arithmetic/latency estimates never encode `invariant_kernel`'s `0-ULP` equivalence contracts (canonical reduction order, Causal-WY / CPR chunked FP32 SIMT recurrence bounds per Decision 0012, or `setmaxnreg` register-floor constraints). Always cross-check Proofline leads against Section 4.2 (`0-ULP` Tax Budget) and actual `fast-probe` / NCU hardware measurements before altering kernel schedules.
