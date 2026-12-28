<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# `invariant_kernel v0.2.0` — Full 7-Model × 4-Wave SM100 Qualification (Scoped Historical Archive)

Pre-release qualification archive of the renamed `invariant_kernel v0.2.0` stack across all
**7 supported models** (**Gemma-4-26B-A4B-it**, **Qwen3.5-35B-A3B**, **Qwen3.8-Flash-Next**,
**Qwen4-35B-A3B**, **GLM-5.3**, **Inkling-2-Small**, and **DeepSeek-V4.1-Flash**) spanning
**4 verification waves** on `4 × 8 × NVIDIA B200 (180 GB HBM3e, SM100, 400 Gb/s RoCEv2)`.
Structured machine-readable metrics and sanitized Gate-1 SHA-256 receipts live in
[`summary.json`](summary.json).

> [!IMPORTANT]
> **Qualification Scope & Hard-Gate Reconciliation (`gate_eligible` Audit):**
> All numerical measurements below are preserved verbatim from the 2026-12-27/28 runs. Under the
> hardened release contract (`tools/run_release_qualification.py`), several archived slices carry
> explicit scope or hard-gate exceptions and are tagged `gate_eligible=false` in
> [`docs/benchmarks/history/`](../../docs/benchmarks/history/) so they are never used as certified
> full-model baselines:
> 1. **Wave 1C Kernel (`45/49` configured families, pre-decode16 ladder):** Optional external
>    `sonicmoe` / `flashqla` venvs were absent on the test host, omitting `4` `sonicmoe`-only
>    training MoE families (`gemma4_moe`, `qwen35_moe`, `qwen38_moe`, `qwen4_35b_moe`; plus `glm5`
>    does not have a configured `sonicmoe` family — 5 training MoE / external-venv slots in total
>    when counting `flash_qla_gdn` baseline remapping); `gemma4_attention` stopped at `58/59` cells
>    before the final `~250s/call` SDPA baseline cell; `gemma4_rms_norm` had `2` `524K F+B`
>    `partial_validation` cells; `glm5_rms_norm` ran `287/288` cells and `glm5_selected_head` hit
>    the upstream `quack-kernels==0.6.5` NaN bug; and all models ran on the pre-decode16 matrix
>    (e.g. `inkling2_rms_norm` `96` cells vs the current `120`-cell 16-point decode ladder). Only
>    `deepseek_v41` (`9/9`, `786/786` cells, `0` fail on the pre-decode16 matrix) achieved complete
>    family/cell coverage for its campaign config.
> 2. **Wave 2 vLLM (`6/7` full official checkpoints + `1` Tier-B proxy):** `glm5` executed on the
>    reduced 7-layer **`GLM-5.3-tiny-tierB`** proxy checkpoint (not the full 78L 744B `GLM-5.3`
>    checkpoint), and Wave 2 ran a single fixed shape (`bs32_p512_g128`) without the mandatory
>    `--suite concurrency` (`B=1..512`) sweep.
> 3. **Waves 3 & 4 SFT (`degradations=[]` & `allocator_oom_retries == 0` exceptions):**
>    - `qwen38` recorded **`1` allocator retry** (`oom_retries=1`) and `[ep/pingpong_disabled]`
>      (`gate_eligible=false`).
>    - `inkling2` recorded non-empty degradations `[ep/fc1_save_spilled, ep/pingpong_disabled]`
>      (`gate_eligible=false`).
>    - `glm5` ran on the reduced 7L **`GLM-5.3-tiny-tierB`** proxy checkpoint (`8G`, not full 78L
>      744B on `32G`) with `[ep/pingpong_disabled]` (`gate_eligible=false`).
>    - Timing modes differed across models (`opt_step=false` on `gemma4`, `qwen35`, and `glm5`
>      Tier-B pure-GPU; `opt_step=true` on `qwen4_35b`, `qwen38`, `deepseek_v41`, and `inkling2`),
>      which are now segregated explicitly in workload keys via `|opt_step=true|false`.
> 4. **Wave 4 RL (`glm5` Tier-B proxy):** `glm5` executed on reduced 7L `GLM-5.3-tiny-tierB`
>    (`8G`, `resp=2048`, `gate_eligible=false`), not full 78L 744B on 32 GPUs.

---

## 1. Executive Verdict & Verified Lineage

| Wave | Scope | Commits Verified | Observed Result | Hard-Gate Eligibility & Scope Notes |
| --- | --- | --- | --- | --- |
| **Wave 0** | Clean package sync + CuTe AOT precompile (`4/4` nodes) | `v0.2.0-rc` | **PASS (`4/4`)** | `7/7` models precompiled (`1,256` `.o` objects/node), strict `invariant_kernel` package rename verified |
| **Wave 1A** | Layer 1 GPU `pytest` (`97/97` files, marked + CUDA-guarded) | `v0.2.0-rc` | **PASS (`97/97`)** | `1,248` passed on `v0.2.0-rc` + `27/27` closure on `v0.2.0-rc` (`test_deepseek_v41_veomni_invariant.py`); `0` runtime/0-ULP bugs |
| **Wave 1B** | Tiny-Model E2E Lifecycle (`7/7` models × `2` tests) | `v0.2.0-rc` | **PASS (`7/7`, `14/14`)** | All `7/7` models pass Stages A–F (`load_weights`, `0-ULP` rollout==train, `sleep(2)`/`wake_up`, no-eager fallback) |
| **Wave 1C** | `tools.kernel_benchmark campaign --tier fast --canary-plus1` | `v0.2.0-rc` | **SCOPED (`45/49` families)** | `5,810` cells done, `0` candidate bugs; `45/45` run `+1` canaries `<= 1.2294x`; **`gate_eligible=false` for 6/7 models** (4 `sonicmoe` MoE families omitted, `gemma4_attention` `58/59`, `glm5` `287/288` + `quack` NaN, pre-decode16 matrix) |
| **Wave 2** | Standalone vLLM `0-ULP` (`bs32_p512_g128`, `FULL_AND_PIECEWISE`) | `v0.2.0-rc` | **SCOPED (`6/7` full + `1` Tier-B)** | **`0 / 3,584`** bit mismatches (`0/512` per model), `degradations=[]`; **`glm5` used 7L `GLM-5.3-tiny-tierB` (`gate_eligible=false`)**; `B=1..512` concurrency suite not yet run |
| **Wave 3** | `8×B200` Standalone DAPO-17k SFT (`20` steps) + RL (`20` steps) | `v0.2.0-rc` | **SFT `3/4` gate-clean (`qwen38` `1` retry); RL `4/4` PASS** | `gemma4`/`qwen35`/`qwen4_35b` SFT gate-clean (`0` retries, `degradations=[]`); **`qwen38` SFT `gate_eligible=false`** (`oom_retries=1`, `[ep/pingpong_disabled]`); `4/4` RL `20/20` steps `0-ULP` (`22,680,588` Gate-1 tokens) |
| **Wave 4** | Giant-Model DAPO-17k SFT (`20` steps) + RL (`10` steps) | `v0.2.0-rc` | **SFT `1/3` gate-clean; RL `2/3` full + `1` Tier-B** | `deepseek_v41` SFT+RL full 40L gate-clean (`degradations=[]`, `0` retries); **`inkling2` SFT `gate_eligible=false`** (degradations recorded; RL full 48L gate-clean); **`glm5` SFT+RL `gate_eligible=false`** (7L Tier-B proxy on `8G`) |
| **Total RL** | All `7/7` models combined (`6` full + `glm5` 7L Tier-B) | `v0.2.0-rc` | **`6/6` Full + `1/1` Tier-B `0-ULP`** | **`0 / 29,852,050`** Step-0 Gate-1 bit mismatches (`7/7` matching SHA-256), **`110/110`** steps `diff_max=0.0, kl=0.0, 0 OOMs` |

### Runtime Environment Pin
- **Stack:** Python `3.12.16`, `torch==2.14.0+cu130`, `vllm==0.35.0+batchinvariant1.cu131`, `transformers==5.27.1`, `verl==0.10.0`, `veomni==0.1.15`, `triton==3.8.0`, `nvidia-cutlass-dsl==4.8.0`, `quack-kernels==0.6.5`, `flash-attn-4==4.0.0b39`, `flashinfer-python==0.7.6.post1`, `deep-gemm==2.6.1+local` (see [`docs/environment.md`](../../docs/environment.md)).
- **Qualification Commit Progression:**
  - `v0.2.0-rc`: Wave 0 precompile + Wave 1A (`96/97`) + Wave 1B (`5/7`) + Wave 1C (`45/49` configured kbench `--tier fast` & `--canary-plus1` families).
  - `v0.2.0-rc`: Wave 1A closure (`97/97`) + Wave 2 (`6/7` full + `glm5` Tier-B vLLM `0-ULP`) + Wave 3 (`4/4` SFT [`qwen38` `1` retry], `3/4` RL `20/20`).
  - `v0.2.0-rc`: Wave 1B `qwen38` closure (`6/7`) + Wave 4 (`deepseek_v41` & `inkling2` full 32G SFT+RL + `glm5` 7L Tier-B 8G SFT+RL).
  - `v0.2.0-rc`: Wave 3 `qwen38_dapo_8gpu` (`ppo_max_token_len_per_gpu=12288`) `20/20` RL closure + Wave 4 `GLM-5.3-tiny-tierB` pure-GPU SFT (`38.19%` 6N MFU, `opt_step=False`, Tier-B proxy).
  - `v0.2.0-rc`: Wave 1B `gemma4` closure (`2/2` PASS after FP32 `pixel_values` + `suppress_tokens: [258880, 258884]` test-fixture parity) -> **`7/7` (`14/14`) E2E lifecycle 100% GREEN**.

---

## 2. Prev Best vs `v0.2.0` Comparison Highlights

Direct apples-to-apples comparisons against the matching-workload `Prev Best` records in
[`docs/benchmarks/history/`](../../docs/benchmarks/history/) (segregating `opt_step=false` vs
`opt_step=true` and flagging non-gate-eligible historical exceptions explicitly):

| Model | Stage | Workload | Prev Best (`date@sha`) | `v0.2.0` Observed | Delta / Status | Gate Eligible & Notes |
| --- | --- | --- | --- | --- | --- | --- |
| **Gemma-4-26B-A4B-it** | SFT | `8gpu\|fsdp=8\|ep=1\|arm=invariant_veomni\|seq=4096\|tok=65536\|opt_step=false` | `25.00%` (`v0.1.0a0-rc (2026-12-07)`, `2,917.6 ms`, `47.22 GiB`) | **`25.01%`** (`2,915.9 ms`, `47.22 GiB`, `0` retries) | **`+0.01 pp` / `-1.7 ms` (`FLAT`)** | `gate_eligible=true`; `degradations=[]` |
| **Qwen3.5-35B-A3B** | SFT | `8gpu\|fsdp=8\|ep=1\|arm=invariant_veomni_fp8\|seq=4096\|tok=65536\|opt_step=false` | `21.69%` (`v0.1.0a0-rc (2026-12-07)`, `2,541.2 ms`, `50.83 GiB`) | **`21.76%`** (`2,532.5 ms`, `51.38 GiB`, `0` retries) | **`+0.07 pp` / `-8.7 ms` (`FLAT`)** | `gate_eligible=true`; `degradations=[]` |
| **Qwen3.5-35B-A3B** | RL | `8gpu\|arm=invariant_veomni_fp8\|recipe=qwen35_dapo_fp8` | `355.77s/step` (`pre-release 2026-12-02` archive) | **`334.60s/step`** (`113.15 GiB`, `20/20` `0-ULP`) | **`-21.17s` / `-6.0%` (`IMPROVED`)** | `gate_eligible=true`; `13,631,580` Gate-1 tokens, reward `0.5182 -> 0.8930` |
| **Qwen3.8-Flash-Next** | RL | `8gpu\|arm=invariant_veomni_fp8\|recipe=qwen38_dapo_8gpu` | `342.84s/step` (`pre-release 2026-11-30` BF16 DAPO) | **`172.22s/step`** (`147.42 GiB`, `20/20` `0-ULP`) | **`-170.62s` / `-49.8%` (`IMPROVED`)** | `gate_eligible=true`; FP8 + `ppo_max_token_len_per_gpu=12288` eliminates Step-4/5 HBM OOM |
| **Qwen4-35B-A3B** | SFT | `8gpu\|fsdp=8\|ep=1\|arm=invariant_veomni_fp8\|seq=4096\|tok=65536\|opt_step=true` | *(new `opt_step=true` key; prior `v0.1.0a0-rc` `17.38%` was `opt_step=false`)* | **`15.55%`** (`3,911.6 ms`, `85.72 GiB`, `0` retries) | **`>= 14.5%` allowlist PASS (`WORKLOAD_MISMATCH` vs `opt_step=false`)** | `gate_eligible=true`; real DAPO-17k w/ optimizer step, `degradations=[]` |
| **GLM-5.3 (Tier-B 7L proxy)** | SFT | `8gpu\|fsdp=8\|ep=8\|arm=invariant_veomni_fp8\|seq=32768\|tok=65536\|opt_step=false\|tier=tierb_7l` | `33.74%` (prior Tier-B pure-GPU baseline) | **`38.19%`** (`2,590.0 ms`, `97.52 GiB`, `0` retries) | **`+4.45 pp` / `+13.2%` (Tier-B proxy)** | **`gate_eligible=false`** (reduced 7L proxy, not full 78L 744B; `[ep/pingpong_disabled]`) |
| **Inkling-2-Small (48L)** | SFT | `32gpu\|fsdp=32\|ep=8\|arm=invariant_veomni_fp8\|seq=32768\|tok=131072\|offload=fsdp_cpu\|opt_step=true` | `23.29%` (`pre-release 2026-12-08`, `31,492.3 ms`, `147.86 GiB`) | **`23.75%`** (`30,878.3 ms`, `112.85 GiB`, `0` retries) | **`+0.46 pp` MFU, `-35.01 GiB` (non-gate)** | **`gate_eligible=false`** (`[ep/fc1_save_spilled, ep/pingpong_disabled]` recorded) |
| **DeepSeek-V4.1-Flash (40L)** | SFT | `32gpu\|fsdp=32\|ep=8\|arm=invariant_veomni_fp8\|seq=8192\|tok=65536\|offload=fsdp_cpu\|opt_step=true` | `18.4%` (pre-`gpu_l2` HBM reservation fix) | **`20.18%`** (`15,899.6 ms`, `135.48 GiB`, `0` retries) | **`+1.78 pp` (`IMPROVED`), `>= 18.0%` PASS** | `gate_eligible=true`; `auto_hbm K=25/40`, `degradations=[]`, `0` retries |
| **DeepSeek-V4.1-Flash (40L)** | RL | `32gpu\|arm=invariant_veomni_fp8\|recipe=deepseek_v41_dapo_fp8_32gpu` | `223.95s/step` (`pre-release 2026-12-23`, `99.22 GiB`) | **`195.49s/step`** (`100.25 GiB`, `10/10` `0-ULP`) | **`-28.46s` / `-12.7%` (`IMPROVED`)** | `gate_eligible=true`; steady `s2..10` median (`200.65s` all-10), `1,245,164` Gate-1 tokens |

---

## 3. Detailed Wave-by-Wave Results

### 3.1 Wave 1 — Layer 1 GPU Pytest, `7/7` E2E Lifecycle & Scoped Kernel Benchmark (`45/49` Configured Families)

- **Layer 1 GPU Pytest (`97/97` files):** `1,248` passed (`48` marked files `628 passed / 0 failed` + `49` CUDA-guarded files `620 passed / 1 failed` on `v0.2.0-rc`), closed to **`97/97` files 100% GREEN** by `27/27` PASS on `tests/trainer/test_deepseek_v41_veomni_invariant.py` at `v0.2.0-rc`.
- **Tiny-Model E2E Lifecycle (`7/7` models, `14/14` tests):**
  - `v0.2.0-rc`: `deepseek_v41` (`346s`), `glm5` (`384s`), `inkling2` (`207s`), `qwen35` (`293s`), `qwen4_35b` (`397s`) — `5/7` (`10/10`) PASS.
  - `v0.2.0-rc`: `qwen38` (`549s`) — `2/2` PASS (`6/7`).
  - `v0.2.0-rc`: `gemma4` (`229.7s`, `0/8` Stage-D multimodal mismatches, `104/104` eager-fallback guard) — `2/2` PASS (`7/7`, `14/14` GREEN).
- **Kernel Benchmark (`v0.2.0-rc`, scoped `45/49` unified-venv-enabled families on the pre-decode16 matrix; optional external `sonicmoe`/`flashqla` venvs were absent on the test host, omitting `4` `sonicmoe` training MoE families [`gemma4_moe`, `qwen35_moe`, `qwen38_moe`, `qwen4_35b_moe`] and remapping `*_gdn` baselines to `fla`/`vllm`):**

| Model | Families Run / Configured | Cells Done | Candidate Bugs | Family Geomean Ratios (`cand / base`, `< 1.0` faster) | `--canary-plus1` (`<= 1.25x`) | Gate Eligible |
| --- | ---: | ---: | ---: | --- | --- | --- |
| `gemma4` | `10 / 11`* | `1,655` | `0` | `fused_add_norm 0.2824`, `rope 0.4499`, `moe_route 0.4150`, `selected_head 0.4793`, `sliding_attention 0.5614`, `rms_norm 0.6463`, `gated_gelu 0.6787`, `moe_infer 0.7229`, `linear 0.9739` (`attention` `58/59` `524K` bwd `8.5×` faster than SDPA) | `10/10` run (`max=1.1899x`) | **NO** (`gemma4_moe` omitted; `attention` `58/59`; pre-decode16) |
| `qwen35` | `8 / 9` | `1,058` | `0` | `moe_route 0.4017`, `gdn 0.4822`, `rms_norm 0.5810`, `attention 0.6932`, `gdn_gated_norm 0.7503`, `fused_add_norm 0.7844`, `moe_infer 0.9045`, `linear 0.9689` | `8/8` run (`max=1.1149x`) | **NO** (`qwen35_moe` omitted; pre-decode16) |
| `qwen38` | `10 / 11` | `1,189` | `0` | `rope 0.0660`, `moe_route 0.3690`, `qsa 0.4946`, `gdn 0.5073`, `gated_residual 0.6899`, `selected_head 0.6922`, `rms_norm 0.7076`, `linear 0.9752`, `moe_infer 0.9909`, `o_projection 0.9963` | `10/10` run (`max=1.2294x`) | **NO** (`qwen38_moe` omitted; pre-decode16) |
| `qwen4_35b` | `5 / 6` | `691` | `0` | `qsa 0.4416`, `gdn 0.4832`, `gated_residual 0.7144`, `moe_infer 0.9101`, `linear 0.9797` | `5/5` run (`max=1.1234x`) | **NO** (`qwen4_35b_moe` omitted; pre-decode16) |
| `glm5` | `2 / 2` | `335` | `0`** | `selected_head 0.7610` (`liger_fused_ce` `48/48` PASS), `rms_norm 0.7674` (`287/288`) | `2/2` (`max=1.0540x`) | **NO** (`rms_norm` `287/288`; `quack` NaN; pre-decode16) |
| `inkling2` | `1 / 1` | `96` | `0` | `rms_norm 1.0164` (`96/96` `mem_ok`, `liger+quack` baselines) | `1/1` (`max=1.0259x`) | **NO** (pre-decode16 `96`-cell matrix; current is `120` cells) |
| `deepseek_v41` | `9 / 9` | `786` | `0` | `indexer 0.0381`, `rope 0.0540`, `engram 0.0811`, `moe_route 0.1498`, `mhc 0.3807`, `sparse_mqa 0.3939`, `rms_norm 0.8038`, `selected_head 0.8389`, `moe 1.0036` | `9/9` (`max=1.0620x`) | **YES** *(for pre-decode16 `786`-cell matrix; requalify on current `1,168`-cell decode16 ladder)* |
| **Total** | **`45 / 49`** | **`5,810`** | **`0`** | **Observed ratios recorded; full 49-family decode16 matrix requires requalification** | **`45/45` run** | **Scoped historical archive** |

*\*`gemma4_rms_norm` 2 cells at `524K` F+B exceed `max_output_bytes` (`partial_validation`, timing kept); `gemma4_attention` ran `58/59` (`0` fail) stopping before final `~250s/call` SDPA baseline cell. \*\*`glm5_selected_head` vs `quack_fused_ce` fails strictly due to upstream `quack-kernels==0.6.5` returning NaN at `V=154,880` while candidate output is finite.*

---

### 3.2 Wave 2 — Standalone vLLM `0-ULP` Qualification (`v0.2.0-rc`, Fixed `bs32_p512_g128` Shape)

Uniform fixed-shape sweep (`B=32, P=512, G=128, max_model_len=4096, VLLM_COMPILE mode=3 + FULL_AND_PIECEWISE, --check-zero-ulp --parity-samples 4`): **`6/7` full official checkpoints + `1` reduced 7L proxy (`GLM-5.3-tiny-tierB`) passed `0-ULP` (`0 / 3,584` logprob bit mismatches, `degradations=[]`).** Note that this archived run predates the mandatory `--suite concurrency` (`B=1..512`) release job.

| Model | Checkpoint | Topology | Arm | `0-ULP` (mism / tok) | Stock Steady (`gen tok/s`) | Invariant Steady (`gen tok/s`) | Stock Ragged (`gen tok/s`) | Invariant Ragged (`gen tok/s`) | Gate Status |
| --- | --- | --- | --- | --- | ---: | ---: | ---: | ---: | --- |
| `gemma4` | `gemma-4-26B-A4B-it` (30L full) | `TP=1` | `both` | `0 / 512` | `4,225.1` | `4,078.0` | `3,110.0` | **`3,124.8`** | **PASS** *(full)* |
| `qwen35` | `Qwen3.5-35B-A3B` (40L full) | `TP=1` | `both` (warm) | `0 / 512` | `4,594.1` | `3,890.0` | `3,601.0` | `3,080.8` | **PASS** *(full)* |
| `qwen4_35b` | `Qwen4-35B-A3B` (40L full) | `TP=1` | `both` | `0 / 512` | `3,024.2` | **`3,204.9`** | `2,117.5` | **`2,207.0`** | **PASS** *(full)* |
| `qwen38` | `Qwen3.8-Flash-Next` (48L full) | `TP=4+EP=4` | `both` (warm) | `0 / 512` | `3,397.6` | `2,902.7` | `2,305.7` | `1,954.3` | **PASS** *(full)* |
| `glm5` | **`GLM-5.3-tiny-tierB` (7L proxy)** | `TP=8+EP=8` | `both` (warm) | `0 / 512` | `13,137.1` | `9,856.1` | `8,903.9` | `7,547.9` | **TIER-B PROXY ONLY** (`gate_eligible=false` for full 744B) |
| `inkling2` | `Inkling-2-Small` (48L full) | `TP=8+EP=8` | `both` | `0 / 512` | `1,785.5` | **`2,431.3`** | `1,590.8` | **`1,737.9`** | **PASS** *(full)* |
| `deepseek_v41` | `DeepSeek-V4.1-Flash-1214` (40L full) | `TP=8+EP=8` | `invariant_fp8` | `0 / 512` | N/A* | **`1,890.4`** | N/A* | **`580.2`** | **PASS** *(full)* |

*\*Stock upstream vLLM 0.35.0 does not ship `DeepseekV41ForCausalLM`.*

---

### 3.3 Waves 3 & 4 — 20-Step Standalone VeOmni SFT (Real DAPO-Math-17k, `2w + 18b = 20` Steps)

| Wave | Model | Commit | Topology, Arm & `opt_step` | `seq / tok/GPU` | Median Step (`ms`) | `6N` MFU (`@2250`) | Peak HBM (`alloc / resv GiB`) | Alloc Retries / OOM | Degradations | Hard-Gate Eligibility |
| --- | --- | --- | --- | --- | ---: | ---: | --- | --- | --- | --- |
| 3 | `gemma4` | `v0.2.0-rc` | `8G F8×E1` `invariant_veomni`, `opt_step=false` | `4096 / 65536` | `2,915.9` | **`25.01%`** | `47.22 / 66.08` | `0 / 0` | `[]` | **PASS** (`gate_eligible=true`) |
| 3 | `qwen35` | `v0.2.0-rc` | `8G F8×E1` `invariant_veomni_fp8`, `opt_step=false` | `4096 / 65536` | `2,532.5` | **`21.76%`** | `51.38 / 73.32` | `0 / 0` | `[]` | **PASS** (`gate_eligible=true`) |
| 3 | `qwen4_35b` | `v0.2.0-rc` | `8G F8×E1` `invariant_veomni_fp8`, `opt_step=true` | `4096 / 65536` | `3,911.6` | **`15.55%`** | `85.72 / 112.73` | `0 / 0` | `[]` | **PASS** (`>=14.5%` allowlist, `gate_eligible=true`) |
| 3 | `qwen38` | `v0.2.0-rc` | `8G F8×E8` `invariant_veomni_fp8`, `opt_step=true` | `4096 / 32768` | `5,897.5` | **`10.31%`** | `145.11 / 175.75` | **`1 / 0`** | **`[ep/pingpong_disabled]`** | **EXCEPTION (`gate_eligible=false`: `oom_retries=1` & non-empty degradation)** |
| 4 | `deepseek_v41` | `v0.2.0-rc` | `32G F32×E8` `invariant_veomni_fp8` (`offload`, `K=25/40`), `opt_step=true` | `8192 / 65536` | `15,899.6` | **`20.18%`** | `135.48 / 170.06` | **`0 / 0`** | `[]` | **PASS** (`gate_eligible=true`) |
| 4 | `inkling2` | `v0.2.0-rc` | `32G F32×E8` `invariant_veomni_fp8` (`offload`, `47/48`), `opt_step=true` | `32768 / 131072` | `30,878.3` | **`23.75%`** | `112.85 / 137.76` | **`0 / 0`** | **`[ep/fc1_save_spilled, ep/pingpong_disabled]`** | **EXCEPTION (`gate_eligible=false`: non-empty degradations)** |
| 4 | `glm5` (**Tier-B 7L proxy**) | `v0.2.0-rc` | `8G F8×E8` `invariant_veomni_fp8` (pure-GPU), `opt_step=false` | `32768 / 65536` | `2,590.0` | **`38.19%`** | `97.52 / 123.56` | **`0 / 0`** | **`[ep/pingpong_disabled]`** | **TIER-B PROXY (`gate_eligible=false`: 7L proxy + degradation)** |
| 4 | `glm5` (**Tier-B 7L proxy**) | `v0.2.0-rc` | `8G F8×E8` `invariant_veomni_fp8` (`offload`), `opt_step=true` | `4096 / 32768` | `3,745.2` | `12.78%` | `50.09 / 79.32` | **`0 / 0`** | **`[ep/pingpong_disabled, fsdp/coalesced_offload_ag_skipped]`** | **TIER-B SMOKE (`gate_eligible=false`)** |

---

### 3.4 Waves 3 & 4 — Multi-Step `0-ULP` VeRL RL (Real DAPO-Math-17k)

**All `6/6` full-model runs + `1/1` reduced 7L `GLM-5.3-tiny-tierB` proxy passed bitwise Step-0 Gate 1 (`0 / 29,852,050` mismatched tokens, `7/7` exact matching rollout-vs-actor SHA-256 digests) and `110/110` completed training steps with `training/rollout_probs_diff_max == 0.0`, `kl == 0.0`, and `0` OOMs.**

| Wave | Model | Commit | Recipe & Arm | Steps | Gate-1 Tokens (`eq / mism`) | Gate-1 SHA-256 (prefix) | Steady `s2..N` Med (`s/step`) | All-Step Med (`s/step`) | Peak HBM (`alloc / resv GiB`) | Reward (`start -> end`) | Gate Status |
| --- | --- | --- | --- | ---: | ---: | --- | ---: | ---: | --- | --- | --- |
| 3 | `gemma4` | `v0.2.0-rc` | `gemma4_dapo` / `invariant_hf` (`8G`) | `20/20` | `1,800,392 / 0` | `4313888aa1a391a1` | `98.81` | `98.89` | `137.79 / 168.01` | `0.7051 -> 0.8633` | **PASS** (`gate_eligible=true`) |
| 3 | `qwen35` | `v0.2.0-rc` | `qwen35_dapo_fp8` / `invariant_veomni_fp8` (`8G`) | `20/20` | `13,631,580 / 0` | `d2d36ccb75c2fb64` | `334.60` | `335.93` | `113.15 / 143.96` | `0.5182 -> 0.8930` | **PASS** (`gate_eligible=true`) |
| 3 | `qwen4_35b` | `v0.2.0-rc` | `qwen4_35b_dapo_fp8` / `invariant_veomni_fp8` (`8G`) | `20/20` | `5,570,040 / 0` | `714eb6d53554ddd8` | `285.20` | `285.23` | `133.17 / 167.86` | `0.6865 -> 0.8855` | **PASS** (`gate_eligible=true`) |
| 3 | `qwen38` | `v0.2.0-rc` | `qwen38_dapo_8gpu` (`12288`) / `invariant_veomni_fp8` (`8G`) | `20/20` | `1,678,576 / 0` | `295ceabb92859b26` | `172.22` | `172.74` | `147.42 / 164.47` | `0.3496 -> 0.8793` | **PASS** (`gate_eligible=true`) |
| 4 | `deepseek_v41` | `v0.2.0-rc` | `deepseek_v41_dapo_fp8_32gpu` / `invariant_veomni_fp8` (`32G`) | `10/10` | `1,245,164 / 0` | `77504e32587fb10c` | `195.49` | `200.65` | `100.25 / 118.38` | `0.7750 -> 0.9227` | **PASS** (`gate_eligible=true`) |
| 4 | `inkling2` | `v0.2.0-rc` | `inkling2_small_dapo_fp8_32gpu` / `invariant_veomni_fp8` (`32G`) | `10/10` | `4,890,848 / 0` | `24c54957c6b997e6` | `361.16` | `368.10` | `80.23 / 96.85` | `0.6701 -> 0.8754` | **PASS** (`gate_eligible=true`) |
| 4 | `glm5` (**Tier-B 7L proxy**) | `v0.2.0-rc` | `glm5_dapo_fp8_32gpu` (`8G, resp=2048`) / `invariant_veomni_fp8` | `10/10` | `1,035,450 / 0` | `7e04c2e1402a03e2` | `83.74` | `83.83` | `70.01 / 114.36` | `0.0000 -> 0.0000` *(7L trunc)* | **TIER-B PROXY** (`gate_eligible=false` for full 744B) |
| **Total** | **`6` full + `1` Tier-B** | — | — | **`110/110`** | **`29,852,050 / 0`** | **`7/7` exact** | — | — | **`0` OOMs** | — | **Scoped Archive** |
