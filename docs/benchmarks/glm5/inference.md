<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# GLM-5.3 (744B) — Stage 2: Standalone vLLM Inference (`TP=4` / `TP=8`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | **Inference** | [SFT](sft.md) | [RL](rl.md).
Unified runtime pins live in [`docs/environment.md`](../../environment.md);
CLI reproduction commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md);
archived closeout metrics live in [`experiments/2026-12-08_five_model_release_closeout/summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json).

---

## 1. Latest Standalone vLLM FP8 W8A8: Tier-B `TP=8` & Full 744B `TP=8+EP=8` (`release baseline v0.1.0a0-rc`, `2026-12-07`)

Executed on `8x NVIDIA B200` (`rl_v32`, `vLLM 0.32.0`, `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, `--check-zero-ulp`; archived in [`experiments/2026-12-08_five_model_release_closeout/report.md`](../../../experiments/2026-12-08_five_model_release_closeout/report.md) and [`summary.json`](../../../experiments/2026-12-08_five_model_release_closeout/summary.json); wall ratio `= T_invariant / T_stock`, `< 1.0` faster):

| Model & Topology (`v0.1.0a0-rc`) | Case (`B / P / G`) | Stock Native Steady | Inv FP8 Steady | Steady Ratio (`%`) | Stock Native Ragged | Inv FP8 Ragged | Ragged Ratio (`%`) | `0-ULP` (`B=1 == B=N`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| Tier-B (`7L`), `TP=8` | `bs96_p256_g256` | `0.784s` (`31,362.3 tok/s`) | `0.813s` (`30,223.4`) | `1.0377x` (`+3.77%`) | `0.702s` (`21,895.0`) | **`0.665s` (`23,106.6`)** | **`0.9476x` (`-5.24%`)** | **PASS** (`0 / 1,024`) |
| Tier-B (`7L`), `TP=8` | `bs64_p512_g4096` | `10.503s` (`24,959.5 tok/s`) | `10.765s` (`24,351.5`) | **`1.0250x` (`+2.50%`)** | `9.151s` (`17,904.0`) | **`9.024s` (`18,155.2`)** | **`0.9862x` (`-1.38%`)** | **PASS** (`0 / 16,384`) |
| **Full 744B (`78L`), `TP=8+EP=8`** | `32/2048/256` (`mml=8192`) | n/a | **`8.656s`** (`946.4` gen / `8,518.0` tot) | standalone receipt | n/a | **`6.358s`** (`805.3` gen / `6,003.6` tot) | standalone receipt | **PASS** (`0 / 1,024`) |

- **Tier-B `TP=8` `4K` steady overhead cut `+11.5% -> +2.50%`**, ragged beats stock on both `bs96` (`-5.24%`) and `4K` (`-1.38%`), and **Full 744B `TP=8+EP=8`** earns its first standalone vLLM `0-ULP` receipt (`0 / 1,024` bit diffs).

---

## 2. Historical Tier-B (`7L, 42.6B`) Standalone vLLM FP8 W8A8 (`TP=4` & `TP=8`, `2026-12-02`)

Executed on `NVIDIA B200` (`rl_v32`, `vllm==0.32.0+batchinvariant1.precompiled`, mandatory
`VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE` CUDA Graphs, fail-closed `kv_cache_dtype="bfloat16"`,
`SymmP2PAllReduce` + 32-CTA copy-only NCCL AllGather, and `enable_flashinfer_autotune=false`):

| Topology & Case | Stock Native Steady | Invariant FP8 Steady | Steady Ratio | Stock Native Ragged | Invariant FP8 Ragged | Ragged Ratio | `0-ULP` Parity (`B=1 == B=N`) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `TP=4`, `bs96_p256_g256` | `1.052s` (`23,361 tok/s`) | **`0.987s`** (`24,906 tok/s`) | **`0.938x`** | `0.915s` (`16,778 tok/s`) | **`0.795s`** (`19,313 tok/s`) | **`0.869x`** | **PASS** (`0 / 1,024`) |
| `TP=4`, `bs64_p512_g4096` | `14.707s` (`17,824 tok/s`) | **`13.395s`** (`19,570 tok/s`) | **`0.911x`** | `11.922s` (`13,743 tok/s`) | **`10.663s`** (`15,366 tok/s`) | **`0.894x`** | **PASS** (`0 / 16,384`) |
| `TP=8`, `bs96_p256_g256` | `0.770s` (`31,898 tok/s`) | `0.809s` (`30,364 tok/s`) | `1.051x` | `0.671s` (`22,882 tok/s`) | **`0.666s`** (`23,076 tok/s`) | **`0.993x`** | **PASS** (`0 / 1,024`) |
| `TP=8`, `bs64_p512_g4096` | `9.690s` (`27,053 tok/s`) | `10.802s` (`24,269 tok/s`) | `1.115x` | `8.758s` (`18,707 tok/s`) | `8.872s` (`18,467 tok/s`) | `1.013x` | **PASS** (`0 / 16,384`) |

---

## 3. Key Engineering Takeaways

- **Beats Stock Native at `TP=4` and Matches Ragged Parity at `TP=8`:** At `TP=4`, Invariant FP8 outperforms stock native across every steady and ragged benchmark (`0.869x–0.938x`, `+6.6%` to `+15.1%` faster) while maintaining exact `0-ULP` parity. At `TP=8`, Invariant FP8 beats native ragged on `bs96_p256_g256` (`0.993x`, `23,076 tok/s`) and tracks within `+1.3%` on `bs64_p512_g4096` ragged (`1.013x`, `18,467 tok/s`).
- **Small-M PDL Decode & `sleep(level=2)` Lifecycle Hygiene:** Pre-routing small-M FP8 MoE decode onto 4 PDL-overlapped SM100 CuTe kernels (`src/invariant_kernel/kernels/common/fp8/small_m_cute.py`) eliminated DeepGEMM JIT cold spikes (`7.3x` steady recovery on `TP=8`). Deferring `SymmP2PAllReduce` initialization out of `CuMemAllocator(tag="weights")` until first `forward()` and refreshing `_rope_cos_sin_cache` in `load_weights()` prevents `cudaErrorIllegalAddress` across `sleep(level=2)` / `wake_up()` cycles (verified in `tests/vllm/test_glm5_vllm_invariant.py` and `tests/vllm/test_glm5_tiny_smoke.py`).
- **V2 Sampler + Prompt Logprobs Parity:** `src/invariant_kernel/integrations/vllm/sampling_v2.py` wraps both `GPUModelRunner.sampler` and `prompt_logprobs_worker` (`GLM5_V2_SAMPLER_CONFIG`), ensuring `0-ULP` logprobs across all prefill and decode steps.
