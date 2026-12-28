<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Inkling-2-Small — Stage 2: Standalone vLLM Inference (`TP=8 + EP=8`)

Per-stage navigation: [Overview](../README.md) | [Kernel](kernel.md) | **Inference** | [SFT](sft.md) | [RL](rl.md).
Implementation contract lives in [`docs/implementation/inkling2.md`](../../implementation/inkling2.md)
and Decision 0021;
CLI reproduction commands live in [`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../runbooks/standalone-sft-and-inference-benchmarks.md).

---

## 1. CPU Roofline Pre-Flight (`1×8×B200`, Full 48L `594.05B` MXFP8/FP8 W8A8)

Screened via `tools/proofline/fsdp_offload_roofline.py` with exact mixed MXFP8/BF16 weight accounting (`587.07B` MXFP8 E4M3 + `1/32` UE8M0 scales + `6.66B` BF16 dense text + `0.328B` frozen BF16 ViT = **`576.84 GiB`** total -> **`72.79 GiB/GPU`** at `TP=8 + EP=8`, `48` local experts, `6Q / 1KV` heads/rank, `4.0 KiB/tok` full KV across `8` global layers, `20.0 MiB/seq` capped SWA KV across `40` local layers, and `~0.38–1.50 GiB/GPU` `InklingConvState` paged conv cache at `BS=64`):

| Scenario (`BS`, `seq`, `gmu`, mode) | `TP` | Status | Exact Weights / GPU | KV + Conv / GPU | Exact KV Headroom | Wake Margin | Decode Read | TP P2P Floor | P2P Share | Verdict |
| --- | ---: | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `BS=64, seq=4K, gmu=0.88` (standalone) | `4` | **OOM** | `144.4 GiB` | `4.9 GiB` | `-2.4 GiB` | `+18.4 GiB` | `17.99 ms` | `1.73 ms` | `8.8%` | Rejected (Decision 0021) |
| `BS=1, seq=4K, gmu=0.88` (standalone) | `8` | **FEASIBLE** | **`72.8 GiB`** | `0.04 GiB` | `+74.1 GiB` | `+18.4 GiB` | `0.37 ms` | `1.73 ms` | `82.2%` | P2P-latency bound (`SymmP2P` critical) |
| **`BS=64, seq=4K, gmu=0.88` (standalone)** | **`8`** | **FEASIBLE** | **`72.8 GiB`** | `3.7 GiB` | **`+70.4 GiB`** | `+18.4 GiB` | `8.99 ms` | `1.73 ms` | `16.1%` | Clean HBM-BW regime |
| **`BS=64, seq=16K, gmu=0.88` (standalone)** | **`8`** | **FEASIBLE** | **`72.8 GiB`** | `6.7 GiB` | **`+67.4 GiB`** | `+18.4 GiB` | `9.50 ms` | `1.73 ms` | `15.4%` | `~15–17M` full KV tokens across batch |
| **`BS=64, seq=32K, gmu=0.88` (standalone)** | **`8`** | **FEASIBLE** | **`72.8 GiB`** | `10.7 GiB` | **`+63.4 GiB`** | `+18.4 GiB` | `10.17 ms` | `1.73 ms` | `14.5%` | Clean long-context headroom |
| **`BS=64, seq=16K, gmu=0.85` (colocated RL)** | **`8`** | **FEASIBLE** | **`72.8 GiB`** | `6.7 GiB` | **`+62.1 GiB`** | **`+18.3 GiB`** | `9.50 ms` | `1.73 ms` | `15.4%` | **Recommended RL rollout config** |

---

## 2. Stage 2 — `8×B200` Tier-B 6L (`76.16B`) Standalone vLLM (`TP=8 + EP=8`)

Executed on `1×8×B200` (`rl_v35_inkling2`, `vllm==0.35.0rc1+batchinvariant1`, authentic MXFP8 UE8M0 Tier-B 6L checkpoint, `TP=8`, `EP=8`, fail-closed `kv_cache_dtype="bfloat16"`, mandatory `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` CUDA Graphs, `enable_chunked_prefill=True`, `enable_prefix_caching=True`, `gpu_memory_utilization=0.85`, `max_model_len=8192`, `max_num_batched_tokens=16384`, `max_num_seqs=96`):

- **Warm NVMe Engine Init:** **`119.90 s`** total (`compilation: 2.53 s`, CUDA graph capture: `51 s` / `0.36 GiB`), `10.81 GiB` weights + non-torch overhead, `2.71 GiB` peak activation, and **`138.07–138.09 GiB`** usable KV cache per GPU (`177.08 / 178.35 GiB` startup free).

| Check / Workload | Configuration | Wall Latencies (3 Iters) | Throughput | `0-ULP` Parity |
| --- | --- | ---: | ---: | --- |
| **`B=1` vs `B=32` `0-ULP` Parity** | `P=512, G=128`, `4` samples (`512` tokens), prefix cache flushed between `B=32` and `B=1` | — | — | **`PASS`** (`token_id_mismatches=0`, **`logprob_bit_mismatches=0/512`**) |
| **Steady-State** | `B=32, P=512, G=128` (`16,384` prompt / `4,096` gen tok) | `[8.141, 5.447, 3.078] s` (`median=5.447s`, `min=3.078s`) | `751.96 gen_tok/s` (`23.50 tok/s/req`), `3,759.78 total_tok/s` | Covered above |
| **Ragged Mixed (`+1` Non-128)** | `B=32`, `P in {65, 129, 257, 385, 512}`, `G in {32, 64, 96, 128}` (`8,282` prompt / `2,560` gen tok) | `[0.415, 5.461, 0.412] s` (`median=0.415s`, `min=0.412s`) | **`6,163.52 gen_tok/s`** (`192.61 tok/s/req`), **`26,103.48 total_tok/s`** | Covered above |

- **Note on iter-to-iter spread:** The `5.461s` outlier on ragged iter-1 and monotonic steady-state drop (`8.141 -> 5.447 -> 3.078s`) correspond to first-hit JIT compilation on novel runtime token-count buckets before settling to `0.412–0.415s` steady ragged latency. Full 48L `594.05B` standalone vLLM sweep remains pending official 48L checkpoint staging on `8×B200`.

---

## 3. Layer 2 Tiny Lifecycle & Tier-A Cross-Stack Parity

| Verification Boundary | Suite / Probe | Result | Verified Contract |
| --- | --- | :---: | --- |
| Tiny 6-Stage Multimodal Lifecycle (`1×B200`) | [`tests/verl/test_e2e_tiny_model_lifecycle.py`](../../../tests/verl/test_e2e_tiny_model_lifecycle.py) (`test_e2e_tiny_model_lifecycle[inkling2]`) | **PASS** | Full 6-stage `0-ULP` VeOmni FSDP2 vs vLLM parity (`V=200,058`), weight reload, `sleep(level=2)` / `wake_up()` with `visual.*` preservation |
| Compile Policy Guard (`1×B200`) | [`tests/verl/test_e2e_tiny_model_lifecycle.py`](../../../tests/verl/test_e2e_tiny_model_lifecycle.py) (`test_tiny_model_no_silent_eager_fallback[inkling2]`) | **PASS** | Enforces mandatory `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` with zero silent eager fallback |
| Tier-A 6L Cross-Stack E2E (`1×B200`, `pre-release`) | `HF/VeOmni(F) == vLLM(P) == vLLM(D)` (`S=17 +1`) | **PASS** | **`0 / 3,400,986`** bit diffs (`max_abs=0.0`, `cos=1.00000000`) in both BF16 and FP8 W8A8 UE8M0 |
