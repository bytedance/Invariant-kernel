<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Stage 2 & 3A/3B Runbook & CLI Reference: Standalone SFT & vLLM Inference Benchmarks

This runbook defines the standardized Stage 2 (vLLM inference) and Stage 3A/3B
(VeOmni SFT) standalone benchmark suites, MFU/HFU accounting protocol, and exact CLI
reproduction commands on `8x NVIDIA B200` (SM100) for:

- **Pure-text VeOmni SFT training** ([`tools/bench_veomni_train_standalone.py`](../../tools/bench_veomni_train_standalone.py)):
  decouples multi-GPU FSDP2 × EP throughput, peak HBM, exact `6N` MFU / `8N` HFU,
  communication-hiding knees, and pure-GPU `--profile-breakdown` anomaly audits
  from full 8-GPU RL launches.
- **Standalone vLLM rollout inference** ([`tools/bench_vllm_standalone.py`](../../tools/bench_vllm_standalone.py)):
  decouples fixed-length (`ignore_eos=True`) steady-state, ragged mixed prefill+decode,
  and `B=1` vs `B=N` `0-ULP` logprob parity checks from RL orchestration.

Stage 2 & 3A/3B standalone benchmarks sit between Stage 1 kernel qualification
([`kernel-benchmark-campaign.md`](kernel-benchmark-campaign.md)) and Stage 4
multi-arm RL runs (see [Five-Stage Performance & Realism Pipeline](../testing.md#five-stage-performance--realism-pipeline-kernel---inference---sft-3a---sft-3b---rl)
and Decision 0018).
**All per-model numerical tables live in a single canonical location under [`docs/benchmarks/`](../benchmarks/README.md)** (never duplicated here):

| Model | Stage 2: Standalone vLLM Inference | Stage 3A & 3B: Standalone SFT | Stage 1 & Stage 4 Links |
| --- | --- | --- | --- |
| **Qwen3.5-35B-A3B** | [docs/benchmarks/qwen35/inference.md](../benchmarks/qwen35/inference.md) | [docs/benchmarks/qwen35/sft.md](../benchmarks/qwen35/sft.md) | [kernel](../benchmarks/qwen35/kernel.md), [rl](../benchmarks/qwen35/rl.md) |
| **Qwen3.8-Flash-Next** | [docs/benchmarks/qwen38/inference.md](../benchmarks/qwen38/inference.md) | [docs/benchmarks/qwen38/sft.md](../benchmarks/qwen38/sft.md) | [kernel](../benchmarks/qwen38/kernel.md), [rl](../benchmarks/qwen38/rl.md) |
| **Qwen4-35B-A3B (`TP=1`)** | [docs/benchmarks/qwen4_35b/inference.md](../benchmarks/qwen4_35b/inference.md) | [docs/benchmarks/qwen4_35b/sft.md](../benchmarks/qwen4_35b/sft.md) | [kernel](../benchmarks/qwen4_35b/kernel.md), [rl](../benchmarks/qwen4_35b/rl.md) |
| **GLM-5.3 (`744B`)** | [docs/benchmarks/glm5/inference.md](../benchmarks/glm5/inference.md) | [docs/benchmarks/glm5/sft.md](../benchmarks/glm5/sft.md) | [kernel](../benchmarks/glm5/kernel.md), [rl](../benchmarks/glm5/rl.md) |
| **Gemma 4 26B-A4B-it** | [docs/benchmarks/gemma4/inference.md](../benchmarks/gemma4/inference.md) | [docs/benchmarks/gemma4/sft.md](../benchmarks/gemma4/sft.md) | [kernel](../benchmarks/gemma4/kernel.md), [rl](../benchmarks/gemma4/rl.md) |
| **Inkling-2-Small (`594B`)** | [docs/benchmarks/inkling2/inference.md](../benchmarks/inkling2/inference.md) | [docs/benchmarks/inkling2/sft.md](../benchmarks/inkling2/sft.md) | [kernel](../benchmarks/inkling2/kernel.md), [rl](../benchmarks/inkling2/rl.md) |

---

## 1. Runtime Stack, MFU Methodology & Allocator Hygiene

- **Hardware / environment pins & exact `6N` MFU / `8N` HFU formulas:** See
  [`docs/benchmarks/README.md`](../benchmarks/README.md) (primary `2,250 TFLOPS` B200 BF16
  dense Tensor Core peak / reference `1,800 TFLOPS`; `config.json`-derived active parameters
  excluding `embed_tokens` and frozen PLE lookup tables; per-`(seq_len, tok/GPU)` causal
  attention / SWA / QSA / GDN accounting; `grad_ckpt=True` `8N` HFU recomputation multiplier).
- **Real dataset mandate (DAPO-Math-17k default):** `tools/bench_veomni_train_standalone.py`
  defaults to `--dataset-path ./data/dapo17k` (prepared via
  `python tools/prepare_rl_assets.py dataset dapo17k`) and packs real tokenized math text
  rather than synthetic random token IDs, ensuring realistic MoE expert-routing skew and
  true SFT cross-entropy loss (`loss_mean`). Never use `--dataset-path synthetic` for
  reported Stage 3A/3B MFU or bottleneck audits (`synthetic` is retained strictly as an
  explicit opt-out for isolated CPU/debug probes).
- **Persistent NVMe compile cache:** `~/.cache/invariant_kernel/rl_cache` (auto-wired via `--cache-root`
  and populated ahead of time via [`tools/precompile_kernels.py`](../../tools/precompile_kernels.py)).
- **Precision & offload hygiene:** Runs directly under VeOmni FSDP2
  `MixedPrecisionConfig(enable=True)` without an outer `torch.autocast` wrapper, and defaults
  to `--no-async-activation-offload` (`enable_async_activation_offload=False`) so PCIe D2H
  stalls never mask GPU kernel performance unless explicitly opted in at `64K+` near HBM ceiling.
- **Allocator hygiene near HBM ceiling:** Do **not** set
  `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` on high-memory 8×B200 SFT runs near
  `175+ GiB` reserved (e.g., Qwen3.8 `32K EP=8`), where `20 MiB` virtual-segment OOM-retries
  can introduce `+11s` host stalls while pure GPU kernel time stays unchanged (see
  operational notes).

### 1.1 Mandatory CPU Roofline Pre-Flight, Two-Phase SFT MFU Gates & Bottleneck Audit

Per Decision 0018
and 5-stage onboarding pipeline, **never launch blind multi-GPU sweeps or jump directly into multi-node RL**:

1. **CPU Roofline Pre-Flight (`tools/proofline/fsdp_offload_roofline.py`):**
   Hard-filters only illegal divisibility and blatant physical OOM (`> 1.15×` HBM / Host RAM);
   **never** hard-prunes by predicted MFU. Ranks feasible/tight `(FSDP, EP, TP, CP, offload, t_mb_cap)`
   candidates by FSDP/PCIe communication-hiding knees, EP intra-NVLink vs cross-node-IB regime,
   and optimizer amortization ratio:
   ```bash
   # Set VENV_DIR to your bootstrapped unified Python 3.12 (vLLM 0.35.0 / VeRL 0.10.0) virtualenv.
   # Training parallelism & micro-batch knee screening (with optional Stage 3A calibration):
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
     "${VENV_DIR}/bin/python" tools/proofline/fsdp_offload_roofline.py \
     --config-json /path/to/model/config.json --n-gpus 32 --t-gpu 131072 --m-mini 1 --seq-len 8192 \
     --plan --plan-fsdp-sizes 32,16 --plan-ep-sizes 1,2,4,8,16 --plan-t-mb-caps 16384,32768,65536

   # Inference TP weight/KV headroom & SymmP2P decode pre-flight:
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
     "${VENV_DIR}/bin/python" tools/proofline/fsdp_offload_roofline.py \
     --config-json /path/to/model/config.json --seq-len 4096 \
     --plan-inference --infer-weight-bytes 1 --infer-kv-bytes 2 --infer-batch-size 64
   ```
2. **Two-Phase SFT MFU Gates (`6N` MFU `@2,250 TFLOPS`):**
   - **Stage 3A (Single-node `8×B200` reduced-layer `L=4..8` SFT):** isolate kernel & intra-node
     `FSDP × EP` efficiency without CPU offload, optimize `6N` MFU toward **`~30%`**, and pass
     its output JSON into `--calibrate-from-sft-json` for Stage 3B. *(Models fitting full-depth
     on 8 GPUs merge 3A/3B.)*
   - **Stage 3B (Full-model multi-node SFT, e.g. `32×B200` with `--fsdp-cpu-offload` where needed):**
     **hard exit gate `6N MFU >= 18.0%`** (`@2,250 TFLOPS`; explicit allowlist floors:
     `qwen38 >= 10.0%`, `qwen4_35b >= 14.5%`) on official checkpoint weights and real DAPO-Math-17k
     (`--dataset-path ./data/dapo17k`) required before launching multi-node RL.
3. **Mandatory Fine-Grained Bottleneck Audit:** Every Inference/SFT/RL run must record
   wall-time decomposition (`fwd / bwd / grad_acc / clip / opt / host bubble` + GPU duty cycle),
   pure-GPU kernel category shares (`--profile-breakdown`), and top-3 hotspot Roofline attribution
   naming the `#1` next optimization target (template in 5-stage onboarding pipeline).

---

## 2. Standardized `--suite` Definitions & Reproduction Commands

### A. Standalone 8-GPU SFT Suites (`tools/bench_veomni_train_standalone.py`)

`--suite custom` (default) preserves explicit `--seq-len` and `--tokens-per-gpu` sweeps.
`--suite quick` and `--suite long` select frozen, seed-deterministic (`--seed 42`)
multi-`(seq_len, tokens_per_gpu)` workload matrices per model profile:

| Model Profile | Default EP (`8 GPUs`) | `--suite quick` `(seq_len, tok/GPU)` | `--suite long` `(seq_len, tok/GPU)` | Notes |
| --- | ---: | --- | --- | --- |
| `qwen35` | `1` | `(4096, 65536)`, `(32768, 65536)` | `(4096, 65536)`, `(32768, 65536)`, `(65536, 262144)`, `(131072, 262144)`, `(262144, 262144)` | Packed varlen (`use_remove_padding=True`), fits in HBM with `--no-async-activation-offload` through `256K@256K` (`98.66 GiB`) |
| `qwen38` | `8` | `(4096, 16384)`, `(4096, 32768)` | `(4096, 16384)`, `(4096, 32768)`, `(4096, 65536)`, `(32768, 65536)` | `ple_cpu_offload=True` default; **`65536 tok/GPU` on `8xB200` requires `--async-activation-offload`** (pass explicitly for `long`) |
| `qwen4_35b` | `1` | `(4096, 65536)`, `(32768, 65536)` | `(4096, 65536)`, `(32768, 65536)`, `(65536, 131072)`, `(131072, 262144)` | `ple_cpu_offload=True` default (`38.15 GiB` PLE at `ple_layer_ids=[2]`); `FSDP=8, EP=1` optimal on `1x8xB200` (`invariant_veomni` & `invariant_veomni_fp8`) |
| `glm5` | `8` | `(4096, 16384)`, `(4096, 32768)` | `(4096, 16384)`, `(4096, 32768)`, `(4096, 65536)`, `(32768, 65536)` | `Stage 3A` shallow/Tier-B runs on `8xB200`; full 744B `Stage 3B` (`32–64xB200`) requires `--fsdp-cpu-offload` (FSDP2 `CPUOffloadPolicy` + fast EP stream load + CPU `AdamW` timing, mutually exclusive with `--async-activation-offload`) |
| `gemma4` | `1` | `(4096, 32768)`, `(4096, 65536)` | `(4096, 65536)`, `(32768, 65536)`, `(65536, 131072)` | Native SM100 varlen sequence packing (`use_remove_padding=True` via `cu_seq_lens_q/k`); dense fallback when `use_remove_padding=False` |
| `inkling2` | `8` | `(4096, 16384)`, `(4096, 32768)` | `(4096, 16384)`, `(4096, 32768)`, `(4096, 65536)`, `(8192, 65536)`, `(16384, 65536)` | `Stage 3A` Tier-B 6L runs on `8xB200`; full 48L `594B` `Stage 3B` (`32xB200`) runs `FSDP=32 × EP=8` with `--fsdp-cpu-offload` (`invariant_veomni_fp8`) |

- **Additional SFT CLI options:** Pass `--fsdp-cpu-offload` (mutually exclusive with `--async-activation-offload`) to enable FSDP2 `CPUOffloadPolicy` + fast EP stream loading + CPU `AdamW` timing for 594B/744B-class runs. `--dataset-path` defaults to `./data/dapo17k` (DAPO-Math-17k, `.parquet`/`.jsonl`/`.json`/`.txt`) so all SFT runs benchmark real tokenized text with SFT loss reporting instead of synthetic random tokens.

```bash
# CPU-only validation & per-point FLOPs dry-run (all 6 models):
for prof in qwen35 qwen38 qwen4_35b glm5 gemma4 inkling2; do
  CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
    "${VENV_DIR}/bin/python" tools/bench_veomni_train_standalone.py \
    --model-profile "$prof" --suite long --gpus 0,1,2,3,4,5,6,7 --dry-run
done

# Qwen3.5 8xB200 SFT (both arms side-by-side, quick or long, with pure-GPU breakdown):
"${VENV_DIR}/bin/python" tools/bench_veomni_train_standalone.py \
  --model-profile qwen35 --arm both --suite quick --gpus 0,1,2,3,4,5,6,7 \
  --warmup-iters 1 --bench-iters 3 --profile-breakdown \
  --json /tmp/q35_sft_quick.json --markdown /tmp/q35_sft_quick.md

"${VENV_DIR}/bin/python" tools/bench_veomni_train_standalone.py \
  --model-profile qwen35 --arm invariant_veomni --suite long --gpus 0,1,2,3,4,5,6,7 \
  --warmup-iters 2 --bench-iters 3 --profile-breakdown \
  --json /tmp/q35_sft_long.json --markdown /tmp/q35_sft_long.md

# Qwen3.8 8xB200 SFT (quick fits without offload; long requires --async-activation-offload at 64K):
"${VENV_DIR}/bin/python" tools/bench_veomni_train_standalone.py \
  --model-profile qwen38 --arm invariant_veomni --suite quick --gpus 0,1,2,3,4,5,6,7 \
  --warmup-iters 2 --bench-iters 3 --profile-breakdown \
  --json /tmp/q38_sft_quick.json --markdown /tmp/q38_sft_quick.md

"${VENV_DIR}/bin/python" tools/bench_veomni_train_standalone.py \
  --model-profile qwen38 --arm invariant_veomni --suite long --async-activation-offload \
  --gpus 0,1,2,3,4,5,6,7 --warmup-iters 2 --bench-iters 3 --profile-breakdown \
  --json /tmp/q38_sft_long.json --markdown /tmp/q38_sft_long.md

# Gemma 4 8xB200 SFT:
"${VENV_DIR}/bin/python" tools/bench_veomni_train_standalone.py \
  --model-profile gemma4 --arm both --suite quick --gpus 0,1,2,3,4,5,6,7 \
  --warmup-iters 1 --bench-iters 3 --profile-breakdown \
  --json /tmp/g4_sft_quick.json --markdown /tmp/g4_sft_quick.md
```

### Multi-Node (`4 × 8 × B200 = 32 GPUs`) Standalone SFT Sweeps (`--nnodes` + `torchrun --_worker`)

For multi-node `FSDP × EP` sweeps (including cross-node `EP=16/32`, which automatically
dispatches to 2-level hierarchical `0-ULP` EP in `common/moe/ep_hier_all2all.py` when
ranks are evenly distributed across `>= 2` physical nodes on SM100):

1. **Plan & verify world breakdown on CPU (`--nnodes 4 --dry-run`):**
   ```bash
   CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
     "${VENV_DIR}/bin/python" tools/bench_veomni_train_standalone.py \
     --model-profile qwen38 --arm invariant_veomni --nnodes 4 --gpus 0,1,2,3,4,5,6,7 \
     --fsdp-sizes 32,16 --ep-sizes 1,2,4,8,16,32 --seq-len 8192 \
     --tokens-per-gpu 8192,16384,32768,49152,65536,81920 --dry-run
   ```
2. **Launch one synchronized `(arm, fsdp_size, ep_size)` slice across all 4 nodes (`NODE_RANK=0..3`):**
   ```bash
   # Execute symmetrically on each node (NODE_RANK=0..3, MASTER_ADDR=<node0_ip>, MASTER_PORT=29500).
   # Export your cluster's RoCEv2/IB NCCL transport variables (e.g., NCCL_NET, NCCL_IB_HCA) before launch;
   # place any wrapper script and --json output path on shared cluster storage (never node-local /tmp).
   "${VENV_DIR}/bin/torchrun" \
     --nnodes=4 --nproc_per_node=8 --node_rank="${NODE_RANK}" \
     --master_addr="${MASTER_ADDR}" --master_port="${MASTER_PORT:-29500}" \
     tools/bench_veomni_train_standalone.py --_worker \
     --model-profile qwen38 --arm invariant_veomni \
     --fsdp-size 32 --ep-sizes 16 --seq-len 8192 \
     --tokens-per-gpu 8192,16384,32768,49152,65536,81920 \
     --grad-ckpt --ple-cpu-offload --no-async-activation-offload \
     --warmup-iters 2 --bench-iters 3 --profile-breakdown \
     --json "${SHARED_OUT_DIR}/inv_fsdp32_ep16.json"
   ```
   - `tools/bench_veomni_train_standalone.py` uses an `1800s` process-group timeout, symmetric cross-rank `projected_oom` guards (`base_alloc_gib` + `0.865` alloc cap + high-`resv` fragmentation check), and rank-0 atomic partial JSON flushing (`.json.partial.tmp` -> `os.replace`) so completed points are durable after every `tokens/GPU` step.

### B. Standalone vLLM Inference Suites (`tools/bench_vllm_standalone.py`)

`--suite single` (default) runs explicit `--batch-size / --prompt-len / --gen-len`.
`--suite quick` runs `bs96_p256_g256` + `bs64_p512_g4096`; `--suite long32k` adds
`bs32_p512_g16384` + `bs16_p512_g32768`; `--suite concurrency` sweeps
`B = (1, 2, 16, 32, 64, 96, 128, 256, 512)` at `P=512, G=128` inside **one** booted `LLM`
instance per arm (automatically enforcing `max_num_seqs >= 512` and `cudagraph_capture_sizes`
covering `512`). Every run records exact `engine_init_s`, per-iteration
`steady_iter_latencies_s`, and `steady_jitter_ratio = max(iters) / median(iters)` (hard
`JITTER_FAIL` redline `<= 1.25x`). All models run under `VLLM_COMPILE` (`mode=3`) +
`FULL_AND_PIECEWISE` CUDA Graphs (`--arm both` executes `stock` and `invariant` in parallel
when `len(--gpus) >= 2 * TP`; all six models share the unified vLLM
`0.35.0` environment in [`docs/environment.md`](../environment.md)):

```bash
# Qwen3.5 (TP=1, parallel stock || invariant on 2 GPUs, long32k + 0-ULP parity):
"${VENV_DIR}/bin/python" tools/bench_vllm_standalone.py \
  --model-profile qwen35 --arm both --suite long32k --gpus 6,7 \
  --check-zero-ulp --json /tmp/bench_qwen35_long32k.json

# Gemma 4 (TP=1, parallel stock || invariant on 2 GPUs, long32k + 0-ULP parity):
"${VENV_DIR}/bin/python" tools/bench_vllm_standalone.py \
  --model-profile gemma4 --arm both --suite long32k --gpus 4,5 \
  --check-zero-ulp --json /tmp/bench_gemma4_long32k.json

# Qwen3.8 (TP=4 / EP=4, sequential stock then invariant on 4 GPUs, quick + 0-ULP parity):
"${VENV_DIR}/bin/python" tools/bench_vllm_standalone.py \
  --model-profile qwen38 --arm both --suite quick --tensor-parallel-size 4 --gpus 0,1,2,3 \
  --check-zero-ulp --json /tmp/bench_qwen38_quick.json
```

---

## 3. Stage 4: Multi-Arm & Single-Job RL Benchmarks (`tools/run_3arm_rl_suite.sh` & `tools/launch_rl_job.sh`)

For repeatable single-node `8xB200` and multi-node Stage 4 RL speed + `0-ULP` parity comparisons between
`native_veomni`, `invariant_veomni` (or `invariant_veomni_fp8`), and `native_veomni_tis` (e.g., `qwen35` via
[`configs/rl/recipes/qwen35_dapo.yaml`](../../configs/rl/recipes/qwen35_dapo.yaml) and
`qwen38` via
[`configs/rl/recipes/qwen38_dapo_8gpu.yaml`](../../configs/rl/recipes/qwen38_dapo_8gpu.yaml)),
use [`tools/run_3arm_rl_suite.sh`](../../tools/run_3arm_rl_suite.sh) or [`tools/launch_rl_job.sh`](../../tools/launch_rl_job.sh)
(full walkthrough in [`second-machine-rl-quickstart.md`](second-machine-rl-quickstart.md)):

```bash
# CPU-only launch-command preview across 3-arm and single-job launchers:
bash tools/run_3arm_rl_suite.sh --model qwen35 --dataset dapo --steps 6 --skip-init --dry-run
bash tools/launch_rl_job.sh --recipe configs/rl/recipes/qwen38_dapo_8gpu.yaml --steps 6 --console-only --dry-run
```

---

## 4. Contract & Realism Unit Tests

- Standalone SFT CLI, suite definitions, per-point FLOPs/MFU/HFU accounting, and pure-GPU
  breakdown tests live in `tests/trainer/test_bench_veomni_train_standalone.py`.
- Cross-model heterogeneous-route / Zipf / ragged kernel realism gates live in
  `tests/contracts/test_kernel_realism_contracts.py` (see also [`docs/environment.md`](../environment.md)).
