<div align="center">

# Invariant Kernel

**Fast and Bitwise-Consistent Kernels for LLM Reinforcement Learning, Training, and Inference** — *CuTe, CUDA, and Triton kernels that guarantee zero mismatch between rollout and training—down to the very last bit—while beating native open-source stacks in both speed and memory.*

`Exact Train-Inference Consistency` · `vLLM · Transformers · VeRL · VeOmni` · `Drop-In Plugin` · `MIT License`

[Why It Matters](#why-train-inference-consistency-matters) · [Speed & Memory](#speed--memory) · [Ecosystem](#works-with-your-stack) · [Install](#installation) · [Quick Start](#quick-start) · [Examples](examples/README.md) · [Verify](#how-consistency-is-verified) · [Docs](#documentation) · [Citation](#citation)

</div>

---

## Why Train-Inference Consistency Matters

On-policy RL algorithms like **GRPO** and **DAPO** assume that the inference engine (rollout) and the training framework evaluate the exact same policy. In practice, they don't: vLLM and the trainer use different kernels, batch sizes, and parallel reduction orders. Because floating-point addition depends on summation order, the same model weights and tokens produce slightly different log-probabilities during rollout vs. training — a gap known as **train-inference mismatch (TIM)**.

In real RL runs, that small numerical gap compounds into big headaches:
- **Training instability & silent collapse:** Without carefully tuned importance-sampling corrections, RL reward can collapse mid-run — or look fine on training curves while final eval accuracy quietly drops.
- **Extra engineering & compute overhead:** Teams spend time tuning importance-sampling clipping and recomputing "old log-probs" on the trainer every step.

**Invariant Kernel removes the mismatch by rewriting both stacks from the ground up.** Instead of patching one side to approximate the other, we rewrite both the inference and training operator stacks around the same fixed reduction order:
- **Rewritten Inference Stack (Prefill & Decode):** Ground-up CuTe / CUDA / Triton kernels for attention, recurrent/linear-attention state, MoE, FP8 GEMM, paged cache, TP/EP collectives, and CUDA Graph replay — faster than stock serving on its own.
- **Rewritten Training Stack (Forward & Backward):** Ground-up forward and backward kernels with FSDP2, Expert Parallelism, sequence packing, and chunked output heads — significantly faster and lower-memory than native SFT stacks on its own.
- **Aligned by Construction (`Prefill == Decode == Train`):** Rollout prefill, rollout decode, and training forward share identical fixed-order arithmetic, guaranteeing exact token log-probabilities (`max diff == 0`) regardless of batch size or request mix — zero rollout correction needed (`IS ratio == 1.0`), direct reuse of rollout log-probs, and drop-in compatibility with standard checkpoints and open-source frameworks.

```mermaid
flowchart LR
    Ckpt["Standard Model Checkpoint<br/>(Unchanged Weights & Keys)"] --> Shared["Shared Fixed-Order Forward Math<br/>(Same Reduction Order Everywhere)"]
    Shared -->|"vLLM Plugin"| Rollout["Rewritten Inference Stack<br/>(Prefill & Decode Kernels)"]
    Shared -->|"Runtime Adapters"| Train["Rewritten Training Stack<br/>(Forward + Fast Custom Backward)"]
    Rollout --> Serve["Standalone vLLM Serving<br/>(Faster + Batch-Invariant)"]
    Train --> SFT["Standalone Multi-GPU SFT<br/>(Faster + Lower Memory)"]
    Rollout --> Match["Exact Log-Prob Parity<br/>(max diff == 0)"]
    Train --> Match
    Match --> RL["Stable On-Policy RL<br/>(No IS Hacks · Reuse Rollout Log-Probs)"]
```

---

## Speed & Memory

> [!TIP]
> **Bitwise consistency does not make training or serving slow.** Across kernels, standalone vLLM serving, multi-GPU SFT, and end-to-end RL, Invariant Kernel matches or beats native open-source stacks while using significantly less GPU memory.

![Invariant Kernel BF16 Speed and Peak Memory vs. Native Stacks](docs/assets/speed_memory.png)

- **Kernels (5,558 shapes on B200):** Across Attention, GDN, MLA/DSA, MoE, GEMM, and Norms, our bitwise-consistent kernels match or beat FlashAttention-4, FlashInfer, SonicMoE, FLA, FlashQLA, Liger, and cuBLAS on **93.3% of latency tests** and **96.0% of memory tests**.
- **Standalone SFT (vs. native VeOmni):**
  - **Qwen3.5-35B (8×B200):** `21.5%–29.5%` MFU (native `13.3%` @ 4K, up to `-24 GiB` peak HBM)
  - **Gemma-4-26B (8×B200):** `23.1%–25.0%` MFU vs. `5.5%` native (`4.17×`, `-109 GiB` HBM)
  - **Qwen4-35B (8×B200):** `17.5%` MFU (native OOMs)
  - **Qwen3.8-Flash-Next 180B (8×B200):** `13.6%` MFU (native OOMs)
  - **GLM-5.3 744B (32–64×B200 Pure-FP8):** `25.2%` MFU (32×B200) / `29.1%` MFU (64×B200, `115.5%` weak scaling) @ 32K
  - **Inkling-2-Small 594B (32×B200 Wave-2 OTF):** `23.3%` MFU @ 32K (`-12 GiB` peak HBM)
  - **DeepSeek-V4.1-Flash 749B (32×B200 Pure-FP8):** `20.9%` 6N MFU (`26.1%` incl. Engram/ViT) @ 16K–32K (`degradations=[]`)
- **Standalone vLLM Serving (`CUDA Graphs` + `torch.compile` ON):** Matches or beats stock BF16 (`-5% to -7%` latency on Qwen4-35B, `-2%` on Qwen3.8 @ 4K); opt-in **FP8 W8A8** cuts latency by **`15%–28%`** vs. stock BF16 (`-22.8%` @ 4K / `-15.5%` @ 32K on Qwen3.5; `-27.7%` on Qwen4-35B).

### Real-World RL Impact

![On-Policy RL Stability Across 3 Benchmarks (Qwen3.5-35B-A3B, 100 Steps)](docs/assets/rl_stability.png)

- **Eliminates mismatch-driven collapse:** Across 100-step Qwen3.5 [Geo3K](experiments/2026-11-21_qwen35_35b_geo3k_100step/report.md), [DAPO-32K](experiments/2026-11-23_qwen35_35b_dapo32k_100step/report.md), and [MM-R1](experiments/2026-11-24_qwen35_35b_mmr1_rl_100step/report.md), native RL diverges (`peak KL = 49.7`) and mitigation heuristics (`TIS` / `Score Centering`) still trail Invariant Kernel (`0.939` vs. `0.874` on Geo3K; `0.941` vs. `0.752` on DAPO-32K; `0.748` vs. `0.588` on MM-R1).
- **Fast, bitwise-consistent RL up to 749B:**
  - **Qwen3.5-35B (8 GPUs):** `19.1%–20.7%` Actor MFU vs. `12.4%` native; opt-in FP8 W8A8 cuts step time by `17%–22%` (`2.28×` faster on Qwen4-35B) with exact bit-for-bit parity.
  - **Qwen3.8-Flash-Next 180B:** Fits on **8 GPUs** (native OOMs).
  - **GLM-5.3 744B (32–64 GPUs, 32K context):** `13.9%` Actor MFU (`1.42×` faster Pure-FP8 actor) with bitwise-consistent log-probs across every step ([Closeout Report](experiments/2026-12-08_five_model_release_closeout/report.md)).
  - **Inkling-2-Small 594B (32 GPUs, multimodal Geo3K):** `10/10` exact `0-ULP` steps (`624,006/624,006` tokens, `acc@1 = 85.36%`, [Inkling-2 Report](experiments/2026-12-08_inkling2_small_wave2_otf_sft_and_geo3k_rl/report.md)).
  - **DeepSeek-V4.1-Flash 749B (32 GPUs, DAPO & Geo3K multimodal):** Exact `0-ULP` across both DAPO (`1,265,275/1,265,275` tokens) and Geo3K multimodal (`479,697/479,697` tokens, [DeepSeek-V4.1 Report](experiments/2026-12-23_deepseek_v41_onboarding/report.md)).
- **Direct rollout log-prob reuse:** Because rollout and training log-probs match bit-for-bit (`max diff == 0`), the trainer can reuse rollout log-probs directly instead of recomputing `old_log_prob`, saving **`7.5s–36.9s/step`**.

> [!NOTE]
> Kernel, serving, SFT, and RL results are measured and verified separately at each stage; see [Benchmarks Overview](docs/benchmarks/README.md) and [`experiments/`](experiments/README.md) for full configs, hardware details, and structured summaries.

---

## Works With Your Stack

Invariant Kernel delivers its rewritten training and inference kernels through a **plugin and runtime adapter layer** — you do not need to fork your serving or training frameworks, and official model checkpoints work unchanged.

| Open-Source Framework | Pinned Version | How It Integrates | What It Enables |
| --- | --- | --- | --- |
| **vLLM** | `vLLM (0.35.0)` | Standard `vllm.general_plugins` plugin + 1 small compatibility patch (`patches/vllm/`) | Consistent rollout prefill & decode with CUDA Graphs and `torch.compile` enabled |
| **Hugging Face Transformers** | `Transformers (5.27.1)` | Lightweight runtime module adapters (`integrations/transformers/`) | Training forward matches vLLM rollout exactly, paired with fast custom backward |
| **VeOmni** | `VeOmni (0.1.15)` | FSDP2 + Expert Parallelism trainer adapters (`integrations/veomni/`) | Sequence-packed training, multi-GPU MoE parallelism, and opt-in FP8 / Pure-FP8 W8A8 |
| **VeRL** | `VeRL (0.10.0)` | Composable RL recipes & runtime hooks (`configs/rl/`, `entry/rl/`, `integrations/verl/`) | Automatic step-by-step exactness check, rollout log-prob reuse, and 3-arm A/B suites |

### Supported Models

| Model | Precision | Rollout & Training Setup | Benchmarks & Contracts |
| --- | --- | --- | --- |
| `google/gemma-4-26B-A4B-it` | BF16 | Rollout `TP=1`; VeRL HF/FSDP2 & VeOmni SFT | [Kernel](docs/benchmarks/gemma4/kernel.md) · [Serving](docs/benchmarks/gemma4/inference.md) · [SFT](docs/benchmarks/gemma4/sft.md) · [RL](docs/benchmarks/gemma4/rl.md) · [Training Guide](docs/implementation/training.md) |
| `Qwen/Qwen3.5-35B-A3B` | BF16 + opt-in FP8 W8A8 | Rollout `TP=1`; VeOmni `FSDP × EP` (`EP=1..8`) | [Kernel](docs/benchmarks/qwen35/kernel.md) · [Serving](docs/benchmarks/qwen35/inference.md) · [SFT](docs/benchmarks/qwen35/sft.md) · [RL](docs/benchmarks/qwen35/rl.md) · [GDN Design](docs/implementation/gdn.md) |
| `Qwen/Qwen3.8-Flash-Next` | BF16 + opt-in FP8 W8A8 | Rollout `TP=1..8`; VeOmni `FSDP × EP` (8–32 GPUs) | [Kernel](docs/benchmarks/qwen38/kernel.md) · [Serving](docs/benchmarks/qwen38/inference.md) · [SFT](docs/benchmarks/qwen38/sft.md) · [RL](docs/benchmarks/qwen38/rl.md) · [Qwen3.8 Guide](docs/implementation/qwen38.md) |
| `Qwen/Qwen4-35B-A3B` | BF16 + opt-in FP8 W8A8 | Rollout `TP=1`; VeOmni FSDP2 (8 GPUs) | [Kernel](docs/benchmarks/qwen4_35b/kernel.md) · [Serving](docs/benchmarks/qwen4_35b/inference.md) · [SFT](docs/benchmarks/qwen4_35b/sft.md) · [RL](docs/benchmarks/qwen4_35b/rl.md) · [Qwen4 Bridge](docs/implementation/qwen38.md#qwen4-35b-a3b-in-place-parameterization--zero-upgrade-bridge) |
| `zai-org/GLM-5.3-BF16` (`744B`) | BF16 + Pure-FP8 W8A8 | Rollout `TP=8 + EP=8`; VeOmni `FSDP × EP` (32–64 GPUs) | [Kernel](docs/benchmarks/glm5/kernel.md) · [Serving](docs/benchmarks/glm5/inference.md) · [SFT](docs/benchmarks/glm5/sft.md) · [RL](docs/benchmarks/glm5/rl.md) · [GLM-5.3 Guide](docs/implementation/glm5.md) |
| `thinkingmachines/Inkling-2-Small-MXFP8` (`594B`) | BF16 + MXFP8/FP8 W8A8 | Rollout `TP=8 + EP=8`; VeOmni `FSDP × EP` (32 GPUs) | [Kernel](docs/benchmarks/inkling2/kernel.md) · [Serving](docs/benchmarks/inkling2/inference.md) · [SFT](docs/benchmarks/inkling2/sft.md) · [RL](docs/benchmarks/inkling2/rl.md) · [Inkling-2 Guide](docs/implementation/inkling2.md) |
| `deepseek-ai/DeepSeek-V4.1-Flash-1214` (`749B`) | BF16 + Pure-FP8 W8A8 | Rollout `TP=8 + EP=8`; VeOmni `FSDP × EP` (32 GPUs) | [Kernel](docs/benchmarks/deepseek_v41/kernel.md) · [Serving](docs/benchmarks/deepseek_v41/inference.md) · [SFT](docs/benchmarks/deepseek_v41/sft.md) · [RL](docs/benchmarks/deepseek_v41/rl.md) · [DeepSeek-V4.1 Guide](docs/implementation/deepseek_v41.md) |

All seven models share a single Python `3.12` environment locked by [`uv.lock`](uv.lock) and [`provenance/sources.toml`](provenance/sources.toml) (`vLLM (0.35.0)`, `VeRL (0.10.0)`, `VeOmni (0.1.15)`, `Transformers (5.27.1)`, `PyTorch (2.14.0)`, `FlashAttention-4 (4.0.0b39)`, `CUTLASS DSL (4.8.0)`, and `DeepGEMM (559d79fb)`), with no separate C++ custom-allreduce build needed.

---

## Installation

### Option A — Existing B200 Environment (No Python / vLLM Reinstall, `< 2s`)

If you are already inside an SM100 (`B200`) container with Python `3.12`, `torch==2.14.0`, `nvidia-cutlass-dsl==4.8.0`, `flash-attn-4==4.0.0b39`, and `deep-gemm==2.6.1`, install `invariant_kernel` directly as a pure-Python + JIT package without touching your existing environment:

```bash
git clone https://github.com/bytedance/Invariant-kernel.git && cd Invariant-kernel
pip install --no-deps -e .
```

- **Works immediately with zero patches:** Standalone `invariant_kernel.ops` / `invariant_kernel.nn` kernels, `AutoInvariantModelForCausalLM` (`Transformers`), and `apply_invariant_kernel_to_veomni` (`VeOmni`), plus Qwen3.5 / Qwen3.8 / Qwen4-35B / GLM-5.3 / Inkling-2-Small / DeepSeek-V4.1-Flash on stock `vllm==0.35.0` (with `VLLM_DISABLE_COMPILE_CACHE=1`).

### Option B — Bare-Metal One-Command Pinned Setup

Starting from a bare B200 host — or running full reproducible qualification with the patched `DeepGEMM (559d79fb)` C++20 wheel, the Gemma 4 / compile-cache `vLLM (0.35.0)` seam wheel, and precompiled CuTe AOT caches — use `tools/init_rl_node.sh`:

```bash
git clone https://github.com/bytedance/Invariant-kernel.git && cd Invariant-kernel

# B1. Standalone SM100 kernels only (PyTorch + FA4 + CUTLASS + patched DeepGEMM; skips vLLM/VeRL/VeOmni):
bash tools/init_rl_node.sh --kernels-only

# B2. Full reproducible RL / vLLM / VeOmni stack (+ assets, warm AOT caches, and --check verification):
bash tools/init_rl_node.sh --model qwen35 --dataset geo3k
bash tools/init_rl_node.sh --model qwen35 --dataset geo3k --check

source .venv/bin/activate
```

### Option C — Thin-Shell Docker Image (`linux/amd64` & `linux/arm64`)

Build a self-contained image directly from `nvidia/cuda:13.1.2-devel-ubuntu24.04` (delegates to `tools/init_rl_node.sh --step env` under `/opt/invariant-kernel`, zero duplicated pins):

```bash
docker build -f docker/Dockerfile --build-arg TORCH_CUDA_ARCH_LIST="10.0a" -t invariant-kernel:sm100 .
# Reuse precompiled PyPI vLLM wheel (when compatible with host driver): --build-arg VLLM_SOURCE_BUILD=0
# Standalone kernels only: --build-arg KERNELS_ONLY=1
```

See [docs/environment.md](docs/environment.md) for full host requirements, multi-stage `COPY --from` layering onto custom cluster base images, exact version pins, and optional kernel precompilation (`tools/precompile_kernels.py`).

---

## Quick Start

| Usage Path | Best For | Entry Point | Runnable Examples (`0 GB` `--tiny-random` Supported) |
| --- | --- | --- | --- |
| **1. Drop-In vLLM Serving** | Batch-invariant serving (`bs=1 == bs=N`) with `mode=3` compile & CUDA Graphs | `invariant-vllm serve` / `create_vllm_llm` | [`examples/integrations/01_vllm_deterministic_serving.py`](examples/integrations/01_vllm_deterministic_serving.py) |
| **2. Drop-In HF & VeOmni** | Rollout-matched SFT / log-prob scoring + fast SM100 backward | `AutoInvariantModelForCausalLM` / `apply_invariant_kernel` / `compute_token_logprobs` | [`examples/integrations/02_verify_vllm_vs_trainer_0ulp.py`](examples/integrations/02_verify_vllm_vs_trainer_0ulp.py) · [`03_veomni_fsdp2_sft_minimal.py`](examples/integrations/03_veomni_fsdp2_sft_minimal.py) |
| **3. Standalone `ops` & `nn` Kernels** | Custom PyTorch, Megatron, TorchTitan, or SGLang models | `from invariant_kernel import ops, nn` (+ `ops.{gemma4,qwen38,glm5}`) | [`examples/kernels/`](examples/README.md#1-standalone-kernel--nnmodule-examples-exampleskernels) (`01`–`04`, `< 10s` each) |
| **4. Full 3-Arm VeRL Recipes** | On-policy GRPO / DAPO RL (`IS ratio == 1.0`, direct rollout log-prob reuse) | `python -m entry.rl.main` / `tools/run_3arm_rl_suite.sh` | [`examples/integrations/04_verl_dropin.sh`](examples/integrations/04_verl_dropin.sh) · [`configs/rl/`](configs/rl/README.md) |

Browse the complete zero-download (`--tiny-random`) and full-checkpoint walkthroughs in **[`examples/README.md`](examples/README.md)**.

### 1. Drop-In Deterministic vLLM Serving (`invariant-vllm` & `create_vllm_llm`)

`invariant-vllm serve` and `create_vllm_llm` automatically configure `VLLM_BATCH_INVARIANT=1`, model-scoped `VLLM_PLUGINS`, `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` CUDA Graphs (`src/invariant_kernel/integrations/vllm/compilation.py`), and required model flags (Qwen3.5 `C=64` aligned FP32 Mamba cache, Gemma 4 `--no-enable-chunked-prefill`, Qwen4-35B CPU-offloaded PLE `ngram_embedding`, Qwen3.8 `TP=4 + EP`, and GLM-5.3 `TP=8 + EP=8` BF16 KV cache):

```bash
# Launch deterministic OpenAI-compatible vLLM server (add --fp8 for SM100 FP8 W8A8):
# Option A users on stock vllm==0.35.0 (without +batchinvariant1): prefix VLLM_DISABLE_COMPILE_CACHE=1
invariant-vllm serve Qwen/Qwen3.5-35B-A3B
invariant-vllm serve Qwen/Qwen4-35B-A3B --fp8 --port 8000

# Inspect the exact underlying `VLLM_BATCH_INVARIANT=1 ... vllm serve ...` command for K8s / Slurm:
invariant-vllm serve Qwen/Qwen3.5-35B-A3B --print-cmd
```

Or in Python (configures plugins and runtime bridges automatically before importing `vllm.LLM`):

```python
from invariant_kernel import create_vllm_llm

# Option A users on stock vllm==0.35.0 (without +batchinvariant1): export VLLM_DISABLE_COMPILE_CACHE=1
llm = create_vllm_llm("Qwen/Qwen3.5-35B-A3B", fp8_w8a8=False)
```

Optimal GPU kernel schedules are selected automatically by SM capability with no manual tuning flags required ([Knobs](docs/implementation/knobs.md)).

### 2. Drop-In Hugging Face Transformers & VeOmni (Exact Log-Prob Parity)

`AutoInvariantModelForCausalLM.from_pretrained` (or in-place `apply_invariant_kernel` / `apply_invariant_kernel_to_veomni`) preserves checkpoint-exact FP32 `A_log` / router tensors during weight load, patches the bitwise-consistent forward + SM100 backward operator bundle, and pairs with `compute_token_logprobs` to match vLLM's rollout softmax denominator bit-for-bit without materializing `[B, S, V]` logits:

```python
import torch
from invariant_kernel import AutoInvariantModelForCausalLM, compute_token_logprobs

model = AutoInvariantModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-35B-A3B", fp8_w8a8=False
).to("cuda")
logprobs = compute_token_logprobs(
    model, input_ids, target_ids=target_ids, indices=pred_indices, temperature=1.0
)
# Bit-for-bit IEEE-754 FP32 match against vLLM processed_logprobs + autograd backward:
assert torch.equal(logprobs.detach().cpu().view(torch.int32), vllm_logprob_bits)
(-logprobs.mean()).backward()
```

For multi-GPU **VeOmni FSDP2 (`× EP`)** training (`examples/integrations/03_veomni_fsdp2_sft_minimal.py`):

```python
from invariant_kernel.veomni import (
    apply_invariant_kernel_to_veomni,
    veomni_eager_ops_config,
    veomni_fp32_param_context,
)

model = build_foundation_model(
    config_path=model_path,
    weights_path=model_path,
    torch_dtype="float32",
    attn_implementation="sdpa",
    ops_implementation=veomni_eager_ops_config(model_path),
    init_device="meta",
)
apply_invariant_kernel_to_veomni(model, fp8_w8a8=False)  # binds bitwise-consistent fwd + SM100 bwd + chunked LM head
with veomni_fp32_param_context(model, weights_path=model_path):
    model = build_parallelize_model(model, weights_path=model_path, **fsdp_kwargs)
```

### 3. Standalone `invariant_kernel.ops` & `invariant_kernel.nn` Primitives

Use framework-free batch-invariant SM100 kernels and checkpoint-compatible `torch.nn.Module` layers directly in any PyTorch codebase (Tier-2 model-specialized kernels live under `invariant_kernel.ops.{gemma4,qwen38,glm5}`):

```python
import torch
from invariant_kernel import nn, ops

x = torch.randn(129, 2048, device="cuda", dtype=torch.bfloat16)
norm = nn.InvariantRMSNorm(2048).to(device="cuda", dtype=torch.bfloat16)
proj = nn.InvariantLinear(2048, 2560).to(device="cuda", dtype=torch.bfloat16)

# Solo decode (bs=1) == prime-batch prefill/train (bs=129) down to the last bit:
out_bs1 = ops.bf16_linear(norm(x[:1]), proj.weight)
out_bs129 = proj(norm(x))
assert torch.equal(out_bs1, out_bs129[:1])
out_bs129.float().square().mean().backward()
```

### 4. Validate, Benchmark & Run On-Policy RL (`VeRL + VeOmni`)

All repository CLIs (`entry.rl.main`, `tools/run_3arm_rl_suite.sh`, `tools/bench_veomni_train_standalone.py`, and `tools/bench_vllm_standalone.py`) switch between untouched native baselines and Invariant Kernel with a single `--arm` flag and require **zero manual environment variables** (existing `verl.trainer.main_ppo` scripts can pass `$(invariant-vllm verl-args qwen35)` directly — see [`examples/integrations/04_verl_dropin.sh`](examples/integrations/04_verl_dropin.sh)):

```bash
# Drop directly into an existing `verl.trainer.main_ppo` command (add `--fp8` for SM100 FP8 W8A8):
python3 -m verl.trainer.main_ppo ... $(invariant-vllm verl-args qwen35)

# Validate single-variable Hydra diff on CPU before launching GPUs:
CUDA_VISIBLE_DEVICES="" python -m entry.rl.main validate \
  --recipe configs/rl/recipes/qwen35_geo3k.yaml \
  --arm invariant_veomni \
  --diff-against native_veomni

# Run matched 3-arm RL comparison (native_veomni vs invariant_veomni vs native_veomni_tis):
bash tools/run_3arm_rl_suite.sh --model qwen35 --dataset geo3k --steps 10

# Benchmark standalone vLLM serving (with bitwise consistency check) & 8-GPU VeOmni SFT (real DAPO-17k text):
python tools/prepare_rl_assets.py model qwen35  # or pass --model Qwen/Qwen3.5-35B-A3B below
python tools/bench_vllm_standalone.py --model-profile qwen35 --arm both --suite quick --check-zero-ulp
python tools/prepare_rl_assets.py dataset dapo17k
python tools/bench_veomni_train_standalone.py --model-profile qwen35 --arm both --suite quick --gpus 0,1,2,3,4,5,6,7 --profile-breakdown
```

During RL training, every step logs `training/rollout_probs_diff_max == 0` and halts immediately if any rollout-vs-training discrepancy ever occurs. See the [Standalone Serving & SFT Runbook](docs/runbooks/standalone-sft-and-inference-benchmarks.md) and [Kernel Benchmark Guide](docs/runbooks/kernel-benchmark-campaign.md).

---

## How Consistency Is Verified

Every operator and model integration is checked against three clear criteria:

1. **Exact consistency:** Identical tokens produce identical log-probabilities across batch sizes, mixed request lengths, prefill vs. decode vs. training forward, sequence packing, and CUDA Graph replay.
2. **Numerical fidelity:** Outputs and training gradients closely match the native baseline on identical inputs.
3. **Speed & memory:** Latency and peak GPU memory are benchmarked directly against untouched native stacks across kernels, serving, SFT, and RL.

Run the fast CPU contract & sanity test suite locally without GPUs:

```bash
CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 \
  pytest -p no:cacheprovider --contract -n auto --dist loadfile
```

See [docs/testing.md](docs/testing.md) for test tiers (`contract` / `full` / `e2e`) and GPU parity checks.

---

## How It Works

Why do inference and training normally disagree? Because each engine chooses different reduction boundaries depending on batch size and sequence length — changing floating-point summation order.

Our approach is simple: **define the reduction boundaries once, and let prefill, decode, and training each pick the fastest GPU schedule that preserves that exact order.**

- **Attention:** Splits KV into fixed-position regions starting at token `0` and merges partial results in a fixed order across prefill, decode, and training.
- **Linear & GEMM:** Fixes the accumulation order along the inner dimension across small-batch decode and large-batch prefill/training.
- **MoE & Expert Parallelism:** Keeps routing, expert activation, and cross-GPU combine order independent of batch size and expert-parallel topology.
- **Linear Attention (GDN):** Uses a fixed chunkwise formulation (`C=64`) shared identically between prefill, paged decode, and training forward.
- **Tensor Parallelism & Norms:** Uses a fixed binary-tree cross-GPU reduction order during rollout and replays the exact same order during training.

Because every forward layer matches identically, MoE expert routing also matches identically without routing replay. Backward passes are outside the exact-match requirement and use fast, numerically faithful gradients (`cos >= 0.99999`). See [`ARCHITECTURE.md`](ARCHITECTURE.md) for the full design and module map.

---

## Limitations

- **Pinned environment:** Exact consistency is qualified against the pinned versions in [`uv.lock`](uv.lock) and [`provenance/sources.toml`](provenance/sources.toml); upgrading vLLM, PyTorch, or kernel libraries requires re-verification.
- **Sequence packing (`use_remove_padding`):** Enabled in VeOmni RL for Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3, Inkling-2-Small, and DeepSeek-V4.1-Flash (and in SFT across all seven models); Gemma 4 HF/FSDP2 RL uses right-padded batches (`use_remove_padding: false`). Speculative decoding and Ulysses sequence parallelism are rejected at startup.
- **Rollout sampling:** Plain temperature sampling (`top_p = 1`, `top_k = -1`, `temperature > 0`, `logprobs_mode="processed_logprobs"`) is required so training scores the exact rollout distribution.
- **Forward-only exactness:** The exact-match guarantee covers forward log-probabilities; backward gradients are mathematically faithful rather than batch-invariant bit for bit.

See [docs/limitations.md](docs/limitations.md) for the full tested configuration matrix.

---

## Documentation

| Topic | Link |
| --- | --- |
| System architecture & module map | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Runnable kernel & integration examples (`--tiny-random` + full models) | [Examples Guide](examples/README.md) |
| Per-model benchmarks (Kernel / Serving / SFT / RL) | [Benchmarks Overview](docs/benchmarks/README.md) ([Gemma 4](docs/benchmarks/gemma4/kernel.md) · [Qwen3.5](docs/benchmarks/qwen35/kernel.md) · [Qwen3.8](docs/benchmarks/qwen38/kernel.md) · [Qwen4-35B](docs/benchmarks/qwen4_35b/kernel.md) · [GLM-5.3](docs/benchmarks/glm5/kernel.md) · [Inkling-2-Small](docs/benchmarks/inkling2/kernel.md) · [DeepSeek-V4.1-Flash](docs/benchmarks/deepseek_v41/kernel.md)) |
| Operator & integration contracts | [Docs Index](docs/README.md) |
| Environment setup & version pins | [Environment](docs/environment.md) · [Patches](patches/README.md) |
| Tested configurations & unsupported settings | [Limitations](docs/limitations.md) |
| Test suites & verification workflow | [Testing](docs/testing.md) |
| RL recipes, benchmark tools & archived runs | [RL Configs](configs/rl/README.md) · [Tools](tools/README.md) · [Experiments](experiments/README.md) |
| Retained & rejected kernel/system optimizations | [Optimizations](docs/optimizations/README.md) |

---

## Related Work & Acknowledgments

### Consistency & RL Foundations
- **Thinking Machines**, [Defeating Nondeterminism in LLM Inference](https://thinkingmachines.ai/blog/defeating-nondeterminism-in-llm-inference/): batch-invariance principles and fixed-size split-KV attention regions.
- **VeXact**, [verl-project/vexact](https://github.com/verl-project/vexact): dense and MoE alignment across vLLM and VeOmni/FSDP, plus RL mismatch studies.
- **IsoExec / SkyRL**, [Unified Execution to Eliminate Trainer-Inference Mismatch](https://vllm.ai/blog/2026-08-21-isoexec): unified rollout/training GDN execution and chunkwise boundary resync (CPR).
- **DeltaNet**, [DeltaNet Explained (Part II)](https://sustcsonglin.github.io/blog/2024/deltanet-2/): chunkwise-parallel formulation behind GDN state propagation.

### Kernel Foundations & Derived Code
- [FlashAttention-4](https://github.com/Dao-AILab/flash-attention), [QuACK](https://github.com/Dao-AILab/quack), [DeepGEMM](https://github.com/deepseek-ai/DeepGEMM), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), [FlashQLA](https://github.com/QwenLM/FlashQLA) (GDN backward formulation), [Liger-Kernel](https://github.com/linkedin/Liger-Kernel) & [Unsloth](https://github.com/unslothai/unsloth) (RMSNorm integration), [Triton](https://github.com/triton-lang/triton), and CuTe DSL.

### Benchmark Baselines
- Kernel latency and memory comparisons are measured against [FlashAttention-4](https://github.com/Dao-AILab/flash-attention), [FlashInfer](https://github.com/flashinfer-ai/flashinfer), [SonicMoE](https://github.com/Dao-AILab/sonic-moe), [FlashQLA](https://github.com/QwenLM/FlashQLA), [flash-linear-attention](https://github.com/fla-org/flash-linear-attention), and [Liger-Kernel](https://github.com/linkedin/Liger-Kernel).

## Citation

If you find **Invariant Kernel** useful in your research or engineering, please cite:

```bibtex
@misc{zhao2026invariantkernel,
  title        = {{Invariant Kernel}: Fast and Bitwise-Consistent Kernels for {LLM} Reinforcement Learning, Training, and Inference},
  author       = {Zhao, Haojun and Chen, Yankai and Lu, Kuan},
  year         = {2026},
  howpublished = {GitHub repository},
  url          = {https://github.com/bytedance/Invariant-kernel}
}
```

## License

Licensed under the [MIT License](LICENSE.md). Apache-2.0 §4(d) attributions (including NVIDIA cuDNN Frontend and vLLM) are collected in [`NOTICE`](NOTICE); files derived from FlashAttention, QuACK, CUTLASS, flash-linear-attention, Liger-Kernel, Unsloth, or other upstream projects retain their original license notices under `LICENSES/` and `src/invariant_kernel/kernels/**/LICENSE.*`.
