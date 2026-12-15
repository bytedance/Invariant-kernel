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
    Rollout --> Match["Exact Log-Prob Parity<br/>(max diff == 0, 0-ULP)"]
    Train --> Match
    Match --> RL["Stable On-Policy RL<br/>(No IS Hacks · Reuse Rollout Log-Probs)"]
```

---

## Speed & Memory

> [!TIP]
> **Exact train-inference consistency does not make training or serving slow.** Across standalone vLLM serving, multi-GPU SFT, and end-to-end RL, Invariant Kernel matches or **beats the native open-source stack** while using **significantly less GPU memory**.

Standalone vLLM serving and multi-GPU SFT speedups below are measured against untouched native baselines; end-to-end RL runs verify **exact rollout-to-training log-probability match (`max diff == 0`) at every step**. Detailed per-stage tables live in [Benchmarks Overview](docs/benchmarks/README.md) and [`experiments/`](experiments/README.md).

![Invariant Kernel BF16 Speed and Peak Memory vs. Native Stacks](docs/assets/speed_memory.png)

### Real-World RL Impact

![On-Policy RL Stability Across 3 Benchmarks (Qwen3.5-35B-A3B, 100 Steps)](docs/assets/rl_stability.png)

- **Eliminates mismatch-driven collapse:** Across 100-step Qwen3.5 [Geo3K](experiments/2026-11-21_qwen35_35b_geo3k_100step/report.md), [DAPO-32K](experiments/2026-11-23_qwen35_35b_dapo32k_100step/report.md), and [MM-R1](experiments/2026-11-24_qwen35_35b_mmr1_rl_100step/report.md) runs (strictly matched BF16), uncorrected native RL diverges (`peak KL = 49.7`, reward drops to `0.341–0.699`), while off-policy mitigation heuristics (`Native + TIS` and `Native + Score Centering`) still trail Invariant Kernel on Geo3K (`0.939` vs `0.874` TIS), DAPO-32K (`Last-10` `0.941` vs `0.752` TIS), and long-reasoning MM-R1 (`0.748` vs `0.588` TIS / `0.549` SC) — removing the need for importance-sampling tuning (consistent with [VeXact](https://github.com/verl-project/vexact)'s external mismatch study where naive rollout log-prob reuse degraded DAPO-NoThink AIME24 from `57.1` to `17.7`, whereas exact consistency matched full-quality DeepMath convergence at `69.6` vs `70.4`).
- **Opt-in FP8 W8A8 forward (BF16 KV cache & BF16 STE backward):** Enabling block-scaled FP8 W8A8 forward on Qwen3.5, Qwen3.8, Qwen4-35B-A3B, and GLM-5.3 (`744B`) preserves exact `0-ULP` rollout-to-training parity (`rollout_probs_diff_max == 0`) and matches BF16 RL convergence across Geo3K, DAPO-32K, and MM-R1 — cutting RL step time by up to `17%–22%` vs. native BF16 (`2.28×` on Qwen4-35B) and an additional `3%–7%` over Invariant BF16 across matched sweeps (up to `22.5%` on 100-step DAPO-32K).
- **Qwen4-35B-A3B & GLM-5.3 (`744B`) speed, memory & `0-ULP` parity:** On Qwen4-35B-A3B, standalone vLLM FP8 W8A8 serving (`TP=1`) cuts steady latency by `-22%` to `-28%` vs. stock native (`0-ULP` across all checked tokens), 8-GPU VeOmni SFT runs cleanly at `4K` and `32K` (`65,536 tok/GPU`) where native VeOmni OOMs, and Geo3K RL holds exact `0-ULP` parity at `2.2×` native step speed; on full `744B` GLM-5.3 (`32×B200`, `TP=8 + EP=8` rollout, `FSDP32 × EP8`), `32K`-response FP8 DAPO RL verifies exact `0-ULP` across all `8,738,028` Step-0 tokens ([Closeout Report](experiments/2026-12-08_five_model_2348c5c_closeout/report.md)).
- **Direct rollout log-prob reuse:** Because rollout log-probs already match training log-probs bit-for-bit (`max diff == 0`), the trainer can reuse rollout log-probs directly with periodic `0-ULP` spot-checks instead of recomputing a full `old_log_prob` forward pass (`7.5s–36.9s/step` across tracked Geo3K and DAPO-32K runs, and `~13s` to `0.25s/step` in [VeXact](https://github.com/verl-project/vexact)'s external DeepMath ablation).
- **Fast at the kernel level too:** Across **`5,500+` operator benchmark shapes (`5,558` exact)** spanning attention, linear attention, MLA/DSA, MoE, GEMM, norms, and fused output heads across all five models, our consistent kernels match or beat open-source baselines (FlashAttention, FlashInfer, Liger, FLA, FlashQLA, SonicMoE, cuBLAS) on **`93.3%` of latency tests** and **`96.0%` of memory tests** overall, with **`12/12` (`87/87` pairs) `+1` irregular-length canaries passing** without slowdowns.

> [!NOTE]
> Kernel, standalone serving, standalone SFT, and end-to-end RL results are verified and reported separately at each stage; see [Benchmarks Overview](docs/benchmarks/README.md) for full configs, hardware details, and structured benchmark summaries ([`experiments/`](experiments/README.md)).

---

## Works With Your Stack

Invariant Kernel delivers its rewritten training and inference kernels through a **plugin and runtime adapter layer** — you do not need to fork your serving or training frameworks, and official model checkpoints work unchanged.

| Open-Source Framework | Pinned Version | How It Integrates | What It Enables |
| --- | --- | --- | --- |
| **vLLM** | `vLLM (0.32.0)` | Standard `vllm.general_plugins` plugin + 1 small compatibility patch (`patches/vllm/`) | Consistent rollout prefill & decode with CUDA Graphs and `torch.compile` enabled |
| **Hugging Face Transformers** | `Transformers (5.19.0)` | Lightweight runtime module adapters (`integrations/transformers/`) | Training forward matches vLLM rollout exactly, paired with fast custom backward |
| **VeOmni** | `VeOmni (0.1.12)` | FSDP2 + Expert Parallelism trainer adapters (`integrations/veomni/`) | Sequence-packed training, multi-GPU MoE parallelism, and opt-in FP8 W8A8 |
| **VeRL** | `VeRL (0.9.1)` | Composable RL recipes & runtime hooks (`configs/rl/`, `entry/rl/`, `integrations/verl/`) | Automatic step-by-step exactness check, rollout log-prob reuse, and 3-arm A/B suites |

### Supported Models

| Model | Precision | Rollout & Training Setup | Benchmarks & Contracts |
| --- | --- | --- | --- |
| `google/gemma-4-26B-A4B-it` | BF16 | Rollout `TP=1`; VeRL HF/FSDP2 & VeOmni SFT | [Kernel](docs/benchmarks/gemma4/kernel.md) · [Serving](docs/benchmarks/gemma4/inference.md) · [SFT](docs/benchmarks/gemma4/sft.md) · [RL](docs/benchmarks/gemma4/rl.md) · [Training Guide](docs/implementation/training.md) |
| `Qwen/Qwen3.5-35B-A3B` | BF16 + opt-in FP8 W8A8 | Rollout `TP=1`; VeOmni `FSDP × EP` (`EP=1..8`) | [Kernel](docs/benchmarks/qwen35/kernel.md) · [Serving](docs/benchmarks/qwen35/inference.md) · [SFT](docs/benchmarks/qwen35/sft.md) · [RL](docs/benchmarks/qwen35/rl.md) · [GDN Design](docs/implementation/gdn.md) |
| `Qwen/Qwen3.8-Flash-Next` | BF16 + opt-in FP8 W8A8 | Rollout `TP=1..8`; VeOmni `FSDP × EP` (8–32 GPUs) | [Kernel](docs/benchmarks/qwen38/kernel.md) · [Serving](docs/benchmarks/qwen38/inference.md) · [SFT](docs/benchmarks/qwen38/sft.md) · [RL](docs/benchmarks/qwen38/rl.md) · [Qwen3.8 Guide](docs/implementation/qwen38.md) |
| `Qwen/Qwen4-35B-A3B` | BF16 + opt-in FP8 W8A8 | Rollout `TP=1`; VeOmni FSDP2 (8 GPUs) | [Kernel](docs/benchmarks/qwen4_35b/kernel.md) · [Serving](docs/benchmarks/qwen4_35b/inference.md) · [SFT](docs/benchmarks/qwen4_35b/sft.md) · [RL](docs/benchmarks/qwen4_35b/rl.md) · [Qwen4 Bridge](docs/implementation/qwen38.md#qwen4-35b-a3b-in-place-parameterization--zero-upgrade-bridge) |
| `zai-org/GLM-5.3-BF16` (`744B`) | BF16 + opt-in FP8 W8A8 | Rollout `TP=8`; VeOmni `FSDP × EP` (32 GPUs) | [Kernel](docs/benchmarks/glm5/kernel.md) · [Serving](docs/benchmarks/glm5/inference.md) · [SFT](docs/benchmarks/glm5/sft.md) · [RL](docs/benchmarks/glm5/rl.md) · [GLM-5.3 Guide](docs/implementation/glm5.md) |

All five models share a single Python `3.12` environment locked by [`uv.lock`](uv.lock) and [`provenance/sources.toml`](provenance/sources.toml) (`vLLM (0.32.0)`, `VeRL (0.9.1)`, `VeOmni (0.1.12)`, `FlashAttention-4 (4.0.0b39)`, `CUTLASS DSL (4.7.1)`, and `DeepGEMM (559d79fb)`), with no separate C++ vLLM source build needed.

---

## Installation

### Option A — Existing B200 Environment (No Python / vLLM Reinstall, `< 2s`)

If you are already inside an SM100 (`B200`) container with Python `3.12`, `torch==2.13.0`, `nvidia-cutlass-dsl==4.7.1`, `flash-attn-4==4.0.0b39`, and `deep-gemm==2.6.1`, install `invariant_kernel` directly as a pure-Python + JIT package without touching your existing environment:

```bash
git clone https://github.com/bytedance/Invariant-kernel.git && cd Invariant-kernel
pip install --no-deps -e .
```

- **Works immediately with zero patches:** Standalone `invariant_kernel.ops` / `invariant_kernel.nn` kernels, `AutoInvariantModelForCausalLM` (`Transformers`), and `apply_invariant_kernel_to_veomni` (`VeOmni`), plus Qwen3.5 / Qwen3.8 / Qwen4-35B / GLM-5.3 on stock `vllm==0.32.0` (with `VLLM_DISABLE_COMPILE_CACHE=1`).

### Option B — Bare-Metal One-Command Pinned Setup

Starting from a bare B200 host — or running full reproducible qualification with the patched `DeepGEMM (559d79fb)` C++20 wheel, the Gemma 4 / compile-cache `vLLM (0.32.0)` seam wheel, and precompiled CuTe AOT caches — use `tools/init_rl_node.sh`:

```bash
git clone https://github.com/bytedance/Invariant-kernel.git && cd Invariant-kernel

# B1. Standalone SM100 kernels only (PyTorch + FA4 + CUTLASS + patched DeepGEMM; skips vLLM/VeRL/VeOmni):
bash tools/init_rl_node.sh --kernels-only

# B2. Full reproducible RL / vLLM / VeOmni stack (+ assets, warm AOT caches, and --check verification):
bash tools/init_rl_node.sh --model qwen35 --dataset geo3k
bash tools/init_rl_node.sh --model qwen35 --dataset geo3k --check

source .venv/bin/activate
```

See [docs/environment.md](docs/environment.md) for full host requirements, exact version pins, and optional kernel precompilation (`tools/precompile_kernels.py`).

---

## Quick Start

| Usage Path | Best For | Entry Point | Runnable Examples (`0 GB` `--tiny-random` Supported) |
| --- | --- | --- | --- |
| **1. Drop-In vLLM Serving** | Batch-invariant serving (`bs=1 == bs=N`) with `mode=3` compile & CUDA Graphs | `invariant-vllm serve` / `create_vllm_llm` | [`examples/integrations/01_vllm_deterministic_serving.py`](examples/integrations/01_vllm_deterministic_serving.py) |
| **2. Drop-In HF & VeOmni** | `0-ULP` rollout-matched SFT / log-prob scoring + fast SM100 backward | `AutoInvariantModelForCausalLM` / `apply_invariant_kernel` / `compute_token_logprobs` | [`examples/integrations/02_verify_vllm_vs_trainer_0ulp.py`](examples/integrations/02_verify_vllm_vs_trainer_0ulp.py) · [`03_veomni_fsdp2_sft_minimal.py`](examples/integrations/03_veomni_fsdp2_sft_minimal.py) |
| **3. Standalone `ops` & `nn` Kernels** | Custom PyTorch, Megatron, TorchTitan, or SGLang models | `from invariant_kernel import ops, nn` (+ `ops.{gemma4,qwen38,glm5}`) | [`examples/kernels/`](examples/README.md#1-standalone-kernel--nnmodule-examples-exampleskernels) (`01`–`04`, `< 10s` each) |
| **4. Full 3-Arm VeRL Recipes** | On-policy GRPO / DAPO RL (`IS ratio == 1.0`, direct rollout log-prob reuse) | `python -m entry.rl.main` / `tools/run_3arm_rl_suite.sh` | [`examples/integrations/04_verl_dropin.sh`](examples/integrations/04_verl_dropin.sh) · [`configs/rl/`](configs/rl/README.md) |

Browse the complete zero-download (`--tiny-random`) and full-checkpoint walkthroughs in **[`examples/README.md`](examples/README.md)**.

### 1. Drop-In Deterministic vLLM Serving (`invariant-vllm` & `create_vllm_llm`)

`invariant-vllm serve` and `create_vllm_llm` automatically configure `VLLM_BATCH_INVARIANT=1`, model-scoped `VLLM_PLUGINS`, `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` CUDA Graphs (`src/invariant_kernel/integrations/vllm/compilation.py`), and required model flags (Qwen3.5 `C=64` aligned FP32 Mamba cache, Gemma 4 `--no-enable-chunked-prefill`, Qwen4-35B CPU-offloaded PLE `ngram_embedding`, Qwen3.8 `TP=4 + EP`, and GLM-5.3 `TP=8 + EP=8` BF16 KV cache):

```bash
# Launch deterministic OpenAI-compatible vLLM server (add --fp8 for SM100 FP8 W8A8):
# Option A users on stock vllm==0.32.0 (without +batchinvariant1): prefix VLLM_DISABLE_COMPILE_CACHE=1
invariant-vllm serve Qwen/Qwen3.5-35B-A3B
invariant-vllm serve Qwen/Qwen4-35B-A3B --fp8 --port 8000

# Inspect the exact underlying `VLLM_BATCH_INVARIANT=1 ... vllm serve ...` command for K8s / Slurm:
invariant-vllm serve Qwen/Qwen3.5-35B-A3B --print-cmd
```

Or in Python (configures plugins and runtime bridges automatically before importing `vllm.LLM`):

```python
from invariant_kernel import create_vllm_llm

# Option A users on stock vllm==0.32.0 (without +batchinvariant1): export VLLM_DISABLE_COMPILE_CACHE=1
llm = create_vllm_llm("Qwen/Qwen3.5-35B-A3B", fp8_w8a8=False)
```

Optimal GPU kernel schedules are selected automatically by SM capability with no manual tuning flags required ([Knobs](docs/implementation/knobs.md)).

### 2. Drop-In Hugging Face Transformers & VeOmni (`0-ULP` Log-Prob Parity)

`AutoInvariantModelForCausalLM.from_pretrained` (or in-place `apply_invariant_kernel` / `apply_invariant_kernel_to_veomni`) preserves checkpoint-exact FP32 `A_log` / router tensors during weight load, patches the full `0-ULP` forward + SM100 backward operator bundle, and pairs with `compute_token_logprobs` to match vLLM's rollout softmax denominator bit-for-bit without materializing `[B, S, V]` logits:

```python
import torch
from invariant_kernel import AutoInvariantModelForCausalLM, compute_token_logprobs

model = AutoInvariantModelForCausalLM.from_pretrained(
    "Qwen/Qwen3.5-35B-A3B", fp8_w8a8=False
).to("cuda")
logprobs = compute_token_logprobs(
    model, input_ids, target_ids=target_ids, indices=pred_indices, temperature=1.0
)
# Exact 0-ULP IEEE-754 FP32 match against vLLM processed_logprobs + autograd backward:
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
apply_invariant_kernel_to_veomni(model, fp8_w8a8=False)  # binds 0-ULP fwd + SM100 bwd + chunked LM head
with veomni_fp32_param_context(model, weights_path=model_path):
    model = build_parallelize_model(model, weights_path=model_path, **fsdp_kwargs)
```

### 3. Standalone `invariant_kernel.ops` & `invariant_kernel.nn` Primitives

Use framework-free `0-ULP` SM100 kernels and checkpoint-compatible `torch.nn.Module` layers directly in any PyTorch codebase (Tier-2 model-specialized kernels live under `invariant_kernel.ops.{gemma4,qwen38,glm5}`):

```python
import torch
from invariant_kernel import nn, ops

x = torch.randn(129, 2048, device="cuda", dtype=torch.bfloat16)
norm = nn.InvariantRMSNorm(2048).to(device="cuda", dtype=torch.bfloat16)
proj = nn.InvariantLinear(2048, 2560).to(device="cuda", dtype=torch.bfloat16)

# Solo decode (bs=1) == prime-batch prefill/train (bs=129) down to the last bit (0-ULP):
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

# Benchmark standalone vLLM serving (with 0-ULP check) & 8-GPU VeOmni SFT (real DAPO-17k text):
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
- **Sequence packing (`use_remove_padding`):** Enabled in VeOmni RL for Qwen3.5, Qwen3.8, Qwen4-35B-A3B, and GLM-5.3 (and in SFT across all models); Gemma 4 HF/FSDP2 RL uses right-padded batches (`use_remove_padding: false`). Speculative decoding and Ulysses sequence parallelism are rejected at startup.
- **Rollout sampling:** Plain temperature sampling (`top_p = 1`, `top_k = -1`, `temperature > 0`, `logprobs_mode="processed_logprobs"`) is required so training scores the exact rollout distribution.
- **Forward-only exactness:** The exact-match guarantee covers forward log-probabilities; backward gradients are mathematically faithful rather than batch-invariant bit for bit.

See [docs/limitations.md](docs/limitations.md) for the full tested configuration matrix.

---

## Documentation

| Topic | Link |
| --- | --- |
| System architecture & module map | [ARCHITECTURE.md](ARCHITECTURE.md) |
| Runnable `0-ULP` kernel & integration examples (`--tiny-random` + full models) | [Examples Guide](examples/README.md) |
| Per-model benchmarks (Kernel / Serving / SFT / RL) | [Benchmarks Overview](docs/benchmarks/README.md) ([Gemma 4](docs/benchmarks/gemma4/kernel.md) · [Qwen3.5](docs/benchmarks/qwen35/kernel.md) · [Qwen3.8](docs/benchmarks/qwen38/kernel.md) · [Qwen4-35B](docs/benchmarks/qwen4_35b/kernel.md) · [GLM-5.3](docs/benchmarks/glm5/kernel.md)) |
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
  author       = {Haojun Zhao and Yankai Chen and Kuan Lu},
  year         = {2026},
  howpublished = {\url{https://github.com/bytedance/Invariant-kernel}},
  url          = {https://github.com/bytedance/Invariant-kernel}
}
```

## License

Licensed under the [MIT License](LICENSE.md). Apache-2.0 §4(d) attributions (including NVIDIA cuDNN Frontend and vLLM) are collected in [`NOTICE`](NOTICE); files derived from FlashAttention, QuACK, CUTLASS, flash-linear-attention, Liger-Kernel, Unsloth, or other upstream projects retain their original license notices under `LICENSES/` and `src/invariant_kernel/kernels/**/LICENSE.*`.
