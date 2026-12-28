<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Invariant Kernel Examples

Runnable, self-verifying examples covering **standalone `0-ULP` SM100 kernels** (`invariant_kernel.ops` & `invariant_kernel.nn`) and **drop-in framework integrations** (`vLLM`, `Hugging Face Transformers`, `VeOmni FSDP2`, and `VeRL`).

Every Python example runs real SM100 (`B200`) device arithmetic, asserts **exact `0-ULP` bitwise equality (`torch.equal` / `max_diff == 0.0`)** across distinct execution regimes, and exercises autograd `.backward()` where supported.

---

## Prerequisites

- **Hardware:** 1× NVIDIA B200 (`SM100`, compute capability `10.0`) for all standalone kernel examples and `--tiny-random` integration examples (`4×–8× B200` for full-checkpoint multi-GPU models such as `Qwen/Qwen3.8-Flash-Next`, `zai-org/GLM-5.3-BF16`, `thinkingmachines/Inkling-2-Small-MXFP8`, or `deepseek-ai/DeepSeek-V4.1-Flash-1214`). All kernels fail closed (`RuntimeError`) on `< SM100` GPUs rather than silently falling back to non-`0-ULP` paths.
- **Environment:**
  - **Standalone kernels (`examples/kernels/`):** Bootstrap the minimal kernel runtime with `bash tools/init_rl_node.sh --kernels-only` and `source .venv/bin/activate`.
  - **Framework integrations (`examples/integrations/`):** Bootstrap the full pinned `vLLM 0.35.0` + `Transformers 5.27.1` + `VeOmni 0.1.15` + `VeRL 0.10.0` environment with `bash tools/init_rl_node.sh --model qwen35 --dataset geo3k` (see [`docs/environment.md`](../docs/environment.md)).

---

## Zero-Download Mode (`--tiny-random`) vs. Official Checkpoints (`--model`)

Downloading a `35B–749B` checkpoint (`70 GB–1.5 TB`) should not be required just to verify `0-ULP` rollout-vs-training parity on a new GPU node:

- **`--tiny-random` (`0 GB` network download, `< 60s` on 1× B200):** Example scripts accept `--tiny-random` (with optional `--tiny-spec {qwen35,qwen4_35b,qwen38,glm5,inkling2,deepseek_v41}`, defaulting to `qwen35`) and invoke `tools/checkpoints/build_tiny_checkpoint.py --from-tiny-spec <spec>` under the hood to materialize a deterministic shallow full-width BF16 checkpoint (preserving exact FP32 `A_log` / ShortConv / AttnRes / mHC / router parameters) in a temporary directory, running every real SM100 CuTe, FA4, DeepGEMM, and Triton kernel end-to-end.
- **`--model <hf_id_or_local_dir>`:** Runs the exact same script against an official Hugging Face repository ID or local NVMe snapshot (`Qwen/Qwen3.5-35B-A3B`, `google/gemma-4-26B-A4B-it`, `Qwen/Qwen3.8-Flash-Next`, `Qwen/Qwen4-35B-A3B`, `zai-org/GLM-5.3-BF16`, `thinkingmachines/Inkling-2-Small-MXFP8`, or `deepseek-ai/DeepSeek-V4.1-Flash-1214`), with optional `--fp8` where FP8 W8A8 is qualified.

---

## 1. Standalone Kernel & `nn.Module` Examples (`examples/kernels/`)

Zero checkpoint download, 1× B200 GPU, `< 10s` each:

| Script | Public APIs Exercised | Verified `0-ULP` Property & Autograd Check |
| --- | --- | --- |
| [`kernels/01_linear_fp8_and_rmsnorm.py`](kernels/01_linear_fp8_and_rmsnorm.py) | `ops.bf16_linear`, `ops.fp8_linear`, `ops.fp8_quantize_weight_128x128`, `ops.rms_norm`, `ops.fused_add_rms_norm`, `nn.InvariantLinear`, `nn.InvariantFP8Linear`, `nn.InvariantRMSNorm` | `bs=1 == bs=129` (`+1` prime batch) for BF16 Linear, FP8 W8A8 Linear (on-the-fly STE vs. pre-quantized tuple), standard & zero-centered RMSNorm, `fused_add_rms_norm == add + rms_norm`, checkpoint-compatible `state_dict()`, and `.backward()` |
| [`kernels/02_causal_wy_gdn_p_d_f.py`](kernels/02_causal_wy_gdn_p_d_f.py) | `ops.causal_conv1d`, `ops.causal_wy_gdn`, `ops.causal_wy_gdn_prefill`, `ops.causal_wy_gdn_decode_step`, `ops.CausalWyDecodeState`, `nn.InvariantCausalConv1d` | `T=193` (`3 * 64 + 1` `+1` tail) sequence run three ways: (F) varlen training forward + `.backward()`, (P) `C=64`-aligned multi-chunk prefill `[0:128]` + `[128:193]`, and (D) mid-chunk prefill `[0:61]` + 132 token-by-token paged decode steps across three inline `j==63` commits (`F == P == D` at `0-ULP`) |
| [`kernels/03_fixed_region_attention_and_mla.py`](kernels/03_fixed_region_attention_and_mla.py) | `ops.gated_fixed_region_attention_varlen`, `ops.gated_fixed_region_attention_paged_prefill`, `ops.gated_fixed_region_attention_paged_decode`, `ops.absorbed_sparse_mla`, `ops.absorbed_sparse_mla_paged` | `L=1025` (`2 * 512 + 1` fixed regions) with shuffled paged KV caches: proves `varlen == paged_prefill == paged_decode` (`0-ULP` outputs & FP32 natural-log LSE) + `.backward()` for both `R=512` Gated FA4 and `D_qk=576 / D_v=512` Absorbed Sparse MLA |
| [`kernels/04_moe_and_chunked_logprobs.py`](kernels/04_moe_and_chunked_logprobs.py) | `ops.ordered_topk`, `ops.swiglu_moe`, `ops.fp8_swiglu_moe`, `ops.fp8_prepare_moe_weights`, `ops.selected_logprobs`, `ops.chunked_selected_lm_head`, `nn.InvariantSwiGLUMoE`, `nn.InvariantChunkedLMHead` | Skewed power-law routing (`E=256, K=8`) proving `M=1` small-M decode == `M=2500` QuACK/DeepGEMM grouped-GEMM (`0-ULP`) in BF16 & FP8 + `.backward()`, plus `chunked_selected_lm_head == bf16_linear + selected_logprobs` (`0-ULP` without materializing `[T, V]` logits), unchanged when same-pass entropy / `sum(p^2)` are requested (chunk-invariant, checked against FP64) |

Run all four standalone kernel examples:

```bash
python3 examples/kernels/01_linear_fp8_and_rmsnorm.py
python3 examples/kernels/02_causal_wy_gdn_p_d_f.py
python3 examples/kernels/03_fixed_region_attention_and_mla.py
python3 examples/kernels/04_moe_and_chunked_logprobs.py
```

*(Model-specialized Tier-2 primitives for Gemma 4 SWA / `D=512` global FA4 / GeGLU MoE, Qwen3.8 QSA / virtual TP-tree `o_proj` / Gated Residual, and GLM-5.3 Lightning Indexer / noaux-TC routing are available under `invariant_kernel.ops.{gemma4,qwen38,glm5}`.)*

---

## 2. Drop-In Framework Integration Examples (`examples/integrations/`)

| Script | Frameworks | What It Demonstrates |
| --- | --- | --- |
| [`integrations/01_vllm_deterministic_serving.py`](integrations/01_vllm_deterministic_serving.py) | `vLLM` (`invariant_kernel.vllm`) | Launches `create_vllm_llm` with `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` CUDA Graphs and proves `B=1` solo serving matches `B=16` ragged `+1`-length batching (`65, 129, 257` prompt tokens) with `0` token-ID and `0` FP32 log-prob bit differences (`0-ULP`) |
| [`integrations/02_verify_vllm_vs_trainer_0ulp.py`](integrations/02_verify_vllm_vs_trainer_0ulp.py) | `vLLM` ↔ `Transformers` / `VeOmni` | **Flagship 1-GPU end-to-end proof:** generates tokens in vLLM (`temperature=1.0, top_p=1.0, top_k=-1`), records IEEE-754 FP32 `processed_logprobs` bits, tears down vLLM, scores the exact sequence via `AutoInvariantModelForCausalLM` (`--backend transformers`) or `apply_invariant_kernel_to_veomni` (`--backend veomni`) + `compute_token_logprobs`, asserts `max_diff == 0.0` (`0-ULP`), and runs `.backward()` |
| [`integrations/03_veomni_fsdp2_sft_minimal.py`](integrations/03_veomni_fsdp2_sft_minimal.py) | `VeOmni FSDP2` (`invariant_kernel.veomni`) | Minimal `torchrun` FSDP2 (`× EP`) packed-sequence (`cu_seq_lens_q` / `cu_seq_lens_k`) SFT loop using `veomni_eager_ops_config`, `apply_invariant_kernel_to_veomni`, `veomni_fp32_param_context`, `compute_token_logprobs`, and `AdamW` |
| [`integrations/04_verl_dropin.sh`](integrations/04_verl_dropin.sh) | `VeRL 0.10.0 + VeOmni` (`invariant-vllm verl-args` / `entry.rl.main`) | Emits transparent model-scoped VeRL Hydra flags via `invariant-vllm verl-args <model> [--fp8]` for existing `verl.trainer.main_ppo` scripts, and validates/launches (or dry-runs on CPU with `--dry-run`) `0-ULP` on-policy GRPO/DAPO RL |

Run the zero-download `--tiny-random` integration suite on 1× B200 (plus CPU `--dry-run` for VeRL):

```bash
# 1. Batch-invariant vLLM serving (B=1 vs B=16 ragged batch == 0-ULP)
python3 examples/integrations/01_vllm_deterministic_serving.py --tiny-random

# 2. Flagship vLLM rollout vs HF Transformers / VeOmni trainer == 0-ULP + backward
python3 examples/integrations/02_verify_vllm_vs_trainer_0ulp.py --tiny-random --backend transformers
python3 examples/integrations/02_verify_vllm_vs_trainer_0ulp.py --tiny-random --backend veomni

# 3. Minimal VeOmni FSDP2 packed-sequence SFT training loop
torchrun --standalone --nproc_per_node=1 examples/integrations/03_veomni_fsdp2_sft_minimal.py --tiny-random

# 4. VeRL 0.10.0 + VeOmni transparent Hydra overrides & CPU recipe dry-run
invariant-vllm verl-args qwen35
./examples/integrations/04_verl_dropin.sh --dry-run
```

Or run against an official checkpoint:

```bash
python3 examples/integrations/02_verify_vllm_vs_trainer_0ulp.py --model Qwen/Qwen3.5-35B-A3B
torchrun --standalone --nproc_per_node=8 examples/integrations/03_veomni_fsdp2_sft_minimal.py --model Qwen/Qwen3.5-35B-A3B
./examples/integrations/04_verl_dropin.sh --model qwen35 --dataset geo3k
```

---

## Expected Output

Parity scripts exit `0` only if every `torch.equal` / IEEE-754 bit comparison passes with zero ULP drift and finite backward gradients (even under `python -O`), printing `[PASS 0-ULP]`; standalone SFT smoke and CPU config dry-runs print `[PASS SFT smoke]` and `[PASS config dry-run]` respectively:

```text
[PASS 0-ULP] 01_linear_fp8_and_rmsnorm: bf16_linear=0-ULP fp8_linear=0-ULP rms_norm=0-ULP fused_add_rms_norm=0-ULP backward=OK
[PASS 0-ULP] 02_causal_wy_gdn_p_d_f: T=193 (3*64+1) F==P=0-ULP F==D=0-ULP E_state=0-ULP conv1d+gdn_backward=OK
[PASS 0-ULP] 03_fixed_region_attention_and_mla: L=1025 FA4(varlen==paged_prefill==paged_decode)=0-ULP MLA(contiguous==paged==decode)=0-ULP backward=OK
[PASS 0-ULP] 04_moe_and_chunked_logprobs: MoE(M=1==M=2500 BF16 & FP8)=0-ULP chunked_lm_head(V=248320)=0-ULP backward=OK
[PASS 0-ULP] 02_verify_vllm_vs_trainer_0ulp (backend=transformers): tokens_checked=64 mismatched_tokens=0 max_ulp_diff=0 max_abs_diff=0.0 backward=OK
[PASS SFT smoke] 03_veomni_fsdp2_sft_minimal: world_size=1 ep_size=1 steps=2 losses=[...] fsdp2_backward=OK
[PASS config dry-run] 04_verl_dropin.sh: validated configs/rl/recipes/qwen35_geo3k.yaml (arm=invariant_veomni, 42 Hydra overrides via 'invariant-vllm verl-args') on CPU (--dry-run)
```
