<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# GLM-5.3 architecture and execution

GLM-5.3 (`GlmMoeDsaForCausalLM`, `model_type="glm_moe_dsa"`, `78` layers: `3` dense MLP + `75` sparse MoE, `E=256` routed experts / `top_k=8`, `H=6144`, MLA + DSA `IndexShare`, `V=154880`, `rope_theta=8000000`) runs on B200/SM100 in both BF16 (`invariant_veomni`) and primary FP8 W8A8 (`invariant_veomni_fp8`, `float8_e4m3fn` `1x128` act / `128x128` weight with packed `INT32` UE8M0 scales, BF16 KV cache, and BF16 STE backward).

This document is the implementation contract; retained optimizations live in [`docs/optimizations/README.md`](../optimizations/README.md) and support boundaries live in [`docs/limitations.md`](../limitations.md).

## MLA + DSA `IndexShare` and Sparse Attention

- **IndexShare schedule**: Alternating full Lightning Indexer layers and shared-route layers reuse the upstream layer's selected `top_k=2048` token indices verbatim without recomputing indexer scores.
- **Lightning Indexer** (`src/invariant_kernel/kernels/glm5/indexer.py`):
  - `32` indexer heads of `D=128`, ReLU-weighted FP32 score accumulation with deterministic tie-breaking by ascending logical token position, and exact `k_norm` LayerNorm + FP32 `weights_proj` (`glm5_router_logits`).
  - Contiguous prefill/training uses SM100 CuTe AOT `tcgen05` kernels and SM100 radix top-k; paged vLLM decode uses uniform-page zero-metadata SM100 CuTe kernels. Off-SM100 CUDA devices fall back to Triton score accumulation (`_glm5_score_contig_triton_kernel` / paged Triton) and deterministic PyTorch top-k (`_deterministic_topk_torch_fallback`).
- **Sparse MLA** (`src/invariant_kernel/kernels/glm5/sparse_mla.py`):
  - `64` query heads (`qk_nope_head_dim=192`, `qk_rope_head_dim=64`, `kv_lora_rank=512`, `v_head_dim=256`), absorbed `W_UK` / `W_UV` batched projections (Head-First CLC Persistent SM100 CuTe prefill + 4-warp Swapped-AB Lean decode + SM100 CuTe / strided `torch.bmm` backward), and 5-WG (`640T`) `tcgen05.mma.ws` Sparse MLA forward with reverse-LPT scheduling and zero L2 scratch. Off-SM100 CUDA devices fall back to fixed-`BK=64` Triton batched projections, Triton Sparse MLA forward, and Triton sparse backward (`_triton_sparse_mla_backward`), while CPU calls fail closed.
  - `kv_cache_dtype="bfloat16"` is enforced fail-closed in `src/invariant_kernel/integrations/vllm/glm5/config.py` (overriding vLLM SM100's `auto -> fp8_e4m3` default).

## Router, RoPE, and FP32 Retention

- `mlp.gate.weight`, `mlp.gate.e_score_correction_bias`, and `self_attn.indexer.weights_proj.weight` remain strictly **FP32** across both vLLM and VeOmni FSDP2 (`native_fp32_param_groups`), preventing mixed-precision cast drift in NoAux-TC routing (`n_group=1, topk_group=1, top_k=8`, `routed_scaling_factor=2.5`) and indexer head weighting.
- Interleaved RoPE (`rotary_dim=64`, `rope_theta=8000000`) shares a single deterministic FP32 cos/sin table (`src/invariant_kernel/kernels/glm5/router_rope.py`) refreshed in-place on `load_weights()` so vLLM `sleep(level=2)` / `wake_up()` preserves fixed CUDA Graph addresses and exact values.

## FP8 W8A8, `TP=8 + EP=8` Canonical Tree, and 32×B200 Offload

- **Rollout (`src/invariant_kernel/integrations/vllm/glm5/`)**:
  - Runs under mandatory `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE` CUDA Graphs (`src/invariant_kernel/integrations/vllm/glm5/config.py`), `gpu_memory_utilization=0.88`, and `kernel_config.enable_flashinfer_autotune=false` on invariant arms (zero FlashInfer kernels are executed on invariant GLM-5.3, saving cold startup time; `VLLM_DISABLE_COMPILE_CACHE=1` remains VeRL's upstream default to avoid `vllm#31199` multi-worker compile-cache corruption). Wraps both `GPUModelRunner.sampler` and `prompt_logprobs_worker` via `src/invariant_kernel/integrations/vllm/sampling_v2.py` (`GLM5_V2_SAMPLER_CONFIG`, `launch_sm100_selected_logprobs`, `max_contiguous_4=True`).
  - Uses `SymmP2PAllReduce` (deferred out of `CuMemAllocator(tag="weights")` until first `forward()` for `sleep(level=2)` safety) and 32-CTA copy-only NCCL AllGather (`src/invariant_kernel/integrations/vllm/glm5/comm.py`), plus 4 PDL-overlapped SM100 CuTe small-M FP8 MoE decode kernels in `src/invariant_kernel/kernels/common/fp8/small_m_cute.py` (dispatched via `src/invariant_kernel/kernels/common/fp8/moe.py`).
- **Canonical `TP=8 + EP=8` binary-tree replay (`src/invariant_kernel/kernels/glm5/ep_tree.py`)**:
  - When rollout uses `TP=8, EP=8` (4 independent single-node replicas on 32×B200, `~89 GiB/GPU` FP8 weights), `Glm5VeOmniInvariantTaskRunner` (`src/invariant_kernel/integrations/veomni/main_ppo.py`) automatically propagates `tp_tree_leaves=8` (to `o_proj`, dense `mlp.down_proj`, and MoE `shared_experts.down_proj`) and `ep_tree_leaves=8` (to routed `experts` via `glm5_combine_k8_ep_tree`) into VeOmni training forward while keeping backward on the single monolithic BF16 STE path.
  - Yields exact `0-ULP` (`diff_max == 0.0`, `kl == 0.0`) across `vLLM TP=8 + EP=8` and `VeOmni FSDP32 × EP8`.
- **Training & 32×B200 memory budget (`src/invariant_kernel/integrations/transformers/glm5/modeling.py`, `src/invariant_kernel/integrations/veomni/glm5.py`)**:
  - `glm5_fp8_ep_all2all_moe` (`src/invariant_kernel/integrations/transformers/glm5/modeling.py`, failing closed with `RuntimeError` off-SM100) delegates directly to the shared topology-invariant EP All-to-All engine in `src/invariant_kernel/kernels/common/moe/ep_all2all.py` (`fp8_w8a8=True, fp8_use_ue8m0=True`, intra-node NVLink 5 `SymmP2P`, cross-node 2-level hierarchical `ep_hier_all2all.py`, or NCCL fallback, with `glm5_combine_k8_ep_tree` when `ep_tree_leaves > 0` and overlapped `shared_experts` callbacks; verified in `tests/trainer/test_glm5_fp8_ep.py`).
  - Under PyTorch FSDP2 `mixed_precision=True`, `param.grad` stays FP32 even with `reduce_dtype="bfloat16"`, placing full 744B (`743.05B` trunk, `23.22B/GPU` on 32 GPUs) at `194.1 GiB > 183.3 GiB` without FSDP CPU offload. Setting `enable_fsdp_offload: true` (`CPUOffloadPolicy(pin_memory=True)`), `param_offload: false`, `optimizer_offload: false`, `use_kl_loss: false`, `enable_async_activation_offload: false`, `save_freq: -1` (on both BF16 and FP8 recipes), and matched `log_prob_max_token_len_per_gpu` (`81920` on 64-GPU / `69632` on 32-GPU, preventing VeRL's default `262K` `old_log_prob` micro-batch OOM) keeps actor peak HBM at `~45–55 GiB/GPU` and host RAM at `~2.70 TiB/node` (`vLLM sleep(level=2)` uses `0 GiB` CPU RAM). `entry/rl/main.py` and `configs/rl/base.yaml` also pin `VERL_FILE_LOGGER_ROOT` off the repository root so VeRL's `FileLogger` cannot create a shadowing `<repo_root>/invariant_kernel/` namespace directory.

## Entry Points and Tests

- Kernels: `src/invariant_kernel/kernels/glm5/sparse_mla.py`, `src/invariant_kernel/kernels/glm5/indexer.py`, `src/invariant_kernel/kernels/glm5/router_rope.py`, `src/invariant_kernel/kernels/glm5/ep_tree.py`, `src/invariant_kernel/kernels/common/fp8/small_m_cute.py`, `src/invariant_kernel/kernels/common/fp8/moe.py`
- Integrations: `src/invariant_kernel/integrations/transformers/glm5/modeling.py`, `src/invariant_kernel/integrations/veomni/glm5.py`, `src/invariant_kernel/integrations/vllm/glm5/modeling.py`, `src/invariant_kernel/integrations/vllm/glm5/comm.py`
- RL configs: `configs/rl/models/glm5.yaml`, `configs/rl/recipes/glm5_dapo.yaml`, `configs/rl/recipes/glm5_dapo_32gpu.yaml`, `configs/rl/recipes/glm5_dapo_fp8.yaml`, `configs/rl/recipes/glm5_dapo_fp8_32gpu.yaml`
- Tests: `tests/kernels/test_glm5_common_prereqs.py`, `tests/kernels/test_glm5_indexer.py`, `tests/kernels/test_glm5_router_rope.py`, `tests/kernels/test_glm5_sparse_mla.py`, `tests/trainer/test_glm5_veomni_invariant.py`, `tests/trainer/test_glm5_fp8_ep.py`, `tests/vllm/test_glm5_vllm_invariant.py`, `tests/vllm/test_glm5_tiny_smoke.py`
