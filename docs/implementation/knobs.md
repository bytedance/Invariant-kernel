<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Environment Variables, Frozen Constants, and Dispatch Contract

Per Decision 0011, all
process-level `BATCH_INVARIANT_*` / `INVARIANT_RL_*` kernel-selection, fusion, backward-mode,
tile-schedule, and static-capacity environment switches have been **retired** from
`src/invariant_kernel/`. Hardware dispatch runs unconditionally through
`invariant_kernel.kernels.common.arch` (`torch.cuda.get_device_capability()` -> `(10, 0)` SM100/B200
optimal defaults), arithmetic split-region constants are frozen in Python/model configuration, and
workspace/token capacities derive automatically from actual inputs, engine config, and device HBM.

This contract is enforced permanently on CPU by
`tests/contracts/test_no_legacy_qwen_traps.py::TestDecision0011EnvKnobGuardrail` (which fails on any
unauthorized `os.environ` / `os.getenv` access or new non-I/O `BATCH_INVARIANT_*` /
`INVARIANT_RL_*` identifier anywhere under `src/invariant_kernel/`).

## Active pure filesystem I/O environment variables

Only the standard XDG base directory variable remains active in `src/invariant_kernel/` (zero
repository-owned environment variables). None of the cache paths alters kernel arithmetic,
reduction trees, rounding boundaries, or device schedules:

| Variable | Default | Read in | Purpose |
| --- | --- | --- | --- |
| `XDG_CACHE_HOME` | `~/.cache` (`$XDG_CACHE_HOME/invariant_kernel/{cute_aot,gemma4_fa4_phase,qwen35_fa4_phase,fla-source}` and `$XDG_CACHE_HOME/invariant_kernel/cpu_ext`) | `kernels/common/cute_aot_cache.py`, `kernels/common/fa4/phase_host.py`, `kernels/gdn/fla_backward.py`, `integrations/veomni/fsdp2_cpu_offload_opt.py` | Base directory for content-addressed compiled CuTe C-ABI `.so`/`.o` caches, FA4 phase CUDA extensions, optional local `flash-linear-attention` (`ebf3a0cf`) source checkouts, and compiled AVX-512 OpenMP CPU-offload `.so` helpers (`cpu_ext`). Programmatic callers can also override paths explicitly via `set_default_cute_aot_dir(...)`, `build_dir=...`, `fla_source_dir=...`, `verify_runtime(manifest_path, report_dir=...)`, and `entry.rl.main --gate1-artifact/--gate1-setting`. |

### Upstream / toolchain environment variables

Integration and JIT code also reads or sets standard upstream/system variables (`VLLM_BATCH_INVARIANT`,
`VLLM_PLUGINS`, `CUDA_HOME`, `CUBLAS_WORKSPACE_CONFIG`, `CUBLASLT_WORKSPACE_SIZE`,
`FLA_DISABLE_BACKEND_DISPATCH`, `RANK`, `LOCAL_RANK`), and standalone diagnostic tools
(`tools/proofline/fsdp_offload_roofline.py`) may read `PROOFLINE_ROOT` (path to an external `proofline`
checkout; never imported or read under `src/invariant_kernel/`). These belong to vLLM, CUDA,
cuBLAS, FLA, torchrun, or external diagnostics rather than this project's knob surface.

Two upstream vLLM variables remain read-only **fail-closed rejection guards** (scoped in
`tests/contracts/test_no_legacy_qwen_traps.py::ALLOWED_FAIL_CLOSED_GUARD_ENV_ACCESSES`, never set
in `configs/rl/` or `tools/`, and removed from blanket `ALLOWED_INTEGRATION_SYSTEM_ENV_VARS` and
`entry/rl/validate.py::ALLOWED_VEOMNI_ARM_DIFF_EXACT`):

- `VLLM_USE_V2_MODEL_RUNNER` (**V1 runner retired**): legacy vLLM Model Runner V1
  (`VLLM_USE_V2_MODEL_RUNNER="0"`) has been removed across Qwen3.5 and Qwen3.8; invariant rollout
  is strictly V2-only, and setting `VLLM_USE_V2_MODEL_RUNNER="0"` fails closed at startup.
- `VLLM_CUSTOM_ALLREDUCE_ALGO` (**`tbik_tree` retired**): Qwen3.8 runs on untouched `vLLM 0.35.0`
  with `SymmetricMemory` NVLink P2P (`SymmP2PAllReduce`), not a C++ `tbik_tree` source build.
  Only unset (`None`), `"symm_p2p"`, or upstream `vLLM 0.35.0` `init_batch_invariance()`'s
  `"1stage"` are accepted; `"tbik_tree"` and `"2stage"` fail closed.

## Frozen arithmetic constants and automatic sizing

Values that must stay identical across rollout prefill (`P`), rollout decode (`D`), and HF/FSDP
training forward (`F`) are frozen in Python/model configuration rather than read from `os.environ`:

| Boundary | Frozen constant / automatic rule | Owning module |
| --- | --- | --- |
| SM90 BF16 TP linear | Use a 128×128×64 leaf tile for at least 512 rows when N is divisible by 128 and leaf K by 64. Fuse two local leaves for at most 32 rows when leaf K is divisible by 64. Shard the rank tree for TP4/8 at 1,024 or more rows with default chunking. | `kernels/common/linear/{fixed_matmul,tp_tree}.py` |
| Gemma 4 global attention region | `R = 512` (`256` accepted only via explicit Python argument for tests/ablations) | `attention_config.py` |
| Qwen3.5 global attention region | `QWEN35_ATTENTION_REGION = 512` (`256/512/1024/2048/4096` accepted only via explicit Python argument) | `kernels/qwen35/attention_config.py` |
| Attention decode workspace & CTA split | Auto-derived from `(batch, max_model_len, region_size)` and device HBM (`qwen35_attention_workspace_bytes`), with wave-balanced `select_decode_nc` across prime split counts; prefill/training use CTA-resident virtual split | `kernels/common/fa4/phase_host.py`, `kernels/qwen35/attention.py`, `kernels/gemma4/attention/fa4/` |
| MoE single-call token ceiling | Auto-derived from actual token count with 64-bit row addressing (`*_MOE_DEFAULT_MAX_TOKENS = 524800`, `*_MOE_STRUCTURAL_MAX_TOKENS = 1 << 20`, no int32 element cap) | `kernels/common/moe/sm100_swiglu.py`, `kernels/qwen35/moe_cute.py`, `kernels/qwen38/moe_complete.py` |
| Qwen3.5 opt-in FP8 W8A8 | `FP8_BLOCK_SIZE = 128`, `FP8_MAX = 448.0`, Pass-1 forward `_SCALE_FLOOR = 1e-4`, SM100 packed `INT32` UE8M0 hardware scales (`use_ue8m0=True` required on SM100; unpacked FP32 fails closed), BF16 KV cache & BF16 STE backward; vLLM opt-in via `additional_config.qwen35_fp8_w8a8` (plus optional `qwen35_fp8_include_gdn` / `qwen35_fp8_include_lm_head`; zero non-I/O env knobs) | `kernels/common/fp8/quant.py`, `kernels/qwen35/moe_fp8.py`, `integrations/vllm/qwen3_5/modeling.py`, `integrations/veomni/verl_qwen3_5_fp8.py` |
| Qwen3.8 & Qwen4-35B opt-in FP8 W8A8 | Same SM100 `1x128` act / `128x128` weight E4M3 packed `INT32` UE8M0 contract; vLLM opt-in via `additional_config.qwen38_fp8_w8a8` or `additional_config.qwen4_fp8_w8a8` (plus optional `qwen38_fp8_use_ue8m0` / `qwen38_fp8_include_gdn`; shared experts, GR, PLE, KV cache & STE backward stay BF16; zero non-I/O env knobs) | `kernels/qwen38/{spec,linear_fp8,moe_fp8}.py`, `integrations/vllm/{fp8_weights.py,qwen3_8/fp8.py}`, `integrations/veomni/verl_{qwen3_8,qwen4_35b}_fp8.py` |
| GLM-5.3 MLA+DSA & FP8 W8A8 | `GLM5_MLA_REGION_SIZE = 512`, `GLM5_INDEXER_DEFAULT_TOPK = 2048`, `GLM5_ROPE_THETA = 8_000_000.0`, `chunk_size = 2048`, canonical `TP=EP` binary-tree replay (`tp_tree_leaves == ep_tree_leaves`), SM100 packed `INT32` UE8M0 FP8 W8A8 with BF16 KV cache (Pass-1 forward `_SCALE_FLOOR = 1e-4`), Pure-FP8 SM100 dense/MoE/Sparse-MLA backward (backward-only `FP8_BWD_SCALE_FLOOR = 1e-12`), and FSDP2 FP8 AllGather + Two-Level L1→L2 shard cache (`gpu_l2_cache=True` in SFT, `gpu_l2_cache=False` in colocated RL, `bf16_reduce_scatter_fp32_groups=False` default); vLLM opt-in via `additional_config.glm5_fp8_w8a8` / `glm5_fp8_use_ue8m0` (zero non-I/O env knobs) | `kernels/glm5/{sparse_mla,indexer,router_rope,ep_tree}.py`, `kernels/common/fp8/{quant,backward,moe_backward}.py`, `integrations/vllm/glm5/config.py`, `integrations/veomni/{fp8_all_gather,fsdp2_cpu_offload_opt,verl_glm5_fp8}.py` |
| Inkling-2-Small Attention, ShortConv, AttnRes, SiTU MoE & Softcap-30 Head | `Inkling2ModelSpec` (`R_GLOBAL = 512`, `R_SWA = 256`, `W_SWA = 1024`, `KV_TILE = 64`, `D = 128`, `GQA = 6`, `D_REL = 16`, `REL_EXTENT = 1024`, `C_QK = 16*sqrt(2)`, `C_REL = 8.0`, `LOG_SCALING_N_FLOOR = 8192`, `LOG_SCALING_ALPHA = 0.1`, `MLP_GATE_SOFTCAP = 4.0`, `MLP_UP_SOFTCAP = 25.0`, `ROUTE_SCALE = 8.0`, `FINAL_LOGIT_SOFTCAP = 30.0`, `UNPADDED_VOCAB_SIZE = 200058`); Wave-2 SM100 zero-`mRel` OTF `r_eff @ rel_proj` (`materialize_rel_logits=False` default on SM100 BF16), `kv_cache_dtype="bfloat16"` fail-closed, MXFP8/FP8 W8A8 UE8M0 SiTU MoE (`FP8_BWD_SCALE_FLOOR = 1e-12` bwd) + `TP=EP` canonical binary-tree replay (`common/moe/ep_tree.py`), and `V_aligned = 200,064` LM-head backward with `do_not_specialize=["logits_stride"]`; vLLM opt-in via `additional_config.inkling2_fp8_w8a8` (zero non-I/O env knobs) | `kernels/inkling2/{spec,prologue,attention_cute_sm100,attention_bwd_cute_sm100,sconv,attn_res,router,moe}.py`, `kernels/common/{moe/ep_tree,fp8/mxfp8,logprob/sm100_selected}.py`, `integrations/vllm/inkling2/config.py`, `integrations/veomni/verl_inkling2_fp8.py` |
| DeepSeek-V4.1-Flash CSA2 Sparse MQA, Two-Level Indexer, mHC, Engram, Dual RoPE, VL Router & Pure-FP8 MoE | `DeepseekV41ModelSpec` (`W = 128` [`sliding_window = 128`], `R_SPARSE = 128` [`DSV41_MQA_REGION_SIZE = 128`, `DSV41_MQA_BLOCK_K = 64`], `index_topk = 512`, `candidate_topk_blocks = 2048`, `candidate_block_size = 8`, `o_groups = 8`, `o_lora_rank = 1024`, `swiglu_limit = 10.0`, `hc_mult = 4`, `hc_sinkhorn_iters = 20`, `engram_layer_ids = (1, 14)`, `rms_norm_eps = 1e-20`, `vocab_size = 129280`, `enable_kv_round = False` default); Pure-FP8 `1x128 / 128x128` UE8M0 backbone & MoE (`FP8_BWD_SCALE_FLOOR = 1e-12` bwd), `kv_cache_dtype = "bfloat16"` fail-closed, canonical `TP=EP` binary-tree replay (`K = 6`), HBM-derived partial-layer activation offload (`K = 18` at `65K`, `K = 24` at `73K` under `forward_prefetch_blocks = 2` via `usable_hbm_fraction = 0.84` + `1.8 GiB/extra prefetch block`); vLLM opt-in via `additional_config.deepseek_v41_fp8_w8a8` / `deepseek_v41_fp8_use_ue8m0` / `deepseek_v41_enable_kv_round` (zero non-I/O env knobs) | `kernels/deepseek_v41/{spec,sparse_mqa,indexer,compressor,mhc,engram,router_rope,shared_swiglu,vision,ep_tree}.py`, `integrations/vllm/deepseek_v41/config.py`, `integrations/veomni/{activation_offload,verl_deepseek_v41_fp8}.py` |
| GDN Causal-WY (`C=64`) program & SM100 backward | SM100 defaults unconditionally to **Causal-WY (`C = 64`)** (Decision 0016): 3-stage `tcgen05` WY prefill (`causal_wy_prefill.py`) and Zero-TMEM `mma.sync.m16n8k16.bf16` paged decode (`causal_wy_decode.py`) with inline `j == 63` commit & 2-payload `MambaSpec`; legacy CPR (`state_mode="pool"`, `cute_prefill.py` / `cute_decode_fused.py` / `cute_recurrent.py`) retained off-SM100 / for explicit fallback; SM100 native CuTe DSL (`cute_bwd/`) + `sm100_backward.py` backward default (with Triton/FLA fallback off-SM100 per Decision 0015) | `kernels/gdn/` |
| Qwen3.8 & Qwen4-35B QSA & GR | Parameterized via `Qwen4ModelSpec` (`QWEN38_FLASH_NEXT_SPEC`, `QWEN4_35B_A3B_SPEC` in `kernels/qwen38/spec.py`): SM100 `D=256` `QsaForwardSm100D256` (`r_q=14` split schedule for Qwen4 `group_size=8`) / v2 split-pass backward (with selective activation checkpointing above `2048` tokens), fused GR with small-M PDL (`_PDL_ENABLED = True`), and `Qwen38OProjectionKernel` | `kernels/qwen38/spec.py`, `kernels/qwen38/qsa/`, `kernels/qwen38/gr/virtual/`, `kernels/qwen38/o_projection_cute.py` |
| Chunked LM-head output scoring | Always enabled at `DEFAULT_OUTPUT_CHUNK_SIZE = 1024` across Gemma 4, Qwen3.5, Qwen3.8, and Qwen4-35B-A3B, and at `2048` across GLM-5.3 (`GLM5_DEFAULT_OUTPUT_CHUNK_SIZE = 2048`), Inkling-2-Small (`INKLING2_DEFAULT_OUTPUT_CHUNK_SIZE = 2048`), and DeepSeek-V4.1-Flash (`DEEPSEEK_V41_DEFAULT_OUTPUT_CHUNK_SIZE = 2048`) | `integrations/verl/{qwen3_5/patches/output_policy,qwen3_8/output_policy,gemma4/patches/output}.py`, `integrations/transformers/{glm5,inkling2,deepseek_v41}/chunked_output.py` |
| Gemma 4 training optimizations & causal attention | Enabled by default (`_gemma4_training_optimizations_enabled() == True`); pure causal text attention across SWA (`cute_swa_backward` `N >= 16`) and global `D=512` (`bwd_sm100` zero-padded to `max(256, ceil_128(N))`) per Decision 0014; explicit Python kwargs on `prepare_gemma4_model_for_training` remain for controlled tests | `integrations/verl/gemma4/patches/fsdp.py`, `integrations/transformers/gemma4/modeling.py`, `kernels/gemma4/attention/training_attention.py` |
| Old log-prob cadence | Default every `10` steps (`old_logprob_every`) | `integrations/verl/old_logprob_cadence.py` |
| CuTe AOT binary cache | Always enabled via `load_or_compile_cute_aot` (fail-open to in-process compilation on cache error) | `kernels/common/cute_aot_cache.py` |
| AVX-512 CPU-offload helper cache (`cpu_ext`) | Always enabled via `_get_avx512_cpu_offload_lib` (`XDG_CACHE_HOME` takes precedence over writable local NVMe cache; fail-open to chunked PyTorch fallback on non-AVX-512 hosts or compile/alloc error) | `integrations/veomni/fsdp2_cpu_offload_opt.py` |

## Retired environment knobs (removed under Decision 0011)

The following legacy environment variables are **no longer read** by `src/invariant_kernel/`
(setting them in a shell or Ray `runtime_env` has zero effect):

- **Attention & workspace:** `BATCH_INVARIANT_QWEN35_ATTENTION_BACKEND`,
  `BATCH_INVARIANT_QWEN35_ATTENTION_REGION`, `BATCH_INVARIANT_QWEN35_ATTENTION_WORKSPACE_BYTES`,
  `BATCH_INVARIANT_GEMMA4_FULL_ATTENTION_REGION_SIZE`,
  `BATCH_INVARIANT_GEMMA4_POSTPROMPT_GRAPH_GUARD`.
- **GDN:** `BATCH_INVARIANT_QWEN35`, `BATCH_INVARIANT_QWEN35_GDN`,
  `BATCH_INVARIANT_QWEN35_GDN_KERNEL`, `BATCH_INVARIANT_QWEN35_GDN_TRAINER_KERNEL`,
  `BATCH_INVARIANT_QWEN35_GDN_NATIVE_KERNELS`, `BATCH_INVARIANT_QWEN35_GDN_PREFILL_STATE`,
  `BATCH_INVARIANT_QWEN35_GDN_PC_CLUSTER_SIZE`, `BATCH_INVARIANT_QWEN35_GDN_PC_MIN_BLOCKS`,
  `BATCH_INVARIANT_QWEN35_GDN_PIN_CONFIGS`, `BATCH_INVARIANT_QWEN35_GDN_CUTE_RECURRENT`,
  `BATCH_INVARIANT_QWEN35_GDN_CUTE_PREFILL_BV`,
  `BATCH_INVARIANT_QWEN35_GDN_CUTE_PREFILL_THREADS`,
  `BATCH_INVARIANT_QWEN35_GDN_CUTE_DECODE_BV`, `BATCH_INVARIANT_QWEN35_GDN_FLA_BACKWARD`,
  `BATCH_INVARIANT_QWEN35_GDN_MATERIALIZED_PREFILL`,
  `BATCH_INVARIANT_GDN_FUSED_SPLIT_APPEND`, `BATCH_INVARIANT_QWEN35_NATIVE_RESYNC_ROWS`.
- **MoE, Qwen3.8 QSA/GR, Output, Training & Cache:** `BATCH_INVARIANT_QWEN35_MOE_MAX_TOKENS`,
  `BATCH_INVARIANT_QWEN38_MOE_MAX_TOKENS`, `BATCH_INVARIANT_QWEN35_CHUNKED_OUTPUT`,
  `BATCH_INVARIANT_QWEN35_OUTPUT_CHUNK_SIZE`, `BATCH_INVARIANT_GEMMA4_CHUNKED_OUTPUT`,
  `BATCH_INVARIANT_GEMMA4_OUTPUT_CHUNK_SIZE`, `BATCH_INVARIANT_GEMMA4_TRAINING_OPTIMIZATIONS`,
  `BATCH_INVARIANT_QWEN38_QSA_BACKWARD`, `BATCH_INVARIANT_QWEN38_QSA_SELECTIVE_CHECKPOINT`,
  `BATCH_INVARIANT_QWEN38_QSA_CHECKPOINT_MIN_SEQ`, `BATCH_INVARIANT_QWEN38_GR_FUSED`,
  `BATCH_INVARIANT_QWEN38_GR_PDL`, `BATCH_INVARIANT_QWEN38`, `BATCH_INVARIANT_QWEN38_TBIK_NVSHMEM_MANIFEST`,
  `BATCH_INVARIANT_RL_GATE1_REQUIRED`,
  `BATCH_INVARIANT_RL_OLD_LOGPROB_EVERY`, `INVARIANT_RL_DISABLE_CUTE_AOT`.
- **Retired I/O & path env vars (replaced by `XDG_CACHE_HOME` and explicit Python/CLI arguments):**
  `INVARIANT_RL_CUTE_AOT_DIR`, `GEMMA4_PHASE_BUILD_DIR`, `QWEN35_PHASE_BUILD_DIR`,
  `BATCH_INVARIANT_QWEN35_FLA_SOURCE`, `BATCH_INVARIANT_RUNTIME_MANIFEST`,
  `BATCH_INVARIANT_RUNTIME_REPORT_DIR`, `BATCH_INVARIANT_QWEN38_RL_CONTRACT`,
  `BATCH_INVARIANT_QWEN38_RL_CONTRACT_SHA256`, `BATCH_INVARIANT_QWEN38_RL_REPORT_DIR`,
  `BATCH_INVARIANT_RL_GATE1_ARTIFACT`, `BATCH_INVARIANT_RL_GATE1_SETTING`.

Reintroducing any process-level arithmetic or scheduling knob requires explicit user review per
Decision 0011 and updating both
this file and `tests/contracts/test_no_legacy_qwen_traps.py` in the same commit.
