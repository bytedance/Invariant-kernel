<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Environment Variables, Frozen Constants, and Dispatch Contract

All process-level `BATCH_INVARIANT_*` / `INVARIANT_RL_*` kernel-selection, fusion, backward-mode,
tile-schedule, and static-capacity environment switches have been **retired** from
`src/invariant_kernel/`. Hardware dispatch runs unconditionally through
`invariant_kernel.kernels.common.arch` (`torch.cuda.get_device_capability()` -> `(10, 0)` SM100/B200
optimal defaults), arithmetic split-region constants are frozen in Python/model configuration, and
workspace/token capacities derive automatically from actual inputs, engine config, and device HBM.

This contract is enforced permanently on CPU by
`tests/contracts/test_no_legacy_qwen_traps.py::TestEnvKnobGuardrail` (which fails on any
unauthorized `os.environ` / `os.getenv` access or new non-I/O `BATCH_INVARIANT_*` /
`INVARIANT_RL_*` identifier anywhere under `src/invariant_kernel/`).

## Zero repository-owned environment variables (`0` custom env vars)

**ZERO (`0`)** repository-owned environment variables (`BATCH_INVARIANT_*`, `INVARIANT_RL_*`,
`INVARIANT_KERNEL_*`, `GEMMA4_PHASE_*`, `QWEN35_PHASE_*` — all retired and no longer read) remain
active in
`src/invariant_kernel/`, `entry/`, or `configs/rl/`. All local caches resolve automatically under
standard `$XDG_CACHE_HOME/invariant_kernel/` (fallback `~/.cache/invariant_kernel/`), and all
manifest, contract, source-checkout, and Step-0 Gate 1 artifact paths are passed as explicit
Python function parameters or CLI flags:

| Boundary | Standard default / explicit argument | Owning module | Purpose |
| --- | --- | --- | --- |
| CuTe AOT binary cache | `$XDG_CACHE_HOME/invariant_kernel/cute_aot` (`~/.cache/invariant_kernel/cute_aot`), or explicit `cache_dir` / `set_default_cute_aot_dir(...)` | `kernels/common/cute_aot_cache.py` | Local disk directory for content-addressed compiled CuTe C-ABI `.so` / `.o` caches. |
| Gemma 4 FA4 phase build cache | `$XDG_CACHE_HOME/invariant_kernel/gemma4_fa4_phase` (`~/.cache/invariant_kernel/gemma4_fa4_phase`), or explicit `library(build_dir=...)` | `kernels/gemma4/attention/fa4/decode.py`, `kernels/common/fa4/phase_host.py` | Local JIT build directory for the Gemma 4 FA4 phase CUDA extension. |
| Qwen3.5 FA4 phase build cache | `$XDG_CACHE_HOME/invariant_kernel/qwen35_fa4_phase` (`~/.cache/invariant_kernel/qwen35_fa4_phase`), or explicit `library(build_dir=...)` | `kernels/qwen35/fa4/decode.py`, `kernels/common/fa4/phase_host.py` | Local JIT build directory for the Qwen3.5 FA4 phase CUDA extension. |
| Pinned FLA backward checkout | `third_party/flash-linear-attention`, `$XDG_CACHE_HOME/invariant_kernel/fla-source` (`~/.cache/invariant_kernel/fla-source`), `sys.path`, or explicit `fla_source_dir=...` | `kernels/gdn/fla_backward.py` | Local path to the pinned `flash-linear-attention` (`ebf3a0cf`) source checkout (required only when off-SM100 FLA fallback runs). |
| Runtime provenance manifest & report | Explicit `verify_runtime(manifest_path, report_dir=...)` / `verify_runtime_manifest(manifest_path, report_dir=...)` | `runtime_validation.py`, `integrations/vllm/plugin.py` | Verifies a frozen `runtime.json` provenance manifest and optionally writes `runtime-<pid>.json` to `report_dir`. |
| Qwen3.8 RL preflight contract & report | Explicit `contract_path`, `contract_sha256`, `report_dir` parameters (or `model_config.override_config` keys) | `integrations/verl/qwen3_8/{rl_contract,fsdp,rl}.py` | Verifies the preflight-generated Qwen3.8 RL contract JSON and writes per-rank FSDP construction reports. |
| VeRL Step-0 Gate 1 artifact & setting | Explicit `install_rl_gate1_capture(model, artifact_path=..., setting=...)` or CLI `--gate1-artifact` / `--gate1-setting` | `integrations/verl/gate1.py`, `entry/rl/main.py`, `tools/launch_rl_job.sh` | Writes the Step-0 rollout-vs-FSDP `0-ULP` Gate 1 JSON artifact and optional qualification matrix `setting` id. |

### Upstream / toolchain environment variables

Integration and JIT code also reads or sets standard upstream/system variables (`VLLM_BATCH_INVARIANT`,
`VLLM_PLUGINS`, `CUDA_HOME`, `CUBLAS_WORKSPACE_CONFIG`, `CUBLASLT_WORKSPACE_SIZE`,
`FLA_DISABLE_BACKEND_DISPATCH`, `RANK`, `LOCAL_RANK`). These belong to vLLM, CUDA,
cuBLAS, FLA, or torchrun rather than this project's knob surface.

Two upstream vLLM variables remain read-only **fail-closed rejection guards** (scoped in
`tests/contracts/test_no_legacy_qwen_traps.py::ALLOWED_FAIL_CLOSED_GUARD_ENV_ACCESSES`, never set
in `configs/rl/` or `tools/`, and removed from blanket `ALLOWED_INTEGRATION_SYSTEM_ENV_VARS` and
`entry/rl/validate.py::ALLOWED_VEOMNI_ARM_DIFF_EXACT`):

- `VLLM_USE_V2_MODEL_RUNNER` (**V1 runner retired**): legacy vLLM Model Runner V1
  (`VLLM_USE_V2_MODEL_RUNNER="0"`) has been removed across Qwen3.5 and Qwen3.8; invariant rollout
  is strictly V2-only, and setting `VLLM_USE_V2_MODEL_RUNNER="0"` fails closed at startup.
- `VLLM_CUSTOM_ALLREDUCE_ALGO` (**`tbik_tree` retired**): Qwen3.8 runs on untouched `vLLM 0.32.0`
  with `SymmetricMemory` NVLink P2P (`SymmP2PAllReduce`), not a C++ `tbik_tree` source build.
  Only unset (`None`), `"symm_p2p"`, or upstream `vLLM 0.32.0` `init_batch_invariance()`'s
  `"1stage"` are accepted; `"tbik_tree"` and `"2stage"` fail closed.

## Frozen arithmetic constants and automatic sizing

Values that must stay identical across rollout prefill (`P`), rollout decode (`D`), and HF/FSDP
training forward (`F`) are frozen in Python/model configuration rather than read from `os.environ`:

| Boundary | Frozen constant / automatic rule | Owning module |
| --- | --- | --- |
| Gemma 4 global attention region | `R = 512` (`256` accepted only via explicit Python argument for tests/ablations) | `kernels/gemma4/attention_config.py` |
| Qwen3.5 global attention region | `QWEN35_ATTENTION_REGION = 512` (`256/512/1024/2048/4096` accepted only via explicit Python argument) | `kernels/qwen35/attention_config.py` |
| Attention decode workspace & CTA split | Auto-derived from `(batch, max_model_len, region_size)` and device HBM (`qwen35_attention_workspace_bytes`), with wave-balanced `select_decode_nc` across prime split counts; prefill/training use CTA-resident virtual split | `kernels/common/fa4/phase_host.py`, `kernels/qwen35/attention.py`, `kernels/gemma4/attention/fa4/` |
| MoE single-call token ceiling | Auto-derived from actual token count with 64-bit row addressing (`*_MOE_DEFAULT_MAX_TOKENS = 524800`, `*_MOE_STRUCTURAL_MAX_TOKENS = 1 << 20`, no int32 element cap) | `kernels/common/moe/sm100_swiglu.py`, `kernels/qwen35/moe_cute.py`, `kernels/qwen38/moe_complete.py` |
| Qwen3.5 opt-in FP8 W8A8 | `FP8_BLOCK_SIZE = 128`, `FP8_MAX = 448.0`, `_SCALE_FLOOR = 1e-4`, SM100 packed `INT32` UE8M0 hardware scales (`use_ue8m0=True` required on SM100; unpacked FP32 fails closed), BF16 KV cache & BF16 STE backward; vLLM opt-in via `additional_config.qwen35_fp8_w8a8` (plus optional `qwen35_fp8_include_gdn` / `qwen35_fp8_include_lm_head`; zero non-I/O env knobs) | `kernels/common/fp8/quant.py`, `kernels/qwen35/moe_fp8.py`, `integrations/vllm/qwen3_5/modeling.py`, `integrations/veomni/verl_qwen3_5_fp8.py` |
| Qwen3.8 & Qwen4-35B opt-in FP8 W8A8 | Same SM100 `1x128` act / `128x128` weight E4M3 packed `INT32` UE8M0 contract; vLLM opt-in via `additional_config.qwen38_fp8_w8a8` or `additional_config.qwen4_fp8_w8a8` (plus optional `qwen38_fp8_use_ue8m0` / `qwen38_fp8_include_gdn`; shared experts, GR, PLE, KV cache & STE backward stay BF16; zero non-I/O env knobs) | `kernels/qwen38/{spec,linear_fp8,moe_fp8}.py`, `integrations/vllm/{fp8_weights.py,qwen3_8/fp8.py}`, `integrations/veomni/verl_{qwen3_8,qwen4_35b}_fp8.py` |
| GLM-5.3 MLA+DSA & FP8 W8A8 | `GLM5_MLA_REGION_SIZE = 512`, `GLM5_INDEXER_DEFAULT_TOPK = 2048`, `GLM5_ROPE_THETA = 8_000_000.0`, `chunk_size = 2048`, canonical `TP=EP` binary-tree replay (`tp_tree_leaves == ep_tree_leaves`), SM100 packed `INT32` UE8M0 FP8 W8A8 with BF16 KV cache & BF16 STE backward; vLLM opt-in via `additional_config.glm5_fp8_w8a8` / `glm5_fp8_use_ue8m0` (zero non-I/O env knobs) | `kernels/glm5/{sparse_mla,indexer,router_rope,ep_tree}.py`, `integrations/vllm/glm5/config.py`, `integrations/veomni/verl_glm5_fp8.py` |
| GDN Causal-WY (`C=64`) program & SM100 backward | SM100 defaults unconditionally to **Causal-WY (`C = 64`)**: 3-stage `tcgen05` WY prefill (`causal_wy_prefill.py`) and Zero-TMEM `mma.sync.m16n8k16.bf16` paged decode (`causal_wy_decode.py`) with inline `j == 63` commit & 2-payload `MambaSpec`; legacy CPR (`state_mode="pool"`, `cute_prefill.py` / `cute_decode_fused.py` / `cute_recurrent.py`) retained off-SM100 / for explicit fallback; SM100 native CuTe DSL (`cute_bwd/`) + `sm100_backward.py` backward default (with Triton/FLA fallback off-SM100) | `kernels/gdn/` |
| Qwen3.8 & Qwen4-35B QSA & GR | Parameterized via `Qwen4ModelSpec` (`QWEN38_FLASH_NEXT_SPEC`, `QWEN4_35B_A3B_SPEC` in `kernels/qwen38/spec.py`): SM100 `D=256` `QsaForwardSm100D256` (`r_q=14` split schedule for Qwen4 `group_size=8`) / v2 split-pass backward (with selective activation checkpointing above `2048` tokens), fused GR with small-M PDL (`_PDL_ENABLED = True`), and `Qwen38OProjectionKernel` | `kernels/qwen38/spec.py`, `kernels/qwen38/qsa/`, `kernels/qwen38/gr/virtual/`, `kernels/qwen38/o_projection_cute.py` |
| Chunked LM-head output scoring | Always enabled at `DEFAULT_OUTPUT_CHUNK_SIZE = 1024` across Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, and GLM-5.3 | `integrations/verl/{qwen3_5/patches/output_policy,qwen3_8/output_policy,gemma4/patches/output}.py` |
| Gemma 4 training optimizations & causal attention | Enabled by default (`_gemma4_training_optimizations_enabled() == True`); pure causal text attention across SWA (`cute_swa_backward` `N >= 16`) and global `D=512` (`bwd_sm100` zero-padded to `max(256, ceil_128(N))`); explicit Python kwargs on `prepare_gemma4_model_for_training` remain for controlled tests | `integrations/verl/gemma4/patches/fsdp.py`, `integrations/transformers/gemma4/modeling.py`, `kernels/gemma4/attention/training_attention.py` |
| Old log-prob cadence | Default every `10` steps (`old_logprob_every`) | `integrations/verl/old_logprob_cadence.py` |
| CuTe AOT binary cache | Always enabled via `load_or_compile_cute_aot` (fail-open to in-process compilation on cache error) | `kernels/common/cute_aot_cache.py` |

## Retired environment knobs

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
  `BATCH_INVARIANT_RL_GATE1_ARTIFACT`, `BATCH_INVARIANT_RL_GATE1_REQUIRED`,
  `BATCH_INVARIANT_RL_OLD_LOGPROB_EVERY`, `INVARIANT_RL_CUTE_AOT_DIR`,
  `INVARIANT_RL_DISABLE_CUTE_AOT`.

Reintroducing any process-level arithmetic or scheduling knob requires explicit review and updating both
this file and `tests/contracts/test_no_legacy_qwen_traps.py` in the same commit.
