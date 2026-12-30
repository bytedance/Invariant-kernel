<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Limitations

The invariance guarantee is forward-only: for the same weights and token, the
selected-token log-probability recorded by vLLM rollout is bitwise equal to the
one the HuggingFace/VeRL training forward computes. Backward produces
mathematically correct gradients, not bitwise-reproducible ones.

## Tested configurations

Each configuration below was run as RL on 8 B200 GPUs (FSDP, rollout TP1), and
every valid response token of every step was bitwise equal between rollout and
training. A configuration that is not listed is not known to be invariant.

| Setting | Gemma 4 | Qwen3.5 |
| --- | :---: | :---: |
| Reference recipe (Geo3K images for Gemma 4, DAPO-17K text for Qwen3.5) | ✓ | ✓ |
| Rollout temperature 0.7 and 1.3 | ✓ | ✓ |
| Different micro-batch sizes for actor, old log-prob and ref | ✓ | ✓ |
| Dynamic batch size | ✓ | ✓ |
| Batches mixing image and text-only prompts | ✓ | ✓ |
| Checkpoint save and resume | ✓ | ✓ |
| Validation during training | ✓ | ✓ |
| Prompt lengths on attention-region, prefix-cache and state-block boundaries | ✓ | ✓ |
| Shared prompt prefixes with KV-cache preemption | | ✓ |
| Long prefills split across scheduler steps | | ✓ |
| Prefix-cache block size 64 | | ✓ |
| Attention region R256 | ✓ | |
| CUDA Graph mode `PIECEWISE` | | ✓ |
| Parameters stored in BF16 | | ✓ |
| Left-truncated prompts | | ✓ |
| Rollout `load_format: auto`, layer-by-layer weight publication | | ✓ |
| Multiple PPO epochs and mini-batches, entropy bonus, KL in reward | ✓ | |
| Opt-in FP8 W8A8 forward (`invariant_veomni_fp8`, `EP=1`, BF16 KV & STE backward) | | ✓ |

For Qwen3.8, temperature other than 1 is verified at operator level only.
For Qwen4-35B-A3B (`TP=1`, `FSDP=8`, `load_format: auto`), `8xB200` `0-ULP` RL is verified across Geo3K multimodal BF16 (`invariant_veomni`), Geo3K multimodal FP8 W8A8 (`invariant_veomni_fp8`), and DAPO pure-text BF16 (`invariant_veomni`), including the post-`(1604, 440)`-fix `10/10` BF16 & `10/10` FP8 Geo3K RL closure (`v0.1.0a0-rc`, [`experiments/2026-12-08_five_model_release_closeout`](../experiments/2026-12-08_five_model_release_closeout/report.md)); `TP=2/4` `K=8` EP-tree rollout is out of scope for the current release.
For GLM-5.3 (`744B`, `TP=8 + EP=8` rollout, `FSDP32 × EP8` with `enable_fsdp_offload=true`), `32xB200` FP8 W8A8 DAPO RL `0-ULP` is verified across 4K-response Run v2 (`5/5` steps), Run v3 (`3/3` steps, `873,838/873,838` tokens), `pre-release` (`1,818,180/1,818,180` tokens), `v0.1.0a0-rc` 32K-response (`3/3` steps, `8,738,028/8,738,028` Step-0 tokens), and Pure-FP8 (`2/2` steps, `8,705,664/8,705,664` plus `64xB200` Gate-1 `8,797,873/8,797,873`), alongside `8xB200` Tier-B `TP=1` and `TP=8+EP=8` `0-ULP` RL.
For Inkling-2-Small (`594.05B`, `TP=8 + EP=8` rollout, `FSDP32 × EP8` with `enable_fsdp_offload=true`), Stage 1 SM100 CuTe Wave-2 `tcgen05` OTF attention / `H=4608` RMSNorm / ShortConv / AttnRes / Pure-FP8 SiTU MoE / frozen Perception Encoder ViT, Stage 2 `8xB200` standalone vLLM (`0/512` `0-ULP`, `6,153.4 tok/s`), Stage 3B `32xB200` full-48L Wave-2 OTF DAPO-17k Pure-FP8 SFT (`23.29%` 6N MFU at `32K@131K`), and Stage 4 `32xB200` full-48L Geo3K multimodal 10-step FP8 RL (`10/10` steps `0-ULP`, `624,006/624,006` Gate-1 tokens, `acc@1 = 85.36%`, [`experiments/2026-12-08_inkling2_small_wave2_otf_sft_and_geo3k_rl`](../experiments/2026-12-08_inkling2_small_wave2_otf_sft_and_geo3k_rl/report.md)) are GPU-verified on B200.
For DeepSeek-V4.1-Flash (`748.98B` total / `551.95B` trainable + `188.83 GiB` frozen `1×32` FP8 Engram + frozen 32L ViT & trainable Aligner, `TP=8 + EP=8` rollout, `FSDP32 × EP8`), Stage 1 SM100 kernels (`9/9` `--tier fast` `786/786` `0` fail, `9/9` `+1` canary `60/60`, full-40L Gate-2 `cos=0.9911, KL=0.00788`), Stage 2 `8xB200` full-40L standalone vLLM (`0/1,024` C1, `0/16,384` C2, Geo3K MM `0/1,024` + `sleep(level=2)` `1,016.72 GiB` freed + post-wake `0/512` `0-ULP`), Stage 3B `32xB200` full-40L Pure-FP8 DAPO-17k SFT (`20.90%/26.13%` 6N MFU at `16K@65K`, `20.83%/26.03%` at `32K@65K`, `degradations=[]`), and Stage 4B `32xB200` full-40L Pure-FP8 RL (DAPO `1,265,275/1,265,275` + s2 `0/1,199,224`; Geo3K MM `479,697/479,697` + s2 `0/568,876`, [`experiments/2026-12-23_deepseek_v41_onboarding`](../experiments/2026-12-23_deepseek_v41_onboarding/report.md)) are GPU-verified on B200.

## Unsupported

These are rejected at startup.

| Setting | Reason |
| --- | --- |
| Rollout `top_p < 1`, `top_k > 0` | The rollout records the truncated distribution, which training does not score. |
| `logprobs_mode` other than `processed_logprobs`; temperature `<= 0` | Training scores the temperature-scaled distribution. |
| Ulysses sequence parallel, fused kernels, and `invariant_hf` / Gemma 4 legacy Triton sequence packing (`use_remove_padding`) | Ulysses SP and fused kernels are rejected on all models; `invariant_hf` RL stays dense/right-padded (`use_remove_padding: false`) and Gemma 4 legacy Triton packing fails closed (pure-VeOmni RL runs `use_remove_padding: true`). |
| Speculative decoding | Advances GDN state outside the fixed chunk grid. |
| Gemma 4 chunked prefill | Not supported by the attention contract. |
| Qwen3.5 CUDA Graph mode `FULL_DECODE_ONLY` | Only `FULL_AND_PIECEWISE` and `PIECEWISE` are supported. |
| vLLM Model Runner V1 for Qwen3.5 / Qwen3.8 / Qwen4-35B-A3B | Retired; Model Runner V2 is required and V1 is rejected at startup (`gdn_v2_common.assert_v2_model_runner`). |

*Note on sequence packing (`use_remove_padding`):* SM100
sequence packing preserves logical position-0 reduction origins across pure-VeOmni
RL (`configs/rl/arms/invariant_veomni.yaml`, `use_remove_padding: true` across
Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3, Inkling-2-Small, and DeepSeek-V4.1-Flash,
alongside standalone varlen SFT across all seven models).
By contrast, `invariant_hf` (`configs/rl/arms/invariant_hf.yaml`, used by Gemma 4
HF/FSDP2 RL) remains dense/right-padded (`use_remove_padding: false`), and Gemma 4
legacy Triton sequence packing continues to fail closed at startup (as tracked in
the **Unsupported** table above).

## Design and performance limits

- **Hardware and versions.** B200 (SM100), BF16 default plus opt-in SM100 FP8 W8A8
  (`E4M3` `1x128` act / `128x128` weight packed `INT32` UE8M0 forward with BF16 KV cache and BF16
  STE backward: Qwen3.5 `EP=1` RL-qualified, Qwen4-35B-A3B `TP=1` / `EP=1` 8-GPU Geo3K multimodal
  RL verified through `10/10` post-fix closure on `v0.1.0a0-rc`, Qwen3.8 `EP in {1,2,4,8}` / TP4
  rollout operator-qualified with 8-GPU Geo3K RL verified through `10/10` + `30/30` `0-ULP` on
  `v0.1.0a0-rc` [`596,471` FP8 Step-0 tokens], and GLM-5.3 `EP in {1,4,8}` / `TP=EP` rollout
  operator-qualified with 32-GPU 4K & 32K `0-ULP` RL verified [`3/3` steps, `8,738,028` Step-0
  tokens on `v0.1.0a0-rc`]); every dependency is
  pinned ([environment](environment.md)). Another vLLM, FlashInfer, DeepGEMM,
  CUTLASS DSL or FA4 build must be re-verified. Hardware schedules dispatch
  through `kernels.common.arch.sm_capability()` rather than environment variables.
- **Gemma 4 causal-only text attention.** Gemma 4 text global and sliding-window layers execute pure causal attention
  (accepting and ignoring `mm_token_type_ids=None` in HF/VeRL and keeping
  `supports_mm_prefix() -> True` while stripping `mm_req_doc_ranges=None` in
  vLLM), while the 27-layer ViT vision tower retains bidirectional patch
  self-attention. The Geo3K reference recipe (`10/10` steps `0-ULP`, `685,817`
  tokens) is verified on `pre-release`
  ([closeout report](../experiments/2026-12-08_five_model_release_closeout/report.md)).
- **Fixed attention regions.** The region size (`R = 512`) is frozen in
  Python/model configuration and shared by prefill, decode and training forward
  ([knobs](implementation/knobs.md)). Decode splits depend only on sequence
  length, not on batch occupancy.
- **`D=256` attention with 24 query / 4 KV heads (GQA=6).** Supported at the operator
  boundary (`ops.gated_fixed_region_attention_{varlen,paged_prefill,paged_decode}`); no
  model route selects it yet. Long queries (`8K–60K` tokens) cost the same per head as
  16Q/2KV (`1.33x–1.61x` in total for `1.5x` the heads). Short paged queries depend on the
  batch and the KV capacity, measured in CUDA Graph replay on GB200 (152 SMs) against one
  16Q/2KV launch: up to 3 requests the unpacked launch fits the device in one wave and costs
  `1.0x–1.1x`; 4–6 requests take two waves, `1.9x–2.1x`. From 7 requests (more than two
  waves) the schedule follows the mean query length. At `KV >= 16K`, means of `<= 128`
  tokens run as two padded packed 16Q/2KV launches at `1.8x–2.2x`, and the unpacked schedule
  just above costs `1.4x–2.9x`. At `KV = 4K–8K` the padded launches cover means of `<= 64`
  tokens at `2.1x–2.8x`, and the unpacked schedule peaks at `2.7x–3.3x` just above. Both
  fall to `1.3x–1.7x` at 512 tokens. One more token across the rule therefore costs up to
  `1.6x` at `KV >= 16K` and up to `2.1x` at `KV = 8K` (`B=32`, 64 to 65 tokens:
  `0.46 -> 0.96 ms`). Eager, the padded route adds about `0.2 ms` of host time, so on a short
  cache it is host-bound and slower than the unpacked launch it replaces (`B=8, KV=4K`, 16
  tokens: `0.34` against `0.23 ms`, and `0.12 ms` at 16Q/2KV). The rule reads the mean, so
  one long request moves a batch of short ones onto the unpacked schedule: 31 requests of 16
  tokens plus one of 4096 (`KV=16K`) take `2.8 ms` unpacked against `1.8 ms` padded and
  `1.0 ms` at 16Q/2KV. Decode is one native launch.
  In CUDA Graph replay on GB200 (hot L2, distinct pages per request) it costs
  `1.0x–2.1x` one 16Q/2KV launch for twice the KV heads: `10.9 / 10.5 us` at `B=1, KV=4K`,
  `148 / 79 us` at `B=8, KV=32K`, and `2.0x` where reading K/V from HBM bounds the step
  (`B=72`: `1.26 / 0.63 ms` at `KV=32K`, `2.35 / 1.17 ms` at `60K`). The warp-MMA reference
  decode (`warp_merge=False`, contiguous K/V) and the debug intermediates are 16Q/2KV only.
  Cross-pair and P/D/F equality are stated for finite operands; as at 16Q/2KV, which
  masked `0 * Inf` products a non-finite K/V value reaches follows the tile schedule.
  **Open stage gate:** the end-to-end effect on a 27B model (step time, throughput, peak
  memory) and every B200 figure are unmeasured.
- **Long-sequence and sliding-window attention.** On SM100, Qwen3.5 FA4
  virtual-split prefill matches or beats stock FA4 through `16K` and sits within
  `1.02x–1.06x` at `262K` (decode passes `24/24` fast cells vs FA4 and `22/24`
  vs FlashInfer on `v0.1.0a0-rc`). Gemma 4 SWA rollout prefill stays on its deterministic `KV=32 / R=128`
  contract floor (`1.03x–1.26x` vs non-invariant FlashInfer, `< 0.006%` of an RL
  step).
- **GDN.** On SM100 (B200), Qwen3.5, Qwen3.8, and Qwen4-35B-A3B default unconditionally to
  **Causal-WY (`C = 64`)**:
  3-stage `tcgen05` WY prefill (`kernels/gdn/causal_wy_prefill.py`) and Zero-TMEM
  `mma.sync.m16n8k16.bf16` paged decode (`kernels/gdn/causal_wy_decode.py`) with inline
  `j == 63` commit (eliminating outside-graph `layer_batched_resync`, compacting SM100
  `MambaSpec` from 3 to 2 payloads, enabling default `enable_chunked_prefill=True`, and
  achieving `47/48` Q35, `45/48` Q38, and `47/48` Qwen4-35B `lat_ok` vs `fla_gdn` on `v0.1.0a0-rc`).
  SM100 CuTe DSL backward (`kernels/gdn/cute_bwd/` + `kernels/gdn/sm100_backward.py`) is
  the default backward route; legacy CPR (`state_mode="pool"`) is retained only for
  non-SM100 GPUs and explicit fallback calls.
- **TP4.** Qwen3.8's fixed-tree all-reduce (shared `SymmetricMemory` NVLink P2P
  via `src/invariant_kernel/integrations/vllm/symm_p2p.py`) costs about 2.5%
  of a decode step.
- **Expert Parallelism (`EP > 1`).** Topology-invariant `0-ULP` All-to-All EP
  (`common/moe/ep_all2all.py` for intra-node NVLink 5 `SymmP2P v3` +
  `common/moe/ep_hier_all2all.py` for cross-node 2-level hierarchical rail IB +
  NVLink 5) is wired on VeOmni for Qwen3.8 (`E=512`, `EP=2/4/8/16/32`,
  `ep_tree_leaves in {0, 4, 8}`), Qwen3.5 (`E=256`, `EP=2/4/8`,
  `ep_tree_leaves=0`), Qwen4-35B-A3B (`E=256, K=8, I=512`, `EP in {1, 4, 8}`,
  `ep_tree_leaves=0` at `TP=1`; `EP=1` is optimal on `1x8xB200` SFT), and
  GLM-5.3 (`E=256`, `K=8`, FP8 W8A8 `EP=1/4/8`,
  canonical `tp_tree_leaves=ep_tree_leaves in {1, 2, 4, 8}` matching vLLM
  `TP=EP`). Operator-level multi-GPU / multi-node
  `EP=1 == EP=2 == EP=4 == EP=8 == EP=16 == EP=32` parity and `8x–32xB200`
  VeOmni SFT sweeps are separate from full end-to-end RL Stage 4 Gate 1 matrix
  entries above.
- **Qwen4-35B-A3B (`qwen4_moe`, `Qwen4MoeForConditionalGeneration`, `40L`, `E=256, K=8`).**
  Runs via the runtime bridge on pinned `transformers==5.27.1`,
  `vllm==0.35.0+batchinvariant1`, `veomni==0.1.15`, and `verl==0.10.0`.
  Rollout is qualified at `TP=1` (`VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`,
  `cpu_offload_gb=48` for `38.15 GiB` frozen BF16 PLE at `ple_layer_ids=[2]`) in
  both BF16 and opt-in FP8 W8A8 (`additional_config.qwen4_fp8_w8a8=true`).
  Because VeOmni actor publication uses `export_trainable_only=True` (omitting
  frozen PLE and 27L ViT weights from refit), `actor_rollout_ref.rollout.load_format: auto`
  is mandatory. Single-node `8xB200` `FSDP=8, EP=1` BF16 & FP8 W8A8 Geo3K multimodal
  RL (`10/10` steps `0-ULP` each on `v0.1.0a0-rc`,
  [`experiments/2026-12-08_five_model_release_closeout`](../experiments/2026-12-08_five_model_release_closeout/report.md)) and DAPO pure-text BF16 RL are verified; `TP=2/4` `K=8` EP-tree
  rollout is out of scope for the current release. See
  [Qwen4-35B-A3B](implementation/qwen38.md#qwen4-35b-a3b-in-place-parameterization--zero-upgrade-bridge).
- **GLM-5.3 (`GlmMoeDsaForCausalLM`, `744B` / `78L` / `E=256, K=8` / MLA+DSA).**
  SM100 `0-ULP` FP8 W8A8 rollout (`vLLM TP=4/8 + EP=4/8`, BF16 KV cache,
  `VLLM_COMPILE (mode=3) + FULL_AND_PIECEWISE`) and VeOmni FSDP2 × EP training
  (`enable_fsdp_offload=true` for both 32-GPU and 64-GPU 744B) require matching
  `rollout.expert_parallel_size == rollout.tensor_model_parallel_size` when
  `rollout_tp > 1` (fail-closed in `integrations/veomni/main_ppo.py`); see
  [GLM-5.3](implementation/glm5.md).
- **Inkling-2-Small (`Inkling2ForConditionalGeneration`, `594.05B` / `48L` / `E=384, K=8` / 40L SWA + 8L Full + ShortConv + Block AttnRes + frozen 23L ViT).**
  Runs on the unified Python 3.12 stack (`transformers==5.27.1`, `vllm==0.35.0+batchinvariant1`,
  `verl==0.10.0`, `veomni==0.1.15`, `torch==2.14.0`, `cutlass-dsl==4.8.0`).
  Requires `TP=8 + EP=8` rollout (`TP=4` KV-OOMs on 180 GiB B200) with BF16 KV cache;
  `mtp.safetensors` / DSpark speculative decoding and ViT unfreezing in RL are excluded.
  See [Inkling-2-Small](implementation/inkling2.md) and [Benchmarks](benchmarks/inkling2/kernel.md).
- **DeepSeek-V4.1-Flash (`DeepseekV41ForCausalLM`, `748.98B` / `551.95B` trainable / `40L` / `E=384, K=6` / CSA2 Sparse MQA + Two-Level Indexer + 4-Stream `mHC` + Frozen `188.83 GiB` FP8 Engram + Frozen 32L ViT & Trainable Aligner).**
  Runs on the unified Python 3.12 stack with Pure-FP8 (`1×128 / 128×128` UE8M0) backbone & MoE
  (`enable_kv_round=False` default, `actor.optim.weight_decay=0.0`, `rollout.load_format: auto`,
  `TP=8 + EP=8` rollout with BF16 KV cache, `FSDP32 × EP8` with `enable_fsdp_offload=true`).
  Training the frozen `188.83 GiB` Engram table, unfreezing the 32L ViT, and 3L DSPark MTP
  speculative decoding are excluded. See [DeepSeek-V4.1-Flash](implementation/deepseek_v41.md) and
  [Benchmarks](benchmarks/deepseek_v41/kernel.md).
- **Backward.** Not bitwise reproducible across batches.
