<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.8 and Qwen4-35B-A3B architecture and execution

Qwen3.8 runs on B200/SM100, BF16, rollout TP4/EP4 (and TP8/EP8). The official
checkpoint revision is `de4b8e4d43b917e7706784d8bb445c9af86a3540`; verify all
recorded files before initialization. This document is the implementation
contract; measured results live in [`docs/benchmarks/`](../benchmarks/README.md)
and support boundaries live in [`docs/limitations.md`](../limitations.md).

The 48 layers contain 36 GDN and 12 QSA blocks, 512 routed experts/top-10,
and four residual streams. These are Q38 contracts; Gemma has no PLE or GDN.

## QSA

Each query produces four indexer heads of D128. The indexer scores complete
four-token blocks, selects up to 512 blocks with logical-ID tie breaking, and
adds the unclosed zero-to-three-token tail. Main attention uses 24 query heads,
two KV heads and D256. The full main KV cache remains present.

Route equality precedes attention equality: compare the ordered block/token IDs
and tails before debugging Q/K/V, sparse softmax/merge or output gating. The
2052-token boundary is the first true block-exclusion case; short dense-like
fixtures cannot establish sparse selection. Batch relocation, page placement,
near ties and tail closure remain required cases.

Native top-k can choose different members of an exact cutoff tie on identical
inputs. Paged prefill/decode and contiguous training forward now share a
[cutoff repair](../../src/invariant_kernel/kernels/qwen38/qsa/topk.py): retain
all strictly greater scores and fill the remaining cutoff-equal slots by
ascending logical block ID via chunked scanning (`BLOCK_CHUNK=2048`), before
ordered token expansion. It does not alter
scores; unambiguous rows and rows with at most 512 visible blocks retain their
native selection. Sorting native selected IDs alone cannot fix membership.
`tests/kernels/test_qwen38_qsa_cutoff_ties.py` pins the repair. As an internal
measurement, the native selector alternated between two tied blocks on
identical frozen inputs from a DAPO rollout row, which was the first divergence
of the parent run.

The indexer still scans history; the full QSA prefill is not strictly O(N).
Contiguous indexer scoring (`_qwen38_qsa_contiguous_score_kernel`) packs up to 16
same-request query rows into TensorCore N while retaining `num_warps=2` and
emitting unscaled raw FP32 sums (matching vLLM `0.35.0`'s `qsa_indexer.py` with no
`/ sqrt(128)` division, which otherwise collapses ~17% of adjacent FP32 pairs
into false cutoff ties once `visible_blocks > 512`) for `0-ULP` score identity.
Contiguous sparse attention (`qwen38_qsa_fixed_sparse_contiguous_attention`)
shares each KV head across its 12 Q heads (`2` head groups, `USE_INT32_ADDR` after
bounds verification), routing `rows <= 128` through an 8-split + sequential-merge
realization while large-M folds inline. Paged small-M falls back to a local split-8
partial kernel + sequential merge when the external vLLM native op is absent.
The selected implementation reuses native packed QKV, norm/RoPE/indexer/cache
plumbing. On SM100, vLLM `0.35.0` paged rollout routes directly onto `QsaDecodeSm100D256`
(Cluster-8/4/2 DSMEM, Split-8+PDL, and single-CTA online tiers for `rows <= sm_count`)
and zero-TMEM 3-CTA/SM `QsaDecodeWarpMmaSm100D256` (`rows > sm_count`), consuming
vLLM's interleaved `BLNHC` KV cache (`block_size=1600, stride=512`), packed
2052-column `valid_count` routes, non-blocking `cp_async_mbarrier_arrive_noinc`
pipelining, and fused `0-ULP` BF16 sigmoid `output_gate`. HF uses the
contiguous QSA forward (`QsaClassifyBlocksSm100` zero-host-sync block classifier
routing homogeneous `r_q`-blocks to `QsaForwardSm100D256` with `8`-split+PDL
small-`M` / 4-WG `cp.async`/`tcgen05` prefill, and heterogeneous per-query sparse
rows to 3-CTA/SM zero-TMEM `QsaSparseWarpMmaSm100D256` across both contiguous
`24Q/2KV` training and paged `6Q/1KV` rollout prefill, preserving identical `0-ULP`
arithmetic), alongside `0-ULP` training glue fusions (`qwen38_gr_inject_combine`,
`qwen38_gr_inject_combine_and_block`, `_Qwen38GatedResidualBlock`, `_gdn_split_qkv`, `_apply_sparse_vocab_mask`, and
sparse EP=8 router/shared bridges),
supports jagged `use_remove_padding` packing via `qwen38_qsa_contiguous_pre_indexer`
`cu_seqlens` logical block-0 origins and global route offset shifts in
`qsa_backward.py`, and saves its actual selected IDs per autograd call; on SM100 backward dispatches to
the split-pass SM100 v2 zero-carrier `D=256` sparse backward in
`kernels/qwen38/qsa/backward/_qsa_d256.py` and `_bridge.py` (`sm100_qsa_d256_backward`) for
sequences up to `524,288` tokens (`QsaBwdLseOdOSm100` fused `(scaled_lse, -sum(O*dO))`,
`QsaBwdPackBatchRoutesSm100` multi-batch route packing, zero-host-sync GPU-predicated deterministic
`dQ` via `QsaBwdQOuterCsrBuilderSm100` -> `QsaBwdDqDenseTileSm100` / `QsaBwdDqSparseSm100` with
`dq_diff_bits == 0`, and K-split sub-tile pipelined KV-outer `dKV` via `QsaBwdKvCsrBuilderSm100` +
`QsaBwdDkvKvOuterSm100` + `QsaBwdConvertDkvSm100` over L2-resident Q-slabs capped at
`_Q_SLAB_MAX=8192` to keep CSR scratch `<= 50 MiB` at `32K` near the HBM ceiling — note that K-split/slab
`dK`/`dV` accumulate reordered FP32 partial reductions and are Gate-2 approximate (`cos >= 0.999997`),
outside the forward-only `0-ULP` contract), falling back to
`QsaBackwardSm100D256` (`Int64` direct-indexed non-TMA strides) only for sequences exceeding
`524,288` tokens.

Code: [rollout](../../src/invariant_kernel/integrations/vllm/qwen3_8/qsa.py),
[HF](../../src/invariant_kernel/integrations/transformers/qwen3_8/attention.py),
[selector](../../src/invariant_kernel/kernels/qwen38/qsa/qsa.py),
[contiguous forward](../../src/invariant_kernel/kernels/qwen38/qsa/contiguous.py),
[SM100 forward](../../src/invariant_kernel/kernels/qwen38/qsa/cute_fwd.py),
[SM100 D256 backward](../../src/invariant_kernel/kernels/qwen38/qsa/backward/__init__.py)
([`_bridge.py`](../../src/invariant_kernel/kernels/qwen38/qsa/backward/_bridge.py),
[`_qsa_d256.py`](../../src/invariant_kernel/kernels/qwen38/qsa/backward/_qsa_d256.py)).

## Projections, GDN and MoE

P/D use actual rank-local projection shapes and a fixed canonical BF16 binary tree
(`TP in {1, 2, 4, 8}`). Under `VLLM_BATCH_INVARIANT`, `integrations/vllm/qwen3_8/linear_configs.py`
hooks `UnquantizedLinearMethod.apply` and `UnquantizedEmbeddingMethod.apply` so all
86 bias-free SM100 BF16 TP4 vLLM projections (`36x` GDN `in_proj_qkvz (4096,2560)`,
`36x` GDN `in_proj_ba (24,2560)`, `12x` QSA merged `qkv+indexer (4224,2560)`,
`1x` PLE merged `kv_proj (12800,2560)`, `1x` `ParallelLMHead (62080,2560)`, plus
`TP=1/2/8` shards) dispatch onto `0-ULP` SM100 CuTe/DeepGEMM (`kernels/qwen38/linear_sm100.py`)
rather than falling back to Triton `matmul_kernel_persistent`. HF/FSDP
uses local full Parameters and, at the required output boundaries, four separate
accumulators/leaf casts followed by the same tree; VeOmni `EP > 1` (`512 % ep_size == 0`,
including `EP=8, FSDP=8` with `ep_fsdp_size=1`) shards `mlp.experts.{gate_up_proj,down_proj}`
along `Shard(0)` and routes through `kernels/common/moe/ep_all2all.py` with the
same virtual 4-leaf BF16 combine (`0-ULP` vs `EP=1` and vLLM TP4/EP4). It does not turn the training
stack into TP4 or pack HF Parameters. On SM100 the attention O projection runs
`Qwen38OProjectionKernel` (`kernels/qwen38/_o_projection_kernel.py`, dispatched
via `kernels/qwen38/o_projection_cute.py`), a `VirtualGemmSm100`
2-CTA CLC persistent specialization that folds all four `LEAF_K=1536` BF16 leaf
reductions in a single launch.
See the shared [GDN](gdn.md) and [MoE](moe.md) contracts.

## PLE, GR and vision

PLE preserves bigram/trigram/EOS history, integer hash/lookup and dilated
short-convolution state. The model-declared CPU table remains excluded from
FSDP; its HC4 grouped norms reuse the fixed GR provider (`hc_norm` backward runs the
SM100 CuTe PDL `GrRmsBwd4CtaSm100` + `GrInjectCombineBwdSm100` kernels in
`kernels/qwen38/gr/fused_ops.py` with single-pass Triton fallback across all 100 sites).
GR retains four-stream order, grouped RMSNorm, the selected virtual-S10 K10240 projection,
explicit cast/rounding policy, cross-sublayer `qwen38_gr_inject_combine_and_block`
(`kernels/qwen38/gr/fused_ops.py`), full-TMA 2-CTA 8-warp `GrUpGateSm100Tma8W`
(`kernels/qwen38/gr/fused_up_gate.py`), and SM100 CuTe PDL gate/up/glue
(`kernels/qwen38/gr/{gate_pdl,glue}.py`). HF retains its official split Linear
Parameters; rollout may use native merged storage.

HF [vision.py](../../src/invariant_kernel/integrations/transformers/qwen3_8/vision.py)
is installed by the Q38 FSDP loader (`verl/qwen3_8/fsdp.py`) after the model is
sharded. It reuses the Q35 vision frontend with Q38's actual TP-tree alignment.
It is required for real multimodal P-D-F checks.

## Native runtime ownership

Default vLLM rollout TP/EP communication uses PyTorch 2.14.0 native
`torch.distributed._symmetric_memory` NVLink P2P via the shared vLLM P2P backend
(`integrations/vllm/symm_p2p.py`, `kernels/common/dist_p2p.py`,
`kernels/common/linear/tp_tree.py`, and `kernels/common/moe/ep_all2all.py`),
preserving exact `0-ULP` parity across `TP in {1, 2, 4, 8}` and `EP in {1, 2, 4, 8}`
with zero external NVSHMEM dependency.
On SM100, `dist_p2p.py:p2p_allreduce_into` launches a single AOT-cached CuTe kernel
(`_Sm100P2pAllReduceKernel`, `64 CTAs x 512 threads`) fusing optional `pre_addend`
(`bf16(inp + pre_addend)` prior to peer push via `symm_tp_all_reduce_with_pre_addend` /
`qwen38_rollout[_fp8]_moe_split`) and optional post-reduction `residual`, input staging,
monotonic per-CTA `uint32` epoch ping-pong (`slots 0/1`) cross-rank relaxed-spin
`release.sys`/`acquire.sys` sync, and 256-bit `v4.u64` / 128-bit L1-bypass canonical BF16
binary-tree reduction (selecting `protocol=3` push for `TP=2` when `slot_bytes >= 2 MiB`) in
both eager and `VLLM_COMPILE` (`mode=3`) + `FULL_AND_PIECEWISE` /
`FULL_DECODE_ONLY` CUDA Graph replay (zero post-barrier, collective-invariant
protocol selection, and automatic bounded `dist.all_gather_single` fallback when
`SymmetricMemory` is unavailable). All-gather remains a separate
native/copy-communicator route; the legacy `tbik_nvshmem` backend has been
retired.

Prefix caching and chunked prefill (`enable_chunked_prefill=True`) are both enabled by
default on SM100 Causal-WY (Decision 0016),
with SM100 2-payload `(conv, entry)` `MambaSpec` compaction (`-49.5%` page size, `block_size=832`)
and dirty-tracked steady-state decode host dispatch (`WholePrefillAsyncScheduler` and 3-payload
CPR remain only as non-SM100 fallback). Native-default comparisons keep automatic Inductor,
custom ops, capture buckets and chunking. No Graph disable workaround is part of invariance.

Shared P2P core: [dist_p2p.py](../../src/invariant_kernel/kernels/common/dist_p2p.py),
[symm_p2p.py](../../src/invariant_kernel/integrations/vllm/symm_p2p.py),
[linear_configs.py](../../src/invariant_kernel/integrations/vllm/qwen3_8/linear_configs.py).
Dependency identity: unified Python 3.12 / vLLM `0.35.0` environment in [docs/environment.md](../environment.md).
The old IPC bridge, legacy `tbik_nvshmem` pool, legacy C++ custom-allreduce vLLM source patch, and expert-only MoE implementations are retired and not selectable routes.

## Opt-in FP8 W8A8 mode

Qwen3.8 supports an opt-in SM100 FP8 W8A8 (`float8_e4m3fn`, `1x128` act / `128x128` packed `INT32`
UE8M0 weight) forward path (`additional_config.qwen38_fp8_w8a8=true` in vLLM, `verl_qwen3_8_fp8` in
VeOmni/VeRL, recipe `configs/rl/recipes/qwen38_geo3k_8gpu_fp8.yaml`) while keeping shared experts
(non-128-aligned TP4 `K=160` / TP8 `K=80`), GDN (by default, unless `qwen38_fp8_include_gdn=true`),
GR, PLE, router, KV cache, and STE backward in BF16:

- **Cross-rank TP & FSDP alignment (`kernels/qwen38/linear_fp8.py`):** Eligible QSA projections
  (`q_proj`, `k_proj`, `v_proj`, `index_qk_proj` — all 128-row aligned across TP4/TP8 — and packed
  vLLM `Qwen4ExpQSAQKVIndexerLinear`) use `sm100_fp8_linear_forward` (`_SmallMEarlyPdlActQuantUe8m0`
  + `tile_k=256` `_LeanSm100Fp8Gemm` CuTe small-M GEMM for `M <= 256, N <= 16384` + 128 MiB per-stream
  scratch, DeepGEMM `fp8_gemm_nt` above `M > 256`) and `sm100_fp8_linear_autograd` (sharing `1x128`
  activation quantization on training QSA inputs). Row-parallel `o_proj` (`K=6144`) uses the single-launch SM100 CuTe kernel
  `common/fp8/tp_tree_cute.py` (`Fp8TpTreeVirtualGemmKernel` + uncapped `_SPEC_SWP192` with
  `max_swizzle=16` for `M >= 513, N >= 256` including `M > 6144` + PDL-chained blocked-SF
  quantizers, folding the exact BF16 binary reduction tree across contiguous `6144 // tp_size` leaves
  inside epilogue registers for `tp_size in {2, 4, 8}`, falling back to per-leaf
  `sm100_fp8_linear_forward` + binary-tree reduction otherwise via `qwen38_fp8_fsdp_o_projection`).
- **Rollout single-copy FP8 & EP alignment (`integrations/vllm/qwen3_8/fp8.py`, `kernels/qwen38/moe_fp8.py`):**
  vLLM `RoutedExperts` and eligible linear layers allocate single-copy fixed-address FP8 + UE8M0
  buffers via `integrations/vllm/fp8_weights.py` (dropping permanent BF16 routed expert mirrors,
  loading 180B in `32.75 GiB/GPU` on TP4/EP4 with `67.21 GiB/GPU` KV cache @ `0.6` utilization, and
  supporting `sleep(level=1)`/`wake_up()`). Rollout MoE dispatches small-M decode through
  `common/fp8/small_m_cute.py` (`num_total_experts=512` preserving global EP-sharded expert density)
  and DeepGEMM above `M*K > 16384`; training `EP={1,2,4,8}` reproduces exact `ep_tree_leaves={4,8}`
  virtual binary-tree parity over `ep_all2all.py` (`fp8_w8a8=True`, pre-dispatch FP8 pack on
  forward-only waves + `K=10` canonical remote leaf pre-reduction).
- **Verification boundary:** Pinned at `0-ULP` (`diff_bits == 0`) across 1-GPU kernel/vLLM/trainer
  gates (`tests/kernels/test_qwen38_fp8_kernels.py`, `tests/vllm/test_qwen38_fp8_vllm.py`,
  `tests/trainer/test_qwen38_fp8_integration.py`), 4-GPU distributed `EP=4` + `TP=4` cross-topology
  tests, real 180B 4-GPU `TP4/EP4` vLLM standalone rollout (`B=1 == B=4` and `sleep/wake`), and
  end-to-end 8-GPU Geo3K FP8 RL (`10/10` + `30/30` `0-ULP` on `v0.1.0a0-rc`, `596,471` FP8 / `902,140`
  combined BF16+FP8 Step-0 binary-verified tokens; see [Qwen3.8 RL](../benchmarks/qwen38/rl.md)).

## Qwen4-35B-A3B in-place parameterization & zero-upgrade bridge

Per Decision 0019,
`Qwen/Qwen4-35B-A3B` (`model_type="qwen4_moe"`, `Qwen4MoeForConditionalGeneration`, slug
`qwen4_35b`) shares the `kernels/qwen38/` and `integrations/*/qwen3_8/` implementation via
in-place parameterization rather than vertical code cloning, running on the unified pinned
stack (`transformers==5.27.1`, `vllm==0.35.0+batchinvariant1`, `veomni==0.1.15`, `verl==0.10.0`;
originally bridged on `vllm==0.32.0`).

- **Frozen geometry (`src/invariant_kernel/kernels/qwen38/spec.py` — `QWEN4_35B_A3B_SPEC`):**
  40 decoder layers (`30` GDN `16K/32V D=128` + `10` QSA `16Q/2KV D=256`, `group_size=8`,
  `indexer_budget=2048`), `H=2048`, GR (`hc=4, hyper=8192, lowrank=256, S8`), PLE
  (`ple_layer_ids=[2]` -> 0-indexed `layers.1`, `ple_embed_dim=2048`, `20.48B` frozen params /
  `38.15 GiB` BF16, `split_ngram_parts=128`, `make_ngram_vocab_size_divisible_by=512`), MoE
  (`E=256, K=8, I=512 + 1 shared`, `ep_tree_leaves=0` at `TP=1`), 27L ViT (`out_hidden_size=2048`),
  `vocab_size=248320`, and `3.3227B` active linear/conv params (`6N = 20.88 GFLOPs/tok @4K`,
  `21.14 @32K`).
- **Zero-upgrade runtime bridge:**
  - HF Transformers (`src/invariant_kernel/integrations/transformers/qwen3_8/qwen4_moe_bridge.py`,
    `install_hf_qwen4_moe_bridge`): normalizes `qwen4_moe{,_text,_vision} -> qwen4_exp{,_text,_vision}`
    and registers AutoConfig / AutoModel / tokenizer / processor / weight-conversion mappings.
  - vLLM `0.35.0` (`src/invariant_kernel/integrations/vllm/qwen3_8/qwen4_moe_bridge.py`,
    `install_vllm_qwen4_moe_bridge`): registers `Qwen4MoeForConditionalGeneration` /
    `Qwen4MoeForCausalLM` in `ModelRegistry`, `MODELS_CONFIG_MAP`, `vllm.config.engram`
    (`_NGRAM_LAYER_FIELDS` / `_ENGRAM_LAYER_ID_FIELDS` -> `ple_layer_ids`), and hybrid/engram
    allow-lists. When `VLLM_BATCH_INVARIANT=0`, `integrations/vllm/qwen3_8/tp.py` (`register`)
    and `integrations/veomni/verl_default.py` (`_install_qwen4_native_vllm_bridge_hook`) enable
    only this zero-arithmetic architecture alias so untouched `native_veomni*` EngineCore
    workers load `Qwen4Moe*` without modifying any operator or arithmetic.
  - VeOmni & VeRL (`src/invariant_kernel/integrations/veomni/verl_qwen4_35b.py`,
    `src/invariant_kernel/integrations/veomni/verl_qwen4_35b_fp8.py`,
    `src/invariant_kernel/integrations/verl/qwen3_8/worker.py`, `configs/rl/models/qwen4_35b.yaml`):
    uses `export_trainable_only=True` (frozen CPU-offloaded `38.15 GiB` PLE + frozen 27L ViT
    excluded from refit), requiring `actor_rollout_ref.rollout.load_format: auto` so vLLM
    initializes frozen weights from disk; `patch_verl_qwen4_hf_processor_module` binds
    `Qwen4ExpModel.get_rope_index` and recovers VeRL's `skip_special_tokens=True` multimodal
    feature extraction via `Qwen4VLProcessor`'s `input_ids` path.
- **SM100 operator & topology specializations:**
  - QSA `group_size=8` uses `r_q=14` in `split_mode` (`sEpiPart=116.5 KiB <= 128 KiB` `sK+sV`
    SMEM alias; `r_q=16` overflows at `130 KiB`, fail-closed in
    `src/invariant_kernel/kernels/qwen38/qsa/_cute_prefill.py`).
  - MoE supports `ep_tree_leaves=0` direct unsharded shared expert + routed-only `ep_all2all`
    across `EP in {1, 4, 8}` (`src/invariant_kernel/integrations/transformers/qwen3_8/modeling.py`),
    with `EP=1` as the default `1x8xB200` topology (`TP=1` rollout, `cpu_offload_gb=48`,
    `VLLM_COMPILE mode=3` + `FULL_AND_PIECEWISE`, opt-in FP8 W8A8 via
    `additional_config.qwen4_fp8_w8a8=true`). `TP=1` ViT reuses
    `src/invariant_kernel/integrations/transformers/qwen3_5/invariant_vision.py`. `TP=2/4`
    `K=8` EP-tree rollout is deferred to Wave 2 (Decision 0019).
  - Measured 4-stage scorecards live in [`docs/benchmarks/qwen4_35b/`](../benchmarks/README.md).
