# MoE implementation

This describes the selected MoE routes across Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, and GLM-5.3.
Measured kernel and model results live in
[`docs/benchmarks/`](../benchmarks/README.md), and support boundaries live in
[`docs/limitations.md`](../limitations.md).

| Model | Routed forward | Complete operator |
| --- | --- | --- |
| Gemma 4 | Existing Triton expert GEMMs (`kernels/gemma4/moe/triton.py`) | `kernels/gemma4/moe/` (`moe.py`, `backward.py`, `backward_gather.py`, `router_projection*.py`, `router_gradient.py`, `routing.py` per Decision 0014), ordered combine and retained small-kernel optimizations |
| Qwen3.5 | Shared SM100 SwiGLU core (small-M CuTe `sm100_cute_small_m.py` + QuACK `gemm_act(swiglu)`, 0-ULP scalar match); opt-in FP8 W8A8 CuTe small-M + DeepGEMM core (`common/fp8/{small_m_cute.py,moe.py}`) | `kernels/qwen35/moe.py`, `kernels/qwen35/moe_cute.py`, opt-in `kernels/qwen35/moe_fp8.py`, rollout parts ops (`qwen35_invariant_moe_parts`, `qwen35_invariant_fp8_moe_parts_packed`), VeOmni EP `common/moe/ep_all2all.py` + cross-node 2-level hierarchical `common/moe/ep_hier_all2all.py` (`ep_tree_leaves=0`), and native Inductor add/norm fusion |
| Qwen3.8 | Same shared SM100 SwiGLU core, local 128-expert EP partitions with `-1` padding skip; opt-in FP8 W8A8 CuTe small-M (`common/fp8/small_m_cute.py`) + DeepGEMM core (`common/fp8/moe.py` `sm100_fp8_swiglu_moe_forward_routed` + `ep_tree_leaves in {0, 4, 8}` with `-1` padding skip) | `kernels/qwen38/moe_complete.py` + opt-in `kernels/qwen38/moe_fp8.py` on rollout and HF; VeOmni EP `common/moe/ep_all2all.py` (`fp8_w8a8=True`, pre-dispatch FP8 pack + `K=10` remote leaf pre-reduction) + cross-node `common/moe/ep_hier_all2all.py` (`ep_tree_leaves in {4, 8}`); actual TP4 or local four-leaf tree |
| Qwen4-35B-A3B | Same shared SM100 SwiGLU core (`E=256, K=8, H=2048, I=512 + 1 shared`, `ep_tree_leaves=0` at `TP=1`) in BF16 and opt-in FP8 W8A8 (`common/fp8/{small_m_cute.py,moe.py}`) | Parameterized `kernels/qwen38/{spec.py,moe_complete.py,moe_fp8.py}` (`QWEN4_35B_A3B_SPEC`) across vLLM `TP=1` and VeOmni `FSDP8 × EP1` (plus `common/moe/ep_all2all.py` `EP={4,8}` parity; `EP=1` is optimal on `1x8xB200`) |
| GLM-5.3 | Same shared SM100 SwiGLU core (`E=256, K=8, H=6144, I=2048`) + primary FP8 W8A8 CuTe small-M (`common/fp8/small_m_cute.py`) & DeepGEMM core (`common/fp8/moe.py`, `E_local=32` under `EP=8`) with `glm5_combine_k8_ep_tree` (`ep_tree_leaves in {1, 2, 4, 8}`) | `kernels/glm5/ep_tree.py` (`glm5_combine_k8_ep_tree`, `glm5_fp8_row_parallel_tree_forward`), `integrations/vllm/glm5/moe.py` (`TP=8 + EP=8`), and VeOmni FP8 EP `SymmP2P` (`integrations/transformers/glm5/modeling.py`, `integrations/veomni/glm5.py`) |

The shared SwiGLU SM100 implementation for Qwen3.5 (`E=256, K=8, H=2048, I=512`, canonical `[gate, up]` W13)
and Qwen3.8 local EP4 (`E=128, K=10, H=2560, I=640`, `expert_offset=128 * ep_rank`) lives in
[common/moe/sm100_swiglu.py](../../src/invariant_kernel/kernels/common/moe/sm100_swiglu.py),
[common/moe/sm100_cute_small_m.py](../../src/invariant_kernel/kernels/common/moe/sm100_cute_small_m.py), and
[common/moe/sm100_swiglu_backward.py](../../src/invariant_kernel/kernels/common/moe/sm100_swiglu_backward.py), reusing
[common/moe/gather_combine.py](../../src/invariant_kernel/kernels/common/moe/gather_combine.py)
and `kernels/common/moe/triton_sort.py` without altering Gemma 4 GeGLU. Shared routing and ordered combine helpers remain in
`kernels/common/moe/routing.py` and `kernels/common/moe/gather_combine.py`.
The geometry objects (`QWEN35_SM100_MOE`, `QWEN38_LOCAL_SM100_MOE`, `QWEN38_COMPLETE_SM100_MOE`) keep each model's calibrated
cutoff (`quack_cutoff=2048` on Q35, `384` on Q38 128E local, `2048` on Q38 512E complete) explicit.
Gemma's CuTe comparison did not replace its selected Triton operator.

## Retained performance choices

- Canonical checkpoint Parameters (`w13`, `w2`) are borrowed directly; no interleaved state,
  persistent transformed weight replica, optimizer remap or per-forward repack.
- Below `quack_cutoff` (`M < 2048` on Qwen3.5; `M < 384` on Qwen3.8 128E local and `M < 2048` on
  Qwen3.8 512E complete), SM100 dispatches `_triton_small_m_forward` to the pure-CuTe persistent
  swapped-AB `tcgen05` module in
  [common/moe/sm100_cute_small_m.py](../../src/invariant_kernel/kernels/common/moe/sm100_cute_small_m.py)
  (`sm100_cute_small_m_routed`, `BN in {8, 16, 64}`, 1-CTA SMEM counting sort for decode/low-occupancy
  and PDL-chained sort + contiguous 3D TMA for mid-M, NVMe AOT-cached via `load_or_compile_cute_aot`),
  matching QuACK's exact scalar inline-PTX `swiglu` rounding (`ex2.approx.ftz` + `rcp.approx.ftz` -> `bf16`)
  and PDL-synchronized deterministic slot-ordered FP32 combine (`_fast_wsum_k8_kernel` / `_fast_wsum_k10_kernel`);
  the Triton small-M kernels remain only as a non-SM100 / ineligible-geometry fallback. At and
  above `quack_cutoff`, deterministic bitmatrix sort (`sm100_sort_v2_hist_kernel` / `scatter`),
  QuACK `gemm_act(activation="swiglu")` + `gemm_tuned.fn`, and `_wcomb_k8_1d_kernel` / `_wcomb_k10_1d_kernel`
  preserve 0-ULP `P == D == F` invariance across both regimes and CUDA Graph replay.
- Shared experts use the native auxiliary-stream policy and record borrowed
  tensor lifetimes on their consuming streams. Stream thresholds and explicit
  native disable settings remain respected.
- The compact integer assignment and shared activation/output fusion preserve
  existing rounding. Q35's residual/norm fusion is restricted to the eligible
  same-op, single-use graph pattern; other consumers keep materialized outputs.
- Q38 consumes native `ForwardContext.is_padding` through its opaque MoE op.
  The existing ordered-top-k store writes expert ID −1 for padded rows; valid
  logits, tie breaking, route weights and arithmetic remain unchanged. Existing
  assignment/combine kernels skip those routes without an added mask launch.

## Qwen3.8 EP tree boundary (`ep_tree_leaves in {0, 4, 8}`)

`sm100_swiglu_moe_combine_slots`, `sm100_swiglu_moe_forward`,
`sm100_swiglu_moe_forward_with_state`, `ep_all2all_moe_forward`, and
`ep_all2all_moe` accept `ep_tree_leaves in {0, 4, 8}` (fail-closed `ValueError`
for any other value or `bool`, and requiring `top_k == 10`, `expert_offset == 0`,
and `num_experts % ep_tree_leaves == 0` when `ep_tree_leaves > 0`):

- `ep_tree_leaves=0`: canonical slot-ordered FP32 combine across all experts
  with a single BF16 cast (`shared_leaves` disallowed).
- `ep_tree_leaves=4`: virtual 4-leaf combine matching `TP4/EP4` rollout. Each
  virtual rank `r in 0..3` owns whole experts `[r*(E//4), (r+1)*(E//4))`
  (`128` experts for `E=512`), sums its routed slots in FP32 in canonical
  slot order, casts to BF16, optionally adds `shared_leaves[r]` (`[4, M, H]`
  contiguous BF16, K=160 shared down slices) in BF16, and reduces via the
  2-level BF16 binary tree `bf16(bf16(L0+L1) + bf16(L2+L3))`.
- `ep_tree_leaves=8`: virtual 8-leaf combine matching `TP8/EP8` rollout. Each
  virtual rank `r in 0..7` owns whole experts `[r*(E//8), (r+1)*(E//8))`
  (`64` experts for `E=512`), sums its routed slots in FP32 in canonical
  slot order, casts to BF16, optionally adds `shared_leaves[r]` (`[8, M, H]`
  contiguous BF16, K=80 shared down slices) in BF16, and reduces via the
  3-level BF16 binary tree
  `bf16(bf16(bf16(L0+L1) + bf16(L2+L3)) + bf16(bf16(L4+L5) + bf16(L6+L7)))`.

Rollout performs one TP reduction at this complete-operator boundary.
HF/VeOmni `EP=1` performs the same local tree with official Parameters gathered
by native FSDP (`install_qwen38_moe_hf_forward(..., ep_tree_leaves=4)` by
default for TP4/EP4 rollout, or `ep_tree_leaves=8` for TP8/EP8 rollout). VeOmni
`EP > 1` (e.g. `EP=2/4/8/16/32`, including `EP=8, FSDP=8` with `ep_fsdp_size=1`
where each rank holds its local `Shard(0)` `512 // ep_size` experts without
expert FSDP2 AllGather) routes forward and backward through
[common/moe/ep_all2all.py](../../src/invariant_kernel/kernels/common/moe/ep_all2all.py)
with `use_symm_p2p=True` by default — selecting intra-node `SymmP2P v3` when
all ranks share one physical host, auto-dispatching to the DeepEP-style 2-level
hierarchical cross-node engine in
[common/moe/ep_hier_all2all.py](../../src/invariant_kernel/kernels/common/moe/ep_hier_all2all.py)
when `ep_size > local_world_size` with equal contiguous ranks per node on SM100,
and falling back to flat NCCL `dist.all_to_all_single` otherwise — with the same
`ep_tree_leaves` and `shared_leaves`, preserving `0-ULP`
`EP=1 == EP=2 == EP=4 == EP=8 == EP=16 == EP=32` parity with both `vLLM TP4/EP4`
(`ep_tree_leaves=4`) and `vLLM TP8/EP8` (`ep_tree_leaves=8`) while keeping
FSDP2 `mlp.experts` hooks and `ep_group` weight broadcast export intact.

> **Why dense fixed-`[M, K]` and deduplicated variable-multiplicity EP stay separate pipelines:**
> Single-rank and local-partition kernels (`sm100_swiglu.py`, `sm100_cute_small_m.py`, `fp8/{moe,small_m_cute}.py`) index a fixed `[M, top_k]` slot grid where every token has constant multiplicity `K` and combines directly in local registers/HBM without deduplication tables or P2P wave state.
> Distributed `EP > 1` (`ep_all2all.py`, `ep_hier_all2all.py`) deduplicates tokens per destination rank/node so each received `x_uniq` row fans out to a variable `1..K` local expert subset across bounded `126 MiB` `SymmP2P` streaming waves and asymmetric `A_idx` backward scatter, sharing the exact scalar SwiGLU rounding and `ep_tree_leaves` combine contract (`0-ULP`) without penalizing `EP=1`/rollout small-M paths.

### Qwen3.5 VeOmni EP (`ep_tree_leaves=0`)

Qwen3.5 VeOmni (`E=256, K=8, H=2048, I=512`, `EP=2/4/8` holding `256 // ep_size`
local experts) routes routed-expert forward and backward through the exact same
[common/moe/ep_all2all.py](../../src/invariant_kernel/kernels/common/moe/ep_all2all.py)
path (`ep_tree_leaves=0, shared_leaves=None`) and adds its `qwen35` canonical
shared expert natively on top (`routed + shared`), preserving bit-identical
`EP=1 == EP=2 == EP=4 == EP=8` parity and `mlp.experts` FSDP2 hook semantics.

The intra-node `SymmetricMemory` transport allocates one fixed `126.016 MiB`
(`<= 128 MiB` L2-resident hard ceiling on B200, while `dist_p2p.DEFAULT_SYMM_MAX_BYTES = 40 MiB`
stays preserved for TP) `SymmP2PPool` + `SymmSlotRing` per `(ep_group, device)`
paired with a lock-free 2-page POSIX `/dev/shm` `m_local` exchange (zero CUDA
host syncs across arbitrary ragged `M_local`, including `M_local == 0` on some
ranks and `45,000+` on others):
- **Single-shot regime (`M_total * K <= max_single_slots`):** 3-slot single-purpose
  ring (`42 MiB/slot`, CUDA-Graph capturable) with zero-copy `out=comb_view` and
  fused remote combine (`_ep_p2p_combine_k10_ep_tree_kernel`).
- **Streaming deduplicated regime (`M_total * K > max_single_slots`, up to `320K+`):**
  proportional cross-rank wave plan (`_STREAM_WAVE_MAX_SLOTS = 1,310,720`),
  per-destination token deduplication (`2.65x` less NVLink payload at `EP=4`,
  `1.70x` at `EP=8`), AOT-cached SM100 CuTe 256-thread dual-die interleaved
  2-CTAs/SM 256-bit `v4.u64` per-CTA-pair 2-slot NVLink streamer
  (`_Sm100EpStreamP2pKernel`, `sm100_ep_stream_p2p_v3`, with `cluster=(2,1,1)` TPC-pair P2P packing and deferred `droute` transfer, zero `tok_meta` P2P
  transfer), direct QuACK grouped GEMM on deduplicated `x_uniq` via `A_idx`
  (with static `is_dynamic_persistent=False` on over-provisioned `w2`/`dx`
  buffers), fused `sorted_out[inverse]` combine push + zero-copy multi-wave
  combine (`_ep_stream_combine_k10_ep_tree_wave_kernel`), and flattened
  `ctx.save_for_backward` wave state (switching to per-wave recompute above
  `524,288` global tokens).

### Cross-Node 2-Level Hierarchical `0-ULP` EP Transport (`common/moe/ep_hier_all2all.py`)

When an EP process group spans multiple physical nodes (`ep_size > local_world_size`,
e.g. `EP=16` across 2 nodes or `EP=32` across 4 nodes on `32xB200`) and
`use_symm_p2p=True`, [common/moe/ep_all2all.py](../../src/invariant_kernel/kernels/common/moe/ep_all2all.py)
automatically probes `get_or_init_hier_context(...)` in
[common/moe/ep_hier_all2all.py](../../src/invariant_kernel/kernels/common/moe/ep_hier_all2all.py)
with zero non-I/O environment knobs (requires `ep_size >= 4`, SM100 with QuACK,
`num_nodes >= 2` distinct physical hosts resolved via `TCPStore` +
`_local_host_identity()`, and contiguous equal ranks per node
`local_ep_size = ep_size // num_nodes in [2..8]`; otherwise falls back cleanly
to flat NCCL `dist.all_to_all_single`):

- **Sub-communicators (`intra_pg` + `rail_pg`):** Splits `ep_group` once into
  node-local `intra_pg` (backed by the existing `126.016 MiB` L2-resident
  `SymmP2PPool` + `_CpuShmMExchange` NVLink 5 workspace) and cross-node
  same-local-rank `rail_pg` (400 Gb/s RoCEv2 / InfiniBand).
- **Level-1 (Inter-Node Rail IB Deduplicated Dispatch):**
  `_hier_node_dedup_{hist,scan,scatter}_kernel` deduplicates each rank's tokens
  per destination node (`self` stays zero-copy on-node; each remote node
  receives each hit token at most once alongside node-shifted expert IDs
  `ids_node`), cutting cross-node IB dispatch payload from `K=10x` down to
  `<= num_nodes` (`~2.5x–3.8x`) via rail-aligned `dist.all_to_all_single`.
- **Level-2 (Intra-Node NVLink 5 `SymmP2P v3` + Canonical Leaf Pre-Reduction):**
  Executes `_p2p_stream_forward_waves(..., exact_recv_bounds=True)` over
  `intra_pg` (preserving unanimous `used_quack` across ranks even when a rank
  receives `0` local tokens), then pre-reduces on-node expert outputs into
  `V = ep_tree_leaves // num_nodes` canonical BF16 leaves per node via
  `_wcomb_k10_multi_leaf_kernel` (exact canonical FP32 slot-order tree
  `(((m0+m4)+(m1+m5))+((m2+m6)+(m3+m7)))+(m8+m9)` -> BF16 matching
  `sm100_swiglu._ep{4,8}_k10_compact_reduce`), or scatters valid raw slots via
  `_ep_scatter_raw_slots_kernel` when `ep_tree_leaves == 0`.
- **Home Combine (`0-ULP`) & Autograd Backward:** `_hier_combine_level1` returns
  the pre-reduced BF16 leaves (or raw slots for `L=0`) over `rail_pg`, and
  `_hier_home_leaf_tree_combine_kernel` merges all leaves + optional
  `shared_leaves` via the exact canonical BF16 binary tree (or
  `sm100_swiglu_moe_combine_slots` for `L=0`), guaranteeing bitwise
  `EP=1 == EP=2 == EP=4 == EP=8 == EP=16 == EP=32` forward parity (`diff_bits == 0`
  across `ep_tree_leaves in {0, 4, 8}`). `hier_ep_all2all_moe_autograd_backward`
  ships deduplicated `dy_local` over `rail_pg`, runs intra-node
  `_p2p_stream_backward_waves`, returns pre-reduced `dx_node` + `droute` over
  `rail_pg`, and accumulates gradients via `_hier_home_dx_combine_kernel` and
  `_hier_home_droute_scatter_kernel`.

## Opt-in Qwen3.5 FP8 W8A8 MoE (`EP=1`)

When Qwen3.5 FP8 W8A8 is explicitly opted into (`additional_config.qwen35_fp8_w8a8=true` in vLLM,
`verl_qwen3_5_fp8` in VeOmni/VeRL), eligible text linears (`self_attn.{q,k,v,o}_proj`,
`shared_expert.{gate,up,down}_proj`; optionally GDN linears and `lm_head`) and all 40 MoE layers
execute strict `0-ULP` FP8 W8A8 forward while keeping router, `shared_expert_gate`, KV cache,
GDN state, and backward in BF16:

- **Block quantization & packed UE8M0 scales:** `src/invariant_kernel/kernels/common/fp8/quant.py`
  implements row- and block-independent `float8_e4m3fn` quantization (`FP8_BLOCK_SIZE = 128`,
  `FP8_MAX = 448.0`, `_SCALE_FLOOR = 1e-4`): `1x128` activation blocks and `128x128` weight blocks
  emitting DeepGEMM's MN-major packed `INT32` UE8M0 hardware scale layout directly from AOT-cached
  SM100 CuTe kernels (with `int64`-addressed `gridDim.x` Triton fallbacks). SM100 requires
  `use_ue8m0=True` (`disable_ue8m0_cast=False`); unpacked FP32 scales fail closed.
- **Linear & routed/complete MoE forward:** `src/invariant_kernel/kernels/common/fp8/linear.py`
  (`sm100_fp8_linear_forward`) and `src/invariant_kernel/kernels/common/fp8/moe.py`
  (`sm100_fp8_swiglu_moe_forward`) execute `_LeanSm100Fp8Gemm` (6-warp SM100 CuTe block-scaled GEMM
  with 128 MiB per-stream scratch for `M <= 256, N <= 16384`), `common/fp8/small_m_cute.py`
  (swapped-AB `tcgen05` `CtaGroup.ONE` 1-CTA counting sort with direct SMEM atomics,
  register-cached `mIds` for `<= 2048` slots, and PDL `1x128` act quant +
  persistent fused `W13 -> W2` with double-buffered `sEpi` (`bn <= 32`) and generic-to-async global proxy fence for small-M routed MoE,
  preserving exact EP-sharded effective expert count via `num_total_experts`), and DeepGEMM
  `fp8_gemm_nt` / `m_grouped_fp8_gemm_nt_contiguous` (`use_psum_layout=True`, dynamic
  `0-ULP`-invariant alignment `{16, 32, 64, 128}`), chained with AOT-cached PDL CuTe sort
  (`sort_mode in {0, 1, 2}`), 8-warp `.cs` / 256-bit global quantizers (`common/fp8/quant.py`),
  zero-SMEM SwiGLU + packed UE8M0 quant, and 128-bit `K=8`/`K=10` slot combine.
  `src/invariant_kernel/kernels/qwen35/moe_fp8.py` shares `prequant_x` across routed and packed
  `shared_gate_up` branches (requiring `shared_gate.shape[0] % 128 == 0` so joint training
  quantization matches split rollout quantization bit-for-bit) and runs fused CuTe BF16
  `silu_mul` + packed UE8M0 quantization on an overlapped auxiliary stream.
- **BF16 STE backward without forward recompute:** `sm100_fp8_swiglu_moe_forward_with_state`
  replaces the inference SwiGLU-quant kernel with a fused PDL CuTe runner emitting both `a2_fp8`
  and compact `b16x2`-interleaved `fc1_compact`, handing the 11-element state directly to
  `sm100_swiglu_moe_backward_from_state` (zero BF16 GEMM1 or sort recompute), while
  `_Qwen35Fp8CompleteMoEFn.backward` reuses saved `router_logits` and shared intermediates through
  parameterized `_shared_scalar_gate_bwd_kernel(..., FROM_SIG=True)` (`kernels/common/moe/shared_expert_vjp.py`).
- **vLLM single-copy buffers & FX fusion:** `src/invariant_kernel/integrations/vllm/fp8_weights.py`
  and `src/invariant_kernel/integrations/vllm/qwen3_5/modeling.py` retain single-copy
  fixed-address FP8 buffers (no BF16 Parameter mirrors), stream-quantizing incoming weights in
  `load_weights` / in-place RL refit and unpacking packed `INT32` UE8M0 scales back to finite FP32
  on `cuda -> cpu` moves. `src/invariant_kernel/integrations/vllm/qwen3_5/moe_fusion.py`
  fuses `torch.ops.vllm.qwen35_invariant_fp8_moe_parts_packed.default` + `aten.add.Tensor` +
  `qwen35_invariant_add_norm.default` into `qwen35_invariant_moe_add_norm.default` under
  `VLLM_COMPILE (mode=3)`.

## Opt-in Qwen3.8 FP8 W8A8 MoE (`EP={1, 2, 4, 8}` + `ep_tree_leaves in {0, 4, 8}`)

`kernels/qwen38/moe_fp8.py` extends the opt-in SM100 FP8 W8A8 contract to Qwen3.8 (`E=512`,
`top_k=10`, `H=2560`, `I=640`) across both TP4/EP4 rollout and `EP=1`/`EP > 1` training:

- **Padding-safe routed FP8 core:** `common/fp8/moe.py` guarantees `-1` (`is_padding`) and
  out-of-range `eid - expert_offset` skipping (`inv_flat[s] = -1`, zero output), supports
  `ep_tree_leaves in {0, 4, 8}` with BF16 `shared_leaves` via `sm100_swiglu_moe_combine_slots`, and
  exports `sm100_fp8_swiglu_moe_forward_routed` (`K in {1, 10}`, uncombined `[M, K, H]` BF16
  outputs).
- **Topology-invariant `EP > 1` + STE backward:** `ep_all2all.py` and `ep_hier_all2all.py` accept
  `fp8_w8a8=True, fp8_use_ue8m0=True`, running pre-dispatch SM100 CuTe PDL `1x128` FP8 quantization
  + packed UE8M0 staging (`_get_sm100_fp8_ep_quant_pack_local_runner` /
  `_get_sm100_fp8_ep_gather_prequant_a1_runner` with `_fp8_ep_*` Triton fallbacks) on forward-only
  (`save_state_for_bwd=False`) streaming waves, 1-wave solo-CTA `C -> M` launch ordering
  (`overlap_p2p=False`), and `alias_a1_gu_in_out2` disjoint-half aliasing + early weight/token
  release when `4 * inter <= hidden` (with BF16 staging preserved when STE backward saves BF16
  `x_uniq`, quantized once per unique token by SM100 CuTe PDL `_get_sm100_fp8_ep_quant_scatter_a1_runner`
  and activated via `_get_sm100_fp8_ep_swiglu_quant_runner` with Triton fallbacks) and
  canonical `0-ULP` remote leaf pre-reduction (`_get_sm100_ep_remote_leaf_reduce_k10_runner`
  for `leaves_per_rank in {1, 2}` with `_ep_remote_leaf_reduce_k10_kernel` fallback +
  `_ep_home_leaf_combine_k10_kernel`, cutting `y_back` P2P payload by `2.5x–2.65x` at `top_k=10`)
  alongside backward `dy_uniq || fc1` overlap across `EP=1`, single-shot P2P, streaming P2P,
  hierarchical 2-level, and NCCL routes (`diff_bits == 0` vs `EP=1` and `TP4/EP4` rollout). Shared
  expert projections (split width `160` at TP4 / `80` at TP8, non-128-aligned), router (accelerated
  by `common/moe/sm100_routing.py:_get_qwen38_small_m_compiled` at `M <= 8192`), `in_proj_ba`,
  GR, PLE, and KV cache remain in BF16. Under vLLM `VLLM_COMPILE`, `integrations/vllm/qwen3_8/moe_complete.py:_forward`
  uses `qwen38_rollout[_fp8]_moe_split` + `symm_tp_all_reduce_with_pre_addend` to fuse `bf16(routed + shared)`
  directly into P2P AllReduce before peer push (`diff_bits == 0`). For small-M rollout (`common/fp8/small_m_cute.py`),
  `_Sm100Fp8MoeSortQuant` (`v4`) fuses invalid-slot `mRouted` zeroing + 1-barrier `E<=128` scan,
  `select_fp8_small_m_schedule` switches `M=77..128` to `bn=16` (`avg <= 1.5`), and
  `_Sm100Fp8MoeFusedW13W2Cluster2` (`cl2_v2`) accelerates ultra-low-M (`avg <= 0.12`, or `top_k=1`
  `avg <= 0.5`) via `cluster=(2,1,1)` Gate||Up DSMEM fusion + adaptive Single-N/Dual-N W2.

## Backward and verification

Q35 and Q38 training candidates use
[moe_native_backward.py](../../src/invariant_kernel/integrations/transformers/moe_native_backward.py),
dispatching the routed SwiGLU VJP to `kernels/common/moe/sm100_swiglu_backward.py:sm100_swiglu_moe_backward`
(`_bitmatrix_moe_sort`, `sm100_cast_expert_weights_bf16` for FP32 masters, QuACK `gemm_tuned`
for recomputed FC1 / W13 dgrad / indexed-`A_idx` `dW13` and `dW2`, fused `dswiglu` `ColVecLoad` /
`ColVecReduce` epilogue for `dFC1` / `postact` / `droute`, and `sm100_gather_combine` for `dx`)
with actual forward expert IDs, omitting saved `fc1` / down primals and retaining native
router/shared VJPs. Both family adapters retain the
[HF grouped-MM bridge](../../src/invariant_kernel/integrations/transformers/moe_backward.py)
as a CPU reference; CUDA calls select `kernels/common/moe/sm100_swiglu_backward.py`.
Neither route reruns top-k. CPU/GPU contracts are pinned by
`tests/kernels/test_sm100_swiglu_moe.py`, `tests/trainer/test_qwen35_native_backward.py`, and
`tests/trainer/test_qwen_moe_default_backward.py`;
the standalone operator and FSDP2 world-1 checks are internal measurements.
Model backward/optimizer/checkpoint qualification remains distinct from forward.

`tools/kernel_benchmark/moe.py`
compares the complete operators against native MoE baselines on matched inputs. Its
arithmetic, stream, FSDP, sanitizer and native-comparison results are internal
measurements of the tested candidates and do not qualify the current model.
