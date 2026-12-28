# GDN arithmetic and state ownership

On SM100 (B200), Q35, Q38, and Qwen4-35B-A3B default to **Causal-WY (`C=64`)** per
Decision 0016 (3-stage `tcgen05` WY prefill in
`kernels/gdn/causal_wy_prefill.py` + bit-identical Zero-TMEM `mma.sync.m16n8k16.bf16` paged decode
in `kernels/gdn/causal_wy_decode.py`, with inline `j==63` commit eliminating outside-graph
`layer_batched_resync`). Legacy CPR (`state_mode="pool"` / `kernels/gdn/cute_prefill.py` +
`cute_decode_fused.py` / `cute_recurrent.py`) is retained as the non-SM100 and explicit fallback
contract. Gemma and GLM-5.3 have no GDN. This is an implementation contract; benchmark claims and boundaries live in
[`docs/benchmarks/`](../benchmarks/README.md) and [`docs/limitations.md`](../limitations.md).

## Canonical arithmetic

Write the ordinary recurrent transition of token `n` as `F_n`, and its
state-transition part as `f_n`; write the WY state-only transition of chunk `i`
as `g_i`. With a fixed chunk size `C=64`, CPR is defined as:

\[
E_{i+1}=g_i(E_i),\qquad R_{i,0}=Q(E_i),
\]

\[
(R_{i,j+1},o_{iC+j})=F_{iC+j}(R_{i,j}),\qquad 0\le j<C,
\]

where:

- `E_i` is the FP32 boundary/entry-chain state at position `iC`;
- `R_{i,j}` is the FP32 running state after `j` visible recurrent steps inside
  the chunk;
- `Q(E) = FP32(BF16(E))` is the canonical boundary snapshot;
- `g` produces only the canonical cross-chunk entry state;
- every model-visible output `o_n` comes from `F_n`; the stock chunk-output pass
  is not used.

Dropping the token argument, this can be written `S_(iC+j) = f^j(g^i(S_0))`, but
an implementation must keep `entry_state`, `running_state` and `Q` distinct.

### Why a third program is needed

The stock training/prefill chunk algorithm produces state and output with a
triangular solve, matmuls and a chunk scan; stock decode recurs token by token.
The two are equal over the reals, but they differ in floating-point multiply-add
grouping, reduction tree, casts and state materialization, so they do not agree
bit for bit on their own.

CPR does not require `g` and `f^64` to agree bytewise. It chooses:

- cross-chunk state always comes from one `g` chain;
- visible output, both inside a chunk and in decode, always comes from one
  recurrent `f` arithmetic family;
- every 64 tokens the natural recurrence's exit state is discarded and resynced
  from the next `g` entry.

That is exactly the candidate program P, D and F can share. Any approximate
route that truncates history dynamically from the gate decay changes the model
algorithm and is outside this contract.

## The P/F and D state machines

### Shared Q35/Q38 training-forward & SM100 native backward dispatch

Per Decision 0011,
the historical environment switches `BATCH_INVARIANT_QWEN35_GDN_PREFILL_STATE`,
`BATCH_INVARIANT_QWEN35_GDN_PC_CLUSTER_SIZE`, and `BATCH_INVARIANT_QWEN35_GDN_PC_MIN_BLOCKS`
are retired; dispatch is selected deterministically by device capability (`kernels/common/arch.py`)
and explicit Python/config state parameters. On SM100 (B200), both Q35 and Q38 training forward
(`F`, zero-copy packed post-conv `gdn_native_chunk_synced_mixed`, with `gdn_native_chunk_synced`
retained for explicit split `(q, k, v)` callers) and rollout prefill (`P`) default to
**Causal-WY (`C=64`)** (`kernels/gdn/causal_wy_prefill.py`) per
Decision 0016, while rollout decode (`D`)
defaults to Zero-TMEM warp-MMA `kernels/gdn/causal_wy_decode.py` with inline `j==63`
`entry_state` commit (no outside-graph `layer_batched_resync`). Non-SM100 GPUs and explicit
`state_mode="pool"` calls fall back to the legacy CPR path (`kernels/gdn/cute_prefill.py`,
`cute_decode_fused.py`, `cute_recurrent.py`; the experimental `gdn_cute_pc/` variant and
`gdn_cute_prefill_bf16_state.py` shim were retired at pre-refactor pre-release history per
Decision 0013).

For training backward (`B` / `F+B`), packed mixed-`y` forwards dispatch eligible SM100 BF16
workloads via `kernels/gdn/sm100_backward.py:sm100_gdn_native_mixed_vjp` (writing `dmixed` in
place via outer-strided `_mark_3d_strided` views in `cute_bwd/`), while explicit split
`gdn_native_chunk_synced` callers route through `kernels/gdn/fla_backward.py` ->
`kernels/gdn/sm100_backward.py:sm100_gdn_native_core_vjp`. Both paths execute the hottest stages
(`kkt_solve`, `prepare_h`, `fused_bwd`) on native SM100 CuTe DSL (`tcgen05` + TMEM + TMA) kernels
in `kernels/gdn/cute_bwd/` (zero `tilelang` dependency, per
Decision 0015), combined with
wave-aligned `auto_cp` and deterministic Triton prep/epilogue kernels (the superseded SM100
Triton core backward fallback was pruned in pre-release history); non-SM100 GPUs and unsupported
chunk shapes bypass `sm100_backward.py` in `kernels/gdn/fla_backward.py` and route straight to
external FLA (`fla_native_core_vjp` / `fla_chunk_vjp` / `fla_chunk_vjp_replay`).
For short depthwise convolution (`W=4`), SM100 B200 workloads dispatch packed varlen BF16 forward
through `kernels/gdn/causal_conv1d_sm100.py:sm100_causal_conv1d_fwd` (wired in
`kernels/gdn/ops.py:_GdnNativeConvAutograd.forward`, exact `0-ULP` bit-identical to vLLM
`causal_conv1d_fn` and step-by-step `causal_conv1d_update`, with transparent fallback to vLLM for
non-BF16 / non-256-aligned `D` / `W != 4`) and backward through
`kernels/gdn/causal_conv1d_sm100.py:sm100_causal_conv1d_bwd` (wired in
`integrations/transformers/qwen3_5/native_backward.py:native_conv_vjp`, single-pass fused
sliding-window `Sm100Conv1dBwd2ChBatch` with deterministic PDL Stage 2 and 64-bit Triton fallback
for non-256-divisible `D` or `W in (2, 3)`; off-SM100 GPUs retain pinned FLA `causal_conv1d_bwd`).
`tests/kernels/test_gdn_prefill_dispatch.py`, `tests/kernels/test_gdn_sm100_backward.py`,
`tests/kernels/test_gdn_cute_sm100_backward.py`, and
`tests/kernels/test_gdn_causal_conv1d_sm100.py` pin dispatch, ABI, and Graph/backward parity.

### Prefill and the training forward

Logically there are two stages:

1. the boundary pass `g` produces `E_i` for each chunk;
2. the visible pass `f` starts from `Q(E_i)` and produces output sequentially
   for that chunk's up to 64 tokens.

The two stages may be separate kernels or a fused schedule, but they must not
change the `g` chain, the per-chunk BF16 snapshot, `f`'s token order, or the
row-local reduction tree. Ordinary dense or right-padded training rows use the
same chunk origins logically; physical packing must not quietly move the
boundary grid.

### Decode

Each active request keeps at least:

- `entry_state`: the FP32 `E_i` of the most recently closed boundary;
- `running_state`: the FP32 `R_{i,j}` of the current open chunk;
- the raw K/V/a/b open-tail inputs, so `g` can close the chunk after the 64th
  token;
- the GDN short-convolution history.

An ordinary token first runs `F_n` from the current `running_state` and produces
the closing token's output. If that token brings the open chunk to 64, `g_i`
then runs from `entry_state` using the saved raw inputs, updates the next
`entry_state`, and finally sets `running_state = Q(entry_state)` and clears the
tail. The resync is state maintenance, not a second output kernel, and must not
overwrite state before the closing token's output exists.

Prefix cache, preemption, copy-on-write and Graph replay must restore or rebuild
that same logical state. Physical cache pages and slots may change; the chunk
origins and the number of boundaries may not.

## Fixed numerical boundaries

The current Qwen3.5-35B-A3B TP=1 instance is `Hq=16, Hv=32, K=V=128, C=64`, with
BF16 wire and output and FP32 state. A backend may not change these on its own:

- the axis, FP32 reduction tree, epsilon and casts of the Q/K L2 normalization;
- the sigmoid gate preparation and the floating-point form of alpha and beta;
- the repeat mapping from K heads to V and Q heads;
- the per-V-row K reduction and rank-one state-update order;
- the Q-head output reduction and the final BF16 cast;
- the ordering of the `g` boundary chain, the `Q` snapshot and the visible `f`.

P/F and D may use different CTA counts, V-row tiles and data movement. That
holds as long as each V row still has a unique writer, no reduction, atomic or
data dependency crosses rows, and the elementwise floating-point DAG above is
unchanged.

## SM100 Causal-WY (`C=64`) physical schedule (default) and legacy CPR fallback

On SM100 (B200), Decision 0016 supersedes the
CPR FP32-SIMT visible-recurrence floor (Decision 0012):
- **Prefill & training forward (`kernels/gdn/causal_wy_prefill.py`, `causal_wy_common.py`)**:
  3-stage SM100 `tcgen05` TensorCore WY chunk program (`C=64`, `H_0 = BF16(E_0)`, BF16 `D_tilde`,
  strictly causal intra-chunk output) with hardware-dispatched Stage 2 V-split (`_select_stage2_bv`:
  `BV in {32, 64, 128}`) and memory-bounded packed varlen slabbing (`N >= 1`) reusing one
  bounded workspace across `64K–524K` sequences.
- **Paged decode (`kernels/gdn/causal_wy_decode.py`)**: Zero-TMEM warp-level
  `mma.sync.m16n8k16.bf16` (empirically `0-ULP` bit-identical to `tcgen05.mma.cta_group::1.kind::f16`)
  executing the exact row-$j$ causal slice of the same `C=64` WY chunk and committing `E_pool`
  inline at `j == 63` inside the CUDA Graph (eliminating outside-graph `layer_batched_resync`).

The legacy CPR physical schedule below (`kernels/gdn/cute_prefill.py`, `cute_decode_fused.py`,
`cute_recurrent.py`) remains intact for non-SM100 devices and explicit `state_mode="pool"` callers.

### Long/varlen P/F

| Item | Current realization |
|---|---|
| work item | one `(chunk <= 64, Hv head)` |
| owner | one CTA owns the complete `V=128` rows |
| launch | 256 threads; grid=`num_chunks * Hv` |
| preparation | each warp prepares one token; one CTA barrier after a full publish |
| resources | 100,352 B dynamic SMEM requested at launch for `kernels/gdn/cute_prefill.py` v2 (stride-20 bank-conflict-free `s_q`/`s_k` `2 * 64 * 160 * 4 B` + `s_gb` `512 B` + `s_v` BF16 staging `64 * 136 * 2 B` + `512 B` margin; `110` registers/thread, `0` local/spill in SM100 SASS audit) |

Each 8-lane group uses four rows of ILP, and each physical lane carries two
original logical lanes 64 K elements apart. The two local accumulation chains
run independently, a local merge reproduces the original shuffle8, and then
shuffle4/2/1 run. In `kernels/gdn/cute_prefill.py` v2, shared Q/K use bank-conflict-free
stride-20 lane-group layout (`LDS.128`/`STS.128`), `v` stages through SMEM via
128-bit coalesced vector loads/stores, and the inner recurrence issues packed
`F32x2` (`FFMA2`) instructions while keeping the exact 16-lane logical operation
tree. All P/F entries fix `BV=128 / threads=256` directly in Python (retired env
knobs per Decision 0011).
In internal measurements old and new prefill were compared across full 64-token
chunks and ragged lengths (up to 262K): outputs and chunk exit states are
bytewise identical (`0-ULP`). Further CPR-only tuning against non-invariant chunked baselines was stopped at the CPR FP32-SIMT
floor per Decision 0012 and superseded on
SM100 by Causal-WY (`C=64`) per Decision 0016.

### T=1 decode

| Item | Current realization |
|---|---|
| work item | one `(request, Hv head, BV tile)` |
| owner | Q35 `BV=64`, two independent CTAs per head; Q38 `BV=32`, four |
| launch | 128 threads; grid=`batch * Hv * (V / BV)` |
| preparation | half-warp register-only Q/K/gate; no CTA barrier |
| resources | at `BV=64`: 72 registers/thread; the allocator reserves 1,352 B dynamic SMEM; no local memory |

Decode arithmetic reads no SMEM. `BV=32/64/128` give bit-identical output and
state, which shows that different CTA counts only partition independent V rows.
`BV=64` is the Q35 Pareto point and `BV=32` is pinned for Q38 directly in Python
dispatch (no runtime env override per Decision 0011). When eligible on SM100,
`kernels/gdn/chunk_synced_state.py` dispatches decode through
`kernels/gdn/cute_decode_fused.py:maybe_cute_decode_fused` to eliminate the separate
split/append launch while preserving exact `0-ULP` parity.

TMA, TMEM, DSMEM, clusters, 2-CTA MMA, persistence and PDL are not used in the legacy CPR
SIMT kernels (SM100 TensorCore `tcgen05` / TMEM / warp-MMA execution lives in
`kernels/gdn/causal_wy_prefill.py`, `causal_wy_decode.py`, and `kernels/gdn/cute_bwd/`).

## Engine ownership and retained optimizations

- **Model Runner V2-only & shared V2 GDN layer (`integrations/vllm/gdn_v2_common.py`):**
  Legacy vLLM Model Runner V1 (`VLLM_USE_V2_MODEL_RUNNER=0`) is retired across Q35 and Q38 and
  rejected at startup by `gdn_v2_common.assert_v2_model_runner`. Shared V2 lifecycle helpers live
  in `integrations/vllm/gdn_v2_common.py`: `runtime_sleep_pool_context`,
  `register_v2_gdn_wake_reset` (single `GPUWorker.wake_up` hook resetting both Q35
  `NativeGDNWorkspace` and Q38 GDN slots/states/dirty flags on `tags=None` or `"kv_cache"`),
  `get_gdn_mamba_state_spec_pair` / `gdn_mamba_state_dtypes` (SM100 2-payload Causal-WY vs
  non-SM100 3-payload CPR `MambaSpec` descriptors shared by `qwen3_5/{prefix_cache,modeling}.py`
  and `qwen3_8/{prefix_cache,gdn}.py`), and once-per-step CPU prefill host metadata
  (`build_v2_gdn_prefill_host_step`) plus a cross-layer `step_shared` dict. Both Q35
  (`NativeGDNWorkspace.prepare_v2`) and Q38 (`Qwen38InvariantModelState.preprocess_state`) build
  prefill host metadata once per step from CPU NumPy `input_batch` arrays (zero per-layer D2H
  syncs) and pass `step_shared` into `ChunkSyncedGDN._prefill_causal_wy_post_conv`, caching
  `(cu_i32, chunk_indices, chunk_offsets, has_init_t, new_pos_t)` via
  `causal_wy_prefill.build_varlen_chunk_meta_from_lens` once on layer 0 for reuse across all
  remaining layers (`24` in Q35, `36` in Q38, `30` in Qwen4-35B-A3B `16K/32V D=128`). When `T > 32768` (`_DEFAULT_SLAB_L`),
  `chunk_indices`/`chunk_offsets` stay `None` and only `lens_host` is supplied so memory-bounded
  slab streaming stays active with zero GPU syncs. Q35 rollout sampling uses V2 `Qwen35V2Sampler`
  (`integrations/vllm/qwen3_5/sampling.py`; V1 `PrebuiltParallelSampler` and `sampling_graph.py`
  are retired).
- Q35 `NativePagedGDN` binds SM100 2-payload `(conv, entry)` pages (`-49.4%` page
  size, `block_size=1152`) on Causal-WY (falling back to 3-payload `(conv, running, entry)`
  on non-SM100 CPR); open-tail K/V/a/b and request-row mapping belong to the runner. Native
  COW/pre-copy and partial-prefix matching remain in use. C64 is arithmetic cadence, not
  the physical page size or a requirement to retain every C64 checkpoint.
- Q35 uses `vllm/qwen3_5/cache_config.py:native_cache_options`, native aligned cache and
  FP32 SSM state. Cache-enabled runs require chunked prefill. Native page
  geometry is resolved by vLLM, not hard-coded in the operator.
  Prefill convolution reuses a host plan built from the prefill-only offsets;
  mixed decode/prefill metadata must not supply its full non-speculative plan
  to a convolution that consumes only the prefill slice.
- Q38 and Qwen4-35B-A3B share Q35's `NativePagedGDN` + `NativeGDNWorkspace`
  route by default (all non-materialized configs, including default chunked
  prefill and `enable_prefix_caching=False`), binding all `36` / `30` GDN layers
  onto vLLM's native 2-payload `(conv, entry)` Mamba pages (`-30.76 GiB` on
  Qwen4-35B-A3B `TP=1, B=512`, `-13.84 GiB/GPU` on Q38 `TP=4, B=512`) while
  skipping Qwen4Exp's separate PLE `SHORT_CONV` Mamba group and allocating
  `CausalWyDecodeState` open tails inside `profile_run()` before
  `determine_available_memory()` sizes the KV cache. `Qwen38InvariantModelState`
  in `vllm/qwen3_8/model_state.py` delegates native-paged steps to
  `NativeGDNWorkspace` (leaving physical Mamba page IDs intact and keeping
  `get_cache_checkpoint_alignment() -> None`) and retains the private
  `ChunkSyncedGDN` + `vllm/qwen3_5/prefix_cache.py` bridge only for non-chunked
  materialized prefix caching (`enable_prefix_caching=True, enable_chunked_prefill=False`).
- `kernels/gdn/cute_recurrent.py` retains the vectorizable native-state stride/alignment
  facts. `kernels/gdn/cute_prefill.py` retains the virtual16 reduction tree described
  above. Dispatch must not accidentally replace either with a research kernel.
- Caller-owned decode output and fused split/append eliminate redundant copies.
  Q35 batched resync is the default; Q38's separate copy policy remains bound
  to its actual selected environment. Prefix publication, resync and visible
  recurrent outputs are distinct operations.
  Q35 limits each independent state-pass batch to 32 pending request rows by
  default (configured in Python at workspace construction; the legacy
  `BATCH_INVARIANT_QWEN35_NATIVE_RESYNC_ROWS` env knob is retired per
  Decision 0011).
  Every setting still respects the unchanged state kernel's CUDA grid-y limit
  of 65535 lanes across layers, requests and value heads. This batching changes
  temporary workspace size, not the C64 cadence or per-request arithmetic.
  Native state-copy layer offsets use 64-bit multiplication before forming
  addresses, including when stacked state payloads exceed signed-int32 range.
- Cached projection preparation follows weight load/refit and storage lifecycle.
  All resyncs preserve entry/running ownership, final-token-before-resync order,
  and fixed Graph addresses. Reset/rebind/cleanup invalidate the appropriate
  descriptors and release scratch.
  Request tails retain their CuMem allocator/pool tuple across replacement of
  the runner's `kv_cache` pool. An already active native KV pool is reused;
  native sleep/wake tags and captured tensor addresses remain unchanged.

## Evidence and limits

Each retained change has a CPU contract (one-off historical GPU probes were retired before the public release):

| Change | CPU contract | Benchmark / verification |
| --- | --- | --- |
| virtual16 prefill leaf | `tests/kernels/test_gdn_prefill_dispatch.py` | `tools/kernel_benchmark/gdn.py` |
| decode state layout | `tests/vllm/test_qwen38_gdn_contract.py` | `tools/kernel_benchmark/gdn.py` |
| caller-owned decode output | `tests/kernels/test_gdn_decode_output.py` | `tools/kernel_benchmark/gdn.py` |
| native page metadata and bounded resync | `tests/vllm/test_qwen35_native_gdn.py` | `tests/vllm/test_qwen38_gdn_contract.py` |
| large stacked state-copy offsets | `tests/vllm/test_qwen35_native_gdn.py` | — |
| native sampler installation policy | `tests/vllm/test_qwen35_native_gdn_installation.py` | — |
| profiling-tail CuMem pool lifetime | `tests/vllm/test_qwen35_native_gdn_installation.py` | — |
| unified `bf16_entry_state` forward | `tests/kernels/test_gdn_prefill_dispatch.py` | `tools/kernel_benchmark/gdn.py` |
| SM100 fused decode (`kernels/gdn/cute_decode_fused.py`) | `tests/kernels/test_gdn_decode_output.py`, `tests/vllm/test_qwen35_native_gdn.py` | `tools/kernel_benchmark/gdn.py` |
| SM100 native `auto_cp`, CuTe `tcgen05` backward & mixed fused-`y` VJP (`kernels/gdn/sm100_backward.py`, `kernels/gdn/cute_bwd/`, `ops.py:gdn_native_chunk_synced_mixed`) | `tests/kernels/test_gdn_sm100_backward.py`, `tests/kernels/test_gdn_cute_sm100_backward.py` | `tools/kernel_benchmark/gdn.py` |
| SM100 CuTe DSL `0-ULP` `causal_conv1d` forward & fused backward (`kernels/gdn/causal_conv1d_sm100.py`) | `tests/kernels/test_gdn_causal_conv1d_sm100.py` | [Q35 kernel](../benchmarks/qwen35/kernel.md), [Q38 kernel](../benchmarks/qwen38/kernel.md) |
| SM100 Causal-WY (`C=64`) `tcgen05` prefill (Stage 2 V-split `BV=32/64/128`, packed varlen slabbing) & Zero-TMEM warp-MMA decode (`kernels/gdn/causal_wy_{common,prefill,decode}.py`, Decision 0016) | `tests/kernels/test_gdn_causal_wy.py`, `tests/contracts/test_plus1_eligibility_contracts.py` | `tools/kernel_benchmark/gdn.py` |
| V2-only runner gate, shared `integrations/vllm/gdn_v2_common.py` wake/spec helpers & cross-layer `step_shared` prefill metadata caching (0 GPU syncs) | `tests/vllm/test_qwen35_v2_runner.py`, `tests/vllm/test_qwen38_gdn_contract.py`, `tests/vllm/test_qwen35_native_gdn.py` | — |
| Q38 / Qwen4-35B-A3B native-paged GDN ownership (`NativePagedGDN` + `NativeGDNWorkspace`, skipping PLE `SHORT_CONV`, pre-`determine_available_memory` tail allocation) | `tests/vllm/test_qwen4_native_paged_gdn_contract.py`, `tests/vllm/test_qwen38_gdn_contract.py` | — |

The Q35 and Q38 model results, which cover the actual engine/FSDP consumers,
are internal measurements. Do not restart arithmetic investigation because a
model or RL lifecycle edge is absent. Training backward is separate from CPR
forward (defaulting on SM100 to `kernels/gdn/sm100_backward.py` + `kernels/gdn/cute_bwd/` when eligible) and
retains its own qualification limits.
