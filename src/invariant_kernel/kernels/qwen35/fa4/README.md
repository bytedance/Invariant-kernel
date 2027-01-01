<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Qwen3.5 FA4 phase schedules

Selected forward family for B200/SM100, BF16, head size 256 and causal bottom-right
attention, with 16 query heads over 2 KV heads (GQA=8, Qwen3.5-35B-A3B) or 24 over 4
(GQA=6, Qwen3.5/3.6/3.8-27B); see [Head geometries](#head-geometries). The vLLM and HF/FSDP adapters select this
family. Qwen3.5 carries its own qualification scope, separate from Gemma 4.

`runtime.Attention` retains the parent plan/binding interface, and
`runtime.run_varlen_paged_virtual` provides the ragged varlen
(`cu_seqlens_q`) + paged KV virtual-split entry point (zero per-shape plan cache,
zero per-request host loop, zero DtoH sync; one producer launch, or two on the
padded route of [Head geometries](#head-geometries)). Q capacity 1 selects `Sm100Decode`
(or `WarpDecode` fallback); larger capacities select the virtual split
(`route="virtual"`). `route="decode"` forces the split decode + ordered merge at
any query capacity; it is the virtual split's bitwise reference. The explicit
split prefill producer is retired. Contiguous KV and paged KV (64/128 tokens per
page) use the same arithmetic. The cache frontend, model composition, backward
and FSDP lifecycle require separate operator qualification.

All routes retain BF16 K16 grouping, descending KV64 online-softmax tiles,
origin-zero logical regions, normalized FP32 partials/LSE and the parent's ordered
merge and BF16 output gate. `Config` defaults to `region_size=512`, `tile_m=128`,
`tile_n=64`, `clip_causal=True`, `prefetch_merge=True`, `stream_store=True`;
R256 is a separately tested arithmetic family. Region size must stay fixed across
phases; the number of regions is ceil(KV capacity / R).

## Head geometries

`attention_config.QWEN35_ATTENTION_HEAD_GEOMETRIES` lists the admitted
`(query heads, KV heads)` pairs: `(16, 2)` and `(24, 4)`. A query head's regions,
tile order, merge order and rounding do not depend on how many heads share its KV
head, so for finite operands a head keeps its bits whichever pair it is launched in
(`test_gqa6_rows_equal_the_same_heads_launched_as_gqa8`). The pair selects only the
physical schedule:

- **Virtual split.** The packed-GQA layout needs a query tile that holds whole KV-head
  groups. `tile_m=128` holds groups of 8 and not of 6, so GQA=6 runs the same 2-CTA
  producer unpacked (`_producer_pack_gqa`); the packed 2-CTA producer cannot load Q by
  TMA there and is never built. Unpacked, each query head owns its tiles and every tile
  scans the request's KV range, so `run_varlen_paged_virtual` runs short queries (a mean
  of at most `MAX_MEAN_QUERY = 64` tokens per request, or 128 once the page table spans
  `LONG_KV_CAPACITY = 16384` KV tokens) whose unpacked tiles need more than two waves of
  the device (`prefers_padded_pack` in `padded_pack.py`) as packed 16Q/2KV launches
  instead, two KV heads at a time with six query heads zero-padded to eight; the two
  schedules are bitwise equal, and the output gate runs once on the restored rows. Every
  compile and plan cache key carries the pair:
  the tensor layouts of two pairs are otherwise indistinguishable to the cache.
- **Decode.** `Sm100Decode` and `run_sm100_decode` launch one CTA per KV head, so the pair
  sets the grid (`kv_heads`) and the rows a CTA stores (`qheads_per_kvhead`); a plan has
  no default pair and `bind` rejects tensors of another one. The MMA tile
  stays eight query rows: with six query heads the Q TMA box runs past the head axis and
  zero-fills the last two, which are never folded or stored. The CTA split per request is
  planned on `batch * kv_heads / 2`, the number of two-KV-head requests that load the
  device equally. The warp-MMA reference decode and the `debug` intermediates remain
  16Q/2KV layouts and reject other pairs.
- **Backward.** The native FA4 backward takes the pair from its operands.

## Virtual split (prefill and HF/FSDP forward)

One 2-CTA cluster (or 1-CTA fallback when `use_2cta_instrs=False`) owns one
128-row Q tile (`pack_gqa=True` on the 2-CTA path at 16Q/2KV, unpacked at 24Q/4KV) and visits its regions in
ascending order (`RegionTileScheduler`). Each warp role runs its unchanged
per-work-tile body once per region, so region r gets fresh softmax state and a
zero-initialized O, as its explicit split CTA would. At the end of region r the
dual correction warpgroups form the normalized partial exactly as the explicit
epilogue does and fold it into a register-resident prefix G with
`ordered_merge`'s recurrence (`fma.rn(acc, old, p * new)`, regions with `-inf`
LSE skipped). After the last region they write `BF16(G / denominator)` and the
natural LSE. There is no partial workspace, fill or merge launch;
`workspace_bytes` is 0.

The output gate `BF16(x * BF16(sigmoid(g)))` is the elementwise `gate.output_gate`
epilogue with the merge's expressions (chunked at `1 << 30` elements to prevent
`i32` CuTe indexing overflow at `512K`). It is not a reduction; evaluating the
per-element sigmoid inside the CTA serializes it on the correction warps and
measured about four times slower than the GPU-wide epilogue. `ungated=` receives
the pre-gate primal for HF backward. Recurring launches: producer + gate (two; three on
the padded 24Q/4KV route), versus two fills + producer + merge (four) on the retired explicit prefill.

Resources on the default SM100 2-CTA virtual schedule at 16Q/2KV (`use_2cta_instrs=True`,
`qk_n_factor=2`, `pack_gqa=True`, `dual_correction=True`,
`sm_stats_ping_pong=True`, `separate_kv_smem=True`, `q_stage=1`, 1 CTA/SM):

| resource | use |
| --- | --- |
| TMEM 512 columns | S slots 0-127 and 128-255 (`qk_n_factor=2`), O 256-511 (`virtual_g_tmem_cols=0`) |
| register pool | softmax 120 + dual correction `2 × 184` + other 24 = 512 (`virtual_g_smem_cols=0`) |
| SMEM | Q 64 KiB, separate K/V pipelines (`k_stage=3`, `v_stage=4`, no `sG` SMEM buffer) |
| tile scheduler | `SingleTileLPTScheduler` (`is_persistent=False`, L2-swizzled causal LPT per KV head) |

Execution change inside the virtual route (`s_double_buffer=True`, arithmetic unchanged):
S/P alternate between the two TMEM S slots, and the MMA warp issues
`QK0 QK1 PV0 QK2 PV1 ...`, so softmax of tile t+1 overlaps PV of tile t. The load
warp issues K/V in the same order.

| barrier | producer | consumers | protects |
| --- | --- | --- | --- |
| `s_p_o[2]` full | MMA commit after QK(t), slot t&1 | softmax, phase (t>>1)&1 | S(t) written |
| `s_p_o[2]` empty | softmax (P(t) written) + correction (O ready for PV(t)) | MMA before PV(t) | P(t) and rescaled O |
| `o_acc[1]` | MMA commit after every PV(t) | correction before the rescale for t+1 and the final fold | rescale strictly between PV(t) and PV(t+1) |
| `sm_stats` | ping-ponged (`sm_stats_ping_pong=True`) | correction / softmax | `sScale` overlap across tiles |

QK(t+2) reuses slot t&1 after PV(t) has read P(t) (tensor-core order). At most one
`o_acc` commit is outstanding. Dropping the `o_acc` wait is a tested negative
control: it changes the forced-rescale case's region partials while its final output
can still match, so intermediate comparison is required.

`tests/kernels/test_qwen35_fa4_virtual_split.py` compares every region's partial, partial
LSE and merge prefix, the gated output, LSE and ungated primal against the split
decode bitwise: unaligned tails, prefix causality, shuffled page64,
R256, forced rescale, a single query, and every BF16 gate bit pattern.

## Decode

For `Q` capacity 1 on SM100/B200 when eligible (`is_sm100_decode_eligible`: single
KV slice up to 256 heads/dims, aligned strides, positive `kv_capacity`, `page_size`
64 or 128, `region_size` multiple of 64), `runtime.Attention` dispatches to
`decode_sm100.Sm100Decode` (`tcgen05` warp-specialized decode using `tiler_qk=(64,8,256)`
and single `D=256` `tiler_pv=(128,8,64)`, `fold_prefix` directly to gated BF16 output when
`kv_capacity <= region_size`, or split-state reduction via `launch_phase_merge_fast`
with the fused `ex2_noftz` + BF16 sigmoid output gate epilogue). Unsupported shapes and
`route="decode"` fall back to the 16Q/2KV `mma.sync.m16n8k16` warp-MMA reference kernel in
`decode.cu` (128 threads, 72,960 bytes dynamic SMEM, 148 registers/thread, explicit
empty-slot writes, two launches: producer + merge), preserving `0-ULP` bitwise equality
across `Sm100Decode`, `decode.cu`, and `route="virtual"`.

The CUDA binding compiles during planning using the declared nvcc toolchain.
`CUDA_HOME` chooses the toolkit and `QWEN35_PHASE_BUILD_DIR` chooses a local
build cache. The diagnostic cache key includes source and flags; it is not a
package provenance verifier. Reuse only with the recorded toolkit and verify
the binary hash before consuming evidence. No dependency installation is
performed by this package. Upstream FA4 helper validation is inherited from
`common.fa4.source_contract`; its merge is imported unchanged.

See the [attention contract](../../../../../docs/implementation/attention.md) and
[Qwen3.5 kernel benchmarks](../../../../../docs/benchmarks/qwen35/kernel.md).
