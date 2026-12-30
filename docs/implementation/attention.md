# Attention implementation

This describes the selected source routes for Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, and GLM-5.3 on
B200/SM100 BF16. Measured benchmark results live in
[`docs/benchmarks/`](../benchmarks/README.md), and tested support claims live in
[`docs/limitations.md`](../limitations.md).

## Selected providers

| Consumer | Forward entry | Fixed arithmetic |
| --- | --- | --- |
| Gemma global P/D | [vLLM backend](../../src/invariant_kernel/integrations/vllm/backends/gemma4_fa4.py) | `kernels/gemma4/attention/fa4/runtime.py` (`run_varlen_paged_virtual` for multi-request ragged varlen+paged SM100 prefill, `Attention`, `decode_sm100.Sm100Decode` when eligible including vLLM `LBNHC` KV strides); pure causal QK512, PV512, KV32, process-wide R512; P is the virtual split |
| Gemma global F | [HF adapter](../../src/invariant_kernel/integrations/transformers/gemma4/attention_fa4.py) | Same causal phase family and frozen region; virtual split (`run_varlen_contiguous_virtual` + `gemma4_d512_backward_sm100_varlen` for native single-launch packed varlen `use_remove_padding=True`, and `kernels/gemma4/attention/training_attention.py:FlashAttnGQAFunction` + `kernels/gemma4/attention/bwd_sm100.py` for dense causal `slide_size=0, D=512` SM100 lengths, zero-padding `N < 256` or `N % 128 != 0` to `max(256, ceil_128(N))` per Decision 0014) |
| Gemma sliding attention | [vLLM SWA backend](../../src/invariant_kernel/integrations/vllm/backends/swa.py), [HF SWA adapter](../../src/invariant_kernel/integrations/transformers/gemma4/fused_swa.py) | Pure causal `kernels/gemma4/swa/fa4.py` (`Gemma4SwaForwardSm100` 2-CTA persistent + `Gemma4SwaForward1CtaSm100` 1-CTA contiguous, varlen `gemma4_swa_fa4_varlen_forward`, and paged forward, `KV=32, R=128`, with `kernels/gemma4/swa/{paged_fused,fused}.py` fallbacks and SM100 CuTe/Gluon paged decode in `kernels/gemma4/swa/{decode_sm100,triton}.py`); `cute_swa_backward` / `gemma4_swa_backward_cute_varlen` wrap `kernels/gemma4/swa/backward_cute.py` for dense (`N >= 16`) and packed varlen causal SWA |
| Qwen3.5 P/D | [vLLM backend](../../src/invariant_kernel/integrations/vllm/backends/qwen35_fa4.py) | `kernels/qwen35/fa4/runtime.py` (`run_varlen_paged_virtual` for native ragged varlen+paged SM100 prefill, `Attention`, `decode_sm100.Sm100Decode` when eligible); D256, KV64, frozen R512; P is the virtual split |
| Qwen3.5 F | [HF adapter](../../src/invariant_kernel/integrations/transformers/qwen3_5/attention_fa4.py) | Same phase family and frozen region; virtual split |
| Qwen3.8 QSA | [QSA contract](qwen38.md#qsa) | Separate selector/sparse-attention family |
| Qwen4-35B-A3B QSA | [Qwen4-35B QSA contract](qwen38.md#qwen4-35b-a3b-in-place-parameterization--zero-upgrade-bridge) | In-place `Qwen4ModelSpec` parameterization (`16Q/2KV D=256`, `indexer_budget=2048`, `r_q=14` split schedule) |
| GLM-5.3 Sparse MLA+DSA | [GLM-5.3 MLA+DSA contract](glm5.md#mla--dsa-indexshare-and-sparse-attention) | SM100 CuTe v5 Sparse MLA (`D_qk=576/D_v=512`) + Lightning Indexer `IndexShare` (`topk=2048`) |

There is no Gemma or Q35 attention-provider fallback switch. Per
Decision 0011,
the former region environment variables
(`BATCH_INVARIANT_GEMMA4_FULL_ATTENTION_REGION_SIZE`,
`BATCH_INVARIANT_QWEN35_ATTENTION_REGION`) are retired; the retained model
default is frozen at `R = 512` in `attention_config.py` and
`kernels/qwen35/attention_config.py` (with explicit Python `region_size`
arguments accepted only for tests/ablations: `256/512` for Gemma,
`256/512/1024/2048/4096` for Q35). Other values require their own candidate
evidence. P, D and F never choose R by batch size or request position.

The superseded Gemma global Triton modules and their package exports have been
retired. The FA4 frontend, producer, merge and phase runtime are the selected
route; artifacts recorded before the retirement retain their original source
identity.

## FA4 arithmetic and schedule

Both phase families retain BF16 K16 products, descending KV tiles inside an
origin-zero logical region, normalized FP32 partial output/natural LSE, ascending
ordered region merge and final BF16 output. Gemma uses scale 1 after frontend
Q scaling. Q35 uses scale 1/16 and preserves separate BF16 attention and sigmoid
materialization before the BF16 gated output; its LSE is ungated.

Decode is a real split: one producer CTA per region writes the partials, and the
ordered merge reduces them. The reference CUDA implementation uses
`mma.sync.m16n8k16`, cp.async and ldmatrix with eight GQA heads in N8, without Q128
padding. On SM100/B200 when eligible, both Gemma 4 and Qwen3.5 also dispatch Q=1
decode to `decode_sm100.Sm100Decode` (`tcgen05` warp-specialized decode with
wave-balanced `select_decode_nc` across prime split counts; Qwen3.5 folds
single-region decode directly and merges multi-region splits with
`launch_phase_merge_fast`), preserving `0-ULP` bitwise equality with the warp-MMA
reference and virtual split.

The Q35 `D=256` family admits two `(query heads, KV heads)` pairs, frozen in
`kernels/qwen35/attention_config.py` (`QWEN35_ATTENTION_HEAD_GEOMETRIES`): `(16, 2)` for
Qwen3.5-35B-A3B and `(24, 4)` (GQA=6) for Qwen3.5/3.6/3.8-27B. The arithmetic of
one query head is independent of the pair, so the pair selects a schedule only: GQA=6
runs the 2-CTA virtual split unpacked (128-row query tiles hold whole groups of 8, not
of 6) or, for short paged queries whose unpacked tiles need more than two waves of the
device, as zero-padded packed 16Q/2KV launches. Short means a mean of at most 64 tokens per
request, or 128 from a KV capacity of 16K on. Q=1 decode runs either pair in one
`Sm100Decode` launch: a CTA owns one KV head, the pair sets the grid, and the Q TMA
zero-fills the two rows of the eight-row MMA tile that six query heads leave empty.
`tests/kernels/test_qwen35_fa4_head_geometry.py` pins P == D == F, the cross-pair row
equality and the per-pair cache keys at the operator boundary. No model route runs
`(24, 4)`: the Qwen3.5 vLLM route validates the 35B-A3B pair, and the HF route admits only
the `qwen3_5_moe` model types and reshapes to that pair without checking it.

Prefill and the HF/FSDP forward of both models use the **virtual split**: one CTA
owns a Q tile, forms each region's normalized partial and folds it into a
CTA-resident FP32 prefix with the ordered merge's recurrence. There is no partial
workspace and no merge launch. Every region partial, merge prefix, output and LSE
is bitwise equal to the split decode + merge (`route="decode"`, any query capacity),
the reference realization; the explicit split prefill producer is retired. Q35's
BF16 output gate is an elementwise epilogue with the merge's expressions. On SM100
rollout prefill and mixed prefill+decode batches, both Q35 and Gemma 4 vLLM backends
dispatch multi-request prefill rows in a single batched varlen+paged launch via
`run_varlen_paged_virtual` (`kernels/qwen35/fa4/runtime.py` and
`kernels/gemma4/attention/fa4/runtime.py`, with single-row Gemma 4 prefill using the
1-launch `dual_v` persistent virtual kernel) over native ragged `cu_seqlens_q` and
paged KV tables—eliminating per-shape plan caches, per-request host loops, and DtoH
synchronization while staying 0-ULP bitwise equal to split decode and training
forward. Gemma
runs one producer per PV256 slice (or fused `dual_v` on single-row prefill); decode computes QK512 once and writes both
slices. Schedule, resources and barriers are in the
[Q35 phase README](../../src/invariant_kernel/kernels/qwen35/fa4/README.md)
and the [Gemma phase README](../../src/invariant_kernel/kernels/gemma4/attention/fa4/README.md).

`kernels/common/fa4/` owns the shared SM100 virtual-split producer base
(`producer.py`: `FixedRegionForwardSm100Base` / `DescaleTensors`), block-info,
merge, phase-host, role-barrier, tile schedulers, source-contract verifier, and
pinned FA4 helper hashes. `kernels/gemma4/attention/fa4/` and
`kernels/qwen35/fa4/` each own their model's thin `FixedRegionForwardSm100`
producer specialization (geometry validation, SMEM staging, and cross-region QK
/ separate-KV flags), CUDA/SM100 decode, runtime, and license/provenance
records.

Plans compile and allocate before Graph capture; replay reuses output/scratch
and device metadata. Native page tables, query boundaries and cached RoPE are
consumed directly. Q35 retains the packed-stride norm and fused RoPE/gate
surroundings; Gemma retains native metadata and the absence of per-plan DtoH
synchronization. Scratch ownership and empty-row stores remain part of the ABI.

## Checkpoint and input boundaries

HF/FSDP Q/K/V Parameters stay split. Gemma rollout uses native
`QKVParallelLinear` and split-key shard loading. For five global layers,
checkpoint K loads into both K and V shards; K takes learned norm plus RoPE,
V takes weightless norm without RoPE. The 25 sliding layers retain independent V.
Q35 also retains its native packed rollout QKV and split HF state. Packed outputs
are qualified against split outputs bitwise; see
decision 0001.

Dense/right-padded rows are the default training contract. Per
decision 0010 and
decision 0014,
SM100 text sequence packing (`use_remove_padding`) is implemented at the
operator and `fully_shard` FSDP2 boundary via varlen `cu_seqlens` preserving
logical position-0 region origins across Qwen3.5 FA4 and Gemma 4 SM100 causal
text (Gemma 4 legacy Triton packing remains rejected; end-to-end RL
`use_remove_padding` awaits its Stage 4 Gate 1 artifact). Gemma 4 text global
and sliding-window layers execute pure causal attention (vLLM backends retain
`supports_mm_prefix() -> True` while stripping `mm_req_doc_ranges=None` in
`build()`, HF `forward` accepts and ignores `mm_token_type_ids=None`, and the
27-layer ViT vision tower in `kernels/gemma4/vision/` keeps bidirectional patch
self-attention). Gemma 4 candidate chunked prefill remains disabled; Q35 native
aligned prefix caching requires chunked prefill, as distinct model contracts.

Attention backward remains a separate provider. Current correctness, fidelity
and performance suites are indexed in
[tools](../../tools/README.md). CPU/import checks do not replace GPU gates.

For performance comparisons, include the same functional epilogue. Q35's
decode merge and virtual-route gate epilogue perform the BF16 sigmoid/output gate;
a native split-state merge alone does not. Compare the attention plus its gate or
the complete attention region, and keep kernel-duration sums separate from critical
spans.
