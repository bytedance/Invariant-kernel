<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Optimizations

Retained product-code operator, scheduling, and memory optimization schemes — as well as
optimization attempts that proved slower, neutral, or incompatible.

**Scope & value:** this directory records the optimization schemes themselves: why the retained
scheme is used, its quantified impact, scope, and fallback boundaries, and which alternative
candidates were tried and rejected (so dead branches can be deleted while preserving conclusions).

> Backfill boundary: entries cover retained optimizations and negative results from 2026-10-01
> onwards; earlier September baselines (such as the Sep 20–21 `gdn_cute_pc` extraction) remain
> documented in their owning implementation contracts.
>
> Entries name the pre-release work they came from instead of commit hashes; the internal history
> before `v0.1.0a0` is not public (see the [Benchmarks Overview](../benchmarks/README.md)).

## Domain Index

| Domain File | Scope | Primary Models |
|---|---|---|
| [`attention.md`](attention.md) | Global FA4 (`D=256`/`D=512`), Gemma 4 SWA (`D=256`), Qwen3.8 / Qwen4-35B QSA (`D=256`), GLM-5.3 Sparse MLA + Lightning Indexer | Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3 |
| [`gdn.md`](gdn.md) | GDN prefill, decode, `gdn_gated_norm`, `layer_batched_resync`, SM100 CuTe bwd, `causal_conv1d` | Qwen3.5, Qwen3.8, Qwen4-35B-A3B |
| [`moe_and_ep.md`](moe_and_ep.md) | SwiGLU MoE fwd/bwd, Small-M swapped-AB CuTe, MoE routing, Gemma 4 router/MoE, intra-node `SymmP2P` & cross-node hierarchical EP | Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3 |
| [`linear_and_gr.md`](linear_and_gr.md) | Shared SM100 linear core, `N=1` GEMV, `M=128/256` decode GEMM, `O-proj`, Hyper-Connections GR, P2P AllReduce | Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B |
| [`norms_rope_head.md`](norms_rope_head.md) | SM100 RMSNorm fwd/bwd, fused-add-RMSNorm, RoPE, `qk_gate`/`gr_gate_pdl`, Q35 scalar gate, GLM-5.3 router/RoPE, chunked/fused LM heads, training glue | Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3 |
| [`runtime_and_system.md`](runtime_and_system.md) | CuTe AOT cache, `VLLM_COMPILE (mode=3)`, vLLM V2 rollout glue, 180B PLE/offload/`SwapAdamW`/FSDP2, Score Centering, `512K`, seq-packing, harness & cleanup waves | All models |

## Model-to-Domain Lookup

- **Gemma 4 (`26B-A4B`)**: Global FA4 `D=512` & SWA `D=256` ([`attention.md`](attention.md)); router projection/backward, Tag7 top-k routing & `bm=16` MoE ([`moe_and_ep.md`](moe_and_ep.md)); SM100 linear & `M=128/256` decode GEMM ([`linear_and_gr.md`](linear_and_gr.md)); wide `H=2816` CuTe RMSNorm bwd, frozen vision RMS, direct/long-row RoPE, gated-GELU & B001 head ([`norms_rope_head.md`](norms_rope_head.md)); CuTe AOT dummy-tensor cache, zero-Triton decode metadata, `512K` & seq-packing ([`runtime_and_system.md`](runtime_and_system.md)).
- **Qwen3.5 (`35B-A3B`)**: Global FA4 `D=256` virtual split, `SingleTileLPTScheduler` & dual-correction ([`attention.md`](attention.md)); GDN prefill/decode/resync/CuTe bwd & `causal_conv1d` ([`gdn.md`](gdn.md)); Small-M CuTe SwiGLU MoE, `quack_cutoff`, `_PREGATHER_Q35_MAX_OUT_BYTES` & FP8 W8A8 zero-recompute MoE backward ([`moe_and_ep.md`](moe_and_ep.md)); `N=1` CuTe GEMV & SM100 linear schedules ([`linear_and_gr.md`](linear_and_gr.md)); fused-add-RMSNorm, scalar gate+mul, training glue fusions & tempered/untempered BF16 LM head ([`norms_rope_head.md`](norms_rope_head.md)); mixed-step `native_gdn` glue, E2E prefill-vs-decode crossover, single-copy vLLM FP8 weight buffers & Score Centering ([`runtime_and_system.md`](runtime_and_system.md)).
- **Qwen3.8 (`180B` / Flash-Next)**: QSA `D=256` fwd, hybrid warp-MMA, 6-tier `BLNHC` decode & v2 split-pass bwd ([`attention.md`](attention.md)); shared GDN `HV=48` stack, `resync_fused` & `causal_conv1d` ([`gdn.md`](gdn.md)); 512E MoE, EP4 compact combine, `126 MiB` L2-resident `SymmP2P v4`, 2-level hierarchical cross-node EP, FP8 `top_k=10` PDL combine, persistent small-M swapped-AB FP8 MoE, pre-dispatch FP8 / remote-leaf-reduced EP A2A & colocated EP P2P 3D weight refit ([`moe_and_ep.md`](moe_and_ep.md)); 86 vLLM 0.32 linears, `Qwen38OProjectionKernel`, `Qwen38Fp8OProjectionKernel`, lean small-M FP8 GEMM, 8-warp `.cs` UE8M0 quantizers, Hyper-Connections GR fusions & 3-protocol PDL P2P AllReduce ([`linear_and_gr.md`](linear_and_gr.md)); fused GEMM+RowMax LM head, `qk_gate`/`gr_gate_pdl` & `H=2560` CuTe RMSNorm bwd ([`norms_rope_head.md`](norms_rope_head.md)); `VLLM_COMPILE (mode=3)`, single-copy vLLM FP8 buffers, 180B PLE `mmap` + `SwapAdamW` + `reshard_after_forward=experts_only`, plus RL `sleep(level=2)` UVA preservation, `RequestOutputKind.FINAL_ONLY`, `max_num_seqs=128` & precompile closure ([`runtime_and_system.md`](runtime_and_system.md), [`moe_and_ep.md`](moe_and_ep.md)).
- **GLM-5.3 (`744B` / `GlmMoeDsaForCausalLM`)**: SM100 CuTe Sparse MLA v5 (`D_qk=576/D_v=512`), fused `absorb_q`/`project_v` & Lightning Indexer `IndexShare` ([`attention.md`](attention.md)); Small-M PDL FP8 W8A8 MoE decode, VeOmni FP8 EP `SymmP2P` & canonical `TP=8 + EP=8` binary-tree replay ([`moe_and_ep.md`](moe_and_ep.md)); sigmoid/noaux-TC router, `weights_proj` & interleaved RoPE ([`norms_rope_head.md`](norms_rope_head.md)); vLLM `SymmP2P` TP=8 collectives, `sleep(2)`-safe lifecycle, V2 sampler+prompt-logprob wrapping & 32-GPU 744B `enable_fsdp_offload` RL ([`runtime_and_system.md`](runtime_and_system.md)).
- **Qwen4-35B-A3B (`qwen4_moe` / `Qwen4MoeForConditionalGeneration`)**: In-place parameterized QSA (`16Q/2KV D=256`, `r_q=14` split schedule), shared Causal-WY GDN (`16K/32V`), GR (`hc=4, hyper=8192, lowrank=256, S8`), `EP=1` vs `EP=4/8` SFT tradeoff on `E=256, I=512` ([`moe_and_ep.md`](moe_and_ep.md)), and zero-upgrade `TP=1` BF16 / FP8 W8A8 (`+25..34%` vs native BF16) vLLM rollout & `load_format: auto` RL lifecycle ([`runtime_and_system.md`](runtime_and_system.md)).

## Major Settled Negative Results (Do Not Re-Try Without Changed Assumptions)

- **GDN CPR forward prefill chasing vs non-invariant chunked baselines (`fla_gdn` / `flash_qla_gdn`)** — stopped at the legacy `0-ULP` FP32-SIMT CPR floor (`~82.6%` B200 FP32 peak, retained for non-SM100 / `state_mode="pool"` fallback), and subsequently superseded on SM100 by TensorCore Causal-WY (`C=64`); see [`gdn.md`](gdn.md#rejected--negative-results).
- **Gemma 4 SWA rollout prefill chasing beyond `R128/KV32` `0-ULP` physics bound** — remaining `~6%` gap vs FlashInfer `trtllm-gen` is the canonical `3x KV32 alpha` + `1x R128 fold` TMEM col-op floor; see [`attention.md`](attention.md#rejected--negative-results).
- **Gemma 4 attention backward via native FlexAttention or pinned FA4** — FlexAttention is slower and pinned FA4 lacks the required mask; see [`attention.md`](attention.md#rejected--negative-results).
- **Stock DeepEP direct adoption for cross-node EP** — non-deterministic async FP32 atomic combine breaks `0-ULP` parity and adds an external NVSHMEM dependency; see [`moe_and_ep.md`](moe_and_ep.md#rejected--negative-results).
- **Oversized `>= 256 MiB` static EP pool & uncapped Q35 `M=8K/16K` MoE pre-gather** — `256 MiB` thrashes B200's `126 MiB` L2 (`-12%`), and Q35 pre-gather outputs `> 136 MiB` regress `+2.4%–5.5%`; see [`moe_and_ep.md`](moe_and_ep.md#rejected--negative-results).
- **cuBLASLt `:16:8` for Qwen3.8 vLLM linears & legacy `tbik_nvshmem`** — cuBLASLt `:16:8` breaks `UMMA_K=16` `0-ULP` parity, and `tbik_nvshmem` is superseded by native `SymmetricMemory` P2P (`<= 40 MiB` ring); see [`linear_and_gr.md`](linear_and_gr.md#rejected--negative-results).
- **`torch.compile` on `invariant_veomni` FSDP2 training** — default Inductor breaks `0-ULP` (`99.99%` drift) and is slower, while `emulate_precision_casts=True` stays slower than eager under FSDP2 (`-182 ms/48L`); see [`runtime_and_system.md`](runtime_and_system.md#rejected--negative-results).
- **FSDP2 `reshard_after_forward=none` (180B MoE) & unconditional `enable_async_activation_offload: true` (`<= 32K`)** — `none` triggers `+525 ms` allocator GC stalls at `175.54 GiB`, while async offload adds `37%` forward PCIe D2H stalls with zero HBM benefit below `64K`; see [`runtime_and_system.md`](runtime_and_system.md#rejected--negative-results).

## Entry Format

Append verified entries directly to the matching domain file under `## Retained` or
`## Rejected / Negative Results`. Keep machine-specific detail out.

### Retained Entry Template

```markdown
### <Short descriptive title> (`<commit>` optional)
- **Technique & Mechanism** — what changed + physical/arithmetic mechanism preserving 0-ULP/fidelity.
- **Impact & Tradeoffs** — 2–3 sentences summarizing the headline relative delta/speedup/memory impact at the recorded commit, scope, and fallback boundaries (link to `../benchmarks/...` or `../../experiments/...` for full tables).
- **Rejected** — concise rejected variants + quantified reason (or `None`).
- **Evidence** — commit(s), `src/...`, `tests/...`, and relative links to `../benchmarks/...` or `../implementation/...`.
```

### Rejected / Negative Result Template

```markdown
### <Candidate title>
- **Candidate** — what was evaluated and where.
- **Why Rejected** — quantified latency/memory/correctness/dependency reason.
- **Reopen Condition** — what hardware, upstream, or contract assumption would have to change.
- **Evidence** — commit(s), benchmark/decision link, or owning contract doc.
```
