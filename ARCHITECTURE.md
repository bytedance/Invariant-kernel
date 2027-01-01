<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Architecture

Read this before writing code, then the specific contract under `docs/implementation/`. This file is
the current design, kept current under the documentation-currency contract in [`docs/README.md`](docs/README.md); it
routes to the owning documents rather than repeating their numbers, so a parameter appears in
exactly one place.

The system is a plugin and a patch layer. It does not fork vLLM, Hugging Face Transformers, VeRL or
VeOmni, and the official Q/K/V parameters and checkpoint keys are unchanged. Each reduction is
defined once as arithmetic — where its segments start, the order they are combined in, where the
result is rounded — and prefill, decode and the training forward then pick whatever physical
schedule suits their parallelism while computing that same arithmetic.

## Repository map

| Path | Owns | Key entry points / contracts |
| --- | --- | --- |
| Root navigation | Project overview, architecture router, and contribution/security policies | [`README.md`](README.md), [`ARCHITECTURE.md`](ARCHITECTURE.md), [`CONTRIBUTING.md`](CONTRIBUTING.md), [`SECURITY.md`](SECURITY.md) |
| `src/invariant_kernel/kernels/` | Device arithmetic cores (`common/`, `deepseek_v41/`, `gdn/` incl. `cute_bwd/`, `gemma4/`, `glm5/`, `inkling2/`, `qwen35/`, `qwen38/`); strictly acyclic | [Attention](docs/implementation/attention.md), [DeepSeek-V4.1-Flash](docs/implementation/deepseek_v41.md), [GDN](docs/implementation/gdn.md), [GLM-5.3](docs/implementation/glm5.md), [Inkling-2-Small](docs/implementation/inkling2.md), [MoE](docs/implementation/moe.md), [Qwen3.8](docs/implementation/qwen38.md) |
| `src/invariant_kernel/{ops,nn}/` | Framework-free public kernel API: functional & `torch.autograd.Function` primitives (`ops/` Tier-1 + Tier-2 `ops.{gemma4,qwen38,glm5}`) and checkpoint-compatible `torch.nn.Module` layers (`nn/`); imports strictly `torch` + `kernels/*` (never `integrations/*` or `models/*`) | [`examples/README.md`](examples/README.md) |
| `src/invariant_kernel/{vllm,transformers,veomni}.py` | Cross-model public drop-in facades & `invariant-vllm` CLI sitting above `integrations/`, lazily exported via PEP-562 `__getattr__` on root `invariant_kernel` (zero eager `torch`/CUDA import) | [`README.md`](README.md#quick-start), [`examples/README.md`](examples/README.md) |
| `src/invariant_kernel/integrations/` | Four-upstream provider layer: `transformers/` (pure acyclic HF patches), `veomni/` (FSDP2 × EP trainer adapter), `verl/` (VeRL rollout/trainer policy & Gate 1 checks), `vllm/` (vLLM plugin, paged backends, `VLLM_COMPILE` / CUDA Graph policy, shared `symm_p2p.py` & V2-only `gdn_v2_common.py`) | [Training](docs/implementation/training.md) |
| `src/invariant_kernel/models/` | Official checkpoint identity and verification contracts (`gemma4_26b_a4b/`) | [Training](docs/implementation/training.md), [Limitations](docs/limitations.md) |
| `configs/rl/` & `entry/rl/` | Composable VeRL `0.10.0` RL recipes, arms, datasets, model configs, and launch/validation CLI (`entry/rl/main.py`, `entry/rl/validate.py`, `entry/rl/datasets/`) | [`configs/rl/README.md`](configs/rl/README.md) |
| `examples/` | Self-verifying standalone SM100 kernel scripts (`examples/kernels/`) and drop-in framework integration examples (`examples/integrations/`, supporting zero-download `--tiny-random` and official checkpoints) | [`examples/README.md`](examples/README.md) |
| `patches/` | Ordered, revision-pinned compatibility patches (`vllm/`, `deep_gemm/`) tracked by `patches/manifest.toml` | [`patches/README.md`](patches/README.md) |
| `tools/` | Node bootstrap (`init_rl_node.sh`), NVMe kernel precompilation (`precompile_kernels.py`), RL asset preparation (`prepare_rl_assets.py`), standalone inference/SFT & 3-arm RL benchmarks, `kernel_benchmark/`, `proofline/`, `checkpoints/`, and `release/` | [`tools/README.md`](tools/README.md) |
| `tests/` | Tiered verification across five boundary subdirectories (`contracts/`, `kernels/`, `trainer/`, `vllm/`, `verl/`) plus shared `_abi/` and `_shared/` helpers | [`tests/README.md`](tests/README.md), [Testing](docs/testing.md) |
| `docs/` | `docs/implementation/` ([attention](docs/implementation/attention.md), [deepseek_v41](docs/implementation/deepseek_v41.md), [gdn](docs/implementation/gdn.md), [glm5](docs/implementation/glm5.md), [inkling2](docs/implementation/inkling2.md), [moe](docs/implementation/moe.md), [qwen38](docs/implementation/qwen38.md), [training](docs/implementation/training.md), [knobs](docs/implementation/knobs.md)), [`docs/optimizations/`](docs/optimizations/README.md), [`docs/benchmarks/`](docs/benchmarks/README.md), and `docs/runbooks/` | [`docs/README.md`](docs/README.md), [Environment](docs/environment.md), [Limitations](docs/limitations.md) |
| `experiments/` | Archived RL runs, standalone SFT/inference sweeps, and dataset surveys (lightweight reports + structured JSON; raw logs/checkpoints excluded) | [`experiments/README.md`](experiments/README.md) |
| `provenance/` | Pinned upstream source revisions (`provenance/sources.toml`, `uv.lock`), license provenance, and qualification manifests | [Environment](docs/environment.md) |

## Acyclic package dependency DAG

Arrows point from lower-layer foundations to higher-layer consumers. Reverse imports — `kernels/common/` importing model kernels (`deepseek_v41`, `gdn`, `gemma4`, `glm5`, `inkling2`, `qwen35`, `qwen38`), `kernels/qwen38/` importing `kernels/qwen35/`, `ops/` or `nn/` importing `integrations/*` or `models/*`, or `integrations/transformers/` importing `integrations/{veomni,verl,vllm}` — are prohibited and AST-enforced in `tests/contracts/test_docs_and_reuse_contract.py` and `tests/contracts/test_public_api_and_examples_contracts.py` (`integrations/{vllm,verl,veomni}` also call `kernels/*` directly).

```mermaid
flowchart TD
    subgraph L1["Layer 1: Kernels (src/invariant_kernel/kernels/)"]
        KCommon["kernels/common (arch, degradation, fa4, fp8/mxfp8, linear, moe/ep_tree, logprob, rms_norm, dist_p2p, cute_ptx_math, cute_ptx_mem, triton_ptx_math)"]
        KDsv41["kernels/deepseek_v41 (spec, sparse_mqa, compressor, indexer, mhc, shared_swiglu, engram, router_rope, ep_tree, vision)"]
        KGdn["kernels/gdn (Causal-WY C=64 prefill/decode, causal_conv1d, cute_bwd)"]
        KGemma["kernels/gemma4 (attention, swa, moe, vision, head, rope)"]
        KGlm5["kernels/glm5 (sparse_mla, indexer, router_rope, ep_tree)"]
        KInk2["kernels/inkling2 (spec, prologue, attention, sconv, attn_res, router, moe, vision)"]
        KQ35["kernels/qwen35 (fa4, linear_sm100, moe_fp8)"]
        KQ38["kernels/qwen38 (spec, qsa, gr, o_projection_cute, linear_sm100, linear_fp8, moe_fp8)"]
        KCommon --> KDsv41
        KCommon --> KGdn
        KCommon --> KGemma
        KCommon --> KGlm5
        KCommon --> KInk2
        KCommon --> KQ35
        KCommon --> KQ38
    end

    subgraph L1B["Public Kernel API (src/invariant_kernel/{ops,nn}/)"]
        POps["ops/ (Tier-1 linear, norm, rope, gdn, attention, moe, logprob + Tier-2 gemma4, qwen38, glm5)"]
        PNn["nn/ (InvariantRMSNorm, InvariantLinear, InvariantTPRowParallelLinear, InvariantFP8Linear, InvariantCausalConv1d, InvariantSwiGLUMoE, InvariantFP8SwiGLUMoE, InvariantChunkedLMHead)"]
        POps --> PNn
    end

    Models["models/ (checkpoint contracts)"]

    subgraph L23["Layers 2 & 3: Providers & Models (src/invariant_kernel/integrations/)"]
        ITrans["integrations/transformers (pure acyclic HF patches)"]
        IVllm["integrations/vllm (plugin, paged backends, VLLM_COMPILE, symm_p2p)"]
        IVerl["integrations/verl (Gate 1 checks, logprob policy, rollout compat)"]
        IVeomni["integrations/veomni (FSDP2 x EP trainer adapters, main_ppo)"]
        ITrans --> IVllm
        ITrans --> IVerl
        ITrans --> IVeomni
        IVllm --> IVerl
        IVerl --> IVeomni
    end

    subgraph L3B["Public Drop-In Facades (src/invariant_kernel/{vllm,transformers,veomni}.py)"]
        PubApi["vllm.py (invariant-vllm) · transformers.py · veomni.py"]
    end

    subgraph L4["Layer 4: System, Examples & Orchestration"]
        Configs["configs/rl (base.yaml, arms, models, datasets, recipes)"]
        Entry["entry/rl (main.py, validate.py, datasets/)"]
        Examples["examples/ (kernels/ & integrations/)"]
        Configs --> Entry
    end

    Tests["tests/ (contracts, kernels, trainer, vllm, verl)"]

    KCommon --> POps
    KGdn --> POps
    KGemma --> POps
    KGlm5 --> POps
    KQ35 --> POps
    KQ38 --> POps

    KCommon --> ITrans
    KCommon --> IVllm
    KDsv41 --> ITrans
    KGdn --> ITrans
    KGemma --> ITrans
    KGlm5 --> ITrans
    KInk2 --> ITrans
    KQ35 --> ITrans
    KQ38 --> ITrans
    Models --> ITrans
    Models --> IVerl

    ITrans --> PubApi
    IVllm --> PubApi
    IVeomni --> PubApi

    PNn --> Examples
    PubApi --> Examples
    Entry --> Examples

    IVllm --> Entry
    IVerl --> Entry
    IVeomni --> Entry

    Tests -.->|"AST & kernel gates"| KCommon
    Tests -.->|"public API & example gates"| POps
    Tests -.->|"provider & model gates"| ITrans
    Tests -.->|"vLLM plugin gates"| IVllm
    Tests -.->|"RL config & E2E gates"| Entry
```

## Decoupled 0-ULP arithmetic and P-D-F dataflow

Each operator family freezes its reduction DAG once as per-process Python/model-configuration constants, then dispatches distinct SM100 physical schedules for rollout prefill (`P`), rollout decode (`D`), and training forward (`F`) that all converge to `diff_max == 0`. Training backward sits outside the bitwise contract and computes mathematically valid gradients via dedicated SM100/native VJP kernels.

```mermaid
flowchart LR
    subgraph Spec["Frozen 0-ULP Arithmetic Contract (Per-Process Constants)"]
        Weights["Official Checkpoint Weights (BF16, unchanged keys)"]
        Arith["Fixed Reduction DAG (Attn R=512 regions, GDN C=64 Causal-WY, FP32 K-chain, ordered MoE, fixed TP/EP tree)"]
        Weights --> Arith
    end

    subgraph Schedules["Decoupled Physical Schedules (SM100 / B200)"]
        P["P: vLLM Rollout Prefill (virtual-split FA4, Causal-WY tcgen05, DeepGEMM, VLLM_COMPILE + CUDA Graphs)"]
        D["D: vLLM Rollout Decode (explicit split-KV ordered merge, Causal-WY inline j==63 commit, SymmP2P NVLink tree, CUDA Graphs)"]
        F["F: HF / VeOmni / FSDP2 Training Forward (same fixed arithmetic, single-GPU tree replay, rollout softmax denom)"]
    end

    subgraph Gate1["Gate 1 Bitwise Contract (Forward Only)"]
        Eq["Bitwise-Identical Log-Probs (P == D == F, diff_max == 0)"]
        RL["On-Policy RL Step (importance ratio == 1.0, reuse rollout old-log-probs)"]
        Eq --> RL
    end

    Bwd["Training Backward (mathematically valid gradients, outside 0-ULP contract)"]

    Arith -->|"prefill provider"| P
    Arith -->|"decode provider"| D
    Arith -->|"training forward provider"| F

    P --> Eq
    D --> Eq
    F --> Eq
    F -.->|"autograd VJP"| Bwd
```

## The four layers

Layers are ownership and claim boundaries. Evidence earned at one layer does not admit the layer
above it; actual Inductor and graph execution regions guide diagnosis, not these names.

| Layer | Owns | Lives in | Can establish |
| --- | --- | --- | --- |
| Kernel | Device arithmetic: segment boundaries, accumulation order, rounding | `src/invariant_kernel/kernels/` (`common/`, `deepseek_v41/`, `gdn/` incl. `cute_bwd/`, `gemma4/{attention,moe,vision,swa,head,rope}/`, `glm5/`, `inkling2/`, `qwen35/`, `qwen38/`; strictly acyclic) | Kernel exactness and fidelity, kernel-boundary performance |
| Provider | The installed route that makes one consumer (rollout prefill, rollout decode, training forward) execute that arithmetic | Four-upstream layout: `integrations/vllm/` (incl. shared `symm_p2p.py`, V2-only `gdn_v2_common.py`, and `{backends,deepseek_v41,gemma4,glm5,inkling2,qwen3_5,qwen3_8}/`), `integrations/transformers/` (pure acyclic HF operator patches), `integrations/veomni/`, `integrations/verl/` | Complete-operator behavior for that consumer |
| Model | Composition of providers into an official checkpoint's semantics | `integrations/vllm/{deepseek_v41,gemma4,glm5,inkling2,qwen3_5,qwen3_8}/`, `integrations/transformers/<model>/`, `integrations/veomni/` | Model prefill/decode/forward fidelity |
| System | Experiment identity, VeRL/VeOmni/Ray topology, lifecycle, publication, resume | `integrations/verl/`, `configs/rl/`, and `entry/rl/` (incl. `entry/rl/datasets/`) | RL-level results |

A **provider** is the route, not the mathematics. One fixed arithmetic needs a separate provider per
consumer: Gemma global attention runs through a vLLM backend for prefill and decode, and through an
HF adapter for the training forward. Changing which route a consumer executes, or that route's fixed
arithmetic, regions or registration, is a provider change — the class of change that invalidates
both this file and existing evidence.

## Operator families

Every family fixes its arithmetic once and then varies only the schedule. The fixed arithmetic and
the per-consumer routes are specified in the contract column; this table exists to show which
document owns which family.

| Family | Fixed arithmetic, in one line | Contract |
| --- | --- | --- |
| GEMM | One FP32 accumulation chain along K; long-K projections in fixed segments (`common/linear/sm100_core` + `qwen38/o_projection_cute`) | [knobs](docs/implementation/knobs.md), [Qwen3.8](docs/implementation/qwen38.md) |
| Attention | KV in fixed regions from position 0, merged in order; prefill folds every region inside one CTA (`gemma4/swa/fa4` for Gemma SWA, virtual split for global), decode splits explicitly (`decode_sm100`) and merges in the same order; SM100 backward via `gemma4/attention/bwd_sm100` / `gemma4/swa/backward_cute` | [attention](docs/implementation/attention.md) |
| GDN | Causal-WY (`C=64`) on SM100: 3-stage `tcgen05` WY prefill (`gdn/causal_wy_prefill`) and bit-identical Zero-TMEM `mma.sync.m16n8k16.bf16` paged decode (`gdn/causal_wy_decode`) with inline `j==63` commit (eliminating outside-graph resync, compacting SM100 `MambaSpec` 3→2 `(conv, entry)` payloads `-49.5%`, and enabling default `enable_chunked_prefill=True` on both Q35 & Q38); Model Runner V2-only shared lifecycle & cross-layer `step_shared` prefill metadata in `integrations/vllm/gdn_v2_common.py`; SM100 CuTe DSL `0-ULP` `causal_conv1d` forward & fused sliding-window backward (`gdn/causal_conv1d_sm100`); native CuTe `gdn/cute_bwd/` backward default on SM100 | [GDN](docs/implementation/gdn.md) |
| MoE | Shared routed forward (`common/moe/sm100_swiglu`) with an ordered combine and shared SM100 backward (`common/moe/sm100_swiglu_backward`); routing matches because every operator beneath it matches | [MoE](docs/implementation/moe.md) |
| FP8 W8A8 (opt-in) | Row- and block-independent E4M3 quantization (`1x128` act / `128x128` weight, packed `INT32` UE8M0 scales) over DeepGEMM + small-M CuTe (`common/fp8/{quant,linear,moe,small_m_cute,tp_tree_cute}`), Qwen3.5 complete MoE (`qwen35/moe_fp8`), and Qwen3.8 / Qwen4-35B routed MoE + single-launch fused-tree `o_proj` (`common/fp8/tp_tree_cute`) + `EP > 1` All-to-All (`qwen38/{linear_fp8,moe_fp8}` + `ep_all2all`/`ep_hier_all2all`), keeping BF16 KV cache and BF16 STE backward | [MoE](docs/implementation/moe.md), [Qwen3.8](docs/implementation/qwen38.md), [training](docs/implementation/training.md), [knobs](docs/implementation/knobs.md) |
| Norm, softmax, LM head | Fixed per-row regions and order (`common/rms_norm`); training reuses the rollout softmax denominator (`common/logprob/sm100_selected`) | [training](docs/implementation/training.md), [attention](docs/implementation/attention.md) |
| Cross-rank reduction | A fixed combination tree over PyTorch `SymmetricMemory` NVLink P2P (`common/dist_p2p`, `common/linear/tp_tree`, shared `integrations/vllm/symm_p2p.py`), reproduced on one GPU by a single kernel (`qwen38/o_projection_cute` `Qwen38OProjectionKernel`, `qwen38/moe_complete`) for the training side | [Qwen3.8](docs/implementation/qwen38.md) |

## Per-model routes

Models share kernels and diverge at the provider layer. Treat a rule as model-specific unless its
document says otherwise; the flattened cross-model version of a contract is how this file used to go
wrong.

| Model | Where its routes are specified |
| --- | --- |
| Gemma 4 | [attention](docs/implementation/attention.md) (causal text `gemma4/attention/fa4/` + `decode_sm100` + `gemma4/attention/bwd_sm100`, `src/invariant_kernel/attention_config.py`, SWA `gemma4/swa/fa4` + `gemma4/swa/backward_cute`, packed rollout QKV, and ViT `gemma4/vision/`), [MoE](docs/implementation/moe.md) (`gemma4/moe/`), [training](docs/implementation/training.md) including SM100 training operators and text sequence packing |
| Qwen3.5 | [attention](docs/implementation/attention.md) (`qwen35/fa4/` `decode_sm100` + `runtime`), [GDN](docs/implementation/gdn.md) (`gdn/causal_conv1d_sm100` + `gdn/causal_wy_prefill` + `gdn/causal_wy_decode` + `gdn/sm100_backward` / `gdn/cute_bwd/`), [MoE](docs/implementation/moe.md) (`common/moe/sm100_swiglu` + topology-invariant EP `common/moe/ep_all2all` & cross-node 2-level hierarchical `common/moe/ep_hier_all2all`, plus opt-in FP8 W8A8 `common/fp8/{quant,linear,moe}` + `qwen35/moe_fp8`), [training](docs/implementation/training.md) (shared `common/rms_norm`, `qwen35/linear_sm100`, `common/logprob/sm100_selected`, sequence packing, plus `integrations/veomni/` FSDP2 × EP adapter and opt-in `integrations/veomni/verl_qwen3_5_fp8.py` FP8 W8A8 route) |
| Qwen3.8 | [Qwen3.8](docs/implementation/qwen38.md) for QSA (`qwen38/qsa/` + packed `ROW_BLOCK=16` + `QsaClassifyBlocksSm100` / `QsaForwardSm100D256` / `QsaSparseWarpMmaSm100D256` / SM100 v2 split-pass deterministic `dQ` + KV-outer `dKV` with `_Q_SLAB_MAX=8192` in `qwen38/qsa/backward/_qsa_d256.py` and legacy `QsaBackwardSm100D256` fallback `> 524,288`), GR (`qwen38/gr/fused_ops` cross-sublayer `inject_combine_norm_fwd` + CuTe PDL `GrRmsBwd4CtaSm100` / `GrInjectCombineBwdSm100`, `qwen38/gr/fused_up_gate` TMA 8W `GrUpGateSm100Tma8W`, `qwen38/gr/glue`, `qwen38/gr/gate_pdl`, and `VirtualGemmSm100`), PLE (with packed subsequence resets), vision, TP4 (`qwen38/o_projection_cute` `Qwen38OProjectionKernel`) and the cross-rank tree; GDN (`gdn/causal_conv1d_sm100` + `gdn/causal_wy_prefill` + `gdn/causal_wy_decode` + `gdn/sm100_backward` / `gdn/cute_bwd/`), RMSNorm (`common/rms_norm`), linear (`qwen38/linear_sm100`, opt-in FP8 `qwen38/linear_fp8`), selected logprob (`common/logprob/sm100_selected`), MoE (`common/moe/sm100_swiglu` + `ep_all2all` `126 MiB` L2-resident SymmP2P + cross-node 2-level hierarchical `common/moe/ep_hier_all2all` + opt-in FP8 `qwen38/moe_fp8` + `integrations/vllm/{fp8_weights.py,qwen3_8/fp8.py}` + `integrations/veomni/verl_qwen3_8_fp8.py`) and [training](docs/implementation/training.md) sequence packing share the SM100 cores |
| Qwen4-35B-A3B | [Qwen3.8](docs/implementation/qwen38.md#qwen4-35b-a3b-in-place-parameterization--zero-upgrade-bridge): zero-upgrade `qwen4_moe -> qwen4_exp` runtime bridge (`integrations/transformers/qwen3_8/qwen4_moe_bridge.py`, `integrations/vllm/qwen3_8/qwen4_moe_bridge.py`, and zero-arithmetic `VLLM_BATCH_INVARIANT=0` alias in `integrations/veomni/verl_default.py` + `integrations/vllm/qwen3_8/tp.py`) and in-place `Qwen4ModelSpec` parameterization (`kernels/qwen38/spec.py` `QWEN4_35B_A3B_SPEC`) across 30 GDN (`16K/32V D=128`, shared `kernels/gdn/` Causal-WY `C=64`) + 10 QSA (`16Q/2KV D=256`, `indexer_budget=2048`, `qwen38/qsa/` with `r_q=14` split schedule), GR (`hc=4, H=2048, hyper=8192, lowrank=256, S8`, `qwen38/gr/`), PLE (`ple_layer_ids=[2]`, `20.48B` frozen CPU-offloaded table), MoE (`E=256, K=8, I=512 + 1 shared`, `ep_tree_leaves=0` at `TP=1`, BF16 `common/moe/sm100_swiglu` + `ep_all2all` and opt-in FP8 W8A8 `qwen38/{linear_fp8,moe_fp8}`), 27L ViT (`out_hidden_size=2048`, reusing `integrations/transformers/qwen3_5/invariant_vision.py` at `TP=1`), `vocab_size=248320` (`common/logprob/sm100_selected`), and VeOmni FSDP2 adapters (`integrations/veomni/verl_qwen4_35b.py`, `integrations/veomni/verl_qwen4_35b_fp8.py`) |
| GLM-5.3 | [GLM-5.3](docs/implementation/glm5.md) for DeepSeek Sparse Attention (`glm5/sparse_mla` SM100 CuTe v5 MLA+DSA `D_qk=576/D_v=512` prefill/decode + Pure-FP8 CuTe backward & Pass-2 FP8 recompute + `absorb_q`/`project_v`), Lightning Indexer (`glm5/indexer` FP32 `IndexShare` + `topk=2048`), sigmoid/noaux-TC router & interleaved RoPE (`glm5/router_rope`), canonical `TP=8 + EP=8` BF16 binary-tree replay (`glm5/ep_tree`), shared FP8 W8A8 (`common/fp8/{quant,linear,moe,small_m_cute,backward,moe_backward}`) with small-M PDL decode and Pure-FP8 SM100 dense/MoE backward, vLLM V2 `SymmP2P` TP+EP (`integrations/vllm/glm5/`), and VeOmni FSDP2 × EP (`integrations/transformers/glm5/`, `integrations/veomni/{glm5,fp8_all_gather,fsdp2_cpu_offload_opt}.py`) |
| Inkling-2-Small | [Inkling-2-Small](docs/implementation/inkling2.md) on the unified Python 3.12 stack (`transformers==5.27.1`, `vllm==0.35.0`, `verl==0.10.0`): frozen `Inkling2ModelSpec` (`inkling2/spec`), Q/K/V/R L2-clip + `tau(n_floor=8192)` + unsheared `rel_logits` prologue (`inkling2/prologue`), `0-ULP` fixed-region `R_GLOBAL=512`/`R_SWA=256` `GQA=6, D=128` Wave-2 `tcgen05` OTF virtual-split + Split-KV decode + atomic-free OTF backward (`inkling2/attention`, `inkling2/attention_cute_sm100`, `inkling2/attention_bwd_cute_sm100`), static/dynamic `k=4` ShortConv (`inkling2/sconv`), fixed 5-slice Block AttnRes (`inkling2/attn_res`), FP32 router + MXFP8/FP8/BF16 SiTU MoE (`inkling2/{router,moe}` over shared `common/{moe/ep_tree,moe/sm100_swiglu,fp8/mxfp8,fp8/moe,fp8/moe_backward}` + `common/rms_norm` widths `128, 4608` + `common/logprob/sm100_selected` `V=200058, softcap=30.0`), frozen Perception Encoder ViT (`inkling2/vision`), vLLM `TP=8+EP=8` `SymmP2P` plugin (`integrations/vllm/inkling2/`), and VeOmni FSDP2 × EP (`integrations/transformers/inkling2/`, `integrations/veomni/{inkling2_modeling,inkling2,verl_inkling2,verl_inkling2_fp8}.py`) |
| DeepSeek-V4.1-Flash | [DeepSeek-V4.1-Flash](docs/implementation/deepseek_v41.md) on the unified Python 3.12 stack (`transformers==5.27.1`, `vllm==0.35.0`, `verl==0.10.0`, `veomni==0.1.15`): frozen `DeepseekV41ModelSpec` (`deepseek_v41/spec`), CSA2 Sparse MQA (`64Q/1KV, D=512, W=128, topk=512`, grouped `wo_a` + canonical 8-leaf tree `wo_b`, Pure-FP8 bwd; `deepseek_v41/{sparse_mqa,ep_tree}`), Softmax-Gated KV Compressor (`deepseek_v41/compressor`), Two-Level Lightning Indexer (`32H×128D, topk=512`, `enable_kv_round=False` default; `deepseek_v41/indexer`), single-pass 4-stream `mHC` (`deepseek_v41/mhc`), frozen `1×32` FP8 Engram (`deepseek_v41/engram`), Dual Interleaved YaRN RoPE-64 + inverse RoPE & VL `sqrt(softplus)` Top-6 router (`deepseek_v41/router_rope`), Pure-FP8 `swiglu_limit=10.0, K=6` MoE (`common/fp8/{moe,moe_backward,small_m_cute,shared_expert}` + `common/moe/ep_all2all` + `common/rms_norm` widths `128, 512, 1280, 5120` at `eps=1e-20` + `common/logprob/sm100_selected` `V=129280`), frozen 32L 2D-RoPE ViT + trainable Aligner (`deepseek_v41/vision`), vLLM `TP=8+EP=8` 4-cache `SymmP2P` plugin (`integrations/vllm/deepseek_v41/`), VeOmni `FSDP2 × EP × emb_parallel` (`integrations/transformers/deepseek_v41/`, `integrations/veomni/{deepseek_v41_modeling,deepseek_v41,verl_deepseek_v41,verl_deepseek_v41_fp8,activation_offload}.py`), and VeRL compat (`integrations/verl/deepseek_v41/`) |

Per-model support, tested configurations and settings rejected at startup:
[limitations](docs/limitations.md). Artifact-verified kernel, inference, SFT and RL
numbers: [benchmarks](docs/benchmarks/README.md). Retained and rejected kernel/system
optimizations: [optimizations](docs/optimizations/README.md).

## What is frozen per process

Arithmetic split-region parameters (such as `R = 512` global attention regions in `src/invariant_kernel/attention_config.py` and `src/invariant_kernel/kernels/qwen35/attention_config.py`, and `C = 64` GDN
Causal-WY chunks) are frozen Python/model-configuration constants shared identically across rollout
prefill, rollout decode and the training forward. They are not request-level, batch-level, or
environment-variable choices, and hardware schedules dispatch exclusively through
`kernels.common.arch.sm_capability()`.
The frozen constants and the remaining pure-I/O environment variables (cache paths, manifests, and
report directories) are inventoried in [knobs](docs/implementation/knobs.md).

## Outside the bitwise contract

The guarantee is forward-only. Backward produces mathematically correct gradients, not
bitwise-reproducible ones. Sliding-window attention and attention backward are separate providers
with their own evidence. Details and the current performance limits: [limitations](docs/limitations.md),
[training](docs/implementation/training.md).

## Changing this file

Covered by the SSOT ownership contract in [`docs/README.md`](docs/README.md): a provider change updates the
affected row here and the owning contract under `docs/implementation/` in the same commit. Add a row
rather than generalizing an existing one — a table that merges two models' routes into one line is
how a wrong contract gets published.
