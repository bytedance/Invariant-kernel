---
trigger: always_on
---
<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Coding Standards & Hardware Dispatch

## 1. Unified SM Capability Dispatch — Zero Non-I/O Env Switches
- Never add env vars for kernel selection, tile schedules, fusion, backward modes, model gates, or static caps; allow only pure I/O, compiler-cache, manifest, and report vars in [`docs/implementation/knobs.md`](../../docs/implementation/knobs.md).
- Dispatch hardware schedules solely via `invariant_kernel.kernels.common.arch` (`torch.cuda.get_device_capability()` -> `(10, 0)` SM100 default, keyed by `(major, minor)`). Freeze arithmetic constants in Python/model config and auto-derive capacities from inputs, engine config, and HBM.

## 2. Shared Parameterized Cores, Zero Shims & Canonical Layout
- Reuse shared acyclic cores in [`ARCHITECTURE.md`](../../ARCHITECTURE.md) (never clone per-model code vertically); expose genuine `0-ULP` differences as typed parameters.
- Enforce acyclicity: `kernels/common/` never imports model kernels; `kernels/qwen38/` never imports `qwen35`; `integrations/transformers/` never imports `{veomni,verl,vllm}`; no cross-model private `_` imports; inline-PTX helpers live in `kernels/common/{cute_ptx_math,cute_ptx_mem,triton_ptx_math}.py`; benchmark caches use `_input_cache.py` (no `KBENCH_*_INPUT_CACHE_DIR`).
- Hard-switch callers and delete legacy shims, `_LegacySubmoduleFinder` hooks, superseded kernels, and dead probes immediately (record pre-deletion SHAs/findings in [`docs/optimizations/README.md`](../../docs/optimizations/README.md)); preserve `experiments/`.
- Place tests in `tests/{contracts,kernels,trainer,vllm,verl}/` ([`docs/testing.md`](../../docs/testing.md)) and domain scripts in `tools/{release,checkpoints,kernel_benchmark,proofline}/` ([`tools/README.md`](../../tools/README.md)).
- Avoid brittle hardcodes: query `arch.sm_count(device)`, assert structural invariants over exact counts, never hard-lock `model_len`, and honor `${KBENCH_ROOT}`/`--cache-root`/`$XDG_CACHE_HOME` overrides without weakening `0-ULP` contracts or geometry gates.
- **`tl.constexpr` reuse, call-site sweep & symmetric Fail-Fast:** Unify variants differing by 1–2 `tl.constexpr` flags on one stride/mask SSOT (document separate paths); sweep sibling call sites (models/EP/FP8/backward), preserve rebase args, and enforce uniform Fail-Fast checks over single-branch shims.

## 3. 64-Bit (`int64`) Row Addressing & 320K Wrapper Parity
- Cast row/token indices to `tl.int64` / `int64_t` before stride multiplication (`max_seq_len >= 131072`) and never mark dynamic `M` as `tl.constexpr`.
- Keep wrapper caps aligned (`>= 327680`, `numel() >= 2**31`) under `tests/contracts/test_wrapper_320k_capacity_contracts.py`.
- **GPU/Autograd safety:** Never alias read-only inputs into disabled writable pointer slots (use 1-element dummy buffers); add `>= 0`/`< N` `tl.device_assert` on indirect Triton indices; use `grad_output.reshape(...)` in `backward`; omit unused `ctx.saved_tensors` instead of no-op `del`.

## 4. Causal-Only Text Attention & Arbitrary-Length (`+1`) Eligibility
- Text-backbone attention is causal-only ([`docs/implementation/attention.md`](../../docs/implementation/attention.md)); never reintroduce bidirectional text masking (keep ViT self-attention, ignored `mm_token_type_ids=None`, and vLLM `supports_mm_prefix() -> True` with `mm_req_doc_ranges=None`).
- Never leave silent Triton/PyTorch fallbacks on non-128-aligned, short, prime-split, or `+1` lengths (`tests/contracts/test_plus1_eligibility_contracts.py`).

## 5. ABI Contracts, NVMe Caches, Profiling & `VLLM_COMPILE`
- **Zero-hardcode ABI & lifecycle:** Pin only OSS revisions (`pyproject.toml`, `uv.lock`, `provenance/sources.toml`); never hardcode past bug/attr names. Keep CPU Layer 1 (`tests/contracts/test_upstream_abi_contracts.py`) and 1-GPU Layer 2 (`tests/verl/test_e2e_tiny_model_lifecycle.py`) green.
- **NVMe caches & dynamic batching:** Precompile via `tools/precompile_kernels.py` and wire every new CuTe AOT helper there in the same commit. Eliminate per-request Python loops, shape-keyed `_plans` caches, host syncs, and unpinned autotuners; register new models in `DYNAMIC_BATCHING_MODEL_SPECS` and `REGISTERED_SPECS`.
- **Realism & standalone profiling:** Include heterogeneous/skewed distributions for sparse/routed kernels (`tests/contracts/test_kernel_realism_contracts.py`), iterate via standalone 1-GPU inference and 8/32-GPU SFT suites ([`docs/runbooks/standalone-sft-and-inference-benchmarks.md`](../../docs/runbooks/standalone-sft-and-inference-benchmarks.md)) **using real DAPO-Math-17k text (`--dataset-path ./data/dapo17k`, never synthetic random tokens for reported MFU)**, and follow settled compile/offload defaults in [`docs/optimizations/README.md`](../../docs/optimizations/README.md).
- **Mandatory `VLLM_COMPILE (mode=3)` + `FULL_AND_PIECEWISE`:** Default every vLLM invariant model to Inductor glue fusion (`mode=3`) around opaque `0-ULP` custom/splitting ops plus `FULL_AND_PIECEWISE` CUDA Graphs (`tests/contracts/test_vllm_compile_policy_contracts.py`); never ship eager or `FULL_DECODE_ONLY`.
- **Honest contracts, independent oracles & ROI:** Distinguish `0-ULP` from reordered reductions (no fixed-ULP claims under cancellation) and active vs fallback routes; test with independent pure-PyTorch oracles, concise pairs, and real fallbacks; close non-trivial kernels with E2E ROI or open stage gate ([`review-invariant-repo`](../skills/review-invariant-repo/SKILL.md)).

## 6. Pure-VeOmni 3-Arm RL & Topology-Invariant EP/TP
- Standardize multi-arm RL strictly on VeOmni (`native_veomni`, `invariant_veomni`, `native_veomni_tis`; never `native_hf*`). Inspect `veomni/models/transformers/` directly before assuming a model is unsupported.
- Keep `0-ULP` EP/TP topology-invariant over PyTorch native `SymmetricMemory` NVLink P2P with NCCL fallback — never hardcode `EP=4`/`TP=4` or require custom C++ allreduce / NVSHMEM builds ([`docs/implementation/moe.md`](../../docs/implementation/moe.md), [`docs/implementation/qwen38.md`](../../docs/implementation/qwen38.md)).

## 7. Experiment Closeout
- Archive, sanitize, verify, and push completed experiment summaries per [`AGENTS.md`](../../AGENTS.md) and [`experiments/README.md`](../../experiments/README.md).
