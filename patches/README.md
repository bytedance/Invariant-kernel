# Patch inventory

Apply only the series selected by the corresponding build manifest, in its
recorded order. Version labels are insufficient: retain source, patch, wheel,
installed-file and ABI receipts. Cleanup does not migrate the frozen environment.
Model composition and arithmetic stay in `src/invariant_kernel/`.

| Directory | Consumer and retained purpose |
| --- | --- |
| [`vllm/`](vllm/README.md) | Public release builder: Gemma 4 plugin compatibility seams on vLLM 0.35.0 |
| [`deep_gemm/`](deep_gemm/README.md) | Frozen dependency build: C++20 host-extension standard and source-local build helper |

The common series and exact upstream revisions are in
[`manifest.toml`](manifest.toml). The legacy `qwen35_flashinfer/` patch series
was retired when Qwen3.5 moved to FA4 and the stack upgraded to unpatched
`flashinfer-python[cu13]` (`0.7.6.post1` on vLLM `0.35.0`); the legacy Qwen3.8 C++ custom-allreduce
vLLM source patch was retired once Qwen3.8 `TP={2,4,8}` moved to the shared
Python/CuTe `SymmetricMemory` NVLink P2P backend on untouched vLLM `0.35.0`.
All six supported model families (Gemma 4, Qwen3.5, Qwen3.8, Qwen4-35B-A3B, and GLM-5.3 per
Decision 0020, plus Inkling-2-Small per
Decision 0021) share this pinned patch
inventory.

## VeRL/FSDP runtime integration

There is no separate VeRL source fork or `patches/verl/` patch series. Runtime
patches targeting VeRL `v0.10.0` (`769b3e600203af5257caad7b7cdb4588b75e4e2e`)
live as importable Python under `src/invariant_kernel/integrations/verl/`
because the pinned VeRL release does not expose every model-construction, FSDP,
multimodal-preprocessing, selected-logprob, and rollout-lifecycle hook needed by
the invariant candidates.

Model-specific training contracts live in
[`docs/implementation/training.md`](../docs/implementation/training.md), and
composable RL launch recipes (`python -m entry.rl.main`) live in
[`configs/rl/README.md`](../configs/rl/README.md).
