## Summary

<!-- Briefly describe what this pull request changes and why. -->

## Scope

- [ ] Kernels (`src/invariant_kernel/kernels/`)
- [ ] vLLM rollout integration (`src/invariant_kernel/integrations/vllm/`)
- [ ] Training integration (`src/invariant_kernel/integrations/{transformers,veomni,verl}/`)
- [ ] RL entrypoints / recipes (`entry/`, `configs/rl/`)
- [ ] Benchmarks / tooling / tests / docs / CI

## Verification

- [ ] `uv lock --check` passes (pinned environment unchanged unless explicitly qualified)
- [ ] `python tools/apply_license_headers.py --check` passes
- [ ] `CUDA_VISIBLE_DEVICES="" PYTHONDONTWRITEBYTECODE=1 pytest -p no:cacheprovider -q --contract` passes
- [ ] If device arithmetic or operator integration changed: GPU `0-ULP` invariance (Gate 1), native fidelity (Gate 2), and throughput/memory evidence (Gate 3) attached
- [ ] Contributor License Agreement (CLA) signed
