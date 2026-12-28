<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Separate admission for vLLM rollout and HF/FSDP training operators

Use this reference before implementing, reviewing, or handing off an operator frontend. Its purpose
is to prevent shared device arithmetic from being mistaken for a shared engine integration.

## One kernel parent, two frontend candidates

When rollout and training both consume one qualified kernel, record the lineage as:

```text
qualified kernel candidate
├── vLLM rollout frontend candidate
└── HF/FSDP training frontend candidate
```

The children may share a callable or ABI, but neither inherits the other's admission result. Give
each child its own revision, support envelope, route artifact, correctness gates, lifecycle gates,
performance vector, and exclusions.

Do not use the ambiguous labels “HF operator,” “shared operator,” or “F path” without saying whether
the module is naked HF or wrapped by the actual FSDP training engine. Naked HF is a useful adapter
stage, never the completed FSDP operator.

## vLLM rollout operator record

Record and qualify:

- semantic inputs/outputs and the selected kernel parent;
- paged or blocked KV mapping, block tables, slot mapping, cache writes, logical positions, masks,
  SWA origin, tails, and output/LSE layout;
- engine-owned workspace allocation, capacity bounds, graph capture and changed-input replay;
- request batching and relocation, prefill/decode route hits, and fail-closed dispatch;
- sleep/wake and cache/workspace release/recreation;
- published-weight refresh and proof that the next request consumes the new version when in scope;
- Gate 1 rollout P/D/batch/position/page exactness, Gate 2 untouched-default fidelity, and Gate 3
  complete-operator diagnostics. For Gate 3 hold the inherited provider fixed and compare
  bare/direct versus wrapped helper, metadata, and CPU launch work; report the candidate-versus-
  untouched-default end-to-end vector separately.

Explicitly mark backward, optimizer state, DCP/FSDP state loading, and activation checkpointing as
not applicable. Their absence is correct for rollout and provides no evidence about training.

## HF/FSDP training operator record

The training record has four progressive stages. All are required before model handoff.

### A. Naked-HF adapter stage

- install the method/registry and assert the intended provider;
- validate logical tensor mapping, visible dtype/cast points, forward Gate 1/2, and backward against
  an independent reference;
- test the real target shapes and production padding/packing/position forms;
- preserve a fresh-process untouched default control.

This stage is not FSDP qualification and must be reported as `naked_hf_only` until the remaining
stages pass.

### B. Pre-wrap Parameter and state stage

Before FSDP inventories the graph:

- create persistent packed Parameters and any tied/duplicated slices;
- freeze the physical Parameter names, public checkpoint names, and split/pack mappings;
- verify the exact state mapping used by FSDP/DCP, not only `module.state_dict()` after post-hooks;
- verify rank-zero full-state input, non-source/meta-rank materialization, strict load, and public
  plus physical state export;
- verify optimizer identity and gradient mapping for every packed/tied slice.

State-dict hooks that work on naked HF do not prove DCP compatibility. DCP may inventory physical
Parameters before or underneath public alias hooks.

### C. Actual FSDP forward stage

Use the real training engine and FSDP implementation, not a mocked wrapper or static configuration
test. Verify independently for forward-only reference and loss-bearing actor:

- installation occurred before wrapping and the required provider remains selected afterward;
- physical state load completes with no missing, unexpected, silently dropped, or stale values;
- all-gather/reshard presents the expected weight bytes and shape to the operator;
- actual execution counters prove the provider ran; installation attributes and target counts are
  insufficient;
- FSDP master dtype, forward materialization dtype, input dtype, submodule output dtype, residual
  dtype, and gradient dtype match the declared contract;
- production masks, padding, position resets, packed segments, microbatch tails, and modality scope
  either pass or fail closed before expensive model execution.

At least one real sharded probe is required when the operator changes Parameter/state topology.
When resources are unavailable, keep the candidate blocked at the last completed stage and record
the exact minimal probe; do not promote it so a full-model or full-RL allocation becomes the first
FSDP test.

### D. Recompute, backward, optimizer, and checkpoint stage

- run activation-checkpoint recompute through the same provider and input mapping;
- run custom autograd under the saved-tensor/checkpoint hooks used in production; ensure each saved
  tensor is unpacked only as allowed by that lifecycle;
- compare backward to the independent reference and check repeated-run determinism where required;
- perform an optimizer step and verify packed/tied slices, duplicate values, and optimizer states;
- save and reload a checkpoint, then repeat the route and state assertions;
- measure complete forward, recompute, backward, optimizer/state overhead, and peak memory for Gate
  3, using a same-provider bare/direct control for frontend attribution and a separate untouched-
  default end-to-end vector. If the bare control does not exist, mark wrapper overhead and pathology
  `not_measured` rather than subtracting unmatched runs.

An eager naked-HF backward does not admit this stage. A forward-only reference pass does not admit
the actor backward. An actor pass does not prove the separately constructed reference wrapper.

## Hard handoff rule

Use explicit states for every required frontend:

- `not_started`
- `naked_hf_only` (training only)
- `state_mapping_passed` (training only)
- `engine_lifecycle_passed`
- `operator_qualified`
- `blocked` with the missing probe and reason

Only `operator_qualified` may be handed to model integration. A known unsupported frontend such as
packed segments, an untested physical state mapping, missing recompute/backward evidence, or absent
execution-based route assertion is a blocker, not a “remaining non-claim.” Static launcher tests,
environment flags, registry identity, installation counts, import/ABI checks, and Hydra dry-runs are
useful preflight evidence but cannot advance an engine lifecycle state.

If the first actual FSDP or rollout engine run discovers a basic state, dtype, frontend, or custom
autograd failure, demote the candidate to the corresponding incomplete stage and repair the operator
process before spending more model/full-RL resources.
