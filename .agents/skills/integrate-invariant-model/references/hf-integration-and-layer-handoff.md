<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# HF integration and layer handoff

Read this reference when qualified rollout/training operators are being installed into an official
Hugging Face checkpoint, when FSDP preparation changes Parameter structure, or when deciding whether
work belongs at operator or model scope.

## Contents

- [Freeze three independent full-model gates](#freeze-three-independent-full-model-gates)
- [Keep the untouched HF control real](#keep-the-untouched-hf-control-real)
- [Install persistent state before FSDP](#install-persistent-state-before-fsdp)
- [Treat the instantiated graph as the provider inventory](#treat-the-instantiated-graph-as-the-provider-inventory)
- [Audit global registries, ABI adapters, and modality fallbacks](#audit-global-registries-abi-adapters-and-modality-fallbacks)
- [Measure the full training graph](#measure-the-full-training-graph)
- [Switch layers deliberately](#switch-layers-deliberately)

## Freeze three independent full-model gates

The model qualification has three gates that cannot replace or compensate for one another:

1. **Candidate invariance (hard exactness).** Compare required candidate rollout/training D-P-F,
   batching, packing, position, and replay edges byte-for-byte at the declared visible boundaries.
2. **Default fidelity (bounded numerical correctness).** Compare untouched default HF versus
   candidate HF. Teacher-force identical fixed inputs and compare
   FP32 logits, hidden boundaries, loss, selected logprobs, top-token agreement, and gradients where
   required with numerical metrics fixed before tuning. This is normally not bitwise and verifies
   that the invariant graph is not consistently implementing the wrong model.
3. **Performance and resources diagnostic.** First hold inherited providers fixed and compare
   bare/direct versus wrapped fresh-process paths for warm forward, loss-bearing forward,
   backward/recompute when in scope, peak memory, and lifecycle/stage costs. Separately run matched
   default/candidate end-to-end measurements as a total vector. Reference lines are observations,
   not a generic hard degradation gate.

Equal candidate D-P-F does not show that both graphs implement the checkpoint correctly. Small
operator-level differences do not show that 30-layer logits/loss remain close. Run all three gates on the
official checkpoint.

A Gate 2 threshold miss is a fidelity failure, not a Gate 1 invariance failure. Never demand bitwise
default-versus-candidate equality, and never let Gate 3 compensate for either correctness gate.

For semantic fidelity, make mean absolute difference and cosine similarity over the complete
declared comparison population the two model-specific admission metrics; both frozen thresholds
must pass. Record relative L2, ordered-route agreement, selected-logprob summaries, top-1/top-k
agreement, loss delta and selected-gradient relative error as supporting diagnostics. Record FP32
maxima and their tensor locations/values, plus per-row or per-token maxima, for localization only;
never put a maximum in the Gate 2 pass/fail predicate. Structural mask, route or formula errors and
non-finite values fail independently of these aggregates. Do not demand bitwise equality from
untouched native HF. If the user changes the envelope after seeing evidence, retain explicit pre/post
policy provenance.

## Keep the untouched HF control real

Create the default and candidate models in separate fresh processes. HF/VeRL integration may mutate
process-global attention registries, RoPE callables, or imported `logprobs_from_logits` symbols, so
constructing “default” after candidate installation can silently run a hybrid graph.

Use one serialized input manifest containing token IDs, labels, masks, positions, seeds, requested
logit rows, grad mode, and backend policy. Record model class, checkpoint path/revision, config,
Transformers/Torch/provider commits, imported module paths, and route identities in both artifacts.
The default control should use the same project model/checkpoint semantics and loss definition while
leaving invariant operator replacements disabled; do not compare against a different wrapper whose
loss masking or router formula changed.

When GPU memory discourages two resident full models, run serial processes and save only necessary
FP32 boundary tensors or stable summaries. Synchronize before timing and before process exit.

## Install persistent state before FSDP

Any replacement that changes Parameter topology must run before FSDP discovers and shards the
module. Persistent packed QKV needs explicit checkpoint pack/unpack hooks, shard/optimizer identity,
and backward slice mapping. A checkpoint-level K=V formula needs its logical derivative combined
correctly even if the physical packed Parameter stores duplicate slices; test duplicate gradient and
post-step state equality.

Do not confuse `num_kv_shared_layers`, attention-level K=V, and cache layout. Derive each property
from the concrete config and checkpoint rather than family lore. FSDP communication itself is not a
floating-point reduction over model activations, but wrap order, dtype materialization, reshard,
checkpoint recompute, and stale state can select or feed the wrong operator.

## Treat the instantiated graph as the provider inventory

Walk the loaded checkpoint graph and count layer variants and actual shapes. Optional family
features are not pending work when the target config does not instantiate them. Conversely, one
passing layer does not cover another head dimension, sliding/global mask, expert layout, output
projection, norm, RoPE, router, or final reduction.

Inventory processors, modality encoders, pool/projectors and merge/mask paths as model providers
when the checkpoint instantiates them. Give every required entry an explicit `passed`, `failed`, or
`not_tested` status for rollout and training. Frozen weights still produce model-visible activations
and cannot inherit a pass from language-only routes. Same-media requests that reuse encoder/prefix
caches do not prove modality batch execution without counters and distinct-cache controls.

Fail closed when a required provider is missing, and do not falsely register absent paths merely to
satisfy a package-level list. Preserve the exact target scope in every artifact.

## Audit global registries, ABI adapters, and modality fallbacks

HF-facing integration often fails outside the headline kernels:

- Transformers may pass expanded cos/sin tensors, keyword-only operands, or a different head width
  for vision; translate only the qualified text ABI and retain a deliberate fallback elsewhere.
- Python scalar construction, FP32 buffers, BF16 materialization, and persistent/non-persistent
  buffer choice can change model bytes and checkpoint keys.
- Native large-vocabulary log-softmax can differ from rollout despite equal logits; compare logits
  separately from the selected-logprob operator to localize the boundary.
- Monkeypatching a module method may preserve Parameters but still change serialization or compiled
  graph behavior; assert both route installation and state-dict identity.

Use hooks at embeddings, norms, QKV/RoPE, attention output, router logits/routes, expert combine,
residuals, final norm, logits, and selected logprobs. Localize the first material error increase;
later small final error does not excuse an unexplained early divergence.

## Measure the full training graph

Model performance evidence must compare identical physical work. In fresh processes and the same
declared runtime, report:

- load and first-call/JIT time separately;
- warm forward-only latency;
- loss-bearing forward plus backward, including activation-checkpoint or custom recompute;
- optimizer/FSDP time when that boundary is in scope;
- peak allocated and reserved memory;
- route hits and input shape/modality for every sample.

For wrapper attribution, the bare and wrapped paths must use the same provider bytes and workload.
The candidate-versus-untouched-default vector is still required but cannot identify wrapper cost
when provider arithmetic differs. If no honest same-provider bare path exists, report wrapper
increment and wrapper pathology as `not_measured`; do not infer them by subtracting unmatched runs.

Use synchronized repeats and report the sample vector or median after warmup. A rollout prefill time
and an HF forward time are different frontends, not a candidate/default model A/B. An operator
microbenchmark cannot establish whole-model performance because wrappers, Python submission,
checkpoint recompute, and memory pressure can dominate.

## Switch layers deliberately

Stay at operator scope while the unresolved work is physical layout translation, packed Parameter
mapping, autograd, cache/workspace lifecycle, helper launches, or complete-op cost. Hand off when all
instantiated operators have immutable lineage, correctness, route, backward/state, resource, and
performance evidence.

Stay at model scope while the unresolved work is checkpoint loading, graph composition, cumulative
logits/loss fidelity, official-checkpoint P-D-F, model-level default/candidate performance, FSDP
wrap/recompute lifecycle, or model-wide slowdown attribution. Hand an admitted model to
end-to-end RL orchestration ([`docs/runbooks/new-model-onboarding.md`](../../../../docs/runbooks/new-model-onboarding.md))
for actor/ref/rollout scheduling, old-prob alignment, reward/health
monitoring, weight publication, sleep/wake, and full-iteration selection.

Use the actual execution graph to localize; these ownership labels do not constrain where an
observation may be placed. Inductor fusion or a composite GR region need not follow Python module
boundaries. Move repair work between owners only with localization evidence:

- a first-divergent complete-operator boundary or bad state mapping returns to operator integration;
- matched device inputs and divergent outputs in an isolated provider implicate that provider;
  check compiler lowering/route changes before calling it a hand-written kernel defect;
- a model-wide slowdown without an attributed component remains a model profiling task;
- an RL lifecycle or stage-vector failure stays at the RL orchestration layer until localized to a
  model, operator, or kernel boundary.

Every handoff should change the question and its artifact boundary. Repeating lower-level tests after
their admission gates pass is not progress on a model-level claim.
