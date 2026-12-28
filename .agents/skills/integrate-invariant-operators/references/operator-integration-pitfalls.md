<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Operator integration pitfalls

Read this reference when implementing, reviewing, diagnosing, or profiling a rollout or training
frontend around an already qualified invariant kernel.

## Contents

- [Do not confuse physical storage with arithmetic](#do-not-confuse-physical-storage-with-arithmetic)
- [Paged rollout versus contiguous training attention](#paged-rollout-versus-contiguous-training-attention)
- [Continuous batching is not contiguous sequence packing](#continuous-batching-is-not-contiguous-sequence-packing)
- [Freeze both sides of a real multimodal replay](#freeze-both-sides-of-a-real-multimodal-replay)
- [Forward reuse is not backward reuse](#forward-reuse-is-not-backward-reuse)
- [Preserve the qualified device program when extracting it](#preserve-the-qualified-device-program-when-extracting-it)
- [Complete operators are larger than their headline kernels](#complete-operators-are-larger-than-their-headline-kernels)
- [Wrapper overhead can hide a good kernel](#wrapper-overhead-can-hide-a-good-kernel)
- [Move only static work out of forward](#move-only-static-work-out-of-forward)
- [Model and system integration select routes](#model-and-system-integration-select-routes)
- [Do not let process-global patches destroy the default control](#do-not-let-process-global-patches-destroy-the-default-control)
- [HF training adapters must preserve checkpoint and optimizer identity](#hf-training-adapters-must-preserve-checkpoint-and-optimizer-identity)
- [Small dtype and ABI choices are visible arithmetic](#small-dtype-and-abi-choices-are-visible-arithmetic)
- [Large-vocabulary selected logprob needs an explicit backward policy](#large-vocabulary-selected-logprob-needs-an-explicit-backward-policy)
- [Package provenance is part of an operator result](#package-provenance-is-part-of-an-operator-result)
- [Hand off instead of accumulating more operator evidence](#hand-off-instead-of-accumulating-more-operator-evidence)
- [Evidence boundaries](#evidence-boundaries)
- [Keep lifecycle probes independent of unrelated fixtures](#keep-lifecycle-probes-independent-of-unrelated-fixtures)
- [Multi-GPU FSDP2 `FSDPModule` leaf unsharding and frozen-module sleep preservation](#multi-gpu-fsdp2-fsdpmodule-leaf-unsharding-and-frozen-module-sleep-preservation)
- [Zero-host-sync multimodal input and metadata plumbing](#zero-host-sync-multimodal-input-and-metadata-plumbing)

## Do not confuse physical storage with arithmetic

Blocked or paged KV, contiguous KV, DTensor shards, packed Parameters, and cache placement describe
where bytes live. They do not change floating-point results when the adapter reconstructs identical
logical bytes in identical order and selects the same qualified arithmetic.

Investigate these layers as a numerical cause only when there is evidence of:

- cast, quantization, compression, padding-value exposure, or stale weights/cache;
- wrong page, segment, token, position, expert, or packed-slice mapping;
- a layout-dependent dispatch or tail specialization;
- a graph captured with the wrong topology or insufficient capacity;
- unordered floating-point accumulation introduced by the adapter.

FSDP all-gather without cast/compression reconstructs parameter bytes; it is not a reduction over
model values. KV page identifiers may change freely if the logical K/V sequence is preserved. Both
can remain major performance and memory costs.

## Paged rollout versus contiguous training attention

Do not copy the vLLM cache allocator into FSDP merely to reuse attention. Separate the frontend from
the arithmetic:

```text
paged KV + block table  -> paged loader ----\
                                            shared attention arithmetic
contiguous/packed QKV   -> dense loader ----/
```

The loaders must agree on logical K/V coordinates, mask visibility, SWA origin, split boundaries,
tile traversal, and tail behavior. A dense facade that constructs page views is useful as a
correctness oracle. A dedicated dense loader may be the performance implementation.

Do not assume that equal output from one random tensor proves the mapping. Vary page IDs, packed
offset, segment boundaries, query positions, SWA window shifts, split boundaries, and non-divisible
tails. Compare output and LSE when available.

## Continuous batching is not contiguous sequence packing

In continuous batching, each request retains request-local positions and logical KV order through
its block table, slot mapping, sequence length, and scheduler metadata. Two active requests do not
become one arithmetic sequence just because one kernel launch serves both.

Training sequence packing can instead concatenate several logical sequences along one physical
token axis. `cu_seqlens` protects semantic visibility, but it does not by itself reset a canonical
tile program's physical origin. If the qualified program assumes segment-local tile zero, align the
second and later physical starts to the next tile and mask the padding, while retaining a mapping
back to logical token positions. A microbatch of two is normally two packed segments, not an extra
dense tensor dimension. Test target-first/target-last rows, non-divisible first lengths, empty
alignment gaps, and backward slicing.

This is frontend work unless the kernel ABI cannot express a segment origin. Do not modify the
reduction DAG merely because the two engines encode request identity differently.

## Freeze both sides of a real multimodal replay

Persist the exact raw messages/system prompt, chat-template output, tokenizer and processor
versions/options, raw rollout placeholder form, expanded training form, processed media tensors,
positions, padding masks, modality visibility, response IDs/mask, and weight version. Rollout may
own placeholder expansion while HF owns an already expanded sequence; compare after their owned
translations instead of forcing the same physical prompt object into both.

Localize in forward order: processor input and normalization dtype, patch projection, vision
encoder, pool/projector, decoder modality merge, language layers, logits, selected logprob. HF can
normalize pixels in FP32 before the patch weight cast; a generic vLLM postprocessor that casts
`pixel_values` early to BF16 changes the input arithmetic. Multimodal ranges can affect full and
sliding attention and must survive both paged and contiguous frontends, recompute, and backward.

Treat eager and compiled/CUDA-Graph routes as distinct admissions. Internal replay determinism in
one engine proves only that the mismatch is stable; it does not establish cross-engine exactness.

A same-image B1/Bn test can also be weaker than it appears. Shared multimodal UUIDs, encoder caches,
or prefix caches may reuse one media feature tensor while only the language/cache path changes
physical batch. Require route counters plus cache-disabled or distinct-UUID/media controls before
calling it vision batch invariance.

## Forward reuse is not backward reuse

Inference custom ops often expose only forward. Reuse their forward kernel through a narrow ABI;
attach a training-native backward:

- native packed linear forward can use native autograd;
- opaque GEMM forward can use standard linear dgrad/wgrad;
- invariant attention forward can use an existing attention backward and reconstruct needed aux;
- fused MoE forward can save ordered routes and call a fixed-route expert backward.

Rollout has no backward, so backward bitwise equality with rollout is not a contract. Require
mathematical correctness, finite/stable gradients, deterministic repeated execution when requested,
and optimizer-step/checkpoint smoke.

Parameter tying and packed-slice gradient mapping are operator/FSDP concerns. Use established
Parameter, state-dict, shard, and optimizer mapping patterns; do not turn them into new device-kernel
projects.

When FSDP retains an FP32 master Parameter but rollout consumes BF16 weights, make the forward
materialization explicit. The shared forward must receive the same BF16 bytes as rollout, while the
training backward must preserve the derivative of that cast boundary before returning a gradient to
the master Parameter. Testing only BF16 leaf Parameters misses this state/lifecycle contract.

## Preserve the qualified device program when extracting it

Moving a kernel into a shared package is a source-ownership change, not an opportunity for algebraic
cleanup. Triton/CUDA compiler lowering can change when apparently equivalent expressions are
combined, temporaries removed, casts moved, or in-place syntax substituted. Keep the qualified
statement and cast structure literal until same-process tests show the extracted provider is
byte-exact to the original provider on the full envelope.

Compare shared versus original device output directly on identical tensors; agreement with a
mathematical HF/PyTorch reference is a separate semantic test and may legitimately differ by one
model-dtype ULP. Record compiler/package versions. Only refactor after treating the change as a new
kernel candidate with fresh exactness, graph-replay, and performance qualification.

## Complete operators are larger than their headline kernels

Examples:

- Attention includes loader/metadata, producer, reducer, normalization, cache write where present,
  workspace, and output layout.
- Packed QKV includes persistent weight layout, one forward GEMM, slice semantics, and training
  gradient/state mapping.
- Complete MoE includes router projection, stable ordered top-k, pack/sort, expert GEMMs, activation,
  route weight, unpack, and fixed-order combine.
- Selected logprob includes logits dtype/softcap, log-softmax reduction, and sparse gather.

An exact expert GEMM does not qualify complete MoE. A fast attention producer does not qualify the
producer-plus-reducer operator. An operator graph with the same labels does not prove identical
reduction DAGs inside those operators.

## Wrapper overhead can hide a good kernel

A device-kernel improvement can coexist with a complete-operator regression
when frontend and launch overhead dominate. Treat that as a boundary mismatch,
not contradictory timing evidence.

Check for:

- repeated package import, capability query, signature inspection, or shape validation in `forward`;
- per-call workspace allocation instead of owned reusable workspace;
- Python submission of producer and reducer as separate eager launches;
- a slow Python/Triton cache writer when an existing C++ writer preserves semantics;
- hidden tensor materialization, gather, `cat`, page-table construction, or device synchronization;
- first-request JIT or an un-warmed tail shape;
- an operator forced outside a larger CUDA Graph.

Prebind immutable ABI and capability state during module construction. Give workspace and internal
graph objects explicit sleep/wake and release ownership. Do not optimize away a validation or helper
until its arithmetic and lifecycle role is understood.

The useful pattern is not "remove Python checks." Keep a checked public ABI for general callers and
add a narrow package-owned, preflighted engine ABI when the engine can prove its stronger contract.
Prefer a mature engine cache writer when it preserves the exact byte/layout contract. Do not reach
across repositories into private launchers merely to save a wrapper call, and do not fuse or reorder
a producer/reducer boundary when its deterministic merge order is part of the bitwise contract.

For an engine integration, first match the mature composition already used by that engine: callable
binding, cache write, workspace ownership, graph participation, and lifecycle. Do not invent an
optimization that native vLLM does not use unless a matched profile identifies a remaining gap and
the new mechanism has a clear owner, correctness test, and lifecycle contract.

A workspace-only ablation with no wall-time improvement is evidence against retaining large
per-layer scratch. Conversely, a measured latency reduction after prebinding state or replacing a
cache writer is operator/frontend evidence, not evidence that the device kernel changed and not a
universal license to bypass validation.

## Move only static work out of forward

Safe construction-time candidates include immutable device capability, supported dtype/head-shape
tables, resolved callable/ABI, and workspace capacity derived from a declared engine maximum. Keep
dynamic checks at the call boundary when they depend on current tensor bytes or metadata:

- shape/stride/layout and logical-length consistency;
- page, slot, segment, mask, or position bounds;
- workspace and graph-capacity bounds for the current request;
- cache/weight version and sleep/wake lifecycle state;
- dispatch conditions that can select a different arithmetic path.

When removing a check, name the earlier invariant that proves it redundant and keep an assertion or
negative test at the owning boundary. "The engine normally does this" is not a contract.

## Model and system integration select routes

Batching, packing, FSDP, checkpoint recompute, CUDA Graph capture, KV-cache lifetime, and weight
publication should not alter invariant forward bits. They can still:

- select a different `M`, tail, workspace, graph, or backend specialization;
- cause stale-weight or stale-KV execution;
- add all-gather/reshard, recompute, queueing, allocator, or transition time;
- change memory feasibility and therefore the available operator route.

Assert route hits under the real wrapper. Time rollout, reference/actor forward, recompute,
backward, optimizer, weight/KV transition, and orchestration separately before making a full-RL
claim.

## Do not let process-global patches destroy the default control

HF integrations often patch a Transformers registry, a module-level RoPE callable, or a VeRL
`logprobs_from_logits` symbol. Saving the original callable is necessary for fallback, but it does
not make an A/B run clean if the baseline model is constructed after the global patch or imports a
previously patched symbol.

Run untouched default and candidate controls in fresh processes. Feed both from one serialized
fixed-input manifest and verify their route identities independently. If a same-process diagnostic
is unavoidable, provide an explicit restore function and test install/restore/reinstall; do not
infer that deleting a model object restores registries. Keep the default path executable until
model-level semantic and performance A/B is complete.

## HF training adapters must preserve checkpoint and optimizer identity

Packing Q/K/V for one forward launch is not merely a `cat` optimization. If the packed weight is
persistent, create it before FSDP wrapping and define all four mappings: checkpoint split-to-pack,
pack-to-state-dict, packed-slice backward, and optimizer/shard identity. Per-forward repacking both
adds overhead and creates ambiguous optimizer state.

When the checkpoint contract ties values such as K=V but the implementation stores duplicated
packed slices, backward must add the logical K and V derivatives according to the checkpoint
formula and keep duplicated persistent slices and optimizer states equal. Test load, forward,
backward, optimizer step, state-dict round trip, and FSDP wrap order; checking only tensor shapes or
one gradient's presence is insufficient.

Persistent buffers that encode checkpoint formulas should usually be non-persistent if the source
checkpoint does not own them. Derive them with the same cast path as rollout so saving a training
checkpoint neither invents new keys nor changes arithmetic.

## Small dtype and ABI choices are visible arithmetic

Do not dismiss a scalar, cache, or keyword adapter as glue. Recurring failure
modes include:

- a Python double scale multiplied into BF16 activations did not match a scale materialized through
  an FP32 buffer and cast to BF16;
- Transformers supplied expanded cos/sin tensors and sometimes called RoPE with `x=` while the
  shared kernel expected a compact cache and positional arguments;
- a text-only RoPE adapter did not cover a different vision head width and
  needed an explicit fallback;
- equal model logits still produced different selected logprobs when native and fixed-DAG
  log-softmax used different reduction trees.

Audit scalar construction, buffer persistence, promotion/cast points, keyword and shape ABI,
layer/modality variants, and fallback reachability. These belong to operator correctness whenever
they change the bytes presented to or returned by the kernel.

## Large-vocabulary selected logprob needs an explicit backward policy

The visible operator is logits cast/softcap, log-softmax reduction, sparse gather, and its training
gradient. For a large vocabulary, retaining another full `[tokens, vocab]`
probability or logprob tensor across backward can dominate memory. Recomputing the qualified forward reduction in
backward may be preferable, but it adds real training time and must be measured as forward plus
backward/recompute rather than reported as a fast forward-only kernel.

Preserve the original training callable for unsupported shapes and compare the custom gradient to
an independent reference. Report saved tensors, recompute count, peak allocated/reserved memory,
and synchronized complete-op time. Forward P-D-F exactness does not qualify this backward choice.

## Package provenance is part of an operator result

An import that succeeds from an editable sibling checkout is not evidence that the locked training
runtime consumes the published provider. Record the environment owner, source commit, distribution
metadata, PEP 610/direct-url provenance where available, imported module path, and provider symbols.
Build new dependencies without silently upgrading the repository's declared Torch/CUDA/framework stack. After
pinning, recreate or verify a frozen runtime and rerun the route and ABI smoke there.

## Hand off instead of accumulating more operator evidence

The operator layer is complete when each instantiated provider has passed its two correctness gates,
training state/backward checks, route assertion, and complete-op resource/performance measurement.
At that point, more synthetic shapes do not answer whether errors accumulate through the full graph,
whether the official checkpoint's logits/loss remain semantically close to untouched HF, or whether
the model is faster overall.

Produce a handoff packet with immutable revisions, provider inventory, default/candidate toggles,
fixed inputs, operator metrics, route evidence, backward/state status, performance vector, and known
exclusions. Switch to the model layer for official-checkpoint default-versus-candidate A/B, model
P-D-F, and model-level forward/backward memory and time. After model admission, proceed to
end-to-end RL qualification (see [`docs/runbooks/new-model-onboarding.md`](../../../../docs/runbooks/new-model-onboarding.md))
for the VeRL/Ray lifecycle, whole-sequence rollout-versus-FSDP-old-prob
qualification, online reward/health monitoring, and full-RL stages. Switch back only after a model
or RL artifact identifies a specific operator boundary, route, or wrapper as the first divergence
or dominant regression.

## Evidence boundaries

Each operator must pass both: (1) candidate prefill versus untouched default/native prefill on the
same frozen physical input, using operator-family metrics and thresholds fixed before tuning; and
(2) byte-exact candidate P/D/F plus required batch/packing comparisons. The default path is a
semantic production anchor, not an invariance oracle. Do not copy raw-attention tolerances to GEMM,
MoE, logits, or hidden-state boundaries.

Use the smallest statement supported by the artifact:

- device-kernel equality says nothing about frontend mapping;
- synthetic complete-op equality says nothing about FSDP wrapping or production packing;
- FSDP smoke says nothing about rollout P/F byte equality unless both sides were compared;
- rollout E2E says nothing about loss-bearing forward, backward, or weight lifecycle;
- kernel sums, eager wrapper events, and full-RL wall time are different measurement boundaries.

Record the physical input form, adapter, selected provider, route assertion, workspace, graph mode,
backward implementation, timed boundary, and exact excluded scope with every result.

## Keep lifecycle probes independent of unrelated fixtures

A distributed/operator smoke should use the smallest deterministic input that reaches the intended
registration, shard/all-gather, forward, backward, optimizer, and teardown boundaries. Do not make
that probe depend on optional chat templates, remote datasets, media preprocessing, or sampling
unless those are themselves under test. Validate the fixture once before expensive model loading;
classify a fixture failure as orchestration evidence, not an operator failure.

Production dataset/collator coverage remains a separate system gate. Passing a fixed-tensor FSDP
smoke does not qualify that data path, and a data-template error does not disqualify a kernel or
autograd adapter that never ran.

## Multi-GPU FSDP2 `FSDPModule` leaf unsharding and frozen-module sleep preservation

1-GPU FSDP2 hides missing parameter unsharding because every `DTensor` is already local. On
`FSDP >= 2` (especially with `native_fp32_param_groups` or frozen multimodal towers):

- Invoke every FP32 leaf `FSDPModule` through `mod(...)` (`nn.Module.__call__`) rather than reading
  `mod.weight` directly inside a parent custom forward, or explicitly wrap direct child execution in
  `unshard()` / `reshard()` inside `try ... finally` so parameters are unsharded before kernel entry
  and resharded even on error.
- Avoid returning bare weight views across FSDP2 hook boundaries (which trigger autograd view
  warnings or stale storage); wrap zero-copy passthroughs in a dedicated `autograd.Function` when
  needed.
- In vLLM `sleep(level=2)` / `wake_up()` with frozen vision backbones, pass fnmatch glob patterns
  (e.g., `"visual.*"`) to `sleep_preserve_parameter_names` and verify frozen parameter equality after
  `wake_up()` in the Layer-2 tiny-model lifecycle test.

## Zero-host-sync multimodal input and metadata plumbing

Multimodal training frontends routinely expose `200–400 ms/step` of hidden host stalls before or
between layers even when every device kernel is optimal. Enforce all three parts of this `0-ULP`
zero-sync pattern on every multimodal model integration:

1. **Single-slot reusable pinned HtoD staging for `pixel_values`:** Multiprocessing DataLoader
   queues deliver pageable CPU patch tensors (`300–450+ MB`/microbatch), forcing CUDA into
   synchronous `~4 GB/s` pageable HtoD (`80–150 ms`/step). Stage copies through one reusable
   high-water-marked pinned `uint8` buffer (protected by a lock + synchronizing the prior
   `current_stream(device).record_event()` before overwrite, growth reallocation, or `finally:`
   release; pass through directly on CPU, already-pinned inputs, or `FakeTensorMode`) so HtoD runs as
   `~25 GB/s` async DMA with zero per-step `cudaHostAlloc` churn.
2. **Device-cached CPU-FP32 2D-RoPE tables:** Compute each unique `(n_h, n_w)` 2D-RoPE `(cos, sin)`
   table strictly on CPU in FP32 inside `with torch.inference_mode(False), torch.no_grad(), torch.device("cpu"):`
   so first-time population during eval/inference never leaks `is_inference() == True` tensors into
   later training autograd. Cache one device copy keyed by `(n_h, n_w, rope_dim, rope_theta, canonical_device_str)`
   after canonicalizing unindexed `torch.device("cuda")` to `torch.device("cuda", torch.cuda.current_device())`
   (guarded by `not fake_mode`), and concatenate per-batch tables on GPU via `torch.cat` instead of
   per-step synchronous CPU `cat` + `pin_memory()`.
3. **CPU-side `image_grids` / `packed_lengths` forwarding & checkpoint-safe hoisting:** Validate and
   forward CPU-side `image_grids` (via one shared Fail-Fast validator between data prep and model
   merge) and `packed_lengths` alongside GPU tensors so `forward()` avoids `.tolist()`/`.item()`
   GPU-to-CPU drains. Hoist packed segment/compressor plans once per `forward()` and pass the
   resulting plain tensors as kwargs into checkpointed decoder layers so `GradientCheckpointingLayer`
   Pass-2 recompute reuses them with zero extra `.item()` syncs. When falling back to
   `rows_meta.lengths` alongside an explicit `cu_seq_lens_q`, gate reuse on tensor identity or
   version-matched `rows_meta._validated_cu_seqlens` plus `len(packed_lengths) + 1 == cu_q.numel()`
   so standalone HF callers with explicit packed `cu_seq_lens_q` never corrupt document boundaries.
