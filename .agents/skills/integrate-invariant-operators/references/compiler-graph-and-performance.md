<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Compiler, graph, cache and performance integration

Read this reference when qualified custom arithmetic is correct in isolation but a vLLM or model
path is slow, falls back to eager, recompiles across processes, or produces performance evidence
whose workload boundaries are unclear.

Use the current candidate's recorded execution policy and region evidence as the starting point.
The semantic operator graph alone does not fix floating-point reduction, cast, backend or tactic
topology. For admission boundaries and repair attribution, read
[rollout-vs-fsdp-admission.md](rollout-vs-fsdp-admission.md) and
[operator-integration-pitfalls.md](operator-integration-pitfalls.md).

## Contents

- [Keep three execution layers separate](#keep-three-execution-layers-separate)
- [Design invariant-constrained execution regions](#design-invariant-constrained-execution-regions)
- [Use opaque custom operators without giving up model compilation](#use-opaque-custom-operators-without-giving-up-model-compilation)
- [Prefer an evidence-backed blacklist](#prefer-an-evidence-backed-blacklist)
- [Do not confuse vLLM custom-op selection with a compiler blacklist](#do-not-confuse-vllm-custom-op-selection-with-a-compiler-blacklist)
- [Treat compilation cache as a lifecycle](#treat-compilation-cache-as-a-lifecycle)
- [Prove the executed route](#prove-the-executed-route)
- [Measure Gate 3 at two boundaries](#measure-gate-3-at-two-boundaries)
- [Freeze decode throughput units](#freeze-decode-throughput-units)
- [Profile before attributing the gap](#profile-before-attributing-the-gap)
- [Interpret context-dependent crossovers](#interpret-context-dependent-crossovers)
- [Keep rollout and training compiler choices independent](#keep-rollout-and-training-compiler-choices-independent)

## Keep three execution layers separate

Do not collapse these mechanisms into one notion of "fusion":

1. A device kernel owns arithmetic inside one operator, including its reduction DAG.
2. Inductor or another graph compiler lowers and may fuse compile-visible model operations around
   operator boundaries.
3. CUDA Graph captures and replays the resulting launch and copy sequence, including opaque custom
   operator launches.

Inductor does not need to see or replace a custom kernel's internal arithmetic before the model can
be compiled or captured. An opaque node blocks compiler reordering through that node, but ordinary
regions on either side remain optimizable. CUDA Graph can remove repeated host submission cost even
when one opaque operator internally launches several kernels.

It cannot remove the opaque boundary's intermediate HBM store/load, fuse a neighboring prologue or
epilogue into the private kernel, or reuse that kernel's register/TMEM/shared-memory state. CUDA
Graph replays the boundaries cheaply; it does not erase them. Therefore a single whole-step graph
launch can still contain a poor execution-region graph.

Conversely, `torch.compile` being requested does not prove that the production worker compiled the
model, and a CUDA Graph mode name does not prove replay occurred. Resolve and record each layer
independently.

## Design invariant-constrained execution regions

For ordinary numerical optimization, a useful pipeline is:

```text
semantic graph -> execution regions -> kernels -> GPU
```

For bitwise-invariant work, use the stricter picture:

```text
semantic graph + visible arithmetic-topology constraints
    -> qualified execution-region graph
    -> qualified kernels / compiler lowerings
    -> captured runtime launch graph
```

The extra constraints include reduction order, promotion/cast points, backend/tactic selection,
mutation order and phase-specific P/D/F route identity. Two lowerings of the same semantic ATen
graph can be mathematically equivalent but not byte-exact.

Choose region boundaries around heavyweight primitives and real dependency or side-effect barriers.
Leave cheap traceable glue visible when its compiler lowering is admitted; otherwise incorporate it
into a larger qualified private region. Do not equate one semantic module, one Python function, one
dispatcher op and one performance region.

Good candidate regions often look like:

- a private GEMM plus an admitted bias/activation/scale epilogue;
- Q/K normalization plus RoPE and cache update when one qualified implementation owns their exact
  cast and mutation order;
- a complete MoE route/expert/combine region rather than opaque wrappers around every leaf;
- attention producer/reducer/cache effects as one complete operator even when it contains several
  device launches.

Algebraic fusion is a new arithmetic candidate when it changes the executed expression. For
example, moving an RMS normalization factor through a GEMM is valid over real arithmetic under the
stated assumptions but can change finite-precision reduction, multiplication and cast order. It is
not free merely because the equations are symbolically equal; qualify it at kernel/operator and
P-D-F boundaries.

## Use opaque custom operators without giving up model compilation

Give a qualified operator a real dispatcher registration with an accurate schema, fake/meta shape
behavior, mutation and alias declarations, device/dtype/shape checks, and a fail-closed unsupported
path. Keep the operator body as the arithmetic owner; do not expose internal Triton/CUDA expressions
merely to make the outer graph compiler accept the model.

Opacity spends a performance budget. Use it where the private implementation is the selected
heavyweight primitive, owns state/mutation, or protects an arithmetic topology the compiler cannot
yet express. Avoid wrapping a traceable native `linear`, pointwise operation, reshape or complete
compiler-supported region only to collect route counters or hide Python dispatch. Obtain route
evidence from the FX/Inductor artifact, provider construction or a diagnostic build when possible.

For new integrations without a selected project route, use the engine's normal compiled model path
as the design prior. Preserve an existing candidate's evidence-backed policy, including eager
regions; do not restore default compilation merely to satisfy this guideline. Construction-time provider selection may replace
the model operator, but forward should not perform repeated imports, signature inspection,
capability discovery or workspace construction. Bind immutable state once and keep only checks that
depend on current inputs or lifecycle state.

Do not reject model fusion categorically. A fusion is acceptable when it preserves the declared
visible arithmetic and passes the required exact edges. Do reject or isolate a lowering that moves
casts, changes a reduction, violates mutation/alias semantics, or selects a different qualified
provider. Fusion policy is candidate state, not a philosophical property of invariance.

## Prefer an evidence-backed blacklist

Start from the selected project candidate and its measured exceptions; use the mature engine's
ordinary policy when no such candidate exists. Keep qualified custom arithmetic opaque
and blacklist only a compiler node, lowering or shape that has a concrete unsupported-path failure
or an unexplained exactness failure. A narrow compatibility seam may route one unsupported
higher-order operator outside Inductor while leaving all other regions compiled.

Avoid these failure modes:

- setting the whole model to eager because one custom operator is opaque;
- maintaining a whitelist of model operations that Inductor may see;
- silently falling back by default, which can turn a new compiler miss into an unmeasured eager
  candidate;
- claiming a blacklisted node is numerically unsafe when the only evidence is a compile-time API
  incompatibility.

Fail closed on caller settings that conflict with the qualified compiler policy. Requalify the seam
when Torch, Triton, CUDA or the engine changes; an exception needed by one runtime is not a timeless
rule.

## Do not confuse vLLM custom-op selection with a compiler blacklist

Inspect the exact engine version's option semantics. In modern vLLM,
`CompilationConfig.custom_ops` selects whether registered vLLM `CustomOp` modules use their opaque
device implementation or expose a traceable native implementation. With Inductor, `none` is
normally the fusion-oriented base mode; `all` enables opaque implementations, and `+op`/`-op`
provide per-operator overrides.

That option is not the same as Inductor's fallback policy or a blacklist of unsupported graph
nodes. A sound candidate may need all three controls independently:

1. select the qualified heavy custom implementations;
2. expose safe native glue for compiler fusion;
3. narrowly exclude one unsupported compiler node/lowering while keeping fallback-by-default off.

Out-of-tree dispatcher ops registered directly by a plugin can remain opaque regardless of the
vLLM `custom_ops` base mode. Inventory the actual FX graph; do not infer boundary placement from the
configuration string. Changing `all` to `none`, or unwrapping a plugin op, changes the operator
candidate and requires fresh route, exactness and performance evidence.

## Treat compilation cache as a lifecycle

A compiled artifact depends on more than its graph key. Process-global settings that affect lookup,
lowering or generated code must be initialized in the same order before cache lookup and before
compilation. Typical examples include Inductor/Functorch flags, device capability, libdevice path,
runtime ABI, custom-op registration and graph policy.

Nested caches need ownership. Scope AOT/Inductor artifacts under the matching engine cache entry so
unrelated graphs or wheels cannot share an ambiguous directory. If a runtime emits repeated copies
of one identical nested key, collapse only byte-identical duplicates; multiple distinct keys remain
an error unless the cache format explicitly supports them.

Recovery must also be exact. Recompile an artifact only for a recognized stale/missing graph-cache
condition. Do not catch arbitrary load failures and call the rebuild a cache hit.

Qualify cache reuse in a second independent process:

- verify the exact wheel and imported-file digests;
- request the same compiled ranges and route;
- record direct-load latency and compile/save/cache-miss counters;
- require no silent stale recovery or rebuild;
- compare the complete visible output bytes with the producing process.

A fast second call in the same process proves memory-cache reuse, not a portable compiled cache.

## Prove the executed route

Record requested and resolved compiler configuration from inside the actual worker. Also capture
route counters for the selected model/operator providers and runtime evidence for graph replay. For
an autoregressive request, a stable sequence of `cudaGraphLaunch` calls after the first output token
is stronger evidence than configuration text alone.

Also retain or inspect the captured FX/Inductor computation graph. Count opaque heavyweight and
glue nodes, graph partitions, generated fused regions, external kernels, materialized intermediates
and stateful split points. Graph-launch count proves capture coverage; this region inventory proves
what was captured.

Use a deliberate negative control when possible: an incompatible caller policy should fail closed,
and disabling capture for a layerwise diagnostic should visibly change the launch route. Keep
default and candidate in fresh processes when plugin registration or compiler settings are
process-global.

## Measure Gate 3 at two boundaries

Gate 3 needs two different comparisons:

1. **Integration increment:** same provider and workload through bare/direct and wrapped paths. This
   diagnoses wrapper, metadata, workspace, graph and lifecycle overhead.
2. **Total candidate cost:** candidate versus untouched default end to end. This includes different
   kernels/providers and answers whether the shipped candidate is competitive.

For model Gate3, the total-cost comparison must retain the untouched default's native
Inductor, CUDA Graph, custom-op selection and automatic capture policy. Do not degrade
the default to obtain a same-policy ratio. Restricted-default controls are ablations only;
missing or degraded native controls cannot yield a model Gate3 pass. Keep actual workload,
resources and cache work matched. CUDA Graph replay is not an arithmetic transformation
and disabling it is not an invariance repair.

Do not use the second comparison to blame or absolve the wrapper. A candidate can have a faster
kernel and a slower wrapper, or a slower kernel and a zero-cost wrapper. Preserve both vectors.

Separate model load, multimodal initialization, cold graph compilation, first-real-shape JIT, graph
capture, prefix-cache population and steady replay. Report cold and steady results rather than
averaging them into one rate. A native baseline's cache warnings or cold rebuilds are baseline
lifecycle observations, not candidate steady-state speedups.

## Freeze decode throughput units

Aggregate output tokens per second is meaningful only with the workload packet that produced it.
At minimum record:

- request count and active-sequence evolution;
- exact per-request context lengths and total paged KV tokens;
- output length distribution and total counted output tokens;
- prefix-cache hit state and whether the first prefill-produced token is counted;
- max batched tokens, graph policy, chunked-prefill state and sampling policy;
- warmup count, repeat count, wall-time boundary and synchronization method.

A 64-request short/medium-context rollout can report a larger aggregate rate than a 24-request
fixed 12k-context decode even when the latter uses a faster long-context operator. Compare absolute
rates only on matched packets. Use the candidate/default ratio at each packet to discuss relative
performance, and label end-to-end, generation-window and pure-kernel rates as different metrics.

Use the real rollout length distribution for product relevance, but add fixed long-context points
when attention scaling matters. Do not let a convenient engine cap be mistaken for the
checkpoint's supported maximum context.

## Profile before attributing the gap

Use complementary profiles:

- an eager or capture-disabled layerwise run can attribute device-active time to modules and
  operator families, but is not the production throughput result;
- a production graph capture proves replay and separates graph/API submission, GPU execution and
  synchronization/wait;
- the FX/Inductor artifact exposes opaque boundaries and generated fusion groups; when available,
  memory-traffic metrics show whether an intermediate boundary actually reaches HBM;
- operator route counters show which specializations actually executed;
- a fresh-process trace separates cold compile/cache behavior from steady decode.

Useful diagnoses include:

- candidate device-active time is lower but wall time is higher: inspect wrapper, scheduler,
  synchronization and graph participation;
- both variants replay the same number of whole-step graphs and the candidate wins: do not call
  shared scheduler gaps invariant overhead, but do not infer that their internal region graphs are
  equally efficient;
- candidate submits more internal launches but waits much less on the GPU: report both costs and
  use net end-to-end time, not launch count alone;
- one non-attention family regresses while attention wins overall: preserve the localized debt
  instead of claiming every candidate operator is faster.

Do not sum eager layer timings and present them as captured-model wall time. Use layerwise evidence
for attribution and matched graph runs for the final performance vector.

## Interpret context-dependent crossovers

An invariant specialization may lose at short context because fixed setup, workspace, producer/
reducer or multi-stage launch costs dominate. It may win at long context when better tiling, split
parallelism or model-specific geometry reduces the dominant attention work. This is a Pareto
crossover, not contradictory evidence.

Sweep context and concurrency separately. Preserve short, medium and long operating points rather
than replacing them with one universal threshold inferred from a single GPU. Derive any dispatch
knob from measured resource saturation and requalify every selected route for exactness. Keep
future tuning debt explicit when only one range or split setting has been admitted.

When model-layer overhead has been removed, say so narrowly: matched graph evidence can establish
that the integration adds no material regression for the measured packet. It does not prove the
kernel is universally faster, the cold path is solved, or a different training frontend has the
same performance. Whole-step capture alone establishes launch orchestration, not optimal region
partitioning or eliminated intermediate traffic.

## Keep rollout and training compiler choices independent

Rollout and HF/FSDP need the same logical forward result, not the same compiler, graph capture or
fusion implementation. vLLM may compile/capture opaque inference operators while FSDP uses eager,
Inductor, activation checkpointing or training-native backward around a separately qualified
forward boundary.

Do not disable rollout fusion because training cannot use it, and do not infer FSDP admission from
rollout graph exactness. Qualify each executed frontend independently for its P-D-F edge, compiler
route, recompute/backward and lifecycle. If a fusion changes visible bytes, that concrete frontend
candidate fails exactness; the existence of fusion itself is not the cause.
