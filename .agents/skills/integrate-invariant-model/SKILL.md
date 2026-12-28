---
name: integrate-invariant-model
description: Register and qualify an official-checkpoint model across rollout and HF/FSDP stacks. Use for checkpoint semantics, complete instantiated provider inventory, real text/multimodal input contracts, accepting operator handoffs, exact candidate P-D-F invariance, bounded untouched-default fidelity, matched model resources/performance, and first-divergence localization.
---

<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Integrate Invariant Model

The model ledger, handoffs, plan/worklog and evidence index named below are roles the
consuming repository provides, not files this repository ships; see
[the suite overview](../README.md#what-the-consuming-repository-has-to-provide).

Own the official checkpoint's complete semantic graph. The target is one model contract shared by
rollout decode (D), rollout prefill (P) and loss-bearing FSDP forward (F), with batch/packing and
modality invariance inside every required path.

Before planning, read the repository's current model ledger and linked operator handoffs (see
[the suite overview](../README.md#what-the-consuming-repository-has-to-provide)).
Record the mature example, consumed parents, relevant delta and first uncovered boundary in the
existing plan/worklog. Bounded operator results guide integration even when model admission is open;
do not reset them to unknown or retune them without a specific reopening reason.

Read the repository instructions and declared scope/environment. Read
[model-contract-and-qualification.md](references/model-contract-and-qualification.md) before
changing arithmetic or claiming support, and
[hf-integration-and-layer-handoff.md](references/hf-integration-and-layer-handoff.md) for HF/VeRL/
FSDP integration or untouched-HF comparison. Keep admission records and metrics consistent with
[qualification.md](../optimize-invariant-kernels/references/qualification.md) and
[`docs/testing.md`](../../../docs/testing.md). When a compiled/graph route or whole-model performance gap is
in scope, also read
[compiler-graph-and-performance.md](../integrate-invariant-operators/references/compiler-graph-and-performance.md)
before attributing the gap to invariant arithmetic or model integration.

## Accept qualified parents, then ask model questions

Do not redo kernel or synthetic operator qualification at model scope. Verify immutable rollout and
training operator parents, then determine:

- whether the checkpoint loads exactly and hits every instantiated provider;
- whether frozen teacher-forced candidate P remains inside the untouched-default semantic envelope;
- whether required D-P-F, batch/packing, graph and modality edges are byte-exact;
- whether forward, recompute/backward, loss, peak memory and whole-model wall time are acceptable;
- whether FSDP wrapping, state/checkpoint and optimizer lifecycle preserve the selected graph.

The four ownership levels are not a physical execution hierarchy. Observe across levels as needed,
including actual Inductor/GR regions; move implementation work to operator or kernel scope only
after route, input/state or component evidence identifies that repair boundary. An E2E mismatch or
slowdown alone does not justify a lower-level patch. VeRL/Ray scheduling and full-iteration lifecycle
belong to end-to-end RL orchestration ([`docs/runbooks/new-model-onboarding.md`](../../../docs/runbooks/new-model-onboarding.md));
keep diagnostic work distinct from formal model admission.

## Make model promotion type-safe

Build the provider inventory from the instantiated graph, not a family feature list. Every language,
vision/audio, projector, modality merge, mask/position, processor, compiled/graph, rollout, actor,
reference and recompute edge required by the claim has `passed|failed|not_tested` state and execution
evidence. Any required non-pass blocks `model-qualified`; frozen Parameters and successful init do
not imply forward coverage.

Rollout-only P/D equality plus native-HF proximity is not P-D-F admission. A same-image cache reuse
does not prove vision batch invariance. Require direct candidate rollout-versus-candidate FSDP
comparison at frozen intermediate and selected-logprob boundaries.

Keep the edge matrix orthogonal. For every distinct B=n item require its own B=1 oracle in multiple
orders; require both B1-versus-Bn and D-versus-P rather than accepting a self-consistent B=n route.
Cover every model-visible output transformation used by the workload. Exact post-hoc probability of
already emitted IDs does not prove the upstream distribution or decision path was intended.

Give the model candidate an exact checkpoint manifest and one admitted operator parent for every
provider slot. Preserve lineage across rollout, actor, reference, checkpoint recompute and graph
routes. A provider or route change creates a new candidate and invalidates downstream RL evidence.

## Verify the executed release, not the intended source

Before spending GPU time on model gates, run provenance checks with the exact interpreter and
package installation that will produce the evidence. A lock entry, checkout commit, distribution
version, symbol import, or wheel filename is not sufficient: same-version wheels can contain stale
model/operator Python. Bind the model candidate ID to the wheel/artifact SHA256 and a build manifest
of the model-critical installed files, then compare the imported file paths and bytes against that
manifest. At minimum cover the checkpoint model class, processor/modality frontend, scheduler or
runner metadata construction, every selected attention/backend frontend, training adapter, and
shared provider entrypoint. Run the check inside the actual worker environment when controller and
workers can differ.

Any installed-byte, path, manifest, or route mismatch is a model admission failure. Reinstallation
or a changed wheel digest needs a new installation/candidate identity, even when the public version
string is unchanged. Do not relabel an old result as a new pass. For relocation or repackaging with
proven unchanged relevant payload, ABI, provider and policy, retain the parent record through an
explicit identity/delta record and invalidate only affected coverage; packaging identity alone is
not a reason to repeat arithmetic experiments. Give orchestration the wheel digest, critical-file
manifest and any verified parent relation so every worker can check the declared bytes before launch.

## Freeze the model and real-input contract

Record checkpoint/revisions/classes, parameter names/ties/count, GPU/dtype/topology/graph mode,
context/batch/modalities, all D-P-F and within-path edges, tensors checked, default comparison and
thresholds, independent oracle when available, and exclusions.

For chat or multimodal input freeze dataset row/media digest, raw messages and exact system prompt,
template/processor options, rollout placeholder form, expanded training tokens, token IDs, masks,
positions, processed media tensors/dtypes, visibility ranges and weight version. Compare at the
semantic merge boundary. Prompt, expansion, normalization, truncation or EOS drift is a model-input
contract failure, not data noise.

Preserve exact formulas and ordering for norm, RoPE, activations, residual/scales, logits and MoE
routing/combine. Different physical P/D/F kernels are allowed only through qualified operators that
implement the same model-derived comparison graph.

## Qualify progressively

Follow the five-stage gated progression in [`docs/runbooks/new-model-onboarding.md`](../../../docs/runbooks/new-model-onboarding.md): run CPU Roofline pre-flight (`tools/proofline/fsdp_offload_roofline.py --plan` / `--plan-inference`), validate 1-GPU 6-stage ABI & `0-ULP` lifecycle via `tests/_abi/tiny_models.py:REGISTERED_SPECS`, optimize **Stage 3A** single-node 8-GPU shallow SFT (`tools/checkpoints/build_tiny_checkpoint.py --num-layers 4..8`, targeting `~30%` `6N` MFU `@2,250 TFLOPS` and calibrating the full-model Roofline), and clear **Stage 3B** full-model multi-node SFT (**hard gate `6N MFU >= 18.0%`** `@2,250 TFLOPS`, with explicit allowlist floors for `qwen38 >= 10.0%` and `qwen4_35b >= 14.5%` + fine-grained bottleneck audit) before handing off to multi-node RL.

Derive only the missing or invalidated portion of the matrix from the real serving/training workload;
the list below describes coverage, not tests to repeat after every handoff. CPU construction, a tiny text-only B=1
history, or a few decode tokens are smoke controls, not model qualification, when production adds
other instantiated subgraphs, batch composition, long/ragged histories, packing, compiled/cache
routes, FSDP forward/recompute or backward.

1. Exact-runtime provenance, then CPU class/config construction and exact official checkpoint load: no meta Parameters, correct
   devices/ties/counts.
2. Tiny semantic formula tests with boundary and deliberate-tie cases.
3. Verify every required operator parent and execution route, including that the vLLM rollout
   compilation policy defaults to `VLLM_COMPILE (mode=3)` (`backend="inductor"` around opaque
   `0-ULP` `torch.library.custom_op` / `splitting_ops` boundaries) + `FULL_AND_PIECEWISE` CUDA
   Graph across `integrations/vllm/compilation.py`, `configs/rl/models/<model>.yaml`, and
   `tools/bench_vllm_standalone.py` (passing `tests/contracts/test_vllm_compile_policy_contracts.py`).
4. Gate 1 real-weight P-D and within-path batch/packing equality.
5. Gate 1 integrated D-P-F under actual rollout and FSDP wrappers, graph/recompute, tails and modality
   handoff. Progress from token-only control to frozen real media to production packing.
6. Gate 2 fixed-history candidate P versus truly untouched default P, with hooks locating the first
   material max-error increase.
7. Gate 3 matched fresh-process whole-model forward, loss-bearing forward/recompute/backward and
   peak allocated/reserved memory. Decompose this into a same-provider bare/direct-versus-wrapped
   measurement for model/package integration overhead and a separate candidate-versus-untouched-
   default end-to-end vector.
8. Produce an immutable model handoff for orchestration.

Gate 1 requires full declared-tensor byte equality, exact count and first mismatch. Gate 2 is a
coarse semantic-fidelity gate across different backends: its admission verdict is the conjunction of
predeclared mean-absolute-difference and cosine-similarity thresholds over the complete declared
comparison population. Loss, top-k agreement, route overlap, relative L2, percentiles and maxima are
supporting diagnostics unless a separate structural contract requires them. Record and localize
maxima, but never let a maximum independently veto or admit Gate 2. Structural mask/route/formula
violations and non-finite values remain hard failures outside that maximum policy. Freeze the model-
specific envelope when possible; if the user revises it after seeing evidence, preserve both policy
versions and state that provenance explicitly.

Model Gate 3 requires the candidate-versus-untouched-default end-to-end comparison
under the default's native compiler and CUDA Graph strategy. Never disable/downgrade
default Inductor, graph mode, custom-op selection, automatic capture buckets or native
optimizations merely to match the candidate. Match workload, resources and actual cache
work. A restricted-default run is a separately labelled ablation, never a main Gate3 pass.
If native-default evidence is absent or the main comparator was degraded, Gate3 is not
passed; preserve the raw data and record the invalid comparator explicitly. User-defined
performance acceptance is not overridden by a favorable wrapper diagnostic.

Keep the same-provider bare/direct-versus-wrapped measurement separate for package and
integration overhead. It does not replace model native-default performance. If no honest
bare path exists, report wrapper increment as `not_measured`; do not infer it by subtracting
unmatched executions. Inductor fusion (`VLLM_COMPILE`, `mode=3`) and CUDA Graph replay
(`FULL_AND_PIECEWISE`) are orthogonal and BOTH are required by default for every vLLM invariant
model integration. CUDA Graph replay itself preserves arithmetic; never disable graphs or
downgrade to `mode=0` (`CompilationMode.NONE`) or `FULL_DECODE_ONLY` as an invariance workaround.
Register every `0-ULP` arithmetic region as an opaque `torch.library.custom_op` / `splitting_ops`
boundary and localize any numerical drift to compiler lowering, operator/input or state plumbing.

For decode performance, freeze request concurrency, per-request context, output length, cache-hit
state and timing window before comparing token rates. Report a real rollout-distribution workload
and one or more fixed-context points separately. A lower aggregate rate at longer context or lower
concurrency is not a regression; the matched candidate/default ratio and the context-dependent
crossover answer different questions. Verify resolved compiler policy and graph-launch evidence in
the worker before calling a route eager, compiled or captured.

For multimodal localization, close exact earlier boundaries and subdivide only the first failure:
processed media/positions/masks → patch projection → vision blocks → pool/projector → modality merge
→ decoder layers → logits → selected logprob. Treat eager and production compiled/graph execution as
separate coverage routes, but do not name CUDA Graph replay as a numerical cause: first identify any
compiler-selected/lowered operator, dtype, shape, input or launch-sequence change. Likewise, do not
name FSDP communication as a numerical cause when gathered Parameter/data bytes and the forward
route are unchanged. Cross modality visibility with every instantiated attention variant: proving a
sliding layer received the correct range does not prove a later full-attention layer received it.
Capture metadata at construction and kernel-launch boundaries when an adapter can mutate it.

Model-visible derived state and ambient execution policy belong in this route inventory: production
sleep level, non-persistent/rebuilt constants, autocast-protected FP32 boundaries, compiler custom-op
policy, cache state, and actual spawned-worker provider hits. A direct-load pass does not qualify a
published/woken live model, and a Python hook that never fires under cache/graph/direct-provider
execution is not observation evidence.

## Handoff

Promote only an immutable `model` record naming checkpoint/support manifest, every provider state,
operator/kernel parents, installed wheel/artifact and critical-file digests, exact D-P-F edges,
default-fidelity envelope, matched model resources and artifacts. Report registration, Gate 1, Gate
2 and Gate 3 separately. Lead with the implementation/run entrypoint to reuse, settled scoped
conclusions, known debt and the first uncovered system edge. A `diagnostic`, failed, incomplete, or
runtime-provenance-mismatched model record cannot be handed to system/RL as model-qualified to finish
Gate 1 with a larger allocation. Keep any user-requested bounded diagnostic explicitly scoped; its
existence does not promote missing parent gates. Never turn
initialization, rollout-only equality, zero-attention probes or isolated kernels into train-rollout
consistency.
