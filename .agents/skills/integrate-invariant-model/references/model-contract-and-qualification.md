<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Model arithmetic contract and qualification

Use this reference to inventory a model's arithmetic and turn isolated invariant operators into a
train-rollout consistency claim.

## Build an operator inventory

Trace the real forward and record every operation that can affect the compared token. Group by
arithmetic family rather than Python module name:

| Family | Contract to record | High-value checks |
| --- | --- | --- |
| Embedding/input | scaling, modality merge, cast, position construction | text-only and real media handoff |
| Norm | reduction axis/order/dtype, epsilon, inverse-root form, affine/cast | target first/last under packed rows |
| RoPE/position | frequency source, trig dtype, scaling, layout | position and layer-type boundaries |
| Flat GEMM | each `(K,N)`, packed slices, bias/epilogue | D/P/F M matrix, multiple seeds |
| Attention | head/KV shapes, mask/SWA, Q packing, split/merge, LSE/store | D-P plus batch, pages, tails, graph |
| Dense MLP | packed/separate projections, activation approximation, multiply order | packed projection slice and final MLP |
| MoE router | norm/projection, softmax, ties, ordered top-k, scale/renorm | exact logits, identities, slots, weights |
| MoE experts | pack order, grouped GEMMs, activation, route-weight point, combine | real imbalance, empty experts, fixed slots |
| Output | final norm, tied LM head, softcap, suppression/processors, logits dtype, logprob selection | raw/processed logits, selected-logprob bits, emitted ID |

Inventory layer variants separately. One passing sliding-attention layer does not prove a global
attention layer with different head dimensions; one dense layer does not prove an MoE block.

## Preserve formulas, not labels

Two implementations both named RMSNorm, GELU, RoPE, or top-k can differ bitwise. Keep exact:

- promotion and cast-back points;
- epsilon placement and inverse-square-root expression;
- activation approximation (`tanh`, `erf`, exact, fused epilogue);
- left-to-right reductions and slot order;
- scale placement before or after normalization/activation;
- stable tie-breaking by expert ID;
- residual and softcap order.

For MoE, invariance is a complete-operator property. A batch-invariant expert GEMM is insufficient
if router ties, sorting, packing, routing-weight multiplication, or expert combine changes. Avoid
floating-point `index_add_`/atomics for the final top-k reduction; restore ordered top-k slots and
reduce them in an explicit fixed order.

## Define the comparison graph

Every level needs three non-substitutable gates with fixed names and numbering.

**Gate 1, candidate invariance**, compares the same target token across:

- D alone versus D with unrelated requests and different physical positions/pages;
- P alone versus P with unrelated packed sequences and microbatch/tail shapes;
- F alone versus F with unrelated packed training tokens;
- D versus the corresponding P token boundary;
- rollout P versus loss-bearing F;
- rollout D versus F when the production workflow uses that boundary.

**Gate 2, default fidelity**, compares candidate prefill with untouched default/native prefill at
identical logical inputs, weights, positions, masks, and one frozen physical layout/history. Default
prefill need not itself be batch or P/D invariant, so this gate uses boundary-appropriate numerical
metrics and thresholds frozen before candidate tuning; it is normally not bitwise. When an
independent model oracle exists, require the candidate not to widen the established default-to-model
error envelope. This catches candidate paths that are bitwise self-consistent but implement the same
wrong formula.

**Gate 3, performance and resources diagnostic**, primarily compares the same inherited providers,
inputs, graph policy, and lifecycle through bare/direct and wrapped model/package paths. Separately
report the matched candidate-versus-untouched-default end-to-end vector, raw samples, reference-line
observations, and memory/workspace. The E2E vector includes provider differences and cannot diagnose
wrapper overhead. If no honest same-provider bare control exists, wrapper increment and wrapper
pathology remain `not_measured`. Gate 3 cannot compensate for Gate 1 or Gate 2.

Hold target input bytes, weights, positions, masks, and logical KV contents fixed. Disable dropout
and factor out explicitly stochastic training behavior. Vary distractor content, target first/last
position, batch composition, packed offset, sequence lengths, KV page placement, and MoE route
histogram.

Make the batch matrix row-complete: each distinct B=n row needs its own B=1 oracle and at least one
order permutation. D-versus-P equality within B=n is a separate edge and cannot prove that either
endpoint retained its B=1 arithmetic topology. For stateful or cached execution, first qualify the
uncached arithmetic edge with distinct inputs, then add production cache and mixed-schedule coverage.

For Gate 2 full-model default-prefill comparison, teacher-force the same token history. Do not compare two
free-running generations after their first token divergence and call the later tensor differences a
model error. Use the conjunction of mean absolute difference and cosine similarity over the complete
declared population as the primary coarse semantic verdict across different backends, with thresholds
frozen before tuning. Report relative L2, loss, top-token agreement and route overlap as supporting
semantic diagnostics. Also report hidden/logit/selected-logprob maxima with their locations and per-
token/row maxima for diagnosis, but never include a maximum in the Gate 2 pass/fail predicate. A
structural mask/route/formula error or non-finite result still fails independently of favorable
aggregates.

Use multiple seeds and boundary shapes. A single random case can miss router ties or a backend
tactic switch.

### Freeze the model-input history

For chat and multimodal models, teacher forcing begins before `input_ids`. Freeze the dataset row
and media digest, all message roles and the exact system prompt, chat-template/processor revisions,
raw rollout placeholder representation, expanded training representation, exact token IDs,
positions, modality ranges, response boundary/EOS and valid-token mask. Record processed media
tensors and dtypes at the vision input and decoder merge boundaries.

Engine-specific prompt objects may differ because each frontend owns different processing stages.
Require semantic identity at the boundary they feed to the model, and reject double expansion,
early dtype casts, truncation, or changed system prompts. A text-only long-history pass is a useful
language control but does not qualify the vision processor/encoder or multimodal mask route.

At the model output, freeze every postprocessor and decision policy used by the workload. Raw tensor
equality does not imply processed-output equality when a consumer masks, suppresses, clamps,
normalizes, gathers, samples, or decodes differently. Compare the applicable raw, processed,
selected and externally visible boundaries separately, and require every consumer to implement the
same model-visible policy.

## Localize before full E2E

Install temporary observation hooks or a comparison harness at semantically meaningful boundaries:

1. input embeddings/modality merge;
2. each pre-norm output;
3. Q/K/V projections and RoPE;
4. attention output before/after O projection;
5. router logits, ordered expert IDs, and weights;
6. expert gate/up, activation product, down output, and combined MoE output;
7. dense/MoE residual output per layer;
8. final norm, logits, selected logprobs.

For the candidate-invariance graph, compare bytes and stop at the first divergence. A later equal
tensor does not erase an earlier contract violation. For candidate-versus-default semantic
localization, use the frozen numerical metrics at each boundary and identify the first material
increase. Remove or gate heavy hooks after qualification.

A real-weight zero-attention probe is useful to qualify non-attention propagation through all
layers, but its claim must remain explicitly non-attention. Likewise, kernel-lab equality does not
prove wrapper, packing, graph, or FSDP integration.

### Prove the installed model-composition bytes

Model qualification consumes an executable release, not a repository intention. Before loading the
official checkpoint, identify the exact interpreter and inspect imports from inside the same runtime
used by the candidate. Record and verify:

- immutable wheel or package-artifact SHA256 and the source revision it claims;
- imported absolute path and SHA256 for each model-critical Python module selected by the
  instantiated graph;
- the build-manifest expected hash for each of those files, derived from the pinned source revision;
- required ABI/provider symbols and an execution route hit.

The critical set is model-derived. It normally includes the checkpoint model implementation,
processor/modality frontend, runner or scheduler code that constructs masks/positions/metadata,
each selected attention/backend frontend, HF/FSDP preparation adapter, and shared provider
entrypoint. Hashing only a package `__init__.py`, checking a version string, or finding a symbol does
not establish these bytes. Invoke the shared `runtime_provenance.py` helper for the concrete modules
and compare its file hashes with the release manifest; when Ray/containers can differ, repeat inside
the worker rather than trusting the driver.

Resolve absent or different path/hash/revision relations before expensive Gate 1 work. A reinstall
or wheel digest change requires a new installation/candidate identity, even if the normalized
distribution version is identical. Preserve old artifacts. A verified relocation/repackaging record
may establish unchanged relevant payload, ABI, provider and policy and retain scoped parent evidence;
otherwise invalidate the affected model/RL coverage. Neither silently reuse the old manifest nor
automatically rerun numerical gates solely because an installation path or archive digest changed.

## Kernel and operator handoff

For flat GEMM, attention, or fused/grouped MoE device arithmetic, use
`$optimize-invariant-kernels`. Give it the relevant model-derived formula and comparison edges.
Require it to return:

- exact support envelope and fail-closed dispatch;
- recorded bit-sensitive kernel parameters and the selected P/D/F specializations;
- multi-seed target-row/kernel evidence and negative controls;
- the fixed-shape candidate-prefill/default-prefill semantic result and the candidate P/D/F exact
  result;
- device resource, feasibility, and kernel-boundary performance evidence.

Do not require literally one kernel binary. Require identical observable arithmetic for the target
row/token. Tile size, cluster shape, split strategy, output scheduling, and phase-specific
specializations are adjustable kernel choices rather than model contracts. They may differ after
exact tests show each selected path preserves the model-derived contract.

After the forward arithmetic is selected, use `$integrate-invariant-operators` to build and qualify
the rollout and training frontends. That skill owns physical-layout translation such as paged versus
contiguous KV, packed-Parameter and FSDP mappings, thin autograd wrappers, workspace and launch
plumbing, complete-operator latency, and recompute behavior. Do not require the rollout and trainer
to share a cache allocator, scheduler, wrapper, or backward implementation.

FSDP all-gather and KV-cache paging are not numerical causes when they preserve parameter/data bytes,
logical order, masks, positions, and the selected kernel route. They remain orchestration and
performance boundaries and must be tested there. An adapter becomes numerically relevant when it
casts, compresses, reorders, changes visibility, or selects a different arithmetic path.

CUDA Graph replay is likewise not a numerical cause when it replays the same launch sequence over
the same logical inputs and buffers. If eager and a compiled/graph route differ, split compilation
from capture/replay and inspect the first changed operator selection, compiler lowering/fusion,
dtype, shape, workspace state, or launch parameters. Attribute the mismatch to that concrete change,
not to “Graph.” Never spend the numerical search budget on Graph replay or FSDP collectives without
evidence that one of these arithmetic inputs/routes changed.

### Operator-to-model admission

Accept an operator candidate only when its handoff identifies immutable kernel and frontend
revisions, the concrete checkpoint-derived provider slot, both operator correctness gates, route
assertions, backward/state-dict/optimizer/FSDP status where applicable, complete-op time and memory,
runtime provenance, fixed inputs, artifacts, and exclusions. The default control must remain
reproducible; a candidate that globally overwrote it without a fresh-process baseline is not ready
for model semantic A/B.

Model promotion requires the complete instantiated provider inventory, including modality
processors/encoders/projectors and merge/mask paths. Mark missing coverage `not_tested` and block
promotion. Rollout-only P/D and B1/Bn equality plus approximate native-HF proximity is not a
candidate D/P/F result, even when the test uses a real dataset row.

Key visibility/mask providers by both modality semantics and layer/backend variant. For an
alternating sliding/full graph, observe the real range at both metadata construction and execution
for each variant; an exact early sliding layer cannot promote unobserved later full layers. The
official-checkpoint full-sequence selected-logprob comparison remains the final conjunctive check.

Once admitted, stop expanding synthetic operator coverage unless the model comparison finds a new
shape. The next evidence is an official-checkpoint comparison: candidate versus itself for Gate 1
exact D-P-F/batch edges; untouched default versus candidate for Gate 2 numerical fidelity; and for
Gate 3, same-provider bare/direct versus wrapped integration overhead plus a separate matched
untouched-default/candidate end-to-end vector. These are different comparisons and should produce
different artifact sections. Record the wrapper comparison `not_measured` with a reason when no
honest bare control exists.

## Final acceptance

Registration passes only construction and weight identity. Model-semantic qualification passes
only when the official checkpoint passes the frozen same-history candidate-prefill/default-prefill
semantic gate. Kernel qualification passes only its declared device arithmetic and shape envelope.
Operator qualification additionally proves frontend mapping, its own semantic-prefill gate,
candidate P/D/F exactness, backward correctness where applicable, and complete-op cost. Full model
support requires all three levels plus byte-exact candidate D-P-F edges under the actual rollout and
FSDP wrappers. A pass at one level cannot substitute for either gate at another level.

Record raw commands/artifacts and a concise support table. Every pass statement must include model
revision, dtype, GPU/topology, modality, graph mode, batch/sequence envelope, and excluded behavior.
