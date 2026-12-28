<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# Invariant Kernel Agent Skills

Six skills covering bitwise train-rollout invariance work, from device
arithmetic up to engine frontends, model qualification, kernel benchmarking,
and repository code review. They are written for an agent but read as ordinary
methodology; nothing here is specific to one model or to a single repository's
directory layout.

| Skill | Owns |
| --- | --- |
| [`optimize-invariant-kernels`](optimize-invariant-kernels/SKILL.md) | Device arithmetic: CUDA, CuTe, Triton, FlashInfer. Exactness and fidelity gates, kernel-boundary performance, kernel-to-RL codesign. |
| [`author-cute-sm100-kernels`](author-cute-sm100-kernels/SKILL.md) | SM100 CuTe DSL and CUTLASS Python specifically: physical schedules, TMA, TMEM, clusters, warp specialization, 2-CTA topology. |
| [`benchmark-invariant-kernels`](benchmark-invariant-kernels/SKILL.md) | Kernel-boundary campaigns against open-source baselines: coverage, matched work, validated cold-L2 graph-difference timing, controls, contention rejection and reporting. |
| [`integrate-invariant-operators`](integrate-invariant-operators/SKILL.md) | Engine frontends when arithmetic is unchanged: paged and FSDP operators, packed and tile mappings, backward and state, compiler and graph behavior. |
| [`integrate-invariant-model`](integrate-invariant-model/SKILL.md) | Model semantics and complete prefill/decode/forward fidelity against an official checkpoint. |
| [`review-invariant-repo`](review-invariant-repo/SKILL.md) | Three-layer repository code review: automated CPU machine-gate pass, semantic audit of machine blindspots (`0-ULP`/Graph/PDL hazards, cross-stack reuse, bug-fix-to-tests closure, dead code and doc currency), and standardized P0/P1/P2 verdicts. |

## Scope

They assume the vLLM plus VeRL/VeOmni plus FSDP stack. The reasoning transfers -
how to freeze an arithmetic boundary, what separates an exactness gate from a
fidelity gate, why a kernel speedup is not a system result, when evidence stops
being valid - but the concrete route matrices, lifecycle stages and API names
do not. Read them as a worked method for that stack rather than a universal
one.

## What the consuming repository has to provide

The skills repeatedly send you to read a **model ledger**, **linked operator and
model handoffs**, a **plan or worklog**, a **repository evidence index**, and
the **repository instructions**. Those are roles your repository supplies, not
files shipped here:

- a durable per-model record of what was qualified, against which candidate,
  and under which limits;
- the immutable raw artifacts a claim rests on, addressable by digest;
- a shared coordination record with owner, scope and current state, so two
  contributors do not duplicate the same work or contend on the same hardware;
- whatever local instructions bound scope, environment and reporting.

Substitute your own. The skills still apply without them, but nothing will then
stop a settled conclusion from being rediscovered, or a stale summary from
outliving the artifact it summarized - which is most of what these skills exist
to prevent.

Hardware ownership is deliberately absent. How GPUs are shared on a host is a
local policy; it is not part of this method.
