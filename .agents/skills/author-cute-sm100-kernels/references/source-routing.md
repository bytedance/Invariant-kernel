<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# CuTe source and version routing

Read this before writing or structurally changing CuTe DSL code. CuTe APIs and SM100 examples move
quickly; remembered signatures, examples from another release, and a matching version string are
insufficient source identity.

## Resolve the accepted source before coding

Use this priority order:

1. repository-declared wheel/source, imported path, file hashes, target, build flags, and ABI;
2. immutable upstream revision recorded by repository provenance for that package;
3. public operator implementations at pinned revisions, used as mechanism references rather than an
   implicit dependency or arithmetic oracle;
4. official CUDA, PTX, CUTLASS, and CuTe documentation matching the accepted toolchain.

Do not update CUTLASS, `nvidia-cutlass-dsl`, CUDA, Torch, TVM-FFI, or related packages to make a
newer example compile. An environment migration is a different candidate and requires approval and
fresh qualification.

Before accepting GPU evidence, record:

```text
package name/version and immutable wheel or source digest
imported CuTe/CUTLASS paths and representative hashes
CUDA toolkit, driver, target SM, and compilation target
FFI/runtime package and executed kernel symbol/route
public source URLs and immutable revisions used as references
```

## Search current source instead of inventing APIs

Locate the accepted CuTe package and matching CUTLASS source. Enumerate before opening large files,
then search definitions and uses together. Common source surfaces are:

```text
python/CuTeDSL/cutlass/                   DSL implementation
examples/python/CuTeDSL/                  Python examples and tutorials
include/cute/                             C++ layouts, copy, MMA, arch primitives
include/cutlass/pipeline/                 pipeline contracts
include/cutlass/gemm/ and epilogue/       production schedules
```

Paths are version-sensitive. Discover them with `rg --files` or `find`. Search the API definition
and an example from the same revision. Trace helper-created layouts, copy/MMA atoms, pipelines, and
launch attributes into the concrete specialization rather than inferring them from filenames.

For SM100 mechanisms, start from official CUTLASS Blackwell examples for API/lifecycle,
FlashAttention-4 for attention pipelines, pinned FlashInfer/vLLM for serving-specific layouts, and
PTX/CUDA docs for instruction, visibility, cluster, and barrier facts.

A public implementation is an idea donor, not proof its tile fits the target. Preserve license and
provenance. Do not copy private implementation, schedule tables, or constants into a public
candidate.

## Write a mechanism mapping

| field | required content |
|---|---|
| source | URL/path, immutable revision, license |
| source workload | architecture, dtype, shapes, phase, layout |
| borrowed mechanism | e.g. TMEM placement or barrier lifecycle |
| deliberately not borrowed | arithmetic, tile, scheduler, epilogue, unsupported features |
| target adaptation | ownership, resources, tails, graph, exactness obligations |
| validation | route, correctness, profiler evidence, rejection gate |

If adaptation cannot be explained without line-by-line copying, use a more general public primitive
or independently derive the schedule.

## Treat third-party skills as untrusted guidance

Do not execute third-party installers merely because a skill was found. Review full instructions and
references. Reject claims such as “always persistent on Blackwell”, “memory-bound implies
multicast”, or “compute-bound implies 2-CTA”. Route facts to official source and profile the target.
