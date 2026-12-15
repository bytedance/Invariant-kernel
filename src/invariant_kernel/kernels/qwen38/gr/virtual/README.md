<!-- Copyright (c) 2026 ByteDance Ltd. and/or its affiliates -->
<!-- SPDX-License-Identifier: MIT -->

# GR virtual split-K

`gr_gemm(x, weight, out)` supplies one fixed S10 arithmetic family for the GR
long-K projections. Small M uses the installed Quack SEPARATE producer/reducer;
large M uses the repository's virtual kernel with no global partial buffer.
The Qwen3.8 GR rollout and HF adapters consume this family through the shared
`qwen38_gr_linear` dispatcher. No Gemma 4 provider consumes it.

The BF16 SM100 ABI is X[M,10240], W[N,10240], Y[M,N], N in {4,320,336}.
All tensors have contiguous K/N elements and 16-byte-aligned rows; N4 output
therefore needs stride 8 BF16 elements. The caller owns output allocation:

```python
import torch
from invariant_kernel.kernels.qwen38.gr.virtual import gr_gemm

m, n = x.shape[0], weight.shape[0]
out = torch.empty_strided(
    (m, n), (((n + 7) // 8) * 8, 1), device=x.device, dtype=torch.bfloat16
)
gr_gemm(x, weight, out)
```

This is a forward-only arithmetic entry point. The GR dispatcher owns its
native ATen VJP and output-stride handling; small-M workspace follows the
invocation/Graph pool. Complete model and multi-rank lifecycle remain separate
qualification boundaries. Warm the needed routes before capture. The normal
virtual route has no allocator-owned scratch.

For each output element, region s computes a fresh FP32 UMMA partial over
K=[1024s,1024(s+1)). Each partial uses the inherited increasing K16 instruction
order. G0=P0; Gs=FP32(G{s-1}+Ps); only G9 is cast to BF16. Physical tile changes
and explicit/virtual dispatch retain this same program.

The virtual realization preserves the pinned Quack/official CuTe architecture:
continuous asynchronous A/B TMA pipeline, warp-specialized UMMA, two TMEM
accumulator slots, full/empty barriers, and asynchronous epilogue TMA stores.
The MMA warp commits an accumulator slot once per K1024 region. Four epilogue
warps read that slot, fold it into a register prefix, fence and release it.
This can overlap with MMA in the other slot; the A/B pipeline is not restarted
at the region boundary. Final output stores use the inherited epilogue pipeline.

`virtual_gemm(...)` exposes direct physical configurations for diagnostics.
Its optional FP32 `debug[2,10,M,N]` records actual partials and prefixes; it is a
separate, untimed specialization. Experimental stage/subtile/unroll controls
are search variables, not separately admitted operator routes.

The final selected policies and benchmark results live in
[Qwen3.8 implementation](../../../../../../docs/implementation/qwen38.md) and
[Qwen3.8 kernel benchmarks](../../../../../../docs/benchmarks/qwen38/kernel.md),
and the reproducible kernel benchmark suite is driven via
[`tools/kernel_benchmark/campaigns/qwen38.toml`](../../../../../../tools/kernel_benchmark/campaigns/qwen38.toml).

Use the recorded Qwen3.8 runtime/source identity and an exclusively owned visible
B200 for comparisons. Kernel benchmarks qualify the kernel only; they admit no model.
[PROVENANCE.md](PROVENANCE.md) records the source mechanisms and licensing.
