# vLLM patch series

Target: public vLLM `v0.32.0`, revision
`5df63a7203cdb9328d824a27b682e77c7b9928be`.

The Gemma 4 implementations, native packed-QKV projections, invariant operators, and
attention backends belong to the out-of-tree plugin. This series contains only
the missing construction, selected-logprob, processor, and compile-cache
extension seams required to install those implementations.

Native QKV packing remains model/plugin ownership; these compatibility patches
do not implement projection arithmetic or HF/FSDP packed state. Internal URLs,
debug telemetry and production-only monitoring are excluded.

Check this series against a clean checkout before applying it:

```bash
python tools/release/check_patch_series.py --series vllm --source /path/to/clean/vllm
```

`0001-Add-Gemma4-plugin-compatibility-seams.patch` exists because Gemma 4
submodules, selected-logprob arithmetic, the field-scoped processor dtype
override, and the Torch 2.13 standalone-cache lifecycle seams are not reachable
from `vllm.general_plugins` in vLLM `0.32.0`. Earlier patches `0002` (legacy
`FusedMoE` alias) and `0003` (retired `BATCH_INVARIANT_QWEN35_GDN_MATERIALIZED_PREFILL`
seam) were removed in the `v0.32.0` / VeRL `0.9.1` upgrade; vLLM `0.32.0` also
inlined `Gemma4MoE` into `Gemma4DecoderLayer` and natively maps split-K `k_proj`
weights onto `qkv_proj` via `_gemma4_layer_weights_mapper`.

| File | Retained responsibility |
| --- | --- |
| `vllm/compilation/backends.py` | Apply the requested Inductor, Functorch, and libdevice settings before both standalone cache lookup and compilation; an exact stale FX-graph miss recompiles that artifact instead of aborting engine startup. |
| `vllm/compilation/compiler_interface.py` | Version the standalone cache lifecycle, isolate nested AOT/Inductor entries under the matching vLLM cache key, and collapse only repeated copies of one identical Torch 2.13 AOT key; distinct nested artifacts still fail closed. |
| `vllm/model_executor/models/gemma4.py` | Expose construction-time `PluggableLayer` providers for `gemma4_mlp`, `gemma4_router`, `gemma4_attention`, and `gemma4_decoder_layer`. |
| `vllm/model_executor/models/gemma4_mm.py` | Expose construction-time replacement of `gemma4_conditional_generation`. |
| `vllm/multimodal/processing/context.py` | Preserve explicitly requested FP32 processor fields before the plugin receives them. |
| `vllm/v1/sample/ops/topk_topp_sampler.py` | Processed-random logprobs on the fixed DAG for an already activated exact candidate. |
| `vllm/v1/sample/sampler.py` | Legacy/full logprobs on the same exact-candidate DAG. |
| `vllm/v1/worker/gpu/sample/logprob.py` | Selected sparse logprobs on the same exact-candidate DAG. |

Global RMSNorm mutation, generic `batch_invariant.py` dispatch, Gemma-family
config rewriting, and architecture-converter changes were deliberately
removed after audit. Weightless RMSNorm state is plugin-local, and both
attention classes use vLLM's public `CUSTOM` third-party marker. Delete
individual hunks as equivalent supported extension points land upstream; the
plugin remains the owner of model and operator code.
