# vLLM patch series

Target: public vLLM `v0.35.0`, revision
`4cc0dd4cb95e7cbe783e2532778520cfda95b914`.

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
override, and the Torch 2.13/2.14 standalone-cache lifecycle seams are not reachable
from `vllm.general_plugins` in vLLM `0.35.0`. Earlier patches `0002` (legacy
`FusedMoE` alias) and `0003` (retired `BATCH_INVARIANT_QWEN35_GDN_MATERIALIZED_PREFILL`
seam) were removed in the `v0.32.0` / VeRL `0.9.1` upgrade. Starting in `v0.35.0`,
upstream retired the legacy V1 sampler (`vllm/v1/sample/sampler.py` and
`TopKTopPSampler` in `vllm/v1/sample/ops/topk_topp_sampler.py`), routing all
GPU sampling and prompt logprobs through `vllm/v1/worker/gpu/sample/logprob.py`,
replaced `CompilerInterface.compute_hash` with `compile_factors`, and converted
`set_functorch_config(use_aot_compile)` into a context manager.

| File | Retained responsibility |
| --- | --- |
| `vllm/compilation/backends.py` | Apply the requested Inductor, Functorch (`set_functorch_config(self.compiler.use_aot_compile)` context manager), and libdevice settings before both standalone cache lookup and compilation; an exact stale FX-graph miss recompiles that artifact instead of aborting engine startup. |
| `vllm/compilation/compiler_interface.py` | Version the standalone cache lifecycle via `compile_factors`, isolate nested AOT/Inductor entries under the matching vLLM cache key unconditionally when caching is enabled (including `use_aot_compile=True`), and collapse only repeated copies of one identical Torch 2.13/2.14 AOT key; distinct nested artifacts still fail closed. |
| `vllm/model_executor/models/gemma4.py` | Expose construction-time `PluggableLayer` providers for `gemma4_mlp`, `gemma4_router`, `gemma4_attention`, and `gemma4_decoder_layer`. |
| `vllm/model_executor/models/gemma4_mm.py` | Expose construction-time replacement of `gemma4_conditional_generation`. |
| `vllm/multimodal/processing/context.py` | Preserve explicitly requested FP32 processor fields before the plugin receives them. |
| `vllm/v1/worker/gpu/sample/logprob.py` | Selected sparse logprobs on the exact-candidate DAG (now the single V2 GPU sampler/prompt-logprob path after upstream retirement of `vllm/v1/sample/sampler.py` and `TopKTopPSampler`). |

Global RMSNorm mutation, generic `batch_invariant.py` dispatch, Gemma-family
config rewriting, and architecture-converter changes were deliberately
removed after audit. Weightless RMSNorm state is plugin-local, and both
attention classes use vLLM's public `CUSTOM` third-party marker. Delete
individual hunks as equivalent supported extension points land upstream; the
plugin remains the owner of model and operator code.
