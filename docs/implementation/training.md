# Hugging Face, VeRL and FSDP integration

Pure Hugging Face Transformers model operator patches live under
`src/invariant_kernel/integrations/transformers/`, VeRL/FSDP training and
orchestration patches live under `src/invariant_kernel/integrations/verl/`,
and VeOmni FSDP2 adapters live under `src/invariant_kernel/integrations/veomni/`
(per Decision 0015);
there is no separate training framework. All six supported models (Gemma 4,
Qwen3.5, Qwen3.8, Qwen4-35B-A3B, GLM-5.3, and Inkling-2-Small) follow this shared upstream-patch architecture, while model-forward
results remain distinct from complete training-lifecycle qualification.

Measured training and RL results live in
[`docs/benchmarks/`](../benchmarks/README.md) and
[`experiments/`](../../experiments/README.md), and tested support boundaries live
in [`docs/limitations.md`](../limitations.md). The tests named here are CPU
contracts; the tools and GPU test tiers reproduce bounded operator and FSDP checks.

## State and output contracts

- Keep official split Q/K/V Parameters and checkpoint keys. Native FSDP and the
  optimizer retain ownership; inference packing never creates training state.
- Q35's 30 FP32 `A_log` Parameters use native FSDP parameter groups with their
  original FP32 materialization. The construction seam checks Torch's pinned
  signature and restores the callable after construction, including exceptions.
  Device-only moves delegate to native movement without snapshotting FSDP storage.
- Publication preserves those exact FP32 `A_log` bytes through the real VeRL
  exporter. Its short-lived export hook is removed before lazy iteration.
  Other tensors keep upstream BF16 export; unsupported LoRA/QAT and incorrect
  inventory fail closed. There are no extra gradient collectives or shadow weights.
- Dense/right-padded batches are the default input contract. At the operator and
  `fully_shard` FSDP2 boundary, sequence packing (`use_remove_padding`) is
  implemented and tested for Qwen3.5, Qwen3.8, and Gemma 4 SM100 text training
  per decision 0010:
  - Qwen3.5: `integrations/transformers/_packed_row_metadata.py`,
    `integrations/transformers/qwen3_5/row_metadata.py`,
    `integrations/verl/qwen3_5/patches/{fsdp,output_policy}.py`,
    `kernels/gdn/chunk_synced.py`, and `kernels/gdn/fla_backward.py`
    (`tests/trainer/test_qwen35_sequence_packing.py`), preserving logical position-0 reduction
    origins across SM100 Causal-WY `C=64` (legacy CPR off-SM100) GDN and FA4 regions.
  - Qwen3.8: `integrations/transformers/qwen3_8/{row_metadata,ple,qsa_backward,attention}.py`,
    `integrations/verl/qwen3_8/{output_policy,fsdp,rl,rl_contract}.py`,
    and `kernels/qwen38/qsa/contiguous.py`
    (`tests/trainer/test_qwen38_sequence_packing.py`), preserving logical block-0 QSA
    pre-indexing, global route offset shifting, PLE n-gram/dilated-conv isolation,
    and jagged packed log-prob outputs.
  - Gemma 4 (SM100 causal text):
    `integrations/transformers/gemma4/{invariant_attention,row_metadata,attention}.py` and
    `integrations/verl/gemma4/patches/{fsdp,output}.py` (`tests/trainer/test_gemma4_sequence_packing.py`),
    routing Global FA4 `D=512` and SWA `D=256` varlen `cu_seqlens` without `O(T^2)`
    dense masks per decision 0014;
    legacy `triton` attention packing remains rejected
    (`validate_gemma4_triton_sequence_packing_compatibility`).
  End-to-end VeRL RL `use_remove_padding` certification awaits its Stage 4 Gate 1
  artifact on disk.
- Q35 zero-centered RMSNorm backward (`_ZeroCenteredNorm.backward` in
  `integrations/transformers/qwen3_5/modeling.py`) dispatches on SM100 to the shared
  `kernels/common/rms_norm.py:sm100_rms_norm_backward` (`zero_centered=True`).
- Output normalization follows the rollout's actual distribution. The Gemma HF
  selected-logprob adapter suppresses the two multimodal placeholder IDs,
  258880 (`<|image|>`) and 258884 (`<|video|>`), which carry no mass in the
  rollout's selected log-probabilities; normalizing over them made the HF
  denominator heavier and produced one-ULP differences
  (`tests/trainer/test_gemma4_logprob_policy.py`). Q35/Q38 retain their own
  vocabulary/vision-token policies. These policies must not be copied between
  model families.
- MoE and QSA save actual forward routes per invocation for native backward.
  The default backward's internal primal and the externally visible invariant
  forward are distinct numerical boundaries.

## Qwen3.5 persistent training precision

Q35 FSDP accepts BF16 or FP32 persistent Parameters independently of its required
BF16 forward materialization and FP32 gradient reduction. An unspecified actor
storage dtype follows native VeRL's FP32 default; explicit historical BF16
configs remain supported. For precision-matched VeOmni comparisons, explicitly
set actor/ref `model_dtype=fp32` and mixed precision `param_dtype=bf16`,
`reduce_dtype=fp32`. Native FSDP then accumulates gradients and native Adam state
in FP32. Load checkpoint FP32 values directly, including GDN norm weights;
BF16 loading followed by promotion would lose initial master-weight bits.
After native model construction, retain the non-persistent vision RoPE cache
in its original BF16 computation dtype; parameter storage must not promote
this buffer.

The existing FP32 A_log computation/export exception remains. Ordinary published
weights still use native BF16 conversion. This changes neither checkpoint keys
nor forward/backward arithmetic. The construction contract, including direct
FP32 loading and the BF16 vision RoPE buffer, is pinned by
`tests/trainer/test_qwen35_fsdp_precision.py`. The sharded precision lifecycle and the
full-RL observations under FP32 storage are internal measurements.

## Lifecycle

Load/refit, native reshard/offload, scratch cleanup, publication, sleep/wake and
checkpoint/resume retain separate tests and ownership. Q35's derived preparation
and caches are invalidated at the existing lifecycle hooks. Scratch cleanup
before rollout wake does not replace the canonical checkpoint state.

The relevant source modules are `verl/_common.py` (`native_fp32_param_groups`),
`qwen3_5/patches/publication.py`, `output_policy.py` and `lifecycle.py`, plus the original Gemma
patch tree. Scope/ABI checks are retained; cleanup does not redesign these seams.

## Evidence

FP32 grouping is covered on CPU by `tests/trainer/test_qwen35_fsdp_precision.py` and on
GPU by `tests/verl/test_e2e_tiny_model_lifecycle.py`. Publication is covered by
`tests/verl/test_qwen35_publication.py`, which drives the actual VeRL exporter. As an internal measurement, a
two-step RL run under runtime `f8733b4b…` compared 800,396 valid selected tokens
exactly. Later Q35 scratch-only and long runs were recorded under their own
runtimes; none qualifies the final optimized wheel's full
backward/optimizer/checkpoint/RL lifecycle by inheritance.

The numerical impact of native-backward primal recomputation remains a distinct
unresolved boundary. This cleanup neither adds a new VJP nor changes acceptance
criteria. Reproduction starts from [`configs/rl/README.md`](../../configs/rl/README.md) and `python -m entry.rl.main`.


## Qwen3.5 native backward and valid-row scoring

The Q35 training candidate keeps invariant forward arithmetic and uses
native FA4/Quack/FLA and SM100 Triton backward providers from the unchanged
pinned environment. Attention saves ungated BF16 output and natural-log FP32
LSE per invocation; MoE saves the actual routing and follows the native BF16
gradient branch order. GDN reconstructs the native prefix/KKT state needed by
its VJP without an extra complete chunk forward (defaulting on SM100 to
`kernels/gdn/sm100_backward.py` backed by native CuTe SM100 kernels in
`kernels/gdn/cute_bwd/` per Decision 0015,
with Triton/FLA fallback off-SM100). Short depthwise conv (`W=4`) defaults on
SM100 to fused CuTe DSL `sm100_causal_conv1d_bwd`
(`src/invariant_kernel/kernels/gdn/causal_conv1d_sm100.py`), retaining the
pinned FLA VJP off-SM100. Official Parameters, optimizer ownership and checkpoint keys
are unchanged.

Gated RMSNorm backward (`native_gated_norm_vjp` in
`integrations/transformers/qwen3_5/native_backward.py` for `swish`, and
`native_sigmoid_norm_vjp` in `integrations/transformers/qwen3_8/native_backward.py` for
`sigmoid`) dispatches on SM100 to the fused Triton kernel
`sm100_gdn_gated_rms_norm_backward`
(`src/invariant_kernel/kernels/gdn/gated_norm_stats.py`) when eligible
(CUDA SM100, BF16 `x`/`gate`/`grad_output`, `D=128`, matching shapes/device,
`swish`/`silu`/`sigmoid` activation). `_sm100_gated_rms_norm_bwd_kernel`
(`BT=64, num_warps=16, num_stages=2`, in-kernel BF16 weight cast, `tl.int64`
row offsets) recomputes native-primal FP32 `rstd` in-register and writes
per-CTA weight-gradient partials reduced deterministically by 4-CTA
`_sm100_reduce_dw_128_kernel`, eliminating both the separate
`_native_gated_rms_rstd_kernel` launch and the `[rows]` FP32 `rstd` tensor
allocation (`32 MiB` at `262K`) while matching FLA's native-primal VJP
(`max_dx=0`, `max_dg=0`, `cos_dw=0.999999`, `0-ULP` changed-input CUDA Graph
replay). Non-SM100 or ineligible calls fall back to the pinned FLA
`layer_norm_gated_bwd` path, which reconstructs only `rstd` via
`native_gated_rms_rstd` once the pinned FLA autotuner has selected a supported
`(BT, num_warps)` configuration for that exact key (its tile and warp count are
part of the numerical contract, because one supported layout has a different
reduction tree) and retains the full native auxiliary forward on cold or
unfamiliar keys.

Text RoPE retains the existing forward and uses a direct BF16 input VJP when
frequency tensors do not require gradients. It saves only cosine and sine,
rounds each gradient product separately as native autograd does, and preserves
the zero-sign behavior of its slice-gradient additions. Requests for frequency
gradients retain the original replay path. The fixed Q35 partial-NeoX geometry
is checked explicitly; no training Parameter or checkpoint key is packed.
The input-gradient grid follows contiguous heads across tokens, with separate
Q and K regions when both are needed. This removes partially occupied K blocks
while retaining the same per-element products and additions.

The selected-logprob first-order derivative has a fused softmax/gradient kernel
for CUDA BF16 and FP32 logits of width 248320. It follows the pinned native
FP32 softmax's per-thread accumulation and warp/block trees, including its
alignment-dependent head and tail order. The selected-entry addition retains
the native scatter-add FTZ behavior, and non-selected zeros preserve their
sign. BF16 inputs are read directly while following the reduction that native
FP32 promotion would use. Higher derivatives retain the differentiable native
expression. Up to 64 rows, a separate max stage and one CTA per logical native
warp expose more parallelism; output CTAs fold the same 32 warp partials. Larger
inputs keep one CTA per row. The temporary partials belong to the invocation,
and relocation across the two schedules is checked bitwise.
The pinned Inductor cannot lower the Gluon kernel directly, so
compiled execution retains the established softmax plus pointwise derivative;
eager execution and CUDA Graph replay use the fusion. Standalone tests in
`tests/kernels/test_qwen35_selected_softmax_backward.py` and
`tests/kernels/test_qwen35_selected_logprob_backward.py` cover native byte equality,
input alignment, strides, masks, signed zero and changed Graph inputs.

`tests/kernels/test_qwen35_gated_norm_stats.py` and
`tests/kernels/test_qwen35_rope_backward.py` cover the numerical schedule, fused SM100
gated-RMSNorm backward parity, changed-input Graph replay and
saved-state/fallback contracts, and `tools/kernel_benchmark/leaves.py`
measures both leaves against stock baselines (the earlier one-off parent-diff and FSDP
probes were retired before the public release). These checks do not admit
the complete model, compiled training graph or RL lifecycle.

Row metadata belongs to one model invocation and is passed through activation
checkpoint recomputation. Internal projections and MoE gather valid rows while
decoder residuals retain dense/right-padded shape. Chunked output scoring calls
the LM-head module through its separate FSDP boundary and retains invariant
GEMM/logprob, vocabulary suppression, temperature rounding and entropy behavior.
It does not enable packed model inputs.

On SM100 a request for entropy or sum-pi-squared stays on the fused
selected-logprob head (Q35, GLM-5.3, and Q38 when every temperature is exactly
1): `kernels/common/logprob/sm100_selected_aux.py` accumulates both metrics in
the exp-sum pass that produces the log-probability denominator, and the joint
VJP adds their gradients in the existing write pass. The selected
log-probabilities keep their bits. The metrics are FP32 values of the
distribution the log-probability uses (FP32 `logit / temperature`), and are
batch- and chunk-invariant within that route; the chunked route computes them from BF16-tempered
logits in BF16, so the two routes agree only to BF16 precision and the metrics
remain outside the byte-exact contract. `fused_aux_metrics=False` on the scoring
request, or `compute_token_logprobs(fused_aux_metrics=False)`, keeps the chunked
route and its values; the VeRL integrations use the default. Q38 picks the route
per request, not per row: a `T = 1` row reports the fused FP32 metrics only while
every row of its request is at `T = 1`, and the chunked BF16 ones otherwise, so its
metrics and their gradients are invariant across same-route requests only;
`fused_aux_metrics=False` makes them independent of the other rows' temperatures.
`tests/kernels/test_sm100_selected_aux.py`
and `tests/trainer/test_fused_head_aux_metrics.py` pin the routing on CPU and
the bits, accuracy and Gate 2 gradients on SM100.

The backward wiring is pinned on CPU by `tests/trainer/test_qwen35_native_backward.py`
and the scoring path by `tests/trainer/test_qwen35_chunked_output.py`. As an internal
measurement, four combined FSDP8 updates preserved all monitored valid
rollout/HF selected probabilities exactly; whole-iteration performance and
resumed lifecycle retain their own acceptance boundary. These Q35 changes do not
qualify Q38 or Gemma by inheritance.


## Qwen3.5 opt-in FP8 W8A8 training and rollout integration

Qwen3.5 supports an opt-in `0-ULP` FP8 W8A8 forward mode (`EP=1`) while keeping master weights,
FSDP2 parameter ownership, checkpoint keys, `A_log` FP32 export, KV cache, and STE backward in
BF16/FP32:

- **Trainer / VeRL wiring:** `src/invariant_kernel/integrations/veomni/verl_qwen3_5_fp8.py`
  registers the opt-in FP8 VeOmni/VeRL entrypoint (selected by `configs/rl/arms/invariant_veomni_fp8.yaml`
  via upstream `VERL_USE_EXTERNAL_MODULES`), enabling `fp8_w8a8=True` in
  `src/invariant_kernel/integrations/veomni/qwen3_5.py` and
  `src/invariant_kernel/integrations/transformers/qwen3_5/modeling.py`. Eligible text linears
  and all 40 MoE layers quantize weights (`128x128`) and activations (`1x128`) to `float8_e4m3fn`
  with SM100 packed `INT32` UE8M0 scales ([MoE](moe.md#opt-in-qwen35-fp8-w8a8-moe-ep1)) and run
  BF16 STE backward directly from forward-saved compact state (`fc1_compact`, `router_logits`,
  shared intermediates) with zero BF16 forward recompute.
- **Rollout synchronization:** vLLM opts in via `additional_config.qwen35_fp8_w8a8=true`
  ([knobs](knobs.md)), holding single-copy fixed-address FP8 buffers (`_InvariantLinear` /
  `_InvariantMoE`) populated by streaming quantization during `load_weights` and in-place RL
  weight publication (preserving CUDA Graph `data_ptr()` stability and KV-cache HBM headroom),
  unpacking packed `INT32` UE8M0 scales back to finite FP32 on `cuda -> cpu` moves.
- **Verification & archives:** Pinned by `tests/kernels/test_fp8_w8a8_sm100.py`,
  `tests/trainer/test_qwen35_fp8_integration.py`, and `tests/vllm/test_qwen35_fp8_vllm.py`;
  B200 Stage 1–3 benchmarks and 100-step Geo3K / DAPO-Math-17k RL runs are archived under
  `experiments/2026-11-30_qwen35_fp8_w8a8_e2e/README.md`,
  `experiments/2026-12-01_qwen35_35b_geo3k_fp8_100step/report.md`,
  `experiments/2026-12-02_qwen35_35b_dapo32k_fp8_100step/report.md`,
  and `experiments/2026-12-02_qwen35_35b_mmr1_rl_fp8_100step/report.md`.

## Qwen3.8 opt-in FP8 W8A8 training and rollout integration

Qwen3.8 mirrors this opt-in FP8 W8A8 forward architecture across VeOmni `FSDP × EP` (`EP in {1, 2, 4, 8}`)
and vLLM `TP4/EP4` rollout ([Qwen3.8 contract](qwen38.md#opt-in-fp8-w8a8-mode)):

- **Trainer / VeRL wiring:** `src/invariant_kernel/integrations/veomni/verl_qwen3_8_fp8.py`
  enables `fp8_w8a8=True` in `integrations/veomni/qwen3_8.py` and
  `integrations/transformers/qwen3_8/{attention,modeling}.py` (selected by
  `configs/rl/models/qwen38.yaml` `invariant_veomni_fp8` and
  `configs/rl/recipes/qwen38_geo3k_8gpu_fp8.yaml`). QSA projections share `1x128` input
  quantization, `o_proj` executes canonical `tp_size`-leaf `qwen38_fp8_fsdp_o_projection_autograd`,
  and MoE uses `qwen38_fp8_complete_moe_forward_with_state` (`EP=1`) or `ep_all2all.py(..., fp8_w8a8=True)`
  (`EP > 1`) with BF16 STE backward while keeping PLE CPU offload, GR, GDN, and shared experts in BF16.
- **Rollout synchronization:** vLLM opts in via `additional_config.qwen38_fp8_w8a8=true` ([knobs](knobs.md)),
  using `integrations/vllm/fp8_weights.py` and `integrations/vllm/qwen3_8/fp8.py` for single-copy
  fixed-address FP8 weights + UE8M0 scales, streaming RL/checkpoint weight updates, and `sleep/wake`
  CPU↔CUDA moves (`tests/vllm/test_qwen38_fp8_vllm.py`, `tests/trainer/test_qwen38_fp8_integration.py`).


## Gemma valid-row output scoring

Gemma's native VeRL dense-input path can score only valid hidden rows in blocks
of 1024 through the original tied LM-head module. It preserves the full 262144
vocabulary, BF16 final softcap and temperature operations, and the existing
selected-logprob provider with Gemma's own two-ID suppression; it does not use
Q35's vocabulary policy. It does not change attention prefill, packing, split
Q/K/V, Parameters, or checkpoint keys. Requested entropy and sum-pi-squared
remain available.

The scoring branch enters the real head hook; output blocks use non-reentrant
checkpointing with explicit hidden and weight inputs. Gemma's tied head is
owned by root FSDP. Decoder mixed precision remains unchanged; native root
`MixedPrecisionPolicy(output_dtype=None)` preserves FP32 selected scores.
Ordinary HF/SFT and distillation calls keep dense output. Per
Decision 0011,
chunked scoring at `DEFAULT_OUTPUT_CHUNK_SIZE = 1024` is enabled unconditionally
(the legacy `BATCH_INVARIANT_GEMMA4_CHUNKED_OUTPUT` and
`BATCH_INVARIANT_GEMMA4_OUTPUT_CHUNK_SIZE` env switches are retired; explicit
Python arguments remain for controlled tests). Other block sizes need their own
measurement. Dense/right-padding (or SM100 text sequence packing at the
operator/FSDP2 boundary), SP1 and the original scoring provider remain required.

`tests/trainer/test_gemma4_chunked_output.py` pins the dense-equivalent scores and
gradients, the head hooks and the FP32 root output on CPU. As an internal
measurement, the complete model's selected logprobs matched the dense parent
bitwise; native entropy under autocast has a small measured reduction
difference and is not claimed bitwise equal.


### Native backward backends selected for Gemma

The complete-expert backward uses the pinned Quack grouped GEMM. It keeps
GELU(tanh), the expert routing saved by the forward, and the routing-weight
multiply after the down projection; the CPU reference path is retained.
The selected-logprob backward uses Torch FP32 softmax, while the forward keeps
its existing invariant reduction. Backward is not required to be bytewise equal
across batches: acceptance checks the mathematical gradient error and the
actual FSDP lifecycle.

Per Decision 0014, Gemma 4 text global and sliding-window layers execute pure causal attention (while `Gemma4ModelWithDummyMediaZeroDependency.forward` and `Gemma4ForConditionalGenerationWithSparseSFTLoss.forward` continue accepting and ignoring `mm_token_type_ids=None`, and the 27-layer ViT vision tower retains bidirectional patch self-attention). For global layers (`D=512, Hq=16, Hkv=2, causal, slide_size=0`), `FlashAttnGQAFunction` in `src/invariant_kernel/kernels/gemma4/attention/training_attention.py` dispatches `kernels/gemma4/attention/bwd_sm100.py:gemma4_d512_backward_sm100` (SM100 2-CTA `tcgen05` GQA backward) across all arbitrary sequence lengths on SM100 — zero-padding `(q, k, v, o, do, lse)` along `N` to `max(256, ceil_128(N))` and slicing `[:N]` when `N < 256` or `N % 128 != 0` — and retains the Triton backward only for non-SM100 or non-standard configurations. For sliding-window layers, default causal training keeps the Triton backward when `cute_swa_backward` is not installed, while `src/invariant_kernel/integrations/transformers/gemma4/cute_swa_backward.py` dispatches `kernels/gemma4/swa/backward_cute.py` (`_Gemma4LocalBackward256`) across all causal SWA sequences with `N >= 16` (falling back below 16 tokens). In earlier pre-0014 internal measurements native Flex was slower on the former multimodal mask, and the pinned FA4 backward interface does not expose `is_local` directly without the `_Gemma4LocalBackward256` wrapper.


## Q38 RL training state and execution organization

The Q38 model-forward contract stays fixed. The RL/FSDP candidate reuses
Q35's invocation-owned dense-row metadata and native Quack/FLA backward seams,
with Q38's top-10 MoE and sigmoid GDN norm. QSA arithmetic and its saved-route
backward remain unchanged. No kernel or rollout provider changes are included.

Persistent/master Parameters (including frozen vision and PLE), accumulated
gradients and Adam moments use FP32, with one exception: the frozen CPU n-gram
table. It is excluded from FSDP, so every rank holds a full copy, and the loader
casts it to BF16 before its lifecycle is installed (95 GiB instead of 190 GiB
per rank). The lookup already cast selected rows to BF16, so the arithmetic is
unchanged. Native FSDP materialization and publication retain Q38's existing
BF16 boundary for every Parameter, including A_log. FP32 storage does not
authorize changing model-forward arithmetic or importing Q35's model-specific
A_log exception.

The precision policy and the frozen table are pinned by
`tests/trainer/test_qwen38_precision.py`, and chunked scoring by
`tests/trainer/test_qwen38_chunked_output.py`. The operator and FSDP subset results and
the full RL results are internal measurements, kept separate from each other.
Output chunking preserves selected scores at the real-input RL scoring boundary.
Entropy is a metric at the baseline entropy_coeff=0 and has no byte-exact
requirement. At unit temperature it is computed in the fused head's exp-sum
pass; a request with a greedy `0` row, or with `fused_aux_metrics=False`, keeps
the chunked route, whose metrics use the clamped temperature.

## Gemma SM100 training operators (enabled by default under Decision 0011)

Per Decision 0011,
the legacy `BATCH_INVARIANT_GEMMA4_TRAINING_OPTIMIZATIONS` environment switch is
retired and `_gemma4_training_optimizations_enabled()` defaults to `True` in the
VeRL patch (`prepare_gemma4_model_for_training` still accepts an explicit Python
`enable_training_optimizations` argument for controlled comparisons before FSDP
and optimizer creation). The aggregate installer enables SM100 RMS backward
(`kernels/common/rms_norm.py`), causal fused SWA (`kernels/gemma4/swa/fa4.py`), standalone gated-GELU
fusion, chunked MoE backward, and the selected-token head, and selects direct
RoPE and the gather/native expert schedule. The VeRL worker installs fused
vision RMS only after applying its existing frozen-tower policy. Alternate
router accumulation and standalone experimental SWA backward remain separate
installers.

The original Parameters, checkpoint keys and tied embedding/head remain in
place. Dense MLP projections retain their controlled providers. The head
preserves its two suppressed IDs, per-row temperature and autocast-dependent
entropy/sum-pi-squared arithmetic. It bounds the backward scoring working set
without changing the existing VeRL adapter's scoring-row selection. That
adapter scores all valid rows; response-only operator timings cover a
different, explicitly declared workload.

The B001 head delta is recorded separately in
`provenance/gemma4_head_b001.toml`.
Its shared-normalization forward branch requires both entropy and
sum-pi-squared; a selected-logprob plus entropy request follows the existing
two-output forward. The bounded VJP uses the dedicated normalization provider
under its stated BF16 autocast conditions. Benchmark the actual requested
outputs, and test selected scores and auxiliary batch/chunk invariance
separately. The historical A020 lineage remains unchanged.

The subsequent installer checks
reject post-FSDP installation and a replaced forward behind an existing
installation flag. This source-only change does not rename the measured B001
wheel or inherit a new model/FSDP admission from its benchmarks.

The later shared installation preflight
applies the same root/descendant FSDP checks to the independent optimization
installers and aggregate preparation, including repeated installation. MLP
rematerialization also rejects a missing saved forward or a replaced installed
forward. These are installation-only source changes; computation functions and
device sources retain their preceding candidate identity, while the package
payload requires its own qualification.

Preserved auxiliary semantics are not a blanket invariance guarantee: entropy
and sum-pi-squared can differ bitwise when the scoring rows are split differently.
The aggregate path retains the inherited BF16 router scale-gradient accumulation;
the alternate accumulation installer is a separate candidate. The inherited SWA
backward likewise needs its own numerical checks, including unit cotangents.
Passing scaled-cotangent diagnostics or an earlier candidate's bounded FSDP test
does not waive a failed gate or qualify this aggregate package for training.

Causal SWA installation is process-wide, so qualification compares separate
current and optimized processes. Unsupported wrappers and preparation after
FSDP fail closed. Actual kernel routing, forward byte equality, backward
fidelity, memory, timing and the real sharded checkpoint lifecycle require
separate evidence. The Gemma 4 operator qualification
defines those checks and the eight-length matrices. Local bounded results do
not grant full-model, rollout or RL admission.

## Gemma fused RMSNorm backward

*(Note: the earlier experimental `gemma4/recomputed_mlp.py` whole-MLP rematerialization candidate and its synthetic probes were retired in pre-release history in favor of `gemma4/fused_mlp_activation.py`; provenance remains in `provenance/gemma4_mlp_remat.toml`.)*

`gemma4/rms_norm_backward.py:install_gemma4_rms_norm_backward(model)` selects
the shared SM100 backward (`kernels/common/rms_norm.py`) after installing the invariant
norms and before FSDP wrapping (enabled by default through the VeRL Gemma 4
training patch per Decision 0011). The
forward, split Parameters, module hooks and checkpoint keys are unchanged;
CPU calls retain the original mathematical backward.

The device entry `gemma4_rms_norm_backward` in `kernels/gemma4/rms_norm.py` delegates to
`kernels/common/rms_norm.py` (the former `kernels/gemma4_rms_backward/` shim directory was
folded into `kernels/gemma4/rms_norm.py` at pre-refactor pre-release history per
Decision 0013),
recomputing row statistics without materializing full FP32 intermediates, accumulating grouped
scale-gradient partials, and casting dW through BF16 before returning FP32 master
gradients. Supported widths are 256, 512 and 2816, with optional BF16/FP32 scales.
Extraction lineage records
the exact source blobs and adaptation deltas.

`tests/trainer/test_gemma4_rms_backward.py` checks installation, state identity, hooks
and CPU checkpoint fallback, and `tools/kernel_benchmark/` measures RMSNorm backward
across `256/512/2816` widths.

## Qwen4-35B-A3B VeOmni/VeRL integration

Qwen4-35B-A3B (`qwen4_moe`, `40L`, `E=256, K=8`, `38.15 GiB` frozen PLE at `ple_layer_ids=[2]`,
27L ViT) reuses the parameterized Qwen3.8 / GDN stack via the zero-upgrade bridge
(Decision 0019,
[Qwen3.8 & Qwen4-35B contract](qwen38.md#qwen4-35b-a3b-in-place-parameterization--zero-upgrade-bridge)):

- **Entrypoints & bridge:** `src/invariant_kernel/integrations/veomni/verl_qwen4_35b.py` and
  `src/invariant_kernel/integrations/veomni/verl_qwen4_35b_fp8.py` register the BF16 and
  opt-in FP8 W8A8 VeOmni/VeRL arms; `src/invariant_kernel/integrations/transformers/qwen3_8/qwen4_moe_bridge.py`
  bridges `qwen4_moe` onto `qwen4_exp`.
- **Frozen PLE/ViT & RL publication:** Because VeOmni actor publication uses
  `export_trainable_only=True` (omitting frozen PLE and 27L ViT weights from refit),
  `actor_rollout_ref.rollout.load_format: auto` is mandatory so frozen weights stay intact
  across rollout initialization and `sleep`/`wake_up`.

## GLM-5.3 VeOmni FSDP2 offload and CPU optimizer acceleration

GLM-5.3 (`744B`, `GlmMoeDsaForCausalLM`, [GLM-5.3 contract](glm5.md)) integrates via
`src/invariant_kernel/integrations/transformers/glm5/modeling.py`,
`src/invariant_kernel/integrations/veomni/glm5.py`, and
`src/invariant_kernel/integrations/veomni/verl_glm5_fp8.py` (alongside
`verl_glm5.py`), using `enable_fsdp_offload=true` (`CPUOffloadPolicy`) on 32–64×B200:

- **CPU-offload acceleration (`src/invariant_kernel/integrations/veomni/fsdp2_cpu_offload_opt.py`):**
  Provides GPU-NUMA pinning, THP initialization, deferred `0-ULP` gradient clipping, forward-order
  cross-step CPU `AdamW`, and fast EP stream loading (`src/invariant_kernel/integrations/veomni/fast_stream_load.py`)
  with post-load safetensors Linux page-cache eviction to protect host RAM on `3.8 TiB` nodes.

## Inkling-2-Small VeOmni/VeRL integration

Inkling-2-Small (`594B` MXFP8, `Inkling2ForConditionalGeneration` / `Inkling2ForCausalLM`,
[Inkling-2-Small contract](inkling2.md)) integrates on the unified `vLLM 0.35.0 / VeRL 0.10.0 /
Transformers 5.27.1 / VeOmni 0.1.15` stack via
`src/invariant_kernel/integrations/transformers/inkling2/modeling.py`,
`src/invariant_kernel/integrations/veomni/inkling2.py`, and
`src/invariant_kernel/integrations/veomni/verl_inkling2_fp8.py` (alongside
`verl_inkling2.py`), using `FSDP=32 × EP=8`, `enable_fsdp_offload=true`, frozen 23L Perception
Encoder ViT (`export_trainable_only=True` with persistent router bias export), Wave-2 SM100 CuTe
OTF attention/ShortConv/AttnRes/SiTU FP8 MoE backward, and aligned `V=200,064` FP32 softcap-30
chunked logprob scoring (`src/invariant_kernel/integrations/transformers/inkling2/chunked_output.py`).
