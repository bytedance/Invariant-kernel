# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""The (family, model) registry: the two axes of the cell model as data, not as an if-chain.

A benchmark cell is `family x model x phase x mode x shape`. `family` and `model` are ONE key here: every entry
names the model it belongs to, the sourced instance table of that model, the providers, and the per-family
behaviour that genuinely differs (cell naming, manifest checks, resource arithmetic, manifest generation,
reporting). The shared ~90% -- the phase/mode/length/concurrency product, the `not_applicable` declaration
mechanism, `rounds_for`, the resource estimate, the manifest/controls generators -- lives in `contract`,
`manifests` and `coverage` and is driven from these entries.

Registering a new model is adding an entry here (plus a `campaigns/<model>.toml`): no file outside this one
decides what a model is, and `matrix()` refuses an unregistered (family, model) instead of inferring one from
the family. The one thing a genuinely new model still needs elsewhere is its name in `manifest.schema.json`'s
`case.model` enum, which is a checked-in schema, not code.

Hooks are `"<module>:<attr>"` (optionally `("<module>:<attr>", (positional, ...))`) resolved on first call, so
this module imports nothing from the package and every other module can import it at module level -- which is
what removed the bottom-of-file circular-import workaround `contract.py` used to carry.
"""
from __future__ import annotations

import importlib

# Attention decode KV lengths (plan v3 buckets); the per-model shape tables below are the other half of the
# "shape" axis. Here, not in `contract`, because they describe a model, not the protocol.
#
# `AXES_INHERITED` is what a model gets when it declares nothing, so adding a model costs one empty entry.
# `AXES` holds only a model's deviations. A deviation is a claim about that model, so name its source beside
# it -- a checkpoint config field, a structural cap -- because an axis with no source is a guess about a
# model rather than a fact of it. A family's own structural restriction is not a model deviation and stays
# with the family (`contract.MOE_PREFILL_LENGTHS`).
AXES_INHERITED = {"kv_lengths": (512, 2048, 4096, 8192, 16384, 32768, 65536, 131072, 262144)}
AXES = {"qwen35": {},    # max_position_embeddings 262144 covers the whole inherited KV axis: no deviation
        "gemma4": {},    # no sourced deviation; changing this axis means reading the Gemma 4 config first
        "qwen38": {},    # Qwen3.8-Flash-Next max_position_embeddings 262144 covers the inherited KV axis
        "qwen4_35b": {}, # Qwen4-35B-A3B max_position_embeddings 1048576 covers the inherited KV axis
        "glm5": {},      # GLM-5.3 max_position_embeddings 1048576 covers the inherited KV axis
        "inkling2": {},  # Inkling-2-Small max_position_embeddings 1048576 covers the inherited KV axis
        "deepseek_v41": {}}  # DeepSeek-V4.1-Flash max_position_embeddings 1048576 covers the inherited KV axis
KV_LENGTHS = AXES_INHERITED["kv_lengths"]   # the inherited axis; a model's own comes from `axes(model)`
_TRAINING = ("F_training", "B", "F+B")      # == contract.TRAINING_MODES (checked by tests)
ROUTE_E, ROUTE_K = 256, 8
_B = "src/invariant_kernel"
_S = "src/invariant_kernel/integrations"
_K = "src/invariant_kernel/kernels"


# =========================================================================== Qwen3.5-35B-A3B shape tables
# Every zero-centered RMSNorm instance in Qwen3.5-35B-A3B (101 modules: transformers/qwen3_5/modeling.py:803 =
# 40 x (input + post-attention) + 1 final + 10 full-attention layers x (q_norm + k_norm)).
# eps: config.rms_norm_eps (vllm/qwen3_5/modeling.py:166-169,364-365,488-489,536); the repo's own fallback
# is 1e-6 (transformers/qwen3_5/modeling.py:308). Not re-read from a checkpoint config in this task.
QWEN35_SHAPES = {
    "hidden": {"width": 2048, "rows_per_token": 1, "count": 81, "eps": 1e-6, "sources": [
        f"{_S}/vllm/qwen3_5/modeling.py:488 (input_layernorm, 40)", f"{_S}/vllm/qwen3_5/modeling.py:489 (post_attention_layernorm, 40)",
        f"{_S}/vllm/qwen3_5/modeling.py:536 (final norm, 1)", f"{_S}/vllm/qwen3_5/modeling.py:83 (hidden_size=2048)",
        f"{_S}/transformers/qwen3_5/modeling.py:803 (census 101 zero-centered norms)"]},
    "q_norm": {"width": 256, "rows_per_token": 16, "count": 10, "eps": 1e-6, "sources": [
        f"{_S}/vllm/qwen3_5/modeling.py:364 (q_norm width 256)", f"{_S}/vllm/qwen3_5/modeling.py:404-408 (q = [tokens,16,256] per-head rows)",
        f"{_S}/transformers/qwen3_5/modeling.py:600,604 (HF training: view(-1,16,512).chunk -> q_norm)"]},
    "k_norm": {"width": 256, "rows_per_token": 2, "count": 10, "eps": 1e-6, "sources": [
        f"{_S}/vllm/qwen3_5/modeling.py:365 (k_norm width 256)", f"{_S}/vllm/qwen3_5/modeling.py:406,409 (k = [tokens,2,256])",
        f"{_S}/transformers/qwen3_5/modeling.py:602,605 (HF training: view(-1,2,256) -> k_norm)"]},
}
# Routed experts of Qwen3.5-35B-A3B (the router and the shared expert are NOT part of this family).
QWEN35_MOE_SHAPES = {
    "routed": {"width": 2048, "hidden": 2048, "experts": 256, "top_k": 8, "intermediate": 512, "count": 40,
               "w13": [256, 1024, 2048], "w2": [256, 2048, 512], "w13_layout": "concat (gate rows 0..511, up rows 512..1023)",
               "sources": [
                   f"{_B}/kernels/qwen35/moe_cute.py:98-99 (canonical shapes (256,1024,2048), (256,2048,512), hidden 2048)",
                   f"{_B}/kernels/common/moe/sm100_swiglu.py:1485-1505 (top-8 of 256, SM100 SwiGLU dispatch)",
                   f"{_B}/kernels/qwen35/moe_cute.py:28-45 (QWEN35_MOE geometry: top_k 8, intermediate 512)",
                   f"{_B}/integrations/transformers/moe_native_backward.py:100 (gather path shapes (256,1024,2048)/(256,2048,512))",
                   f"{_S}/vllm/qwen3_5/modeling.py:83 (hidden_size=2048)",
                   f"{_S}/transformers/qwen3_5/modeling.py:803 (40 MoE layers)"]}}


_V = "src/invariant_kernel/integrations/vllm/qwen3_5/modeling.py"
_H = "src/invariant_kernel/integrations/transformers/qwen3_5/modeling.py"
_L = "src/invariant_kernel/kernels/qwen35/linear.py"
_C = "src/invariant_kernel/integrations/transformers/qwen3_5/chunked_output.py"
_M = "src/invariant_kernel/kernels/qwen35/moe_cute.py"

# `training`: True = the HF training forward reaches this (N, K) through the shared linear autograd wrapper (so F_training, B and F+B
# exist); False = it does not (reason in `training_reason`). `candidate_site`: False = the candidate is not used at this shape.
LINEAR_SHAPES = {
    "n12352k2048": {"n": 12352, "k": 2048, "count": 30, "phases": "rollout P D", "training": False, "candidate_site": True,
                    "role": "GDN fused in_proj (qkv 8192 + z 4096 + b 32 + a 32)",
                    "training_reason": "HF training splits the GDN input projection into in_proj_qkv/z/b/a (8192/4096/32/32); the fused "
                                       "12352x2048 weight exists only in the rollout model, so there is no training autograd site",
                    "sources": [f"{_V}:239-243 (fused weight (12352, 2048))", f"{_V}:296-299 (qwen35_invariant_linear on the fused weight)",
                                f"{_L}:25 (isoexec_gdn_qkvzba)"]},
    "n8192k2048": {"n": 8192, "k": 2048, "count": 40, "phases": "HF F/training (GDN in_proj_qkv 30, attention q_proj+gate 10)",
                   "training": True, "candidate_site": True, "role": "GDN in_proj_qkv / attention q_proj (q + output gate)",
                   "sources": [f"{_H}:451 (self.in_proj_qkv)", f"{_H}:600 (self.q_proj, view(-1,16,512))",
                               f"{_V}:226 (rollout module exists but the fused 12352 weight is used)", f"{_L}:26"]},
    "n4096k2048": {"n": 4096, "k": 2048, "count": 30, "phases": "HF F/training", "training": True, "candidate_site": True,
                   "role": "GDN in_proj_z", "sources": [f"{_H}:452 (self.in_proj_z)", f"{_V}:227 (rollout fuses it into 12352)", f"{_L}:27"]},
    "n32k2048": {"n": 32, "k": 2048, "count": 60, "phases": "HF F/training", "training": True, "candidate_site": True,
                 "role": "GDN in_proj_b and in_proj_a", "sources": [f"{_H}:453-454 (in_proj_b, in_proj_a)", f"{_V}:228-229", f"{_L}:28"]},
    "n512k2048": {"n": 512, "k": 2048, "count": 100, "phases": "rollout P D (shared gate/up 80); HF training (attention k_proj/v_proj 20)",
                  "training": True, "candidate_site": True, "role": "attention k_proj/v_proj; shared-expert gate_proj/up_proj",
                  "sources": [f"{_H}:602-603 (k_proj, v_proj via _SharedLinear)", f"{_M}:121-122 (shared gate/up, rollout and HF F)",
                              f"{_V}:429-430 (_InvariantLinear(2048, 512))", f"{_L}:29"]},
    "n256k2048": {"n": 256, "k": 2048, "count": 40, "phases": "rollout P D, HF F (router, inside the MoE)", "training": False,
                  "candidate_site": True, "role": "MoE router (BF16 projection before ranking)",
                  "training_reason": "the router linear runs inside the complete-MoE autograd function (transformers/qwen3_5/modeling.py:637 "
                                     "_CompleteMoE, native QuACK VJP), not through the shared linear wrapper; covered by the routed-MoE family F+B",
                  "sources": ["src/invariant_kernel/kernels/qwen35/moe.py:124 (qwen35_route -> qwen35_bf16_linear_forward)",
                              f"{_V}:437 (self.gate = nn.Linear(2048, 256))", f"{_L}:30 (moe_router_bf16)"]},
    "n2048k4096": {"n": 2048, "k": 4096, "count": 40, "phases": "rollout P D, HF F/training", "training": True, "candidate_site": True,
                   "role": "GDN out_proj (30) and attention o_proj (10)",
                   "sources": [f"{_V}:231 (out_proj)", f"{_V}:363,416 (o_proj)", f"{_H}:487 (out_proj), {_H}:616 (o_proj)", f"{_L}:31"]},
    "n2048k512": {"n": 2048, "k": 512, "count": 40, "phases": "rollout P D, HF F (shared-expert down, inside the MoE)", "training": False,
                  "candidate_site": True, "role": "shared-expert down_proj",
                  "training_reason": "the shared-expert linears run inside the complete-MoE autograd function (_CompleteMoE, "
                                     f"{_H}:621-630 _MOE_PARAMETER_NAMES); the _SharedLinear installed on those modules is bypassed by "
                                     "_moe_forward; covered by the routed-MoE family F+B",
                  "sources": [f"{_M}:124 (shared = qwen35_bf16_linear_forward(activation, shared_down))", f"{_V}:431", f"{_L}:32"]},
    "n1k2048": {"n": 1, "k": 2048, "count": 40, "phases": "none on the wired path (see flag)", "training": False, "candidate_site": True,
                "role": "shared-expert scalar gate weight (N=1, fixed Triton matmul)",
                "flag": "NOT a wired call site: the production scalar gate is qwen35_fused_scalar_gate_into "
                        "(kernels/qwen35/moe.py:74, linear -> BF16 -> sigmoid fused) and the _InvariantLinear(2048, 1) / _SharedLinear "
                        "module wrappers are never called for it (the MoE reads shared_expert_gate.weight directly: "
                        f"{_V}:458, {_H}:698). Kept as an operator-level cell because qwen35_bf16_linear_forward accepts the shape ({_L}:34, :160)",
                "training_reason": "not a wired call site and the _SharedLinear wrapper on the module is bypassed by _moe_forward; "
                                   "the scalar gate is part of the routed-MoE family path",
                "sources": [f"{_L}:34,160-161 (N=1 -> _fixed_matmul)", f"{_V}:440 (_InvariantLinear(2048, 1), forward unused)",
                            "src/invariant_kernel/kernels/qwen35/moe.py:74 (fused scalar gate actually used)"]},
    "n248320k2048": {"n": 248320, "k": 2048, "count": 1, "phases": "rollout P D (compute_logits), HF F/training (chunked 1024-row blocks)",
                     "training": True, "candidate_site": True, "role": "lm_head (untied)",
                     "sources": [f"{_V}:631,635 (lm_head, compute_logits)", f"{_C}:104-123 (_head_linear -> qwen35_bf16_linear_forward)",
                                 f"{_C}:38,74 (chunk_size 1024: production training M <= 1024 per call, recomputed under checkpoint)",
                                 f"{_L}:35"]},
    "n9216k2048": {"n": 9216, "k": 2048, "count": 10, "phases": "rollout attention only", "training": False, "candidate_site": False,
                   "role": "rollout packed attention QKV (q+gate 8192 + k 512 + v 512)",
                   "reason": "native cuBLAS in BOTH production paths: rollout attention QKV runs vLLM default_unquantized_gemm "
                             f"({_V}:342-350,362,402), not the candidate; the candidate rejects the shape ({_L}:27-38 shape table, "
                             f":134-151 _validate_bf16_linear); HF uses split 8192/512/512 (covered by those instances). "
                             "Reuse relationship: no candidate kernel exists at this site, so there is no candidate-vs-baseline ratio",
                   "training_reason": "rollout-only packed QKV; HF training is split q/k/v",
                   "sources": [f"{_V}:342-350 (_Qwen35NativeQKVMethod.apply -> default_unquantized_gemm)", f"{_V}:358-362 (QKVParallelLinear 2048, 256, 32, 2)",
                               f"{_V}:402-403 (qkv.split((8192, 512, 512)))"]},
}


# --------------------------------------------------------------------------- shapes (sourced)
# The four HEADS-layout instances extend contract.QWEN35_SHAPES (merged there). `layout` describes the physical
# backing buffer [T, backing_cols] and the logical [T, heads, 256] view the kernel receives (norm kernel branch HEADS=heads).
_NA_ROLLOUT_TRAIN = ("training modes use the HF layout (see the *_train instance); the rollout packed-QKV layout only "
                     "exists in the vLLM engine, which runs F_inference")
_NA_TRAIN_INFER = ("the HF/training layout has no F_inference call site: rollout (F_inference) runs the vLLM packed-QKV "
                   "layout (see the *_rollout instance)")
RMS_HEADS_SHAPES = {
    "q_norm_rollout": {
        "width": 256, "rows_per_token": 16, "count": 10, "eps": 1e-6, "layout_of": "q_norm", "modes": ("F_inference",),
        "layout": {"backing_cols": 9216, "offset": 0, "heads": 16, "head_stride": 512},
        "na": {m: _NA_ROLLOUT_TRAIN for m in _TRAINING},
        "sources": [
            f"{_S}/vllm/qwen3_5/modeling.py:403-405,408 (qkv.split((8192,512,512)); q_gate.view(T,16,512).chunk(2,-1)[0] -> "
            "q strides (9216,512,1), shape [T,16,256])",
            f"{_S}/vllm/qwen3_5/modeling.py:364 (q_norm = _InvariantNorm(256))",
            f"{_K}/qwen35/norm_rope.py:200-210 (3-D stride(-1)==1 input takes the HEADS path: row_stride=stride(1), token_stride=stride(0))"]},
    "k_norm_rollout": {
        "width": 256, "rows_per_token": 2, "count": 10, "eps": 1e-6, "layout_of": "k_norm", "modes": ("F_inference",),
        "layout": {"backing_cols": 9216, "offset": 8192, "heads": 2, "head_stride": 256},
        "na": {m: _NA_ROLLOUT_TRAIN for m in _TRAINING},
        "sources": [
            f"{_S}/vllm/qwen3_5/modeling.py:403,406,409 (k = qkv.split(...)[1].view(T,2,256): strides (9216,256,1), "
            "offset 8192 in the packed QKV)",
            f"{_S}/vllm/qwen3_5/modeling.py:365 (k_norm = _InvariantNorm(256))",
            f"{_K}/qwen35/norm_rope.py:200-210 (HEADS path)"]},
    "q_norm_train": {
        "width": 256, "rows_per_token": 16, "count": 10, "eps": 1e-6, "layout_of": "q_norm",
        "modes": ("F_training", "B", "F+B"),
        "layout": {"backing_cols": 8192, "offset": 0, "heads": 16, "head_stride": 512},
        "na": {"F_inference": _NA_TRAIN_INFER},
        "sources": [
            f"{_S}/transformers/qwen3_5/modeling.py:600-601,604 (q_proj(...).view(-1,16,512).chunk(2,-1)[0] -> q strides (8192,512,1))",
            f"{_S}/transformers/qwen3_5/modeling.py:312-335 (_ZeroCenteredNorm saves x, weight and runs sm100_rms_norm_backward)"]},
    "k_norm_train": {
        "width": 256, "rows_per_token": 2, "count": 10, "eps": 1e-6, "layout_of": "k_norm",
        "modes": ("F_training", "B", "F+B"),
        "layout": {"backing_cols": 512, "offset": 0, "heads": 2, "head_stride": 256},
        "na": {"F_inference": _NA_TRAIN_INFER},
        "sources": [
            f"{_S}/transformers/qwen3_5/modeling.py:602,605 (k_proj(...).view(-1,2,256): dense 3-D, strides (512,256,1))",
            f"{_K}/qwen35/norm_rope.py:200-210 (still the HEADS path: any 3-D input takes it, even a dense one)"]},
}
# Output names/shapes are the rms ones; the 3-D kernel outputs are viewed as [rows, 256] (a free view) so both arms
# present the same ABI.

GATED_SHAPES = {
    "rollout": {
        "width": 128, "rows_per_token": 32, "count": 30, "eps": 1e-6, "modes": ("F_inference",),
        "layout": {"gate": "slice", "backing_cols": 12352, "offset": 8192},
        "na": {m: "training modes run the HF dense-gate layout (instance `train`); the packed-qkvzba gate slice only exists "
                  "in the vLLM engine (F_inference)" for m in _TRAINING},
        "sources": [
            f"{_S}/vllm/qwen3_5/modeling.py:302-305 (projected [T,12352] = qkvzba; split((8192,4096,32,32)); "
            "z = z_flat.view(T,32,128): strides (12352,128,1))",
            f"{_S}/vllm/qwen3_5/modeling.py:306-316 (core = zeros[T,32,128] dense; self.norm(core, z))",
            f"{_K}/qwen35/norm_rope.py:306-355 (candidate: gate read with its packed token stride, never compacted)",
            f"{_S}/vllm/qwen3_5/modeling.py:185-194 (_InvariantGatedNorm, 30 GDN layers)"]},
    "train": {
        "width": 128, "rows_per_token": 32, "count": 30, "eps": 1e-6, "modes": ("F_training", "B", "F+B"),
        "layout": {"gate": "dense"},
        "na": {"F_inference": "the HF training layout has no F_inference call site; rollout (F_inference) runs the packed-qkvzba "
                              "gate slice (instance `rollout`)"},
        "sources": [
            f"{_S}/transformers/qwen3_5/modeling.py:452 (z_all = in_proj_z(...).view(-1,32,128): dense)",
            f"{_S}/transformers/qwen3_5/modeling.py:484-486 (core.view(-1,32,128); self.norm(core, z))",
            f"{_S}/transformers/qwen3_5/modeling.py:312-336 (_GatedNorm: forward = qwen35_gdn_gated_rms_norm_forward with a BF16 wire "
            "cast of the FP32 master weight; backward = native_gated_norm_vjp)",
            f"{_S}/transformers/qwen3_5/native_backward.py:47-88 (native_gated_norm_vjp -> FLA layer_norm_gated_bwd; rstd from "
            "qwen35_gated_norm_stats.native_gated_rms_rstd once FLA's autotune key is warm, else FLA layer_norm_gated_fwd)"]},
}

ROUTE_SHAPES = {
    "route": {
        "width": ROUTE_E, "rows_per_token": 1, "count": 40, "eps": None, "modes": ("F_inference", "F_training"),
        "na": {m: ("router backward is native torch autograd math on the saved ids (softmax/gather/renorm recompute, "
                   "moe_native_backward.py:78-83 / moe_backward.py:100-107), not an invariant kernel; it is inside the MoE "
                   "family B/F+B") for m in ("B", "F+B")},
        "sources": [
            f"{_K}/qwen35/moe.py:116-145 (qwen35_route: _qwen35_route_kernel[(M,)](rounded_logits, weights, ids, stride, "
            "E=256, K=8, expanded_logits_ptr=logits_fp32, num_warps=8, num_stages=1))",
            f"{_K}/common/moe/routing.py:15-44 (_ordered_topk_kernel: selected-logit softmax in FP32, descending, ties by increasing id)",
            f"{_K}/qwen35/moe_cute.py:105 (qwen35_canonical_moe_parts: used by rollout) and {_S}/transformers/qwen3_5/modeling.py:632-662 "
            "(training forward)",
            "BF16 router logits: qwen35_route rounds the DeepGEMM router projection to BF16 before ranking (qwen35_moe.py:122-127)"]},
    "topk": {
        "width": ROUTE_E, "rows_per_token": 1, "count": 0, "eps": None, "modes": ("F_inference", "F_training"),
        "na": {m: ("router backward is native torch autograd math on the saved ids (moe_native_backward.py:78-83), not an "
                   "invariant kernel; it is inside the MoE family B/F+B") for m in ("B", "F+B")},
        "sources": [
            f"{_K}/common/moe/routing.py:47-64 (ordered_topk(logits, 8): the same kernel without the expanded FP32 logits store; "
            "the public wrapper used by Qwen3-8 routing (qwen38_moe_complete.py:48), NOT executed by Qwen3.5 -- isolates "
            "the selection work; count 0 = informational)"]},
}

ADD_NORM_SHAPES = {
    "add_norm": {
        "width": 2048, "rows_per_token": 1, "count": 40, "eps": 1e-6, "modes": ("F_inference",),
        "na": {m: "the HF training model never fuses the residual add into the norm (80+1 plain _ZeroCenteredNorm calls, "
                  "residual adds are aten ops); the fused kernel is rollout-only" for m in _TRAINING},
        "sources": [
            f"{_S}/vllm/qwen3_5/modeling.py:511-519 (post_attention_layernorm(hidden, residual): 40 layers)",
            f"{_S}/vllm/qwen3_5/modeling.py:171-182 (_InvariantNorm with residual -> qwen35_invariant_add_norm)",
            f"{_S}/vllm/qwen3_5/operators.py:53-65 (impl -> qwen35_fused_add_zero_centered_rms_norm_forward)",
            f"{_S}/vllm/qwen3_5/modeling.py:511,515,565 (count 40 = post-attention norms; the 39 input norms + final norm run "
            "this same kernel only when the MoE fusion does not match)"]},
    "moe_add_norm": {
        "width": 2048, "rows_per_token": 1, "count": 40, "eps": 1e-6, "modes": ("F_inference",),
        "na": {m: "rollout-only fusion (qwen35_moe_fusion.py graph pass); HF training has no fused add-norm"
               for m in _TRAINING},
        "sources": [
            f"{_S}/vllm/qwen3_5/moe_fusion.py:7-71 (routed + shared BF16 add fused into the next add_norm: extra=)",
            f"{_S}/vllm/qwen3_5/operators.py:85-97 (qwen35_invariant_moe_add_norm -> ...forward(..., extra=shared))",
            f"{_S}/vllm/qwen3_5/modeling.py:511,515,565 (39 next-layer input norms + the final norm = 40)",
            f"{_K}/qwen35/norm_rope.py:48-96 (x=(x+extra) rounds to BF16 BEFORE the residual add)"]},
}
# Real q/k layouts of the norm kernel's HEADS path (strided 3-D views). The same 20 modules as q_norm / k_norm
# (`layout_of`), measured in the layout each caller passes; the 2-D rows instances above are the kernel's HEADS=0
# branch, which the model never calls for q/k. One table, so `rms_norm/qwen35` has one instance set.
QWEN35_SHAPES.update(RMS_HEADS_SHAPES)


# =========================================================================== Gemma 4 26B-A4B shape tables
_GK = f"{_B}/kernels/gemma4/rms_norm.py"
_GT = f"{_S}/vllm/gemma4/modeling_text.py"
_GV = f"{_S}/transformers/gemma4"
# Weighted and weightless zero-offset RMSNorm instances of Gemma 4 26B-A4B (widths 2816, 256, 512; eps 1e-6).
GEMMA4_RMS_SHAPES = {
    "hidden": {"width": 2816, "rows_per_token": 1, "count": 120, "eps": 1e-6, "sources": [
        f"{_GT}:819-827 (input_layernorm, post_attention_layernorm, pre_feedforward_layernorm, post_feedforward_layernorm "
        "= 4 x RMSNorm(hidden_size) per text layer)",
        f"{_B}/models/gemma4_26b_a4b/contract.py:23,24 (hidden_size=2816, text_layers=30 -> 4 x 30 = 120)",
        f"{_GK}:17 (GEMMA4_26B_RMS_NORM_WIDTHS: 2816 is a supported kernel width)"]},
    "q_norm_sliding": {"width": 256, "rows_per_token": 16, "count": 25, "eps": 1e-6, "sources": [
        f"{_GT}:603 (q_norm = RMSNorm(head_dim))", f"{_GT}:558,562 (num_heads == 16; sliding layers: head_dim 256)",
        f"{_GT}:703,707 (q.unflatten(-1, (num_heads, head_dim)) -> 16 rows of 256 per token)",
        f"{_B}/models/gemma4_26b_a4b/contract.py:41 (sliding_layers=25)"]},
    "k_norm_sliding": {"width": 256, "rows_per_token": 8, "count": 25, "eps": 1e-6, "sources": [
        f"{_GT}:604 (k_norm = RMSNorm(head_dim))", f"{_GT}:562 (sliding layers: head_dim 256, num_kv_heads 8)",
        f"{_GT}:704,708 (k.unflatten(-1, (num_kv_heads, head_dim)) -> 8 rows of 256 per token)",
        f"{_B}/models/gemma4_26b_a4b/contract.py:41 (sliding_layers=25)"]},
    "q_norm_global": {"width": 512, "rows_per_token": 16, "count": 5, "eps": 1e-6, "sources": [
        f"{_GT}:603 (q_norm = RMSNorm(head_dim))", f"{_GT}:558,563 (num_heads == 16; global layers: head_dim 512)",
        f"{_B}/models/gemma4_26b_a4b/contract.py:41 (global_layers=5)", f"{_GK}:17 (512 is a supported kernel width)"]},
    "k_norm_global": {"width": 512, "rows_per_token": 2, "count": 5, "eps": 1e-6, "sources": [
        f"{_GT}:604 (k_norm = RMSNorm(head_dim))", f"{_GT}:563 (global layers: head_dim 512, num_kv_heads 2)",
        f"{_B}/models/gemma4_26b_a4b/contract.py:41 (global_layers=5)"]},
    "router_norm_weightless": {"width": 2816, "rows_per_token": 1, "count": 30, "eps": 1e-6, "weightless": True, "sources": [
        f"{_GT}:377-379 (Gemma4Router.norm = make_gemma4_weightless_rms_norm(2816, eps=1e-6))",
        f"{_B}/models/gemma4_26b_a4b/contract.py:24 (text_layers=30)", f"{_GK}:17 (width 2816 supported)"]},
    "v_norm_sliding_weightless": {"width": 256, "rows_per_token": 8, "count": 25, "eps": 1e-6, "weightless": True, "sources": [
        f"{_GT}:605 (v_norm = make_gemma4_weightless_rms_norm(256, eps=1e-6))",
        f"{_B}/models/gemma4_26b_a4b/contract.py:41 (sliding_layers=25, num_kv_heads=8)"]},
    "v_norm_global_weightless": {"width": 512, "rows_per_token": 2, "count": 5, "eps": 1e-6, "weightless": True, "sources": [
        f"{_GT}:605 (v_norm = make_gemma4_weightless_rms_norm(512, eps=1e-6))",
        f"{_B}/models/gemma4_26b_a4b/contract.py:41 (global_layers=5, num_kv_heads=2)"]},
}


# =========================================================================== Qwen3.8-Flash-Next shape tables
# Standalone zero-centered 1-stream RMSNorm instances of Qwen3.8-Flash-Next (final norm width 2560 + 12 QSA layers'
# q_norm / k_norm width 256; per-layer 4-stream [M, 4, 2560] hc_norm across 97 GR + 3 PLE modules lives in
# `("gated_residual", "qwen38")`).
QWEN38_RMS_SHAPES = {
    "hidden": {"width": 2560, "rows_per_token": 1, "count": 1, "eps": 1e-6, "sources": [
        f"{_S}/vllm/qwen3_8/tp.py:24-31 (model.language_model.norm width 2560)",
        f"{_S}/verl/qwen3_8/fsdp.py:31-59 (final RMSNorm(2560, eps=1e-6))",
        f"{_K}/common/rms_norm.py:25 (SM100_RMS_NORM_WIDTHS includes 2560)"]},
    "q_norm": {"width": 256, "rows_per_token": 24, "count": 12, "eps": 1e-6, "sources": [
        f"{_S}/transformers/qwen3_8/attention.py:210 (QSA q_norm width 256 x 24 query heads, 12 layers)",
        f"{_S}/transformers/qwen3_8/qsa_backward.py:46-50 (zero-centered q_norm (1 + weight))",
        f"{_K}/common/rms_norm.py:25 (SM100_RMS_NORM_WIDTHS includes 256)"]},
    "k_norm": {"width": 256, "rows_per_token": 2, "count": 12, "eps": 1e-6, "sources": [
        f"{_S}/transformers/qwen3_8/attention.py:210 (QSA k_norm width 256 x 2 KV heads, 12 layers)",
        f"{_S}/transformers/qwen3_8/qsa_backward.py:46-50 (zero-centered k_norm (1 + weight))",
        f"{_K}/common/rms_norm.py:25 (SM100_RMS_NORM_WIDTHS includes 256)"]},
}


# =========================================================================== GLM-5.3 shape tables
# Standard (zero_centered=False, eps=1e-5) SM100 RMSNorm instances of GLM-5.3 (78 layers = 3 dense + 75 sparse).
GLM5_RMS_SHAPES = {
    "hidden": {"width": 6144, "rows_per_token": 1, "count": 157, "eps": 1e-5, "sources": [
        f"{_S}/transformers/glm5/modeling.py:488 (input_layernorm 78 + post_attention_layernorm 78 + final norm 1)",
        f"{_S}/vllm/glm5/modeling.py (hidden_size=6144, rms_norm_eps=1e-5)",
        f"{_K}/common/rms_norm.py (SM100_RMS_NORM_WIDTHS includes 6144)"]},
    "q_a_layernorm": {"width": 2048, "rows_per_token": 1, "count": 78, "eps": 1e-5, "sources": [
        f"{_S}/transformers/glm5/modeling.py (MLA q_a_layernorm width q_lora_rank=2048, 78 layers)",
        f"{_K}/common/rms_norm.py (SM100_RMS_NORM_WIDTHS includes 2048)"]},
    "kv_a_layernorm": {"width": 512, "rows_per_token": 1, "count": 78, "eps": 1e-5, "sources": [
        f"{_S}/transformers/glm5/modeling.py (MLA kv_a_layernorm width kv_lora_rank=512, 78 layers)",
        f"{_K}/common/rms_norm.py (SM100_RMS_NORM_WIDTHS includes 512)"]},
}


# =========================================================================== Inkling-2-Small shape tables
# Standard (zero_centered=False, eps=1e-6) SM100 RMSNorm instances of Inkling-2-Small (48 layers, H=4608).
INKLING2_RMS_SHAPES = {
    "hidden": {"width": 4608, "rows_per_token": 1, "count": 114, "eps": 1e-6, "sources": [
        f"{_S}/veomni/inkling2_modeling.py (48L input/post-attn + AttnRes + final RMSNorm, hidden_size=4608, eps=1e-6)",
        f"{_K}/common/rms_norm.py (SM100 standard RMSNorm width=4608)"]},
}


# =========================================================================== DeepSeek-V4.1-Flash shape tables
# Standard (zero_centered=False, eps=1e-20) SM100 RMSNorm instances of DeepSeek-V4.1-Flash (40L, H=5120).
DSV41_RMS_SHAPES = {
    "hidden": {"width": 5120, "rows_per_token": 1, "count": 81, "eps": 1e-20, "sources": [
        f"{_K}/deepseek_v41/spec.py (40L input_layernorm + post_attention_layernorm + final norm, H=5120, eps=1e-20)",
        f"{_K}/common/rms_norm.py (SM100 standard RMSNorm width=5120)"]},
    "q_norm": {"width": 1280, "rows_per_token": 1, "count": 40, "eps": 1e-20, "sources": [
        f"{_K}/deepseek_v41/spec.py (q_lora_rank=1280, 40 attention layers, eps=1e-20)",
        f"{_K}/common/rms_norm.py (SM100 standard RMSNorm width=1280)"]},
    "kv_norm": {"width": 512, "rows_per_token": 1, "count": 44, "eps": 1e-20, "sources": [
        f"{_K}/deepseek_v41/spec.py (head_dim=512, 40 attention kv_norm + 4 compressor norm, eps=1e-20)",
        f"{_K}/common/rms_norm.py (SM100 standard RMSNorm width=512)"]},
    "index_k_norm": {"width": 128, "rows_per_token": 1, "count": 8, "eps": 1e-20, "sources": [
        f"{_K}/deepseek_v41/spec.py (index_head_dim=128, 8 indexer source layers, eps=1e-20)",
        f"{_K}/common/rms_norm.py (SM100 standard RMSNorm width=128)"]},
}


# =========================================================================== entries
# One entry per (family, model). Keys, all optional except `cells`:
#   default          True = the entry `matrix()` uses when no --model is given (at most one per family)
#   leaf             True = a leaf family (plan v3 P1 tier, `leaves.py`)
#   priority         plan v3 cell priority tier: main-table families are P0, leaf families P1
#   shapes           sourced instance table; a "<module>:<attr>" string when the table is inseparable from the
#                    family module's own declaration machinery (gdn, attention)
#   candidate        default candidate provider; baseline: default baseline provider
#   slug             leaf-family cell-id slug
#   axes             the matrix axes this family has; `matrix()` forwards exactly these
#   cells            required-cell generator; cells_args: positional arguments passed before the axes
#   shape_note       one line naming the shape table, for the `matrix` plan JSON
#   shape_label      how the shape table is named in a manifest-check error message
#   resource_caveat  what this family's resource lower bound does not cover (workspaces, rotated copies)
#   controls         harness self-checks (tag, control, and the cell fields that differ); see manifests.control_cell
#   cell_id, validate_case, candidate_of, baseline_of, output_names, expected_outputs, resource_parts,
#   provider_modules, bind, template, measurement, fidelity, generate, describe_not_applicable, report_describe
#                    the per-family behaviour that genuinely differs; absent = the shared default
#   na_label         how a declared cell is named in the campaign log (default: its instance)
ENTRIES = {
    ("rms_norm", "qwen35"): {
        "default": True, "priority": "P1", "shapes": QWEN35_SHAPES, "candidate": "qwen35_rms", "baseline": "liger_rms",
        # `qwen35_rms` = SM100 Triton forward + default training backward (_ZeroCenteredNorm in transformers/qwen3_5/modeling.py).
        "candidates": {"F_inference": ("qwen35_rms",), "F_training": ("qwen35_rms",),
                       "B": ("qwen35_rms",), "F+B": ("qwen35_rms",)},
        "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": "contract:qwen35_rms_cells",
        "shape_note": "Qwen3.5-35B-A3B RMSNorm instances: registry.QWEN35_SHAPES", "shape_label": "QWEN35_SHAPES",
        "cell_id": "contract:cell_id", "validate_case": "contract:validate_rms_case",
        "candidate_of": "contract:rms_candidate_of", "baseline_of": "contract:rms_baseline_of",
        "output_names": "contract:rms_output_names",
        "expected_outputs": "runner:rms_expected_outputs", "resource_parts": "contract:rms_resource_parts",
        "template": "manifests:rms_template", "fidelity": "manifests:rms_fidelity",
        "report_describe": ("manifests:rms_report_describe", ("qwen35",)),
        "provider_modules": "rms_norm:qwen35_rms_provider_modules", "bind": "rms_norm:bind_rms", "prepare": "rms_norm:prepare",
        "generate": "manifests:generate_cells", "controls": "manifests:RMS_CONTROLS"},
    ("moe", "qwen35"): {
        "default": True, "priority": "P0", "shapes": QWEN35_MOE_SHAPES, "candidate": "qwen35_moe",
        "axes": ("phase", "mode", "lengths", "concurrencies", "routings", "baselines"), "cells": "contract:qwen35_moe_cells",
        "shape_note": "Qwen3.5-35B-A3B routed experts: registry.QWEN35_MOE_SHAPES",
        "cell_id": "contract:moe_cell_id", "validate_case": "contract:validate_moe_case",
        "candidate_of": "contract:moe_candidate_of", "baseline_of": "contract:moe_baseline_of",
        "output_names": "contract:moe_output_names", "expected_outputs": "runner:moe_expected_outputs",
        "resource_parts": "contract:moe_resource_parts", "template": "manifests:moe_template",
        "provider_modules": "moe:provider_modules", "bind": "moe:bind_moe", "prepare": "moe:prepare",
        "report_describe": "manifests:moe_report_describe", "measurement": "manifests:moe_measurement",
        "fidelity": "manifests:moe_manifest_fidelity", "generate": "manifests:generate_cells",
        "controls": "manifests:MOE_CONTROLS"},
    ("linear", "qwen35"): {
        "default": True, "priority": "P0", "shapes": LINEAR_SHAPES, "candidate": "qwen35_linear",
        "baseline": "cublas_linear", "axes": ("phase", "mode", "lengths", "concurrencies"),
        "cells": "linear:qwen35_linear_cells", "shape_note": "Qwen3.5-35B-A3B dense linears: registry.LINEAR_SHAPES (linear.LINEAR_SHAPES)",
        "resource_caveat": "DeepGEMM workspace",
        "cell_id": "linear:linear_cell_id", "validate_case": "linear:validate_case",
        "candidate_of": "linear:candidate_of", "output_names": "contract:rms_output_names",
        "expected_outputs": "linear:expected_outputs_linear", "resource_parts": "linear:resource_parts",
        "provider_modules": "linear:provider_modules", "bind": "linear:bind_linear", "prepare": "linear:prepare",
        "template": "linear:template", "measurement": "linear:measurement",
        "fidelity": "linear:manifest_fidelity", "generate": "manifests:generate_cells",
        "controls": "linear:LINEAR_CONTROLS",
        "describe_not_applicable": "manifests:describe_not_applicable", "report_describe": "linear:report_describe"},
    ("gdn", "qwen35"): {
        "default": True, "priority": "P0", "shapes": "gdn:GDN_SHAPES", "candidate": "qwen35_gdn",
        "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": "gdn:qwen35_gdn_cells",
        "shape_note": "Qwen3.5-35B-A3B GDN layer (Hq=Hk=16, Hv=32, K=V=128, C=64): gdn.GDN_SHAPES",
        "resource_caveat": "Triton/CuTe workspaces, eager-backward FP32 autograd graph",
        "cell_id": "gdn:gdn_cell_id", "validate_case": "gdn:validate_case", "candidate_of": "gdn:candidate_of",
        "baseline_of": "registry:manifest_baseline", "output_names": "gdn:output_names_gdn",
        "expected_outputs": "gdn:expected_outputs_gdn", "resource_parts": "gdn:resource_parts",
        "provider_modules": "gdn:provider_modules", "bind": "gdn:bind_gdn", "prepare": "gdn:prepare",
        "template": "gdn:template",
        "measurement": "gdn:measurement", "fidelity": "gdn:manifest_fidelity",
        "generate": "manifests:generate_cells", "controls": "gdn:GDN_CONTROLS",
        "describe_not_applicable": "manifests:describe_not_applicable", "report_describe": "gdn:report_describe"},
    ("attention", "qwen35"): {
        "default": True, "priority": "P0", "shapes": "attention:ATTENTION_SHAPES", "candidate": "qwen35_attention",
        "axes": ("phase", "mode", "lengths", "concurrencies", "kv_lengths"), "cells": "attention:attention_cells",
        "shape_note": "Qwen3.5-35B-A3B full attention: attention.ATTENTION_SHAPES (16Q/2KV/D256)",
        "resource_caveat": "FA4 backward workspace, rotated KV copies",
        "cell_id": "attention:attention_cell_id", "validate_case": "attention:validate_case",
        "baseline_of": "registry:manifest_baseline", "output_names": "attention:output_names",
        "expected_outputs": "attention:expected_outputs", "resource_parts": "attention:resource_parts",
        "provider_modules": "attention:provider_modules", "prepare": "attention:prepare",
        "template": "attention:template",
        "measurement": "attention:measurement", "fidelity": "attention:manifest_fidelity",
        "graph_exact_required": "attention:graph_exact_required",
        "generate": "manifests:generate_cells",
        "controls": "attention:CONTROLS", "describe_not_applicable": "manifests:describe_not_applicable",
        "na_label": "attention:na_label"},
}
# Leaf families: one table plus one engine (leaves.py). Everything else about them is the same shape.
_LEAVES = {"gdn_gated_norm": ("gnorm", "qwen35_gated_norm", "fla_gated_norm", GATED_SHAPES),
           "moe_route": ("route", "qwen35_route", "torch_route", ROUTE_SHAPES),
           "fused_add_norm": ("addnorm", "qwen35_add_norm", "liger_add_norm", ADD_NORM_SHAPES)}
for _family, (_slug, _candidate, _baseline, _shapes) in _LEAVES.items():
    _leaf_entry = {
        "default": True, "leaf": True, "priority": "P1", "slug": _slug, "shapes": _shapes,
        "candidate": _candidate, "baseline": _baseline,
        "axes": ("phase", "mode", "lengths", "concurrencies", "baselines") if _family in ("moe_route", "fused_add_norm") else ("phase", "mode", "lengths", "concurrencies"),
        "cells": ("leaves:leaf_cells", (_family,)), "shape_note": "Qwen3.5-35B-A3B leaf kernels: registry leaf shapes (leaves.FAMILIES)",
        "cell_id": ("leaves:leaf_cell_id_of", (_family,)), "validate_case": "leaves:validate_case",
        "output_names": "leaves:output_names", "expected_outputs": "leaves:expected_outputs",
        "resource_parts": "leaves:resource_parts", "provider_modules": "leaves:provider_modules",
        "bind": "leaves:bind", "prepare": "leaves:prepare", "template": ("leaves:template", (_family,)),
        "fidelity": "leaves:manifest_fidelity",
        "generate": "manifests:generate_cells", "controls": ("leaves:CONTROLS", (_family,))}
    if _family in ("moe_route", "fused_add_norm"):
        _leaf_entry["baseline_of"] = "leaves:baseline_of"
    ENTRIES[(_family, "qwen35")] = _leaf_entry

# Gemma 4 26B-A4B.
ENTRIES[("rms_norm", "gemma4")] = {
    "priority": "P1", "shapes": GEMMA4_RMS_SHAPES, "candidate": "gemma_rms", "baseline": "liger_rms",
    "candidates": {"F_inference": ("gemma_rms",), "F_training": ("gemma_rms",),
                   "B": ("gemma_rms",), "F+B": ("gemma_rms",)},
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": ("contract:model_rms_cells", ("gemma4",)),
    "shape_note": "Gemma 4 26B-A4B RMSNorm instances: registry.GEMMA4_RMS_SHAPES",
    "shape_label": "registry.GEMMA4_RMS_SHAPES",
    "cell_id": "contract:cell_id", "validate_case": "contract:validate_rms_case",
    "candidate_of": "contract:rms_candidate_of", "baseline_of": "contract:rms_baseline_of",
    "output_names": "contract:rms_output_names",
    "expected_outputs": "runner:rms_expected_outputs", "resource_parts": "contract:rms_resource_parts",
    "provider_modules": "rms_norm:gemma4_rms_provider_modules", "bind": "rms_norm:bind_gemma4_rms", "prepare": "rms_norm:prepare",
    "template": "manifests:rms_template", "fidelity": "manifests:rms_fidelity",
    "report_describe": ("manifests:rms_report_describe", ("gemma4",)),
    "generate": "manifests:generate_cells", "controls": "manifests:GEMMA4_RMS_CONTROLS"}

ENTRIES[("linear", "gemma4")] = {
    "priority": "P0", "shapes": "gemma4_linear:GEMMA4_LINEAR_SHAPES", "candidate": "gemma4_linear", "baseline": "cublas_linear",
    "axes": ("phase", "mode", "lengths", "concurrencies"), "cells": "gemma4_linear:gemma4_linear_cells",
    "shape_note": "Gemma 4 26B-A4B dense linears: gemma4_linear.GEMMA4_LINEAR_SHAPES",
    "resource_caveat": "DeepGEMM workspace",
    "cell_id": "gemma4_linear:linear_cell_id", "validate_case": "gemma4_linear:validate_case",
    "candidate_of": "gemma4_linear:candidate_of", "output_names": "contract:rms_output_names",
    "expected_outputs": "gemma4_linear:expected_outputs_linear", "resource_parts": "gemma4_linear:resource_parts",
    "provider_modules": "gemma4_linear:provider_modules", "prepare": "gemma4_linear:prepare",
    "template": "gemma4_linear:template", "measurement": "gemma4_linear:measurement",
    "fidelity": "gemma4_linear:manifest_fidelity", "generate": "manifests:generate_cells",
    "controls": "gemma4_linear:LINEAR_CONTROLS",
    "describe_not_applicable": "manifests:describe_not_applicable", "report_describe": "gemma4_linear:report_describe",
    "report_info": "gemma4_linear:report_info"}

ENTRIES[("moe", "gemma4")] = {
    "priority": "P0", "shapes": "gemma4_moe:GEMMA4_MOE_SHAPES", "candidate": "gemma4_moe",
    "axes": ("phase", "mode", "lengths", "concurrencies", "routings", "baselines"), "cells": "gemma4_moe:gemma4_moe_cells",
    "shape_note": "Gemma 4 26B-A4B routed experts (E=128, K=8, H=2816, I=704, GEGLU): gemma4_moe.GEMMA4_MOE_SHAPES",
    "cell_id": "gemma4_moe:moe_cell_id", "validate_case": "gemma4_moe:validate_case",
    "candidate_of": "gemma4_moe:candidate_of", "baseline_of": "gemma4_moe:baseline_of",
    "output_names": "gemma4_moe:output_names", "expected_outputs": "gemma4_moe:expected_outputs",
    "resource_parts": "gemma4_moe:resource_parts", "provider_modules": "gemma4_moe:provider_modules",
    "prepare": "gemma4_moe:prepare", "template": "gemma4_moe:template",
    "measurement": "gemma4_moe:measurement", "fidelity": "gemma4_moe:manifest_fidelity",
    "generate": "manifests:generate_cells", "controls": "gemma4_moe:MOE_CONTROLS",
    "report_describe": "gemma4_moe:report_describe", "report_info": "gemma4_moe:report_info"}

ENTRIES[("sliding_attention", "gemma4")] = {
    "default": True, "priority": "P0", "shapes": "gemma4_swa:SWA_SHAPES", "candidate": "gemma4_swa",
    "axes": ("phase", "mode", "lengths", "concurrencies", "kv_lengths", "window", "baselines"), "cells": "gemma4_swa:swa_cells",
    "shape_note": "Gemma 4 26B-A4B sliding window attention (W=1024, 16Q/8KV, D=256): gemma4_swa.SWA_SHAPES",
    "resource_caveat": "FlashInfer/flex_attention workspaces, rotated paged KV cache",
    "cell_id": "gemma4_swa:swa_cell_id", "validate_case": "gemma4_swa:validate_case",
    "candidate_of": "gemma4_swa:candidate_of", "baseline_of": "gemma4_swa:baseline_of",
    "output_names": "gemma4_swa:output_names", "expected_outputs": "gemma4_swa:expected_outputs",
    "resource_parts": "gemma4_swa:resource_parts", "provider_modules": "gemma4_swa:provider_modules",
    "prepare": "gemma4_swa:prepare", "template": "gemma4_swa:template",
    "measurement": "gemma4_swa:measurement", "fidelity": "gemma4_swa:manifest_fidelity",
    "generate": "manifests:generate_cells", "controls": "gemma4_swa:SWA_CONTROLS",
    "describe_not_applicable": "gemma4_swa:describe_not_applicable",
    "report_describe": "gemma4_swa:report_describe", "report_info": "gemma4_swa:report_info"}

ENTRIES[("attention", "gemma4")] = {
    "priority": "P0", "shapes": "gemma4_attention:ATTN_SHAPES", "candidate": "gemma4_attention",
    "axes": ("phase", "mode", "lengths", "concurrencies", "kv_lengths"),
    "cells": "gemma4_attention:attn_cells",
    "shape_note": "Gemma 4 26B-A4B global full attention (16Q/2KV, D=512, page=32): gemma4_attention.ATTN_SHAPES",
    "resource_caveat": "FlashInfer workspace, decoded KV workspace, rotated paged KV cache",
    "cell_id": "gemma4_attention:attn_cell_id", "validate_case": "gemma4_attention:validate_case",
    "candidate_of": "gemma4_attention:candidate_of", "baseline_of": "gemma4_attention:baseline_of",
    "output_names": "gemma4_attention:output_names", "expected_outputs": "gemma4_attention:expected_outputs",
    "resource_parts": "gemma4_attention:resource_parts", "provider_modules": "gemma4_attention:provider_modules",
    "prepare": "gemma4_attention:prepare", "template": "gemma4_attention:template",
    "measurement": "gemma4_attention:measurement", "fidelity": "gemma4_attention:manifest_fidelity",
    "graph_exact_required": "gemma4_attention:graph_exact_required",
    "generate": "manifests:generate_cells", "controls": "gemma4_attention:ATTN_CONTROLS",
    "describe_not_applicable": "gemma4_attention:describe_not_applicable",
    "report_describe": "gemma4_attention:report_describe", "report_info": "gemma4_attention:report_info"}

ENTRIES[("selected_head", "gemma4")] = {
    "default": True, "priority": "P0", "shapes": "gemma4_head:HEAD_SHAPES",
    "candidate": "gemma4_selected_head", "baseline": "liger_fused_ce",
    "axes": ("phase", "mode", "lengths", "concurrencies"), "cells": "gemma4_head:head_cells",
    "shape_note": "Gemma 4 26B-A4B selected log-prob LM head (V=262144, H=2816, softcap=30): gemma4_head.HEAD_SHAPES",
    "cell_id": "gemma4_head:head_cell_id", "validate_case": "gemma4_head:validate_case",
    "candidate_of": "gemma4_head:candidate_of", "output_names": "gemma4_head:output_names",
    "expected_outputs": "gemma4_head:expected_outputs", "resource_parts": "gemma4_head:resource_parts",
    "provider_modules": "gemma4_head:provider_modules", "prepare": "gemma4_head:prepare",
    "template": "gemma4_head:template", "measurement": "gemma4_head:measurement",
    "fidelity": "gemma4_head:manifest_fidelity", "generate": "manifests:generate_cells",
    "controls": "gemma4_head:HEAD_CONTROLS",
    "report_describe": "gemma4_head:report_describe", "report_info": "gemma4_head:report_info"}

for _g4_fam, _g4_cand, _g4_base, _g4_shapes, _g4_default in (
    ("fused_add_norm", "gemma4_fused_add_norm", "liger_add_norm", "FUSED_ADD_NORM_SHAPES", False),
    ("gated_gelu", "gemma4_gated_gelu", "liger_geglu", "GATED_GELU_SHAPES", True),
    ("rope", "gemma4_rope", "liger_rope", "ROPE_SHAPES", True),
    ("moe_route", "gemma4_moe_route", "torch_gemma4_route", "MOE_ROUTE_SHAPES", False),
):
    _g4_entry = {
        "priority": "P1", "shapes": f"gemma4_leaves:{_g4_shapes}", "candidate": _g4_cand, "baseline": _g4_base,
        "axes": ("phase", "mode", "lengths", "concurrencies", "baselines") if _g4_fam in ("moe_route", "fused_add_norm", "rope") else ("phase", "mode", "lengths", "concurrencies"),
        "cells": ("gemma4_leaves:leaf_cells", (_g4_fam,)),
        "shape_note": "Gemma 4 26B-A4B leaf kernels: gemma4_leaves.FAMILIES",
        "cell_id": ("gemma4_leaves:leaf_cell_id", (_g4_fam,)),
        "validate_case": "gemma4_leaves:validate_case",
        "candidate_of": "registry:declared_candidate",
        "output_names": "gemma4_leaves:output_names",
        "expected_outputs": "gemma4_leaves:expected_outputs",
        "resource_parts": "gemma4_leaves:resource_parts",
        "provider_modules": "gemma4_leaves:provider_modules",
        "prepare": "gemma4_leaves:prepare",
        "template": ("gemma4_leaves:template", (_g4_fam,)),
        "fidelity": "gemma4_leaves:manifest_fidelity",
        "generate": "manifests:generate_cells",
        "controls": ("gemma4_leaves:CONTROLS", (_g4_fam,)),
        "describe_not_applicable": "manifests:describe_not_applicable",
        "report_describe": "gemma4_leaves:report_describe",
        "report_info": "gemma4_leaves:report_info",
    }
    if _g4_fam in ("moe_route", "fused_add_norm", "rope"):
        _g4_entry["baseline_of"] = "gemma4_leaves:baseline_of"
    if _g4_default:
        _g4_entry["default"] = True
    ENTRIES[(_g4_fam, "gemma4")] = _g4_entry

# Qwen3.8-Flash-Next (48 layers = 36 GDN + 12 QSA, 48 Sparse MoE E=512 top-10, 97 4-stream GR + 1 PLE, V=248320).
ENTRIES[("rms_norm", "qwen38")] = {
    "priority": "P1", "shapes": QWEN38_RMS_SHAPES, "candidate": "qwen38_rms", "baseline": "liger_rms",
    "candidates": {"F_inference": ("qwen38_rms",), "F_training": ("qwen38_rms",),
                   "B": ("qwen38_rms",), "F+B": ("qwen38_rms",)},
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": ("contract:model_rms_cells", ("qwen38",)),
    "shape_note": "Qwen3.8-Flash-Next zero-centered RMSNorm instances: registry.QWEN38_RMS_SHAPES",
    "shape_label": "registry.QWEN38_RMS_SHAPES",
    "cell_id": "contract:cell_id", "validate_case": "contract:validate_rms_case",
    "candidate_of": "contract:rms_candidate_of", "baseline_of": "contract:rms_baseline_of",
    "output_names": "contract:rms_output_names",
    "expected_outputs": "runner:rms_expected_outputs", "resource_parts": "contract:rms_resource_parts",
    "provider_modules": "rms_norm:qwen38_rms_provider_modules", "bind": "rms_norm:bind_qwen38_rms", "prepare": "rms_norm:prepare",
    "template": "manifests:rms_template", "fidelity": "manifests:rms_fidelity",
    "report_describe": ("manifests:rms_report_describe", ("qwen38",)),
    "generate": "manifests:generate_cells", "controls": "manifests:QWEN38_RMS_CONTROLS"}

ENTRIES[("linear", "qwen38")] = {
    "priority": "P0", "shapes": "qwen38_linear:QWEN38_LINEAR_SHAPES", "candidate": "qwen38_linear", "baseline": "cublas_linear",
    "axes": ("phase", "mode", "lengths", "concurrencies"), "cells": "qwen38_linear:qwen38_linear_cells",
    "shape_note": "Qwen3.8-Flash-Next dense BF16 linears: qwen38_linear.QWEN38_LINEAR_SHAPES",
    "resource_caveat": "DeepGEMM / QuACK workspace",
    "cell_id": "qwen38_linear:linear_cell_id", "validate_case": "qwen38_linear:validate_case",
    "candidate_of": "qwen38_linear:candidate_of", "output_names": "contract:rms_output_names",
    "expected_outputs": "qwen38_linear:expected_outputs_linear", "resource_parts": "qwen38_linear:resource_parts",
    "provider_modules": "qwen38_linear:provider_modules", "prepare": "qwen38_linear:prepare",
    "template": "qwen38_linear:template", "measurement": "qwen38_linear:measurement",
    "fidelity": "qwen38_linear:manifest_fidelity", "generate": "manifests:generate_cells",
    "controls": "qwen38_linear:LINEAR_CONTROLS",
    "describe_not_applicable": "manifests:describe_not_applicable",
    "report_describe": "qwen38_linear:report_describe", "report_info": "qwen38_linear:report_info"}

ENTRIES[("o_projection", "qwen38")] = {
    "default": True, "priority": "P0", "shapes": "qwen38_o_proj:OPROJ_SHAPES", "candidate": "qwen38_o_proj", "baseline": "cublas_linear",
    "axes": ("phase", "mode", "lengths", "concurrencies"), "cells": "qwen38_o_proj:oproj_cells",
    "shape_note": "Qwen3.8-Flash-Next 4-leaf K=6144->2560 SM100 CuTe O-projection: qwen38_o_proj.OPROJ_SHAPES",
    "resource_caveat": "CuTe JIT compile / TMA workspace",
    "cell_id": "qwen38_o_proj:oproj_cell_id", "validate_case": "qwen38_o_proj:validate_case",
    "candidate_of": "qwen38_o_proj:candidate_of", "output_names": "contract:rms_output_names",
    "expected_outputs": "qwen38_o_proj:expected_outputs", "resource_parts": "qwen38_o_proj:resource_parts",
    "provider_modules": "qwen38_o_proj:provider_modules", "prepare": "qwen38_o_proj:prepare",
    "template": "qwen38_o_proj:template", "measurement": "qwen38_o_proj:measurement",
    "fidelity": "qwen38_o_proj:manifest_fidelity", "generate": "manifests:generate_cells",
    "controls": "qwen38_o_proj:OPROJ_CONTROLS",
    "describe_not_applicable": "manifests:describe_not_applicable",
    "report_describe": "qwen38_o_proj:report_describe", "report_info": "qwen38_o_proj:report_info"}

ENTRIES[("gated_residual", "qwen38")] = {
    "default": True, "priority": "P0", "shapes": "qwen38_gr:GR_SHAPES", "candidate": "qwen38_gr", "baseline": "pytorch_gr",
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": "qwen38_gr:gr_cells",
    "shape_note": "Qwen3.8-Flash-Next 4-stream Gated Residual + Virtual-S10 K=10240: qwen38_gr.GR_SHAPES",
    "resource_caveat": "QuACK split-10 / CuTe VirtualGemmSm100 workspace",
    "cell_id": "qwen38_gr:gr_cell_id", "validate_case": "qwen38_gr:validate_case",
    "candidate_of": "qwen38_gr:candidate_of", "baseline_of": "qwen38_gr:baseline_of",
    "output_names": "qwen38_gr:output_names",
    "expected_outputs": "qwen38_gr:expected_outputs", "resource_parts": "qwen38_gr:resource_parts",
    "provider_modules": "qwen38_gr:provider_modules", "prepare": "qwen38_gr:prepare",
    "template": "qwen38_gr:template", "measurement": "qwen38_gr:measurement",
    "fidelity": "qwen38_gr:manifest_fidelity", "generate": "manifests:generate_cells",
    "controls": "qwen38_gr:GR_CONTROLS",
    "describe_not_applicable": "manifests:describe_not_applicable",
    "report_describe": "qwen38_gr:report_describe", "report_info": "qwen38_gr:report_info"}

ENTRIES[("moe", "qwen38")] = {
    "priority": "P0", "shapes": "qwen38_moe:QWEN38_MOE_SHAPES", "candidate": "qwen38_moe",
    "axes": ("phase", "mode", "lengths", "concurrencies", "routings", "baselines"), "cells": "qwen38_moe:qwen38_moe_cells",
    "shape_note": "Qwen3.8-Flash-Next routed experts (E=512 4x128 EP4, K=10, H=2560, I=640, SwiGLU): qwen38_moe.QWEN38_MOE_SHAPES",
    "resource_caveat": "QuACK / FlashInfer grouped-GEMM workspace, rotated expert weight copies",
    "cell_id": "qwen38_moe:moe_cell_id", "validate_case": "qwen38_moe:validate_case",
    "candidate_of": "qwen38_moe:candidate_of", "baseline_of": "qwen38_moe:baseline_of",
    "output_names": "qwen38_moe:output_names", "expected_outputs": "qwen38_moe:expected_outputs",
    "resource_parts": "qwen38_moe:resource_parts", "provider_modules": "qwen38_moe:provider_modules",
    "prepare": "qwen38_moe:prepare", "template": "qwen38_moe:template",
    "measurement": "qwen38_moe:measurement", "fidelity": "qwen38_moe:manifest_fidelity",
    "generate": "manifests:generate_cells", "controls": "qwen38_moe:MOE_CONTROLS",
    "report_describe": "qwen38_moe:report_describe", "report_info": "qwen38_moe:report_info"}

ENTRIES[("gdn", "qwen38")] = {
    "priority": "P0", "shapes": "qwen38_gdn:QWEN38_GDN_SHAPES", "candidate": "qwen38_gdn",
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": "qwen38_gdn:qwen38_gdn_cells",
    "shape_note": "Qwen3.8-Flash-Next GDN (TP4 Hk=4/Hv=12 rollout, Hk=16/Hv=48 train, K=V=128, C=64): qwen38_gdn.QWEN38_GDN_SHAPES",
    "resource_caveat": "Triton/CuTe GDN workspaces, rotated recurrent state copies",
    "cell_id": "qwen38_gdn:gdn_cell_id", "validate_case": "qwen38_gdn:validate_case",
    "candidate_of": "qwen38_gdn:candidate_of", "baseline_of": "registry:manifest_baseline",
    "output_names": "qwen38_gdn:output_names_gdn", "expected_outputs": "qwen38_gdn:expected_outputs_gdn",
    "resource_parts": "qwen38_gdn:resource_parts", "provider_modules": "qwen38_gdn:provider_modules",
    "prepare": "qwen38_gdn:prepare", "template": "qwen38_gdn:template",
    "measurement": "qwen38_gdn:measurement", "fidelity": "qwen38_gdn:manifest_fidelity",
    "generate": "manifests:generate_cells", "controls": "qwen38_gdn:GDN_CONTROLS",
    "describe_not_applicable": "manifests:describe_not_applicable",
    "report_describe": "qwen38_gdn:report_describe", "report_info": "qwen38_gdn:report_info"}

ENTRIES[("qsa", "qwen38")] = {
    "default": True, "priority": "P0", "shapes": "qwen38_qsa:QSA_SHAPES", "candidate": "qwen38_qsa",
    "axes": ("phase", "mode", "lengths", "concurrencies", "kv_lengths", "baselines"), "cells": "qwen38_qsa:qsa_cells",
    "shape_note": "Qwen3.8-Flash-Next QSA sparse attention (TP4 6Q/1KV paged rollout, 24Q/2KV contiguous + CuTe DSA carrier train): qwen38_qsa.QSA_SHAPES",
    "resource_caveat": "FlashInfer / flex_attention workspaces, QsaDsaBridge D=576/H=16 carrier buffers",
    "cell_id": "qwen38_qsa:qsa_cell_id", "validate_case": "qwen38_qsa:validate_case",
    "candidate_of": "qwen38_qsa:candidate_of", "baseline_of": "qwen38_qsa:baseline_of",
    "output_names": "qwen38_qsa:output_names", "expected_outputs": "qwen38_qsa:expected_outputs",
    "resource_parts": "qwen38_qsa:resource_parts", "provider_modules": "qwen38_qsa:provider_modules",
    "prepare": "qwen38_qsa:prepare", "template": "qwen38_qsa:template",
    "measurement": "qwen38_qsa:measurement", "fidelity": "qwen38_qsa:manifest_fidelity",
    "graph_exact_required": "qwen38_qsa:graph_exact_required",
    "generate": "manifests:generate_cells", "controls": "qwen38_qsa:QSA_CONTROLS",
    "describe_not_applicable": "qwen38_qsa:describe_not_applicable",
    "report_describe": "qwen38_qsa:report_describe", "report_info": "qwen38_qsa:report_info"}

ENTRIES[("selected_head", "qwen38")] = {
    "priority": "P0", "shapes": "qwen38_head:HEAD_SHAPES",
    "candidate": "qwen38_selected_head", "baseline": "liger_fused_ce",
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": "qwen38_head:head_cells",
    "shape_note": "Qwen3.8-Flash-Next selected log-prob LM head (V=248320, H=2560, chunk=1024): qwen38_head.HEAD_SHAPES",
    "resource_caveat": "1024-row BF16 logit + FP32 softmax chunk buffers",
    "cell_id": "qwen38_head:head_cell_id", "validate_case": "qwen38_head:validate_case",
    "candidate_of": "qwen38_head:candidate_of", "baseline_of": "qwen38_head:baseline_of",
    "output_names": "qwen38_head:output_names",
    "expected_outputs": "qwen38_head:expected_outputs", "resource_parts": "qwen38_head:resource_parts",
    "provider_modules": "qwen38_head:provider_modules", "prepare": "qwen38_head:prepare",
    "template": "qwen38_head:template", "measurement": "qwen38_head:measurement",
    "fidelity": "qwen38_head:manifest_fidelity", "generate": "manifests:generate_cells",
    "controls": "qwen38_head:HEAD_CONTROLS",
    "report_describe": "qwen38_head:report_describe", "report_info": "qwen38_head:report_info"}

for _q38_fam, _q38_cand, _q38_base, _q38_shapes in (
    ("moe_route", "qwen38_route", "torch_qwen38_route", "MOE_ROUTE_SHAPES"),
    ("rope", "qwen38_qk_gate", "torch_qwen38_qk_gate", "ROPE_SHAPES"),
):
    _q38_entry = {
        "priority": "P1", "shapes": f"qwen38_leaves:{_q38_shapes}", "candidate": _q38_cand, "baseline": _q38_base,
        "axes": ("phase", "mode", "lengths", "concurrencies", "baselines") if _q38_fam == "moe_route" else ("phase", "mode", "lengths", "concurrencies"),
        "cells": ("qwen38_leaves:leaf_cells", (_q38_fam,)),
        "shape_note": "Qwen3.8-Flash-Next leaf kernels: qwen38_leaves.FAMILIES",
        "cell_id": ("qwen38_leaves:leaf_cell_id", (_q38_fam,)),
        "validate_case": "qwen38_leaves:validate_case",
        "candidate_of": "registry:declared_candidate",
        "output_names": "qwen38_leaves:output_names",
        "expected_outputs": "qwen38_leaves:expected_outputs",
        "resource_parts": "qwen38_leaves:resource_parts",
        "provider_modules": "qwen38_leaves:provider_modules",
        "prepare": "qwen38_leaves:prepare",
        "template": ("qwen38_leaves:template", (_q38_fam,)),
        "fidelity": "qwen38_leaves:manifest_fidelity",
        "generate": "manifests:generate_cells",
        "controls": ("qwen38_leaves:CONTROLS", (_q38_fam,)),
        "describe_not_applicable": "manifests:describe_not_applicable",
        "report_describe": "qwen38_leaves:report_describe",
        "report_info": "qwen38_leaves:report_info",
    }
    if _q38_fam == "moe_route":
        _q38_entry["baseline_of"] = "qwen38_leaves:baseline_of"
    ENTRIES[(_q38_fam, "qwen38")] = _q38_entry

# GLM-5.3 (744B MoE + MLA + DSA IndexShare, 78 layers = 3 dense + 75 sparse E=256 top-8, V=154880, H=6144).
ENTRIES[("rms_norm", "glm5")] = {
    "priority": "P1", "shapes": GLM5_RMS_SHAPES, "candidate": "glm5_rms", "baseline": "liger_rms",
    "candidates": {"F_inference": ("glm5_rms",), "F_training": ("glm5_rms",),
                   "B": ("glm5_rms",), "F+B": ("glm5_rms",)},
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": ("contract:model_rms_cells", ("glm5",)),
    "shape_note": "GLM-5.3 standard SM100 RMSNorm instances: registry.GLM5_RMS_SHAPES",
    "shape_label": "registry.GLM5_RMS_SHAPES",
    "cell_id": "contract:cell_id", "validate_case": "contract:validate_rms_case",
    "candidate_of": "contract:rms_candidate_of", "baseline_of": "contract:rms_baseline_of",
    "output_names": "contract:rms_output_names",
    "expected_outputs": "runner:rms_expected_outputs", "resource_parts": "contract:rms_resource_parts",
    "provider_modules": "rms_norm:glm5_rms_provider_modules", "bind": "rms_norm:bind_glm5_rms", "prepare": "rms_norm:prepare",
    "template": "manifests:rms_template", "fidelity": "manifests:rms_fidelity",
    "report_describe": ("manifests:rms_report_describe", ("glm5",)),
    "generate": "manifests:generate_cells", "controls": "manifests:GLM5_RMS_CONTROLS"}

ENTRIES[("selected_head", "glm5")] = {
    "priority": "P0", "shapes": "glm5_head:HEAD_SHAPES",
    "candidate": "glm5_selected_head", "baseline": "liger_fused_ce",
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": "glm5_head:head_cells",
    "shape_note": "GLM-5.3 selected log-prob LM head (V=154880, H=6144, chunk=2048): glm5_head.HEAD_SHAPES",
    "resource_caveat": "2048-row BF16 logit + FP32 softmax chunk buffers",
    "cell_id": "glm5_head:head_cell_id", "validate_case": "glm5_head:validate_case",
    "candidate_of": "glm5_head:candidate_of", "baseline_of": "glm5_head:baseline_of",
    "output_names": "glm5_head:output_names",
    "expected_outputs": "glm5_head:expected_outputs", "resource_parts": "glm5_head:resource_parts",
    "provider_modules": "glm5_head:provider_modules", "prepare": "glm5_head:prepare",
    "template": "glm5_head:template", "measurement": "glm5_head:measurement",
    "fidelity": "glm5_head:manifest_fidelity", "generate": "manifests:generate_cells",
    "controls": "glm5_head:HEAD_CONTROLS",
    "report_describe": "glm5_head:report_describe", "report_info": "glm5_head:report_info"}

# Inkling-2-Small (594B-A19B MoE + Hybrid SWA/Global Attention + ShortConv + Block AttnRes, 48L, H=4608, V=200058).
ENTRIES[("rms_norm", "inkling2")] = {
    "priority": "P1", "shapes": INKLING2_RMS_SHAPES, "candidate": "inkling2_rms", "baseline": "liger_rms",
    "candidates": {"F_inference": ("inkling2_rms",), "F_training": ("inkling2_rms",),
                   "B": ("inkling2_rms",), "F+B": ("inkling2_rms",)},
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": ("contract:model_rms_cells", ("inkling2",)),
    "shape_note": "Inkling-2-Small standard SM100 RMSNorm instances: registry.INKLING2_RMS_SHAPES",
    "shape_label": "registry.INKLING2_RMS_SHAPES",
    "cell_id": "contract:cell_id", "validate_case": "contract:validate_rms_case",
    "candidate_of": "contract:rms_candidate_of", "baseline_of": "contract:rms_baseline_of",
    "output_names": "contract:rms_output_names",
    "expected_outputs": "runner:rms_expected_outputs", "resource_parts": "contract:rms_resource_parts",
    "provider_modules": "rms_norm:inkling2_rms_provider_modules", "bind": "rms_norm:bind_inkling2_rms", "prepare": "rms_norm:prepare",
    "template": "manifests:rms_template", "fidelity": "manifests:rms_fidelity",
    "report_describe": ("manifests:rms_report_describe", ("inkling2",)),
    "generate": "manifests:generate_cells", "controls": "manifests:INKLING2_RMS_CONTROLS"}

# DeepSeek-V4.1-Flash (40L CSA2 Sparse MQA + Two-Level Indexer + mHC + Engram + Dual RoPE + Pure-FP8 MoE, H=5120, V=129280).
ENTRIES[("rms_norm", "deepseek_v41")] = {
    "priority": "P1", "shapes": DSV41_RMS_SHAPES, "candidate": "dsv41_rms", "baseline": "liger_rms",
    "candidates": {"F_inference": ("dsv41_rms",), "F_training": ("dsv41_rms",),
                   "B": ("dsv41_rms",), "F+B": ("dsv41_rms",)},
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"),
    "cells": ("contract:model_rms_cells", ("deepseek_v41",)),
    "shape_note": "DeepSeek-V4.1-Flash standard SM100 RMSNorm instances: registry.DSV41_RMS_SHAPES",
    "shape_label": "registry.DSV41_RMS_SHAPES",
    "cell_id": "contract:cell_id", "validate_case": "contract:validate_rms_case",
    "candidate_of": "contract:rms_candidate_of", "baseline_of": "contract:rms_baseline_of",
    "output_names": "contract:rms_output_names",
    "expected_outputs": "runner:rms_expected_outputs", "resource_parts": "contract:rms_resource_parts",
    "provider_modules": "rms_norm:dsv41_rms_provider_modules", "bind": "rms_norm:bind_dsv41_rms", "prepare": "rms_norm:prepare",
    "template": "manifests:rms_template", "fidelity": "manifests:rms_fidelity",
    "report_describe": ("manifests:rms_report_describe", ("deepseek_v41",)),
    "generate": "manifests:generate_cells", "controls": "manifests:DSV41_RMS_CONTROLS",
}

ENTRIES[("selected_head", "deepseek_v41")] = {
    "priority": "P0", "shapes": "deepseek_v41_head:HEAD_SHAPES",
    "candidate": "dsv41_selected_head", "baseline": "liger_fused_ce",
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"), "cells": "deepseek_v41_head:head_cells",
    "shape_note": "DeepSeek-V4.1-Flash selected log-prob LM head (V=129280, H=5120, chunk=2048): deepseek_v41_head.HEAD_SHAPES",
    "resource_caveat": "2048-row BF16 logit + FP32 softmax chunk buffers",
    "cell_id": "deepseek_v41_head:head_cell_id", "validate_case": "deepseek_v41_head:validate_case",
    "candidate_of": "deepseek_v41_head:candidate_of", "baseline_of": "deepseek_v41_head:baseline_of",
    "output_names": "deepseek_v41_head:output_names",
    "expected_outputs": "deepseek_v41_head:expected_outputs", "resource_parts": "deepseek_v41_head:resource_parts",
    "provider_modules": "deepseek_v41_head:provider_modules", "prepare": "deepseek_v41_head:prepare",
    "template": "deepseek_v41_head:template", "measurement": "deepseek_v41_head:measurement",
    "fidelity": "deepseek_v41_head:manifest_fidelity", "generate": "manifests:generate_cells",
    "controls": "deepseek_v41_head:HEAD_CONTROLS",
    "report_describe": "deepseek_v41_head:report_describe", "report_info": "deepseek_v41_head:report_info",
}

ENTRIES[("sparse_mqa", "deepseek_v41")] = {
    "default": True, "priority": "P0", "shapes": "deepseek_v41_attention:SPARSE_MQA_SHAPES",
    "candidate": "dsv41_sparse_mqa", "baseline": "veomni_tilelang_sparse_mqa",
    "axes": ("phase", "mode", "lengths", "concurrencies", "kv_lengths"),
    "cells": "deepseek_v41_attention:mqa_cells",
    "shape_note": "DeepSeek-V4.1-Flash CSA2/SWA Sparse MQA (H=64/8, D=512, K=640/128): deepseek_v41_attention.SPARSE_MQA_SHAPES",
    "resource_caveat": "SM100 CuTe Pure-FP8 backward & VeOmni TileLang workspaces",
    "cell_id": "deepseek_v41_attention:mqa_cell_id", "validate_case": "deepseek_v41_attention:mqa_validate_case",
    "output_names": "deepseek_v41_attention:mqa_output_names",
    "expected_outputs": "deepseek_v41_attention:mqa_expected_outputs",
    "resource_parts": "deepseek_v41_attention:mqa_resource_parts",
    "provider_modules": "deepseek_v41_attention:mqa_provider_modules",
    "prepare": "deepseek_v41_attention:mqa_prepare", "template": "deepseek_v41_attention:mqa_template",
    "measurement": "deepseek_v41_attention:mqa_measurement", "fidelity": "deepseek_v41_attention:mqa_manifest_fidelity",
    "graph_exact_required": "deepseek_v41_attention:mqa_graph_exact_required",
    "generate": "manifests:generate_cells", "controls": "deepseek_v41_attention:SPARSE_MQA_CONTROLS",
    "describe_not_applicable": "manifests:describe_not_applicable",
    "report_describe": "deepseek_v41_attention:mqa_report_describe",
    "report_info": "deepseek_v41_attention:mqa_report_info",
}

ENTRIES[("indexer", "deepseek_v41")] = {
    "default": True, "priority": "P0", "shapes": "deepseek_v41_attention:INDEXER_SHAPES",
    "candidate": "dsv41_indexer", "baseline": "veomni_tilelang_indexer",
    "axes": ("phase", "mode", "lengths", "concurrencies", "kv_lengths"),
    "cells": "deepseek_v41_attention:idx_cells",
    "shape_note": "DeepSeek-V4.1-Flash Two-Level Indexer (H=32, D=128, top_k=512, L1/L2/student): deepseek_v41_attention.INDEXER_SHAPES",
    "resource_caveat": "bounded 208 MiB FP32 score slab & TileLang chunk buffers",
    "cell_id": "deepseek_v41_attention:idx_cell_id", "validate_case": "deepseek_v41_attention:idx_validate_case",
    "output_names": "deepseek_v41_attention:idx_output_names",
    "expected_outputs": "deepseek_v41_attention:idx_expected_outputs",
    "resource_parts": "deepseek_v41_attention:idx_resource_parts",
    "provider_modules": "deepseek_v41_attention:idx_provider_modules",
    "prepare": "deepseek_v41_attention:idx_prepare", "template": "deepseek_v41_attention:idx_template",
    "measurement": "deepseek_v41_attention:idx_measurement", "fidelity": "deepseek_v41_attention:idx_manifest_fidelity",
    "graph_exact_required": "deepseek_v41_attention:idx_graph_exact_required",
    "generate": "manifests:generate_cells", "controls": "deepseek_v41_attention:INDEXER_CONTROLS",
    "describe_not_applicable": "manifests:describe_not_applicable",
    "report_describe": "deepseek_v41_attention:idx_report_describe",
    "report_info": "deepseek_v41_attention:idx_report_info",
}

ENTRIES[("moe", "deepseek_v41")] = {
    "priority": "P0", "shapes": "deepseek_v41_moe:DSV41_MOE_SHAPES",
    "candidate": "dsv41_fp8_moe", "baseline": "dsv41_fp8_moe_unclamped",
    "axes": ("phase", "mode", "lengths", "concurrencies", "routings", "baselines"),
    "cells": "deepseek_v41_moe:moe_cells",
    "shape_note": "DeepSeek-V4.1-Flash EP=8 Pure-FP8 MoE (E_local=48, K=6, H=5120, I=2304, swiglu_limit=10.0): deepseek_v41_moe.DSV41_MOE_SHAPES",
    "resource_caveat": "DeepGEMM / SM100 CuTe small-M FP8 workspace & rotated expert weights",
    "cell_id": "deepseek_v41_moe:moe_cell_id", "validate_case": "deepseek_v41_moe:validate_case",
    "candidate_of": "deepseek_v41_moe:candidate_of", "baseline_of": "deepseek_v41_moe:baseline_of",
    "output_names": "deepseek_v41_moe:output_names", "expected_outputs": "deepseek_v41_moe:expected_outputs",
    "resource_parts": "deepseek_v41_moe:resource_parts", "provider_modules": "deepseek_v41_moe:provider_modules",
    "prepare": "deepseek_v41_moe:prepare", "template": "deepseek_v41_moe:template",
    "measurement": "deepseek_v41_moe:measurement", "fidelity": "deepseek_v41_moe:manifest_fidelity",
    "graph_exact_required": "deepseek_v41_moe:graph_exact_required",
    "generate": "manifests:generate_cells", "controls": "deepseek_v41_moe:MOE_CONTROLS",
    "report_describe": "deepseek_v41_moe:report_describe", "report_info": "deepseek_v41_moe:report_info",
}

for _dsv_fam, (_dsv_prio, _dsv_cand, _dsv_base, _dsv_shapes, _dsv_default) in (
    ("mhc", ("P0", "dsv41_mhc", "veomni_triton_mhc", "deepseek_v41_leaves:MHC_SHAPES", True)),
    ("engram", ("P1", "dsv41_engram", "torch_dsv41_engram", "deepseek_v41_leaves:ENGRAM_SHAPES", True)),
    ("rope", ("P1", "dsv41_rope", "torch_dsv41_rope", "deepseek_v41_leaves:ROPE_SHAPES", False)),
    ("moe_route", ("P1", "dsv41_route", "torch_dsv41_route", "deepseek_v41_leaves:MOE_ROUTE_SHAPES", False)),
):
    _dsv_entry = {
        "priority": _dsv_prio, "shapes": _dsv_shapes, "candidate": _dsv_cand, "baseline": _dsv_base,
        "axes": ("phase", "mode", "lengths", "concurrencies"),
        "cells": ("deepseek_v41_leaves:leaf_cells", (_dsv_fam,)),
        "shape_note": f"DeepSeek-V4.1-Flash {_dsv_fam}: {_dsv_shapes}",
        "cell_id": ("deepseek_v41_leaves:leaf_cell_id", (_dsv_fam,)),
        "validate_case": "deepseek_v41_leaves:validate_case",
        "output_names": "deepseek_v41_leaves:output_names",
        "expected_outputs": "deepseek_v41_leaves:expected_outputs",
        "resource_parts": "deepseek_v41_leaves:resource_parts",
        "provider_modules": "deepseek_v41_leaves:provider_modules",
        "prepare": "deepseek_v41_leaves:prepare",
        "template": ("deepseek_v41_leaves:template", (_dsv_fam,)),
        "fidelity": "deepseek_v41_leaves:manifest_fidelity",
        "generate": "manifests:generate_cells",
        "controls": ("deepseek_v41_leaves:CONTROLS", (_dsv_fam,)),
        "report_describe": ("deepseek_v41_leaves:report_describe", (_dsv_fam,)),
        "report_info": ("deepseek_v41_leaves:report_info", (_dsv_fam,)),
    }
    if _dsv_default:
        _dsv_entry["default"] = True
    ENTRIES[(_dsv_fam, "deepseek_v41")] = _dsv_entry


# =========================================================================== Qwen4-35B-A3B shape tables
# Frozen geometry from src/invariant_kernel/kernels/qwen38/spec.py:QWEN4_35B_A3B_SPEC:
# 40 layers (30 GDN 16K/32V D=128 + 10 QSA 16Q/2KV D=256), H=2048, hc=4 hyper=8192 low_rank=256 split_k=8,
# E=256/K=8/I=512 (ep_tree_leaves=0), PLE at layer 2, V=248320, default rollout TP=1.
_Q4_SPEC = f"{_K}/qwen38/spec.py:258-290 (QWEN4_35B_A3B_SPEC)"
_Q4_REUSE_LINEAR_BWD = (
    "reuse: backward is two cuBLAS torch.mm (dX = dY W, dW = dY^T X) in BOTH arms "
    "(transformers/controlled_linear.py:61-72 ControlledLinear.backward); covered by declaration; "
    "F+B measures the forward-kernel delta."
)
_Q4_GR_NO_TRAIN_MERGED = (
    "HF/FSDP training executes split gr_down_n256k8192 and gr_inject_n4k8192; "
    "the padded merged 272x8192 projection is rollout-only"
)
_Q4_GR_NO_TRAIN_GLUE = (
    "rollout-only fused Triton glue; HF/FSDP training runs unfused PyTorch autograd ops"
)
_Q4_QSA_NA_ROLLOUT_TRAIN = (
    "HF/FSDP training executes contiguous 16Q/2KV QSA (`train`); paged 16Q/2KV QSA "
    "(`rollout`) exists only in rollout (F_inference)"
)
_Q4_QSA_NA_TRAIN_INFER = (
    "rollout F_inference executes paged 16Q/2KV QSA (`rollout`); contiguous 16Q/2KV QSA "
    "(`train`) is the HF/FSDP training path"
)
_Q4_QSA_NA_PRE_INDEXER = (
    "vllm_coupled: QSA pre-indexer compression and initial block top-k require custom vLLM C++ ops "
    "outside standalone kbench interpreters"
)

QWEN4_35B_MOE_SHAPES = {
    "routed": {
        "width": 2048, "hidden": 2048, "experts": 256, "top_k": 8, "intermediate": 512, "count": 40,
        "w13": [256, 1024, 2048], "w2": [256, 2048, 512],
        "w13_layout": "concat (gate rows 0..511, up rows 512..1023)",
        "sources": [
            _Q4_SPEC,
            f"{_K}/qwen38/moe_complete.py (single-pass E=256/K=8/H=2048/I=512 ep_tree_leaves=0)",
            f"{_K}/common/moe/sm100_swiglu.py (sm100_swiglu_moe_forward)",
            f"{_K}/common/moe/sm100_swiglu_backward.py (sm100_swiglu_moe_backward_from_state)",
        ],
    },
}

QWEN4_35B_GDN_SHAPES = {
    "scan": {
        "role": "GDN recurrence (Hk=16, Hv=32, K=V=128, C=64, conv_d=8192), 30 layers",
        "count": 30, "runnable": True, "hq": 16, "hv": 32, "hd": 128, "width": 8192,
        "sources": [
            _Q4_SPEC,
            f"{_K}/gdn/chunk_synced_state.py (_prefill_native / decode)",
            f"{_K}/gdn/ops.py (_GdnNativeChunkSyncedAutograd)",
            f"{_K}/gdn/cute_prefill.py, {_K}/gdn/cute_recurrent.py",
        ],
    },
    "conv": {
        "role": "causal conv1d (kernel 4, 8192 channels, SiLU) + FLA conv backward",
        "count": 30, "runnable": False, "width": 8192,
        "declaration": (
            "reuse",
            "reuse: Qwen4-35B GDN conv calls stock vLLM causal_conv1d_fn/causal_conv1d_update in forward "
            "and stock FLA causal_conv1d_bwd in backward, identical to an OSS baseline",
        ),
        "sources": [_Q4_SPEC, f"{_K}/gdn/chunk_synced_state.py"],
    },
    "resync": {
        "role": "64-token CPR boundary resync (layer_batched_resync across 30 layers)",
        "count": 30, "runnable": False, "width": 8192, "cells": (("F_inference", "decode"),),
        "declaration": (
            "no_baseline",
            "no OSS counterpart: 64-token CPR boundary resync closes chunked recurrent state outside "
            "the decode CUDA graph; FLA/vLLM have no entry/running split",
        ),
        "sources": [_Q4_SPEC, f"{_K}/gdn/chunk_synced_state.py:408"],
    },
}


def _build_q4_linear_shapes():
    rows = (
        (12288, 2048, 30, "rollout P D (TP1 GDN packed in_proj_qkvz)", False, "attention_sm100",
         "rollout TP1 GDN packed in_proj_qkvz (q 2048 + k 2048 + v 4096 + z 4096)",
         "HF training splits GDN input projections into in_proj_qkv/z (n8192k2048, n4096k2048); packed 12288x2048 is rollout-only",
         f"{_K}/qwen38/linear.py"),
        (64, 2048, 30, "rollout P D (TP1 GDN packed in_proj_ba)", False, "attention_sm100",
         "rollout TP1 GDN packed in_proj_ba (b 32 + a 32)",
         "HF training calls split in_proj_b and in_proj_a (n32k2048, count=60); packed 64x2048 is rollout-only",
         f"{_K}/qwen38/linear.py"),
        (9216, 2048, 10, "rollout P D (TP1 QSA packed qkv_proj)", False, "attention_sm100",
         "rollout TP1 QSA packed qkv_proj (q+gate 8192 + k 512 + v 512)",
         "HF training calls split q_proj/k_proj/v_proj (n8192k2048, n512k2048); packed 9216x2048 is rollout-only",
         f"{_K}/qwen38/linear.py"),
        (640, 2048, 10, "rollout P D, HF F (replicated QSA indexer.index_qk_proj)", False, "attention_sm100",
         "QSA replicated indexer.index_qk_proj (4Q*128 + 1K*128)",
         "indexer.index_qk_proj runs inside torch.no_grad() in HF training; forward-only",
         f"{_K}/qwen38/linear.py"),
        (8192, 2048, 41, "HF F/training (GDN in_proj_qkv 30, QSA q_proj 10, PLE key_proj 1)", True, "attention_sm100",
         "HF/FSDP GDN in_proj_qkv (30), QSA q_proj+gate (10), and PLE key_proj (1)", None, f"{_K}/qwen38/linear.py"),
        (4096, 2048, 30, "HF F/training (GDN in_proj_z)", True, "attention_sm100",
         "HF/FSDP GDN in_proj_z (32*128)", None, f"{_K}/qwen38/linear.py"),
        (32, 2048, 60, "HF F/training (GDN in_proj_b 30 + in_proj_a 30)", True, "attention_sm100",
         "HF/FSDP GDN in_proj_b and in_proj_a", None, f"{_K}/qwen38/linear.py"),
        (512, 2048, 100, "rollout P D (shared gate/up 80); HF F/training (QSA k/v 20)", True, "attention_sm100",
         "HF QSA k_proj/v_proj (20) and MoE shared-expert gate_proj/up_proj (80)", None, f"{_K}/qwen38/linear.py"),
        (256, 2048, 40, "rollout P D, HF F (MoE router gate projection)", False, "attention_sm100",
         "MoE router gate projection (E=256)", "router linear runs inside the complete-MoE autograd function",
         f"{_K}/qwen38/moe_complete.py"),
        (2048, 4096, 40, "rollout P D (TP1), HF F/training (QSA o_proj 10 + GDN out_proj 30)", True, "attention_sm100",
         "TP1/FSDP QSA o_proj (10) and GDN out_proj (30)", None, f"{_K}/qwen38/linear.py"),
        (2048, 512, 40, "rollout P D, HF F (MoE shared-expert down_proj)", False, "moe_linear",
         "MoE shared-expert down_proj (DeepGEMM bf16_gemm_nt)",
         "shared-expert down_proj runs inside the complete-MoE autograd function", f"{_K}/qwen38/moe_complete.py"),
        (1, 2048, 40, "rollout P D, HF F (MoE shared-expert scalar gate)", False, "moe_scalar",
         "MoE shared-expert scalar gate projection (N=1 fixed Triton matmul)",
         "scalar gate runs inside the complete-MoE autograd function", f"{_K}/qwen38/moe_complete.py"),
        (2048, 2048, 1, "rollout P D, HF F/training (PLE value_proj on layer 2)", True, "ple_value_proj",
         "PLE value_proj (2048 -> 2048 on layer 2)", None, f"{_K}/qwen38/linear_sm100.py"),
        (248320, 2048, 1, "rollout P D, HF F/training (untied lm_head, chunked 1024-row blocks)", True, "full_lm_head",
         "full untied lm_head (vocab 248320, hidden 2048)", None, f"{_K}/qwen38/linear_sm100.py"),
    )
    out = {}
    for n, k, count, phases, training, dispatch, role, reason, src in rows:
        item = {
            "n": n, "k": k, "count": count, "phases": phases, "training": training,
            "candidate_site": True, "dispatch": dispatch, "role": role, "sources": [_Q4_SPEC, src],
        }
        if reason is not None:
            item["training_reason"] = reason
        out[f"n{n}k{k}"] = item
    return out


QWEN4_35B_LINEAR_SHAPES = _build_q4_linear_shapes()

QWEN4_35B_GR_SHAPES = {
    "gr_down_n256k8192": {
        "kind": "linear", "n": 256, "k": 8192, "width": 8192, "count": 81,
        "modes": ("F_inference", "F_training", "F+B"), "na": {"B": ("reuse", _Q4_REUSE_LINEAR_BWD)},
        "role": "GR hc_down_proj [M,8192]->[M,256] (Virtual-S8 split-8 QuACK / Sm100 CuTe)",
        "sources": [_Q4_SPEC, f"{_K}/qwen38/gr/gated_residual.py", f"{_K}/qwen38/gr/virtual/__init__.py"],
    },
    "gr_inject_n4k8192": {
        "kind": "linear", "n": 4, "k": 8192, "width": 8192, "count": 80,
        "modes": ("F_inference", "F_training", "F+B"), "na": {"B": ("reuse", _Q4_REUSE_LINEAR_BWD)},
        "role": "GR residual_inject_proj [M,8192]->[M,4] (Virtual-S8 split-8 QuACK / Sm100 CuTe)",
        "sources": [_Q4_SPEC, f"{_K}/qwen38/gr/gated_residual.py", f"{_K}/qwen38/gr/virtual/__init__.py"],
    },
    "gr_merged_n272k8192": {
        "kind": "linear", "n": 272, "k": 8192, "width": 8192, "count": 80,
        "modes": ("F_inference",), "na": {m: ("no_training_site", _Q4_GR_NO_TRAIN_MERGED) for m in _TRAINING},
        "role": "rollout merged GR down(256)+inject(4)+pad(12) [M,8192]->[M,272] (Virtual-S8)",
        "sources": [_Q4_SPEC, f"{_K}/qwen38/gr/gated_residual.py", f"{_S}/vllm/qwen3_8/gr.py"],
    },
    "gr_up_n8192k256": {
        "kind": "linear", "n": 8192, "k": 256, "width": 256, "count": 81,
        "modes": ("F_inference", "F_training", "F+B"), "na": {"B": ("reuse", _Q4_REUSE_LINEAR_BWD)},
        "role": "GR hc_up_proj [M,256]->[M,8192] (persistent Triton BLOCK_K=64)",
        "sources": [_Q4_SPEC, f"{_K}/qwen38/gr/gated_residual.py"],
    },
    "hc_norm": {
        "kind": "hc_norm", "width": 8192, "count": 84, "modes": ("F_inference", "F_training", "B", "F+B"), "na": {},
        "role": "4-stream grouped zero-centered RMSNorm [M, 4, 2048] (81 GR + 3 PLE modules)",
        "sources": [_Q4_SPEC, f"{_K}/qwen38/gr/gated_residual.py"],
    },
    "gr_combine_norm": {
        "kind": "combine_norm", "width": 8192, "count": 79,
        "modes": ("F_inference",), "na": {m: ("no_training_site", _Q4_GR_NO_TRAIN_GLUE) for m in _TRAINING},
        "role": "rollout fused stream combine + 4-group zero-centered RMSNorm [M, 4, 2048]",
        "sources": [_Q4_SPEC, f"{_K}/qwen38/gr/glue.py"],
    },
    "gr_gate_pdl": {
        "kind": "gate_pdl", "width": 8192, "count": 81,
        "modes": ("F_inference",), "na": {m: ("no_training_site", _Q4_GR_NO_TRAIN_GLUE) for m in _TRAINING},
        "role": "rollout fused 4-stream sigmoid gate + mean reduction [M, 4, 2048] -> [M, 2048]",
        "sources": [_Q4_SPEC, f"{_K}/qwen38/gr/gate_pdl.py"],
    },
}

QWEN4_35B_QSA_SHAPES = {
    "rollout": {
        "width": 256, "hq": 16, "hkv": 2, "count": 10, "runnable": True, "modes": ("F_inference",),
        "na": {m: _Q4_QSA_NA_ROLLOUT_TRAIN for m in _TRAINING},
        "sources": [_Q4_SPEC, f"{_K}/qwen38/qsa/qsa.py", f"{_S}/vllm/qwen3_8/qsa.py"],
    },
    "train": {
        "width": 256, "hq": 16, "hkv": 2, "count": 10, "runnable": True, "modes": _TRAINING,
        "na": {"F_inference": _Q4_QSA_NA_TRAIN_INFER},
        "sources": [_Q4_SPEC, f"{_K}/qwen38/qsa/contiguous.py", f"{_K}/qwen38/qsa/backward/__init__.py"],
    },
    "pre_indexer": {
        "width": 128, "hq": 4, "hkv": 1, "count": 10, "runnable": False, "modes": (),
        "na": {m: _Q4_QSA_NA_PRE_INDEXER for m in ("F_inference", "F_training", "B", "F+B")},
        "sources": [_Q4_SPEC, f"{_K}/qwen38/qsa/contiguous.py", f"{_K}/qwen38/qsa/topk.py"],
    },
}


# =========================================================================== Qwen4-35B-A3B lazy hooks
# Every helper below imports sibling modules lazily inside the function so `registry` keeps zero
# top-level sibling or torch imports.
_Q4_CACHE = {}


def _q4_controls(rows):
    out = []
    for mode, instance, n, phase, extra_cell in rows:
        for tag, ctrl in (("aa", "aa"), ("2x", "known_2x")):
            item = {"tag": tag, "control": ctrl, "mode": mode, "instance": instance, "n": n, "phase": phase}
            if extra_cell is not None:
                item["cell"] = dict(extra_cell)
            out.append(item)
    return tuple(out)


QWEN4_35B_GDN_CONTROLS = _q4_controls((
    ("F_inference", "scan", 16384, "prefill", None),
    ("F+B", "scan", 16384, "prefill", None),
    ("F_inference", "scan", 1, "decode", None),
))
QWEN4_35B_LINEAR_CONTROLS = tuple(
    {"tag": tag, "control": ctrl, "mode": mode, "instance": inst, "n": n, "phase": phase}
    for tag, ctrl, mode, inst, n, phase in (
        ("aa", "aa", "F_inference", "n8192k2048", 16384, "prefill"),
        ("aa", "aa", "F+B", "n8192k2048", 16384, "prefill"),
        ("2x", "known_2x", "F_inference", "n8192k2048", 16384, "prefill"),
        ("2x", "known_2x", "F+B", "n8192k2048", 16384, "prefill"),
        ("aa", "aa", "F_inference", "n4096k2048", 1, "decode"),
        ("2x", "known_2x", "F_inference", "n4096k2048", 1, "decode"),
    )
)
QWEN4_35B_GR_CONTROLS = _q4_controls((
    ("F_inference", "gr_down_n256k8192", 16384, "prefill", None),
    ("F+B", "hc_norm", 4096, "prefill", None),
    ("F_inference", "gr_merged_n272k8192", 1, "decode", None),
))
QWEN4_35B_QSA_CONTROLS = _q4_controls((
    ("F_inference", "rollout", 16384, "prefill", {"candidate": "qwen4_35b_qsa"}),
    ("F_inference", "rollout", 16, "decode", {"kv_length": 8192, "candidate": "qwen4_35b_qsa"}),
    ("F+B", "train", 8192, "prefill", {"candidate": "qwen4_35b_qsa"}),
))


def _q4_spec():
    spec = _Q4_CACHE.get("spec")
    if spec is None:
        from invariant_kernel.kernels.qwen38.spec import QWEN4_35B_A3B_SPEC

        spec = _Q4_CACHE["spec"] = QWEN4_35B_A3B_SPEC
    return spec


def _q4_base(kind):
    base = _Q4_CACHE.get(kind)
    if base is not None:
        return base
    spec = _q4_spec()
    if kind == "moe":
        from ._bases import MoeFamilyBase
        from .contract import MOE_BASELINES, MOE_CALL_CAP, MOE_ROTATION_BYTES

        m = spec.moe
        base = MoeFamilyBase(
            model="qwen4_35b", candidate="qwen4_35b_moe",
            hidden=m.hidden_size, experts=m.num_experts, top_k=m.top_k, intermediate=m.intermediate_size,
            call_cap=MOE_CALL_CAP,
            na_reason=(
                f"Qwen4-35B-A3B candidate single-call int32 addressing cap {MOE_CALL_CAP} tokens "
                f"(T * {m.top_k} * {m.hidden_size} must stay below 2**31)"
            ),
            rotation_bytes=MOE_ROTATION_BYTES, pad_align=64, shape_label="registry.QWEN4_35B_MOE_SHAPES",
            na_kind="call_cap", train_baselines=MOE_BASELINES, infer_baselines=MOE_BASELINES,
            extra_infer_baselines=("trtllm_moe",), mae_y=2e-3,
        )
    elif kind == "gdn":
        from ._bases import GdnFamilyBase
        from .contract import MODES

        conv_d = (2 * spec.gdn_key_heads + spec.gdn_value_heads) * spec.gdn_head_dim
        base = GdnFamilyBase(
            model="qwen4_35b", candidate="qwen4_35b_gdn", shapes=QWEN4_35B_GDN_SHAPES,
            variant_providers={"default": "qwen4_35b_gdn"}, variants={md: ("default",) for md in MODES},
            baseline_slug={"fla_gdn": "fla", "vllm_gdn": "vllm", "flash_qla_gdn": "flashqla", "qwen4_35b_gdn": "self"},
            default_hq=spec.gdn_key_heads, default_hv=spec.gdn_value_heads, default_width=conv_d,
            state_prefill_mae=1e-3, use_protocol_min_for_na=True, include_prefill_tails_and_small_grads=False,
            decode_tails_key="tails", set_decode_cache_policy=False, set_template_meas_and_fidelity=True,
            cache_all_prefill_do=True, input_cache_stem_prefix="qwen4_35b_gdn_inputs_v1",
            shape_error_msg="qwen4_35b GDN instance/width must match QWEN4_35B_GDN_SHAPES",
            candidate_label="qwen4_35b GDN",
        )
    elif kind == "linear":
        from ._bases import LinearFamilyBase
        from . import qwen38_linear

        base = LinearFamilyBase(
            model="qwen4_35b", candidate="qwen4_35b_linear", shapes=QWEN4_35B_LINEAR_SHAPES,
            default_instance="n8192k2048", reuse_reason=qwen38_linear.REUSE_REASON, baseline="cublas_linear",
            output_cap_bytes=qwen38_linear.OUTPUT_CAP_BYTES,
            output_cap_note="single-call cap (round-0 outputs are saved and cloned); production scores lm_head in 1024-row chunks",
            decode_input_copies=qwen38_linear.DECODE_INPUT_COPIES, rotation_bytes=qwen38_linear.ROTATION_BYTES,
            shape_label="registry.QWEN4_35B_LINEAR_SHAPES", use_protocol_min_for_na=True,
        )
    elif kind == "qsa":
        from ._bases import AttentionFamilyBase
        from . import qwen38_qsa

        qsa = spec.qsa
        kv_layer = 2 * qsa.num_kv_heads * qsa.head_dim * 2
        gdn_req = spec.num_gdn_layers * 2 * (spec.gdn_value_heads * spec.gdn_head_dim * spec.gdn_head_dim * 4)
        base = AttentionFamilyBase(
            model="qwen4_35b", family="qsa", slug="qsa", candidate="qwen4_35b_qsa",
            shapes=QWEN4_35B_QSA_SHAPES, baselines=qwen38_qsa.BASELINES,
            baseline_slug={qwen38_qsa.FLEX_BASELINE: "flex", qwen38_qsa.DECODE_BASELINE: "fi", "qwen4_35b_qsa": "self"},
            head_dim=qsa.head_dim, page_size=qwen38_qsa.PAGE_SIZE,
            kv_bytes_per_token_layer=kv_layer, kv_bytes_per_token_model=spec.num_qsa_layers * kv_layer,
            kv_pool_budget_bytes=qwen38_qsa.KV_POOL_BUDGET_BYTES,
            decode_rotation_target_bytes=qwen38_qsa.DECODE_ROTATION_TARGET_BYTES,
            decode_copy_cap=qwen38_qsa.DECODE_COPY_CAP,
            shape_label="runnable QWEN4_35B_QSA_SHAPES (width = 256)",
            gdn_state_bytes_per_req=gdn_req, prefill_length_divisor=128,
        )
    else:
        raise ValueError(f"unknown qwen4_35b family base {kind!r}")
    _Q4_CACHE[kind] = base
    return base


def _q4_call(kind, method, *args, **kwargs):
    return getattr(_q4_base(kind), method)(*args, **kwargs)


def _q4_shape_role(shapes_tbl, instance):
    return shapes_tbl[instance]["role"]


def _q4_delegate_report_info(mod_name, describe_fn, *, instance, **kw):
    mod = importlib.import_module(f".{mod_name}", __package__)
    if mod_name == "qwen38_gdn" and instance == "scan":
        q38_inst = "scan_train"
    else:
        q38_inst = instance
    info = mod.report_info(instance=q38_inst, **kw)
    info["describe"] = describe_fn(instance)
    return info


# ---- Qwen4-35B MoE hooks
def _q4_moe_cell_id(cell):
    if cell.get("baseline") == "qwen4_35b_moe":
        cell = {**cell, "baseline": "qwen35_moe"}
    return _q4_base("moe").cell_id(cell)


def _q4_moe_expected_outputs(case, provider=None):
    if provider is None or provider.removesuffix("_twice") == "qwen4_35b_moe":
        provider = "qwen35_moe"
    return _q4_base("moe").expected_outputs(case, provider)


def _q4_moe_provider_modules(provider, case):
    from . import moe as q35_moe

    base = provider.removesuffix("_twice")
    if base == "qwen4_35b_moe":
        fwd = (
            "invariant_kernel.kernels.qwen38.moe_complete",
            "invariant_kernel.kernels.qwen38.moe",
            "invariant_kernel.kernels.common.moe.sm100_swiglu",
            "invariant_kernel.kernels.common.moe.sm100_cute_small_m",
            "invariant_kernel.kernels.common.moe.triton_sort",
        )
        if case.get("mode") in ("B", "F+B"):
            return (
                *fwd,
                "invariant_kernel.integrations.transformers.moe_native_backward",
                "invariant_kernel.kernels.common.moe.sm100_swiglu_backward",
                "quack.gemm_interface",
            )
        return fwd
    return q35_moe.provider_modules(base, case)


def _q4_moe_prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    from . import moe as q35_moe
    from ._bases import prepare_rotated_host_inputs, quack_autotune_record

    c = manifest["case"]
    prov = provider.removesuffix("_twice")
    mapped = "qwen35_moe" if prov == "qwen4_35b_moe" else prov
    named = q35_moe._named_modules(modules)
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared,
        build_inputs_fn=q35_moe.make_moe_inputs,
        bind_fn=lambda _idx, d, route: q35_moe.bind_moe(mapped, c, named, d, route),
        extra_copy_bytes_fn=q35_moe.extra_copy_bytes,
        tag="qwen4_35b_moe", warmup_inference_mode=True,
        post_warmup_hook=lambda route: route["configuration"].__setitem__(
            "quack_autotune_after_warmup", quack_autotune_record()
        ),
        route_init=lambda route, host: route.__setitem__(
            "routing", {"kind": c["routing"], "seed": manifest["seed"] + 1, **q35_moe.routing_stats(host["ids"])}
        ),
    )


def _q4_moe_report_describe(instance):
    s = QWEN4_35B_MOE_SHAPES[instance]
    return (
        f"{s['hidden']} hidden, {s['experts']} experts (ep_tree_leaves=0), "
        f"top-{s['top_k']}, intermediate {s['intermediate']}, SwiGLU"
    )


# ---- Qwen4-35B GDN hooks
def _q4_gdn_provider_modules(provider, case):
    from . import gdn as q35_gdn

    base = provider.removesuffix("_twice")
    return q35_gdn.provider_modules(q35_gdn.GDN_CANDIDATE if base == "qwen4_35b_gdn" else base, case)


def _q4_gdn_prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    from . import gdn as q35_gdn
    from ._bases import Unsupported, prepare_rotated_host_inputs
    from .contract import TRAINING_MODES

    c = manifest["case"]
    base = provider.removesuffix("_twice")
    q35_gdn.ensure_paths(c, provider=base)
    gdn_base = _q4_base("gdn")
    hq, hv, conv_d = gdn_base.default_hq, gdn_base.default_hv, gdn_base.default_width

    def _bind(_idx, d, route):
        shape = QWEN4_35B_GDN_SHAPES.get(c.get("instance"))
        if shape is None or not shape["runnable"]:
            raise Unsupported("not_applicable GDN declaration: no runnable adapter")
        if base == "qwen4_35b_gdn" and c["mode"] in TRAINING_MODES:
            return q35_gdn._bind_candidate_training(
                "default", c, {m.__name__: m for m in modules}, d, route, hq=hq, hv=hv, model="qwen4_35b"
            )
        mapped = q35_gdn.GDN_CANDIDATE if base == "qwen4_35b_gdn" else base
        run_inner = q35_gdn.bind_gdn(mapped, c, modules, d, route)
        route.setdefault("configuration", {}).update(hq=hq, hv=hv, conv_d=conv_d, model="qwen4_35b")
        return run_inner

    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=gdn_base.make_inputs,
        bind_fn=_bind, mut_key_fn=lambda case, d: d[q35_gdn.mutable_key(case)],
        extra_copy_bytes_fn=gdn_base.extra_copy_bytes, tag="qwen4_35b_gdn",
    )


# ---- Qwen4-35B Linear hooks
def _q4_linear_output_names(case):
    from .contract import OUTPUT_NAMES

    return OUTPUT_NAMES[case.get("mode", "F_inference")]


def _q4_linear_provider_modules(provider, case):
    from . import qwen38_linear as q38_lin

    wrapper = (q38_lin._WRAPPER,) if case.get("mode", "F_inference") != "F_inference" else ()
    if provider.removesuffix("_twice") == "cublas_linear":
        return ("torch.nn.functional", *wrapper)
    instance = case.get("instance")
    if instance is None:
        return tuple(dict.fromkeys((*q38_lin._CAND_ATTN, *q38_lin._CAND_MOE_DG, *q38_lin._CAND_CFG, *q38_lin._CAND_FULL_HEAD, *wrapper)))
    dispatch_mods = {
        "attention_sm100": q38_lin._CAND_ATTN,
        "moe_linear": q38_lin._CAND_MOE_DG,
        "moe_scalar": q38_lin._CAND_MOE_SCALAR,
        "full_lm_head": q38_lin._CAND_FULL_HEAD,
    }
    return (*dispatch_mods.get(QWEN4_35B_LINEAR_SHAPES[instance]["dispatch"], q38_lin._CAND_CFG), *wrapper)


def _q4_linear_prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    import torch
    from . import qwen38_linear as q38_lin
    from ._bases import Unsupported, bind_controlled_linear, patch_quack_sm100, prepare_rotated_host_inputs
    from ._input_cache import load_or_build_cached_dict

    c = manifest["case"]
    patch_quack_sm100()
    base = provider.removesuffix("_twice")

    def _make_inputs(case, seed):
        n, k = _q4_base("linear").instance_n_k(case["instance"])
        m, mode = case["length"] * case["concurrency"], case["mode"]
        stem = f"qwen4_35b_linear_inputs_v1_{case['instance']}_M{m}_N{n}_K{k}_s{seed}"
        raw = load_or_build_cached_dict(torch, stem, lambda: q38_lin._generate_linear_base_tensors(m, n, k, seed), mmap=True)
        inputs = {"x": raw["x"], "weight": raw["w_bf16"].float() if mode != "F_inference" else raw["w_bf16"]}
        if mode == "F+B":
            inputs["dy"] = raw["dy"]
        return inputs

    def _bind(_idx, inputs, route):
        mode, x, weight, dy = c["mode"], inputs["x"], inputs["weight"], inputs.get("dy")
        if mode == "B":
            raise Unsupported("B is a reuse declaration (identical cuBLAS backward in both arms); no adapter exists")
        named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
        shape = QWEN4_35B_LINEAR_SHAPES[c["instance"]]
        dispatch, n, k = shape["dispatch"], shape["n"], shape["k"]
        out_buf = None
        if base == "cublas_linear":
            forward_kernel, call, kernel_desc = torch.nn.functional.linear, "torch.nn.functional.linear (cuBLAS)", "cuBLAS (torch.nn.functional.linear)"
        elif dispatch == "attention_sm100":
            fn = named["linear"].qwen38_bf16_linear_forward
            out_buf = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
            forward_kernel = lambda a, w, _o=out_buf: fn(a, w, output=_o)
            call, kernel_desc = "qwen38_bf16_linear_forward", "SM100 Qwen4 linear (Lean/QuACK/DeepGEMM UMMA_K=16)"
        elif dispatch in ("moe_linear", "moe_scalar"):
            forward_kernel, call = named["moe_complete"].qwen38_moe_linear, "qwen38_moe_linear"
            kernel_desc = "fixed Triton matmul (N == 1)" if n == 1 else "DeepGEMM bf16_gemm_nt compiled_dims=nk"
        else:
            is_ple = dispatch == "ple_value_proj"
            sm100_attr = "run_qwen38_ple_value_sm100_linear_into" if is_ple else "run_qwen38_head_sm100_linear_into"
            arch_mod, sm100_mod = named.get("arch"), named.get("linear_sm100")
            if x.is_cuda and arch_mod is not None and sm100_mod is not None and arch_mod.is_sm100(x.device) and hasattr(sm100_mod, sm100_attr):
                fn = getattr(sm100_mod, sm100_attr)
                out_buf = torch.empty((x.shape[0], n), dtype=torch.bfloat16, device=x.device)
                forward_kernel = lambda a, w, _fn=fn, _o=out_buf: q38_lin._run_head_sm100(_fn, a, w, _o)
                call = sm100_attr
                kernel_desc = "SM100 0-ULP PLE value_proj (2048 -> 2048)" if is_ple else "SM100 0-ULP LM-head (V=248320, H=2048)"
            elif is_ple:
                cfg = named["linear_configs"].qwen38_linear_config(int(x.shape[0]), n, k)
                kernel = named["training_vision"].matmul_kernel_persistent
                num_sms = int(torch.cuda.get_device_properties(x.device).multi_processor_count) if x.is_cuda else 1
                forward_kernel = lambda a, w, _c=cfg, _k=kernel, _s=num_sms: q38_lin._run_configured_matmul(a, w, cfg=_c, kernel=_k, num_sms=_s)
                call = "matmul_kernel_persistent(qwen38_linear_config, site='ple_value_proj')"
                kernel_desc = f"persistent Triton matmul (BLOCK_K={cfg['BLOCK_SIZE_K']})"
            else:
                mp = named["training_vision"].matmul_persistent
                forward_kernel = lambda a, w: mp(a, w.t(), block_k=128)
                call, kernel_desc = "training_vision.matmul_persistent(block_k=128)", "persistent Triton matmul (BLOCK_K=128)"
        route.update(
            call=call, workspace_bytes=None,
            configuration={
                "n": n, "k": k, "m": x.shape[0], "dispatch": dispatch, "x_dtype": str(x.dtype),
                "output_dtype": "torch.bfloat16", "kernel": kernel_desc,
                "master_weight": "FP32 (BF16-representable)" if mode != "F_inference" else None,
            },
        )
        run = bind_controlled_linear(
            mode, named, x, weight, dy, forward_kernel, route,
            backward_desc="ControlledLinear.backward: torch.mm(dY, W), torch.mm(dY^T, X).to(FP32) (cuBLAS, both arms)",
        )
        if out_buf is not None:
            run._prepared_buffers = (out_buf,)
        return run

    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=_make_inputs,
        bind_fn=_bind, tag="qwen4_35b_linear",
    )


def _q4_linear_report_info(*, fam, instance, mode, phase, baseline="", version="", extra="", **_):
    del phase, baseline
    return {
        "describe": _q4_base("linear").report_describe(instance),
        "blurb": (
            f"Baseline: {fam['baseline_name']} (`{fam['baseline']}`, `torch.nn.functional.linear`) "
            f"torch {version}" + (f"; {extra}" if extra else "") + "."
        ),
        "reuse": (
            "F+B: both arms run `ControlledLinear` (candidate/cuBLAS forward, then shared `torch.mm` "
            "backward), so the ratio isolates forward arithmetic diluted by shared backward; B is declared reuse."
        ) if mode == "F+B" else None,
    }


# ---- Qwen4-35B Gated Residual hooks (hc=4, H=2048, hyper=8192, low_rank=256, merged=272, split_k=8)
def _q4_gr_baselines(instance):
    from . import qwen38_gr

    is_norm = QWEN4_35B_GR_SHAPES[instance]["kind"] == "hc_norm"
    return (
        (qwen38_gr.BASELINE, qwen38_gr.QUACK_HC_NORM_BASELINE) if is_norm else (qwen38_gr.BASELINE,),
        qwen38_gr.QUACK_HC_NORM_BASELINE if is_norm else qwen38_gr.BASELINE,
    )


def _q4_gr_cell_id(cell):
    from . import qwen38_gr
    from .contract import _MODE_SLUG

    axis = "all" if cell.get("scope") == "all" else (cell["length"] if cell["phase"] == "prefill" else cell["concurrency"])
    head = f"qwen4_35b-gr-{cell['instance']}-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
    if cell.get("support") == "not_applicable":
        return f"{head}-na"
    bl = cell.get("baseline")
    return f"{head}-{qwen38_gr.BASELINE_SLUG[bl]}" if bl == qwen38_gr.QUACK_HC_NORM_BASELINE else head


def _q4_gr_cells(*, phase, mode=None, lengths=None, concurrencies=None, instances=None, baselines=None):
    from . import qwen38_gr
    from .contract import CONCURRENCIES, MODES, PREFILL_LENGTHS, TRAINING_MODES, positive, resource_estimate, rounds_for

    concurrencies = CONCURRENCIES if concurrencies is None else concurrencies
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    if instances is not None and set(instances) - set(QWEN4_35B_GR_SHAPES):
        raise ValueError("unknown qwen4_35b gated_residual instance")
    if baselines is not None and set(baselines) - set(qwen38_gr.BASELINES):
        raise ValueError(f"unknown qwen4_35b gated_residual baseline {baselines!r}")
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
    points = [(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]
    for md in modes:
        for name, shape in QWEN4_35B_GR_SHAPES.items():
            if instances is not None and name not in instances:
                continue
            base = {
                "family": "gated_residual", "model": "qwen4_35b", "phase": phase, "mode": md, "instance": name,
                "width": shape["width"], "kv_length": None, "window": None, "priority": "P0",
                "candidate": "qwen4_35b_gr", "resource_review": False,
            }
            if md not in shape["modes"]:
                na_kind, reason = shape["na"][md]
                n, b = (PREFILL_LENGTHS[0], 1) if phase == "prefill" else (1, CONCURRENCIES[0])
                cell = {
                    **base, "length": n, "concurrency": b, "rows": n * b, "rounds": rounds_for(n * b),
                    "baseline": None, "support": "not_applicable", "scope": "all", "na_kind": na_kind,
                    "reason": f"all {'lengths' if phase == 'prefill' else 'concurrencies'}: {reason}",
                }
                cell["cell_id"] = _q4_gr_cell_id(cell)
                yield cell
                continue
            allowed, default_bl = _q4_gr_baselines(name)
            for b_prov in ((default_bl,) if baselines is None else tuple(bp for bp in allowed if bp in baselines)):
                for n, b in points:
                    positive(n, "length")
                    positive(b, "concurrency")
                    cell = {
                        **base, "length": n, "concurrency": b, "rows": n * b, "rounds": rounds_for(n * b),
                        "baseline": b_prov, "support": "runtime_probe_required",
                    }
                    cell["cell_id"] = _q4_gr_cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > (150 << 30)
                    yield cell


def _q4_gr_validate_case(c, m=None):
    from .contract import TRAINING_MODES

    del m
    shape = QWEN4_35B_GR_SHAPES.get(c.get("instance"))
    if shape is None or c["width"] != shape["width"] or "rows_per_token" in c or "routing" in c:
        raise ValueError("qwen4_35b gated_residual instance/width must match QWEN4_35B_GR_SHAPES")
    if c["mode"] not in shape["modes"]:
        na_kind, reason = shape["na"][c["mode"]]
        raise ValueError(f"gated_residual/{c['instance']}: mode {c['mode']} is {na_kind} ({reason})")
    if c["mode"] in TRAINING_MODES and c["phase"] != "prefill":
        raise ValueError(f"{c['mode']} is a training mode: no decode phase")


def _q4_gr_candidate_of(c, m):
    del c
    cand = m["arms"]["candidate"]["provider"]
    if cand != "qwen4_35b_gr":
        raise ValueError(f"candidate provider {cand!r} is not valid for qwen4_35b gated_residual")
    return cand


def _q4_gr_baseline_of(c, m):
    prov = m["arms"]["baseline"]["provider"]
    return prov if prov in _q4_gr_baselines(c["instance"])[0] else None


def _q4_gr_output_names(case):
    kind = QWEN4_35B_GR_SHAPES[case["instance"]]["kind"]
    if kind == "combine_norm":
        return ("streams_next", "normed")
    if kind == "gate_pdl":
        return ("y",)
    return {"F_inference": ("y",), "F_training": ("y",), "B": ("dx", "dw"), "F+B": ("y", "dx", "dw")}[case.get("mode", "F_inference")]


def _q4_gr_expected_outputs(case, provider=None):
    del provider
    gr = _q4_spec().gr
    shape = QWEN4_35B_GR_SHAPES[case["instance"]]
    kind, m, hyper, h = shape["kind"], case["length"] * case["concurrency"], gr.hyper_hidden_size, gr.hidden_size
    if kind == "linear":
        n, k = shape["n"], shape["k"]
        spec = {"y": ([m, n], "torch.bfloat16"), "dx": ([m, k], "torch.bfloat16"), "dw": ([n, k], "torch.float32")}
    elif kind == "hc_norm":
        spec = {"y": ([m, hyper], "torch.bfloat16"), "dx": ([m, hyper], "torch.bfloat16"), "dw": ([hyper], "torch.float32")}
    elif kind == "combine_norm":
        spec = {"streams_next": ([m, hyper], "torch.bfloat16"), "normed": ([m, hyper], "torch.bfloat16")}
    else:
        spec = {"y": ([m, h], "torch.bfloat16")}
    return [{"shape": spec[name][0], "dtype": spec[name][1]} for name in _q4_gr_output_names(case)]


def _q4_gr_resource_parts(cell, dims=None):
    del dims
    gr = _q4_spec().gr
    shape = QWEN4_35B_GR_SHAPES[cell["instance"]]
    kind, m, mode = shape["kind"], cell["length"] * cell["concurrency"], cell.get("mode", "F_inference")
    hc, h, hyper = gr.hc_count, gr.hidden_size, gr.hyper_hidden_size
    if kind == "linear":
        n, k = shape["n"], shape["k"]
        parts = {"x": m * k * 2, "weight_bf16": n * k * 2, "y": m * n * 2}
        if mode != "F_inference":
            parts["fp32_master"] = n * k * 4
        if mode == "F+B":
            parts.update(dy=m * n * 2, dx=m * k * 2, dw_fp32=n * k * 4)
        return parts
    if kind == "hc_norm":
        act = m * hyper * 2
        parts = {"x_y": 2 * act, "weight": hc * h * 6}
        if mode in ("B", "F+B"):
            parts.update(dy_dx=2 * act, fp32_temporaries=2 * m * hyper * 4)
        return parts
    if kind == "combine_norm":
        return {"streams_in_out_normed": 3 * m * hyper * 2, "block_out": m * h * 2, "inject": m * hc * 2}
    return {"up_normed": 2 * m * hyper * 2, "y": m * h * 2}


def _q4_gr_fidelity(instance, rows, mode):
    import math

    shape = QWEN4_35B_GR_SHAPES[instance]
    kind = shape["kind"]
    if kind == "linear":
        n, k = shape["n"], shape["k"]
        mae = 2e-3 if k == _q4_spec().gr.hyper_hidden_size else 2e-4
        fid = {"mae": mae, "cosine": 0.9999}
        if mode == "F+B":
            fid["output_mae"] = {"y": mae, "dx": 1e-4 * math.sqrt(n / k), "dw": 1e-4 * math.sqrt(rows)}
            fid["output_cosine"] = {"y": 0.9999, "dx": 0.99999, "dw": 0.99999}
        return fid
    if kind == "hc_norm":
        fid = {"mae": 2e-3, "cosine": 0.9999}
        if mode in ("B", "F+B"):
            names = _q4_gr_output_names({"instance": instance, "mode": mode})
            out_mae = {"y": 2e-3, "dx": 2e-3, "dw": max(2e-3, 1e-4 * math.sqrt(rows))}
            fid["output_mae"] = {k: v for k, v in out_mae.items() if k in names}
            fid["output_cosine"] = {k: 0.9999 for k in names}
        return fid
    return {"mae": 2e-3, "cosine": 0.9999}


def _q4_gr_manifest_fidelity(cell, m):
    m["fidelity"] = _q4_gr_fidelity(cell["instance"], cell["concurrency"] * cell["length"], cell["mode"])


def _q4_gr_template(*, model="qwen4_35b", mode="F_inference", instance=None):
    from .__main__ import skeleton

    inst = instance if instance in QWEN4_35B_GR_SHAPES else ("hc_norm" if mode == "B" else "gr_down_n256k8192")
    m = skeleton(
        {"model": model, "family": "gated_residual", "phase": "prefill", "mode": mode, "length": 1024,
         "concurrency": 1, "width": QWEN4_35B_GR_SHAPES[inst]["width"], "instance": inst, "priority": "P0"},
        ("qwen4_35b_gr", _q4_gr_baselines(inst)[1]),
    )
    m["fidelity"] = _q4_gr_fidelity(inst, 1024, mode)
    return m


def _q4_gr_provider_modules(provider, case):
    from . import qwen38_gr

    training = case.get("mode", "F_inference") != "F_inference"
    instance = case.get("instance")
    prov = provider.removesuffix("_twice")
    if prov == qwen38_gr.QUACK_HC_NORM_BASELINE:
        return ("quack.rmsnorm",)
    if prov == qwen38_gr.BASELINE:
        if training and (instance is None or QWEN4_35B_GR_SHAPES[instance]["kind"] == "linear"):
            return ("torch.nn.functional", qwen38_gr._WRAPPER)
        return ("torch.nn.functional",)
    virt_mods = (
        qwen38_gr._MOD_VIRT, f"{qwen38_gr._MOD_VIRT}.sm100", f"{qwen38_gr._MOD_VIRT}.explicit_pdl",
        f"{qwen38_gr._MOD_VIRT}.reduce_pdl", "quack.gemm_interface",
    )
    if instance is None:
        base = (qwen38_gr._MOD_GR, *virt_mods[:4], qwen38_gr._MOD_GLUE, qwen38_gr._MOD_GATE, virt_mods[4])
        return (*base, qwen38_gr._WRAPPER) if training else base
    shape = QWEN4_35B_GR_SHAPES[instance]
    kind = shape["kind"]
    if kind == "linear":
        virt = virt_mods if shape["k"] == _q4_spec().gr.hyper_hidden_size else ()
        return (qwen38_gr._MOD_GR, *virt, *((qwen38_gr._WRAPPER,) if training else ()))
    return {
        "hc_norm": (qwen38_gr._MOD_GR,),
        "combine_norm": (qwen38_gr._MOD_GLUE,),
        "gate_pdl": (qwen38_gr._MOD_GATE,),
    }[kind]


def _q4_gr_prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    import torch
    import torch.nn.functional as F
    from . import qwen38_gr
    from ._bases import Unsupported, patch_quack_sm100, prepare_rotated_host_inputs
    from ._input_cache import load_or_build_cached_dict

    c = manifest["case"]
    patch_quack_sm100()
    base, eps = provider.removesuffix("_twice"), qwen38_gr.EPS
    gr = _q4_spec().gr
    hc, h, hyper = gr.hc_count, gr.hidden_size, gr.hyper_hidden_size

    def _gen_base(instance, m, seed):
        shape = QWEN4_35B_GR_SHAPES[instance]
        kind, g = shape["kind"], torch.Generator(device="cpu").manual_seed(seed)
        if kind == "linear":
            n, k = shape["n"], shape["k"]
            return {"x": qwen38_gr._randn_bf16((m, k), 1.0, g), "w_bf16": qwen38_gr._randn_bf16((n, k), k ** -0.5, g), "dy": qwen38_gr._randn_bf16((m, n), 1.0, g)}
        if kind == "hc_norm":
            return {"x": qwen38_gr._randn_bf16((m, hyper), 1.0, g), "w_bf16": qwen38_gr._randn_bf16((hyper,), 0.25, g), "dy": qwen38_gr._randn_bf16((m, hyper), 1.0, g)}
        if kind == "combine_norm":
            return {"x": qwen38_gr._randn_bf16((m, hyper), 1.0, g), "block_out": qwen38_gr._randn_bf16((m, h), 1.0, g), "inject": qwen38_gr._randn_bf16((m, hc), 1.0, g), "weight": qwen38_gr._randn_bf16((hyper,), 0.25, g)}
        return {"x": qwen38_gr._randn_bf16((m, hyper), 1.0, g), "normed": qwen38_gr._randn_bf16((m, hyper), 1.0, g)}

    def _make_inputs(case, seed):
        instance = case["instance"]
        kind, m, mode = QWEN4_35B_GR_SHAPES[instance]["kind"], case["length"] * case["concurrency"], case["mode"]
        raw = load_or_build_cached_dict(torch, f"qwen4_35b_gr_inputs_v1_{instance}_M{m}_s{seed}", lambda: _gen_base(instance, m, seed), mmap=True)
        if kind in ("linear", "hc_norm"):
            inputs = {"x": raw["x"], "weight": raw["w_bf16"].float() if mode != "F_inference" else raw["w_bf16"]}
            if (kind == "linear" and mode == "F+B") or (kind == "hc_norm" and mode in ("B", "F+B")):
                inputs["dy"] = raw["dy"]
            return inputs
        return dict(raw)

    def _bind(_idx, d, route):
        instance, mode = c["instance"], c["mode"]
        shape = QWEN4_35B_GR_SHAPES[instance]
        kind, named = shape["kind"], {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
        if base == qwen38_gr.QUACK_HC_NORM_BASELINE and kind != "hc_norm":
            raise Unsupported(f"{qwen38_gr.QUACK_HC_NORM_BASELINE} only supports hc_norm (got {instance!r})")
        if kind == "linear":
            if mode == "B":
                raise Unsupported("GR linear B is a reuse declaration")
            x, weight, dy = d["x"], d["weight"], d.get("dy")
            fwd_kernel, call = (
                (F.linear, "torch.nn.functional.linear (cuBLAS)")
                if base == qwen38_gr.BASELINE
                else (named["gated_residual"].qwen38_gr_linear_forward, "qwen38_gr_linear_forward")
            )
            route.update(call=call, workspace_bytes=None, configuration={"instance": instance, "n": shape["n"], "k": shape["k"], "m": x.shape[0]})
            if mode == "F_inference":
                return lambda: (fwd_kernel(x, weight),)
            cls = named["controlled_linear"].ControlledLinear
            if mode == "F_training":
                return lambda: (cls.forward(qwen38_gr._LinearCtx(), x, weight, fwd_kernel, False),)
            def run_fb():
                ctx = qwen38_gr._LinearCtx()
                y = cls.forward(ctx, x, weight, fwd_kernel, False)
                return (y, *cls.backward(ctx, dy)[:2])
            return run_fb
        if kind == "hc_norm":
            x, w, dy = d["x"], d["weight"], d.get("dy")
            m = x.shape[0]
            if base == "qwen4_35b_gr":
                gr_mod = named["gated_residual"]
                if mode == "F_inference":
                    route.update(call="_qwen38_gr_grouped_rms_norm_op", workspace_bytes=0, configuration={"eps": eps})
                    return lambda: (gr_mod._qwen38_gr_grouped_rms_norm_op(x, w, eps),)
                fn_cls = gr_mod._Qwen38GroupedRmsNorm
                fwd_cand = lambda ctx: fn_cls.forward(ctx, x, w.to(torch.bfloat16), eps)
                def bwd_cand(ctx):
                    with torch.inference_mode(False):
                        dx, dw_bf16 = fn_cls.backward(ctx, dy)[:2]
                    return dx, dw_bf16.float()
                route.update(call="_Qwen38GroupedRmsNorm.forward/backward", workspace_bytes=None, configuration={"eps": eps})
                if mode == "B":
                    ctx0 = qwen38_gr._NormCtx()
                    fwd_cand(ctx0)
                    run = lambda: bwd_cand(ctx0)
                    run._saved_state = ctx0
                    return run
                if mode == "F_training":
                    return lambda: (fwd_cand(qwen38_gr._NormCtx()),)
                def run_cand_fb():
                    ctx = qwen38_gr._NormCtx()
                    return (fwd_cand(ctx), *bwd_cand(ctx))
                return run_cand_fb
            if base == qwen38_gr.QUACK_HC_NORM_BASELINE:
                rms_mod = named.get("rmsnorm", modules[0])
                fwd_fn, bwd_fn, xv = rms_mod.rmsnorm_fwd, rms_mod.rmsnorm_bwd, x.view(m, hc, h)
                qcfg = {"eps": eps, "weight_offset": 1.0, "streams": hc, "stream_dim": h}
                if mode in ("F_inference", "F_training"):
                    store_rstd = mode == "F_training"
                    call = f"quack.rmsnorm.rmsnorm_fwd(M,{hc},{h}, {'store_rstd=True, ' if store_rstd else ''}weight_offset=1.0)"
                    route.update(call=call, workspace_bytes=0, configuration=qcfg)
                    wv = w.view(hc, h) if mode == "F_inference" else None
                    return lambda: (fwd_fn(xv, wv if wv is not None else w.to(torch.bfloat16).view(hc, h), eps=eps, store_rstd=store_rstd, weight_offset=1.0)[0].view(m, hyper),)
                dyv = dy.view(m, hc, h)
                if mode == "B":
                    wb0 = w.to(torch.bfloat16).view(hc, h)
                    _y0, _, rstd0 = fwd_fn(xv, wb0, eps=eps, store_rstd=True, weight_offset=1.0)
                    del _y0
                    route.update(call=f"quack.rmsnorm.rmsnorm_bwd(M,{hc},{h}, weight_offset=1.0)", workspace_bytes=None, configuration={"eps": eps})
                    def run_quack_b():
                        dx, dw, _, _ = bwd_fn(xv, wb0, dyv, rstd0, weight_offset=1.0)
                        return dx.view(m, hyper), dw.view(hyper).float()
                    run_quack_b._saved_state = (wb0, rstd0)
                    return run_quack_b
                route.update(call=f"quack.rmsnorm.rmsnorm_fwd+bwd(M,{hc},{h}, weight_offset=1.0)", workspace_bytes=None, configuration={"eps": eps})
                def run_quack_fb():
                    wb = w.to(torch.bfloat16).view(hc, h)
                    y, _, rstd = fwd_fn(xv, wb, eps=eps, store_rstd=True, weight_offset=1.0)
                    dx, dw, _, _ = bwd_fn(xv, wb, dyv, rstd, weight_offset=1.0)
                    return y.view(m, hyper), dx.view(m, hyper), dw.view(hyper).float()
                return run_quack_fb
            aten_norm = lambda tx, tw: F.rms_norm(tx.view(m, hc, h), (h,), eps=eps).view(m, hyper) * (1.0 + tw)
            if mode == "F_inference":
                route.update(call=f"F.rms_norm({hc}x{h}) * (1 + weight)", workspace_bytes=0, configuration={"eps": eps})
                return lambda: (F.rms_norm(x.view(m, hc, h), (h,), eps=eps).view(m, hyper) * (1.0 + w).to(torch.bfloat16),)
            if mode == "F_training":
                route.update(call=f"F.rms_norm({hc}x{h}) * (1 + weight.bf16())", workspace_bytes=0, configuration={"eps": eps})
                return lambda: (aten_norm(x, w.to(torch.bfloat16)),)
            with torch.inference_mode(False):
                xg, wg = x.detach().requires_grad_(True), w.detach().requires_grad_(True)
            if mode == "B":
                with torch.inference_mode(False), torch.enable_grad():
                    yg0 = aten_norm(xg, wg.to(torch.bfloat16))
                torch.autograd.graph.set_override_stale_capture_stream(True)
                route.update(call="autograd.grad(F.rms_norm)", workspace_bytes=0, configuration={"eps": eps})
                def run_base_b():
                    with torch.inference_mode(False), torch.enable_grad():
                        return torch.autograd.grad(yg0, (xg, wg), dy, retain_graph=True)
                run_base_b._saved_state = yg0
                return run_base_b
            route.update(call="F.rms_norm + autograd.grad", workspace_bytes=0, configuration={"eps": eps})
            def run_base_fb():
                with torch.inference_mode(False), torch.enable_grad():
                    yg = aten_norm(xg, wg.to(torch.bfloat16))
                    dx, dw = torch.autograd.grad(yg, (xg, wg), dy)
                return yg.detach(), dx, dw
            return run_base_fb
        if kind == "combine_norm":
            streams, block_out, inject, weight = d["x"], d["block_out"], d["inject"], d["weight"]
            m = streams.shape[0]
            if base == "qwen4_35b_gr":
                route.update(call="qwen38_gr_glue.combine_norm", workspace_bytes=0, configuration={"eps": eps})
                return lambda: named["glue"].combine_norm(streams, block_out, inject, weight, eps)
            route.update(call="eager stream combine + F.rms_norm", workspace_bytes=0, configuration={"eps": eps})
            def run_combine_base():
                gate = (2.0 * torch.sigmoid(inject.float() * 0.25)).to(torch.bfloat16)
                combined = (streams.view(m, hc, h) + block_out.unsqueeze(1) * gate.unsqueeze(-1)).view(m, hyper)
                return combined, F.rms_norm(combined.view(m, hc, h), (h,), eps=eps).view(m, hyper) * (1.0 + weight)
            return run_combine_base
        up, normed = d["x"], d["normed"]
        m = up.shape[0]
        if base == "qwen4_35b_gr":
            route.update(call="qwen38_gr_gate_pdl.gr_gate_pdl", workspace_bytes=0, configuration={"streams": hc})
            return lambda: (named["gate_pdl"].gr_gate_pdl(normed, up),)
        route.update(call="eager (sigmoid(up) * normed).mean(dim=1)", workspace_bytes=0, configuration={"streams": hc})
        return lambda: ((torch.sigmoid(up.view(m, hc, h)) * normed.view(m, hc, h)).mean(dim=1).to(torch.bfloat16),)

    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=_make_inputs,
        bind_fn=_bind, mut_key_fn=lambda case, d: d["dy" if case["mode"] == "B" else "x"],
        tag="qwen4_35b_gr", warmup_inference_mode=False,
    )


def _q4_gr_report_info(*, fam, instance, mode, phase, baseline="", version="", extra="", **_):
    from . import qwen38_gr

    del phase, extra
    kind, h = QWEN4_35B_GR_SHAPES[instance]["kind"], _q4_spec().gr.hidden_size
    if kind == "linear":
        blurb = f"Baseline: {fam['baseline_name']} (`F.linear` cuBLAS) torch {version}."
        reuse = (
            "F+B: both arms share `ControlledLinear.backward` (two cuBLAS `torch.mm`), isolating "
            "the Virtual-S8 / persistent-Triton forward delta; B is declared reuse."
        ) if mode == "F+B" else None
    elif kind == "hc_norm":
        blurb = (
            f"Baseline: Dao-AILab QuACK {version} (`quack_hc_norm`: `quack.rmsnorm.rmsnorm_fwd`/`rmsnorm_bwd` "
            f"per-head `(M, 4, {h})`, `eps=1e-6`, `weight_offset=1.0`)."
            if baseline == qwen38_gr.QUACK_HC_NORM_BASELINE
            else f"Baseline: PyTorch {version} ATen `F.rms_norm` per stream `(M, 4, {h})` with `(1 + w)` scale."
        )
        reuse = None
    else:
        blurb, reuse = f"Baseline: PyTorch {version} eager 4-stream hyper-connection composition.", None
    out = {"describe": QWEN4_35B_GR_SHAPES[instance]["role"], "blurb": blurb, "reuse": reuse}
    if kind == "hc_norm" and baseline:
        out["title"] = f"baseline `{baseline}`"
    return out


# ---- Qwen4-35B QSA hooks (16Q/2KV, D=256, 10 QSA + 30 GDN layers, TP=1 rollout & full-head train)
def _q4_qsa_cells(*, phase, mode=None, lengths=None, concurrencies=None, kv_lengths=None, instances=None, baselines=None):
    from . import qwen38_qsa
    from .contract import (
        CONCURRENCIES, KV_LENGTHS, MODES, PREFILL_LENGTHS, TRAINING_MODES, positive, resource_estimate, rounds_for,
    )

    qsa_base, d = _q4_base("qsa"), _q4_spec().qsa.head_dim
    if phase not in ("prefill", "decode"):
        raise ValueError("unknown phase")
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    if instances is not None and set(instances) - set(QWEN4_35B_QSA_SHAPES):
        raise ValueError("unknown qwen4_35b qsa instance")
    if baselines is not None and set(baselines) - set(qwen38_qsa.BASELINES):
        raise ValueError(f"unknown qwen4_35b qsa baseline {baselines!r}")
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    concurrencies = CONCURRENCIES if concurrencies is None else concurrencies
    kv_list = KV_LENGTHS if kv_lengths is None else kv_lengths
    modes = [mode] if mode else (MODES if phase == "prefill" else ("F_inference",))
    for inst in (tuple(QWEN4_35B_QSA_SHAPES) if instances is None else instances):
        shape = QWEN4_35B_QSA_SHAPES[inst]
        for md in modes:
            if not shape["runnable"] or md not in shape["modes"]:
                length = PREFILL_LENGTHS[0] if phase == "prefill" else 1
                cell = {
                    "family": "qsa", "model": "qwen4_35b", "phase": phase, "mode": md, "instance": inst,
                    "width": shape["width"], "length": length, "concurrency": 1,
                    "kv_length": kv_list[0] if phase == "decode" else None, "window": None, "priority": "P0",
                    "candidate": "qwen4_35b_qsa", "baseline": None, "rows": length, "rounds": rounds_for(length),
                    "support": "not_applicable", "scope": "all", "axis": "all",
                    "na_kind": "vllm_coupled" if not shape["runnable"] else "no_call_site",
                    "reason": shape["na"][md], "resource_review": False,
                }
                cell["cell_id"] = qsa_base.cell_id(cell)
                yield cell
                continue
            baseline = qwen38_qsa.allowed_baseline(phase, md)
            if baselines is not None and baseline not in baselines:
                continue
            if phase == "prefill":
                for n in lengths:
                    positive(n, "length")
                    cell = {
                        "family": "qsa", "model": "qwen4_35b", "phase": "prefill", "mode": md, "instance": inst,
                        "width": d, "length": n, "concurrency": 1, "kv_length": None, "window": None,
                        "priority": "P0", "candidate": "qwen4_35b_qsa", "rows": n, "rounds": rounds_for(n),
                        "baseline": baseline, "support": "runtime_probe_required",
                    }
                    cell["cell_id"] = qsa_base.cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > (150 << 30)
                    yield cell
            else:
                for b in concurrencies:
                    positive(b, "concurrency")
                    for kv in kv_list:
                        positive(kv, "kv_length")
                        point = {
                            "family": "qsa", "model": "qwen4_35b", "phase": "decode", "mode": md, "instance": inst,
                            "width": d, "length": 1, "concurrency": b, "kv_length": kv, "window": None,
                            "priority": "P0", "candidate": "qwen4_35b_qsa", "rows": b, "rounds": rounds_for(b),
                        }
                        if not qsa_base.fits_kv_budget(b, kv):
                            gib = qsa_base.engine_kv_bytes(b, kv) / (1 << 30)
                            cell = {
                                **point, "baseline": None, "support": "not_applicable", "na_kind": "kv_budget",
                                "reason": (
                                    f"b={b} x kv={kv} TP1 rank state+KV is {gib:.1f} GiB (20 KiB/tok QSA KV + "
                                    f"120 MiB/req GDN state), exceeding the "
                                    f"{qwen38_qsa.KV_POOL_BUDGET_BYTES >> 30} GiB B200 KV budget"
                                ),
                                "resource_review": False,
                            }
                        else:
                            cell = {**point, "baseline": baseline, "support": "runtime_probe_required"}
                        cell["cell_id"] = qsa_base.cell_id(cell)
                        cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > (150 << 30)
                        yield cell


def _q4_qsa_validate_case(c, m=None):
    return _q4_base("qsa").validate_case(c, m, budget_label="100 GiB TP1 KV+GDN budget")


def _q4_qsa_expected_outputs(case, provider=None):
    from . import qwen38_qsa

    del provider
    qsa = _q4_spec().qsa
    hq, hkv, d = qsa.num_query_heads, qsa.num_kv_heads, qsa.head_dim
    phase, mode = case["phase"], case.get("mode", "F_inference")
    if phase == "decode" or mode == "F_inference":
        tokens = case["concurrency"] if phase == "decode" else case["length"]
        return [{"shape": [tokens, hq, d], "dtype": "torch.bfloat16"}]
    length = case["length"]
    specs = {
        "o": ([length, hq, d], "torch.bfloat16"), "lse": ([length, hq], "torch.float32"),
        "dq": ([length, hq, d], "torch.bfloat16"), "dk": ([length, hkv, d], "torch.bfloat16"),
        "dv": ([length, hkv, d], "torch.bfloat16"), "dgate": ([length, hq, d], "torch.bfloat16"),
    }
    return [{"shape": specs[n][0], "dtype": specs[n][1]} for n in qwen38_qsa.output_names(case)]


def _q4_qsa_resource_parts(cell, dims=None):
    from . import qwen38_qsa

    del dims
    if not QWEN4_35B_QSA_SHAPES.get(cell.get("instance"), {}).get("runnable"):
        return {}
    qsa = _q4_spec().qsa
    hq, hkv, d = qsa.num_query_heads, qsa.num_kv_heads, qsa.head_dim
    phase, mode = cell["phase"], cell.get("mode", "F_inference")
    if phase == "decode":
        b, kv = cell["concurrency"], cell["kv_length"]
        return {
            "kv_cache": _q4_base("qsa").kv_cache_bytes(b, kv),
            "page_table_and_routes": b * (kv // qwen38_qsa.PAGE_SIZE + qwen38_qsa.OUTPUT_WIDTH) * 4,
            "q_gate_out": 3 * b * hq * d * 2,
        }
    t = cell["length"]
    q_bytes, kv_bytes = t * hq * d * 2, 2 * t * hkv * d * 2
    parts = {"q_gate_out": 3 * q_bytes, "kv": kv_bytes, "routes": t * qwen38_qsa.OUTPUT_WIDTH * 4}
    if mode != "F_inference":
        parts.update(ungated=q_bytes, lse=t * hq * 4)
    if mode in ("B", "F+B"):
        parts.update(do_dq_dgate=3 * q_bytes, dk_dv=kv_bytes, qsa_d256_workspace=2176 * t)
    return parts


def _q4_qsa_measurement(cell, meas):
    from . import qwen38_qsa

    if cell["phase"] == "decode":
        meas.update(input_copies=_q4_base("qsa").decode_copies(cell["concurrency"], cell["kv_length"]),
                    rotation_bytes=qwen38_qsa.DECODE_ROTATION_BYTES)
    elif cell["length"] >= 65536 or cell.get("mode") in ("B", "F+B"):
        meas["timeout_s"] = 3600


def _q4_qsa_template(*, model="qwen4_35b", mode="F_inference", instance=None):
    from .__main__ import skeleton
    from . import qwen38_qsa

    inst = instance if instance in ("rollout", "train") else ("rollout" if mode == "F_inference" else "train")
    m = skeleton(
        {"model": model, "family": "qsa", "phase": "prefill", "mode": mode, "length": 1024,
         "concurrency": 1, "width": _q4_spec().qsa.head_dim, "instance": inst, "priority": "P0"},
        ("qwen4_35b_qsa", qwen38_qsa.allowed_baseline("prefill", mode)),
    )
    qwen38_qsa.manifest_fidelity({"mode": mode}, m)
    return m


def _q4_qsa_provider_modules(provider, case):
    from . import qwen38_qsa

    base = provider.removesuffix("_twice")
    return qwen38_qsa.provider_modules(qwen38_qsa.CANDIDATE if base == "qwen4_35b_qsa" else base, case)


def _q4_qsa_prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    from . import qwen38_qsa

    qsa_base, qsa = _q4_base("qsa"), _q4_spec().qsa
    mapped = (
        qwen38_qsa.CANDIDATE + ("_twice" if provider.endswith("_twice") else "")
        if provider.removesuffix("_twice") == "qwen4_35b_qsa" else provider
    )
    overrides = {
        "ROLLOUT_HQ": qsa.num_query_heads, "ROLLOUT_HKV": qsa.num_kv_heads,
        "TRAIN_HQ": qsa.num_query_heads, "TRAIN_HKV": qsa.num_kv_heads,
        "KV_BYTES_PER_TOKEN_LAYER_TP4": qsa_base.kv_bytes_per_token_layer,
        "kv_cache_bytes": qsa_base.kv_cache_bytes,
    }
    saved = {k: getattr(qwen38_qsa, k) for k in overrides}
    for k, v in overrides.items():
        setattr(qwen38_qsa, k, v)
    try:
        prepared = qwen38_qsa.prepare(
            manifest, arm, provider=mapped, repeat=repeat, modules=modules, source=source,
            copies=copies, rotation_bytes=rotation_bytes, Prepared=Prepared,
        )
    finally:
        for k, v in saved.items():
            setattr(qwen38_qsa, k, v)
    prepared.route["provider"] = manifest["arms"][arm]["provider"]
    cfg = prepared.route.get("configuration")
    if isinstance(cfg, dict) and cfg.get("layout") == "NHD paged [blocks,64,1,256]":
        cfg["layout"] = f"NHD paged [blocks,64,{qsa.num_kv_heads},{qsa.head_dim}]"
    return prepared


def _q4_qsa_report_describe(instance):
    from . import qwen38_qsa

    shape, qsa = QWEN4_35B_QSA_SHAPES[instance], _q4_spec().qsa
    if instance == "rollout":
        return f"TP1 {qsa.num_query_heads}Q/{qsa.num_kv_heads}KV, D={qsa.head_dim}, paged page-64, top-{qwen38_qsa.TOKEN_TOPK} sparse + sigmoid gate, {shape['count']} layers"
    if instance == "train":
        return f"{qsa.num_query_heads}Q/{qsa.num_kv_heads}KV, D={qsa.head_dim}, contiguous top-{qwen38_qsa.TOKEN_TOPK} sparse + CuTe D256 backward, {shape['count']} layers"
    return f"QSA pre-indexer compression & top-k ({shape['count']} layers)"


def _q4_base_hooks(kind, method_map):
    return {hook_name: ("registry:_q4_call", (kind, method)) for hook_name, method in method_map.items()}


# Qwen4-35B-A3B (40 layers = 30 GDN 16K/32V + 10 QSA 16Q/2KV, 40 Sparse MoE E=256 top-8, 81 GR hc=4 H=2048, V=248320).
_Q4_STD_BASE_HOOKS = {
    "cells": "cells", "cell_id": "cell_id", "validate_case": "validate_case",
    "candidate_of": "candidate_of", "output_names": "output_names", "expected_outputs": "expected_outputs",
    "resource_parts": "resource_parts", "template": "template",
    "measurement": "measurement", "fidelity": "manifest_fidelity",
}

ENTRIES[("qsa", "qwen4_35b")] = {
    "priority": "P0", "shapes": QWEN4_35B_QSA_SHAPES, "candidate": "qwen4_35b_qsa",
    "axes": ("phase", "mode", "lengths", "concurrencies", "kv_lengths", "baselines"),
    "shape_note": "Qwen4-35B-A3B QSA sparse attention (16Q/2KV D=256 paged rollout & contiguous train): registry.QWEN4_35B_QSA_SHAPES",
    "resource_caveat": "FlashInfer / flex_attention workspaces, QsaBackwardSm100D256 workspace",
    **_q4_base_hooks("qsa", {"cell_id": "cell_id", "candidate_of": "candidate_of"}),
    "cells": "registry:_q4_qsa_cells", "validate_case": "registry:_q4_qsa_validate_case",
    "baseline_of": "qwen38_qsa:baseline_of", "output_names": "qwen38_qsa:output_names",
    "expected_outputs": "registry:_q4_qsa_expected_outputs", "resource_parts": "registry:_q4_qsa_resource_parts",
    "provider_modules": "registry:_q4_qsa_provider_modules", "prepare": "registry:_q4_qsa_prepare",
    "template": "registry:_q4_qsa_template", "measurement": "registry:_q4_qsa_measurement",
    "fidelity": "qwen38_qsa:manifest_fidelity", "graph_exact_required": "qwen38_qsa:graph_exact_required",
    "generate": "manifests:generate_cells", "controls": QWEN4_35B_QSA_CONTROLS,
    "describe_not_applicable": "qwen38_qsa:describe_not_applicable",
    "report_describe": "registry:_q4_qsa_report_describe",
    "report_info": ("registry:_q4_delegate_report_info", ("qwen38_qsa", _q4_qsa_report_describe)),
}

ENTRIES[("gated_residual", "qwen4_35b")] = {
    "priority": "P0", "shapes": QWEN4_35B_GR_SHAPES, "candidate": "qwen4_35b_gr", "baseline": "pytorch_gr",
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"),
    "shape_note": "Qwen4-35B-A3B 4-stream Gated Residual (H=2048, hyper=8192, lowrank=256, Virtual-S8): registry.QWEN4_35B_GR_SHAPES",
    "resource_caveat": "QuACK split-8 / CuTe VirtualGemmSm100 workspace",
    "cells": "registry:_q4_gr_cells", "cell_id": "registry:_q4_gr_cell_id",
    "validate_case": "registry:_q4_gr_validate_case", "candidate_of": "registry:_q4_gr_candidate_of",
    "baseline_of": "registry:_q4_gr_baseline_of", "output_names": "registry:_q4_gr_output_names",
    "expected_outputs": "registry:_q4_gr_expected_outputs", "resource_parts": "registry:_q4_gr_resource_parts",
    "provider_modules": "registry:_q4_gr_provider_modules", "prepare": "registry:_q4_gr_prepare",
    "template": "registry:_q4_gr_template", "measurement": "qwen38_gr:measurement",
    "fidelity": "registry:_q4_gr_manifest_fidelity", "generate": "manifests:generate_cells",
    "controls": QWEN4_35B_GR_CONTROLS, "describe_not_applicable": "manifests:describe_not_applicable",
    "report_describe": ("registry:_q4_shape_role", (QWEN4_35B_GR_SHAPES,)),
    "report_info": "registry:_q4_gr_report_info",
}

ENTRIES[("gdn", "qwen4_35b")] = {
    "priority": "P0", "shapes": QWEN4_35B_GDN_SHAPES, "candidate": "qwen4_35b_gdn",
    "axes": ("phase", "mode", "lengths", "concurrencies", "baselines"),
    "shape_note": "Qwen4-35B-A3B GDN (Hk=16, Hv=32, K=V=128, C=64, conv_d=8192): registry.QWEN4_35B_GDN_SHAPES",
    "resource_caveat": "Triton/CuTe GDN workspaces, rotated recurrent state copies",
    **_q4_base_hooks("gdn", _Q4_STD_BASE_HOOKS),
    "baseline_of": "registry:manifest_baseline",
    "provider_modules": "registry:_q4_gdn_provider_modules", "prepare": "registry:_q4_gdn_prepare",
    "generate": "manifests:generate_cells", "controls": QWEN4_35B_GDN_CONTROLS,
    "describe_not_applicable": "manifests:describe_not_applicable",
    "report_describe": ("registry:_q4_shape_role", (QWEN4_35B_GDN_SHAPES,)),
    "report_info": ("registry:_q4_delegate_report_info", ("qwen38_gdn", lambda inst: QWEN4_35B_GDN_SHAPES[inst]["role"])),
}

ENTRIES[("moe", "qwen4_35b")] = {
    "priority": "P0", "shapes": QWEN4_35B_MOE_SHAPES, "candidate": "qwen4_35b_moe",
    "axes": ("phase", "mode", "lengths", "concurrencies", "routings", "baselines"),
    "shape_note": "Qwen4-35B-A3B routed experts (E=256, K=8, H=2048, I=512, SwiGLU): registry.QWEN4_35B_MOE_SHAPES",
    "resource_caveat": "QuACK / FlashInfer grouped-GEMM workspace, rotated expert weight copies",
    **_q4_base_hooks("moe", {k: v for k, v in _Q4_STD_BASE_HOOKS.items() if k not in ("cell_id", "expected_outputs", "resource_parts")}),
    "cell_id": "registry:_q4_moe_cell_id", "baseline_of": ("registry:_q4_call", ("moe", "baseline_of")),
    "expected_outputs": "registry:_q4_moe_expected_outputs", "resource_parts": "contract:moe_resource_parts",
    "provider_modules": "registry:_q4_moe_provider_modules", "prepare": "registry:_q4_moe_prepare",
    "generate": "manifests:generate_cells", "controls": "manifests:MOE_CONTROLS",
    "report_describe": "registry:_q4_moe_report_describe",
    "report_info": ("registry:_q4_delegate_report_info", ("qwen38_moe", _q4_moe_report_describe)),
}

ENTRIES[("linear", "qwen4_35b")] = {
    "priority": "P0", "shapes": QWEN4_35B_LINEAR_SHAPES, "candidate": "qwen4_35b_linear", "baseline": "cublas_linear",
    "axes": ("phase", "mode", "lengths", "concurrencies"),
    "shape_note": "Qwen4-35B-A3B dense BF16 linears (H=2048, TP=1 + FSDP): registry.QWEN4_35B_LINEAR_SHAPES",
    "resource_caveat": "DeepGEMM / QuACK workspace",
    **_q4_base_hooks("linear", {k: v for k, v in _Q4_STD_BASE_HOOKS.items() if k != "output_names"}),
    "output_names": "registry:_q4_linear_output_names",
    "provider_modules": "registry:_q4_linear_provider_modules", "prepare": "registry:_q4_linear_prepare",
    "generate": "manifests:generate_cells", "controls": QWEN4_35B_LINEAR_CONTROLS,
    "describe_not_applicable": "manifests:describe_not_applicable",
    "report_describe": ("registry:_q4_call", ("linear", "report_describe")),
    "report_info": "registry:_q4_linear_report_info",
}


# =========================================================================== lookup
for _key, _entry in ENTRIES.items():
    _entry["family"], _entry["model"] = _key
LEAF_FAMILIES = tuple(f for (f, _), e in ENTRIES.items() if e.get("leaf"))
FAMILIES = tuple(dict.fromkeys(f for f, _ in ENTRIES))
# (family, model) pairs with a manifest generator: what the campaign layer can actually run.
GENERATES = frozenset(k for k, e in ENTRIES.items() if "generate" in e)
_DEFAULTS = {f: m for (f, m), e in ENTRIES.items() if e.get("default")}


def axes(model):
    """A model's axis tuples: the inherited ones overridden by whatever that model declares.

    An unregistered model is an error rather than an inherited default, for the same reason `entry` refuses an
    unregistered pair: a silent default would make one model's matrix depend on another model's numbers.
    """
    if model not in AXES:
        raise ValueError(f"no registered axes for model {model!r}; declare it in registry.AXES "
                         f"(registered: {sorted(AXES)})")
    return {**AXES_INHERITED, **AXES[model]}


def entry(family, model=None):
    """The (family, model) entry. `model=None` takes the family's declared default entry, never a guess."""
    if model is None:
        if family not in _DEFAULTS:
            raise ValueError(f"family {family!r}: no default model; pass model= (registered: "
                             f"{sorted(m for f, m in ENTRIES if f == family)})")
        model = _DEFAULTS[family]
    found = ENTRIES.get((family, model))
    if found is None:
        raise ValueError(f"no registered benchmark family {family!r} for model {model!r}; register it in "
                         f"registry.ENTRIES (registered for {family!r}: {sorted(m for f, m in ENTRIES if f == family)})")
    return found


_RESOLVED = {}


def _resolve(target):
    if target not in _RESOLVED:
        module, attribute = target.split(":")
        _RESOLVED[target] = getattr(importlib.import_module(f".{module}", __package__), attribute)
    return _RESOLVED[target]


def _split(found):
    """A hook is `"<module>:<attr>"`, that name paired with the arguments bound before the call, or a plain value."""
    if type(found) is tuple and len(found) == 2 and type(found[0]) is str and ":" in found[0]:
        return _resolve(found[0]), found[1]
    return (_resolve(found) if type(found) is str else found), ()


def hook(e, name, default=None):
    """The entry's `name` hook, imported on first use; `default` when the entry does not override it."""
    if e.get(name) is None:
        return default
    target, args = _split(e[name])
    return (lambda *a, **kw: target(*args, *a, **kw)) if args else target


def value(e, name, default=None):
    """A non-callable hook (a shapes table, a controls tuple): resolved, then indexed by its arguments."""
    if e.get(name) is None:
        return default
    target, args = _split(e[name])
    for key in args:
        target = target[key]
    return target


def shapes(e):
    """The entry's sourced instance table ({} for a family whose cells have no instance axis)."""
    return value(e, "shapes", {})


def declared_candidate(c, m):
    """The provider a manifest is checked against is the entry's own candidate, whatever the manifest claims."""
    return entry(c["family"], c["model"])["candidate"]


def manifest_baseline(c, m):
    """Families whose own `validate_case` already checked the baseline provider."""
    return m["arms"]["baseline"]["provider"]


def declared_baseline(c, m):
    return entry(c["family"], c["model"]).get("baseline")
