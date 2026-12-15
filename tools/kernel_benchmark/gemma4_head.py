# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Gemma 4 26B-A4B selected log-prob fused LM head family: softcap=30.0, V=262144, H=2816.

Candidate: ``transformers.gemma4.fused_head._FusedHead`` (controlled DeepGEMM forward/recompute + Triton/cutlass VJP,
chunk=1024, softcap=30.0, masking suppressed token IDs 258880 and 258884).
Baseline: ``liger_kernel.ops.fused_linear_cross_entropy`` chunked ``liger_cross_entropy_kernel`` loop
(softcap=30.0, reduction="none", accum_dtype=float32, sync-free for CUDA Graph capture, self-checked on 32 rows
against ``LigerFusedLinearCrossEntropyFunction.apply`` inside ``prepare()``). Synthetic labels are drawn in
``[0, 258880)`` so the suppressed token IDs never trigger inf/nan outputs.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

from ._bases import AutogradCtx, HEAD_CONTROLS, HeadFamilyBase
from .contract import MODES, TRAINING_MODES, case_rows

CANDIDATE = "gemma4_selected_head"
BASELINE = "liger_fused_ce"
H, V = 2816, 262144
SOFTCAP = 30.0
CAND_CHUNK = 1024
MAX_VALID_LABEL = 258880
ROTATION_BYTES = 8 << 30
DECODE_INPUT_COPIES = 8
LIGER_MAX_FUSED_SIZE = 32768
LIGER_NUM_WARPS = 32

HEAD_SHAPES = {
    "lm_head": {
        "width": H,
        "vocab": V,
        "softcap": SOFTCAP,
        "count": 1,
        "modes": MODES,
        "sources": [
            "src/invariant_kernel/integrations/transformers/gemma4/fused_head.py:132",
            "src/invariant_kernel/kernels/gemma4/head/selected.py:1",
            "src/invariant_kernel/integrations/vllm/gemma4/modeling_text.py:1810-1820",
        ],
    }
}

_INF_MODS = (
    "invariant_kernel.integrations.transformers.gemma4.fused_head",
    "invariant_kernel.kernels.gemma4.head.selected",
    "invariant_kernel.integrations.transformers.gemma4.invariant_linear",
    "invariant_kernel.kernels.gemma4.linear",
)
_BWD_MODS = (*_INF_MODS, "invariant_kernel.kernels.gemma4.head.vjp")
_HEAD_GRAD_FLAGS = (True, True, False, False, False, False, False, False)

_BASE = HeadFamilyBase(
    model="gemma4",
    candidate=CANDIDATE,
    hidden=H,
    vocab=V,
    shape_label="gemma4_head.HEAD_SHAPES",
    baseline=BASELINE,
    softcap=SOFTCAP,
    cand_chunk=CAND_CHUNK,
    rotation_bytes=ROTATION_BYTES,
    decode_input_copies=DECODE_INPUT_COPIES,
    liger_max_fused_size=LIGER_MAX_FUSED_SIZE,
    liger_num_warps=LIGER_NUM_WARPS,
    chunk_logits_divisor=94,
    labels_bytes_per_row=16,
    labels_key="labels_temp_lp",
    inf_mods=_INF_MODS,
    bwd_mods=_BWD_MODS,
    describe_text=f"hidden {H}, vocab {V}, softcap {SOFTCAP}, selected log-prob head (masking suppressed IDs)",
    bwd_reuse_note=(
        "In backward, both `_FusedHead.backward` and `LigerFusedLinearCrossEntropyFunction` "
        "recompute `[chunk, vocab]` logits from saved activations/weights (`reduction=\"none\"` defers grads "
        "so per-token `dlp` scales logit gradients prior to `dW` reduction)."
    ),
)

# --------------------------------------------------------------------------- matrix & contract
head_cell_id = _BASE.cell_id
head_cells = _BASE.cells
validate_case = _BASE.validate_case
candidate_of = _BASE.candidate_of
output_names = _BASE.output_names
expected_outputs = _BASE.expected_outputs
resource_parts = _BASE.resource_parts
head_fidelity = _BASE.fidelity
manifest_fidelity = _BASE.manifest_fidelity
measurement = _BASE.measurement
template = _BASE.template
provider_modules = _BASE.provider_modules
report_describe = _BASE.report_describe
report_info = _BASE.report_info


# --------------------------------------------------------------------------- deterministic inputs & bindings


def _make_inputs(torch, case, seed):
    rows, mode = case_rows(case), case["mode"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((rows, H), generator=g, dtype=torch.float32).to(torch.bfloat16)
    weight = (torch.randn((V, H), generator=g, dtype=torch.float32) * (H ** -0.5)).to(torch.bfloat16)
    if mode in TRAINING_MODES:
        weight = weight.float()
    labels = torch.randint(0, MAX_VALID_LABEL, (rows,), generator=g, dtype=torch.int64)
    temperatures = torch.ones((rows,), dtype=torch.float32)
    inputs = {"x": x, "weight": weight, "labels": labels, "temperatures": temperatures}
    if mode in ("B", "F+B"):
        inputs["dlp"] = torch.randn((rows,), generator=g, dtype=torch.float32)
    return inputs


def _bind_candidate(torch, mode, named, d, route):
    fused_head_cls = named["fused_head"]._FusedHead
    x, w, labels, temps, dlp = d["x"], d["weight"], d["labels"], d["temperatures"], d.get("dlp")

    def fwd(ctx):
        with torch.inference_mode(False), torch.autocast("cuda", dtype=torch.bfloat16):
            return fused_head_cls.forward(ctx, x, w, labels, temps, SOFTCAP, CAND_CHUNK, False, False)[0]

    def bwd(ctx):
        with torch.inference_mode(False):
            return fused_head_cls.backward(ctx, dlp)[:2]

    ctx0 = AutogradCtx(_HEAD_GRAD_FLAGS)
    if mode == "B":
        fwd(ctx0)
        run = lambda: bwd(ctx0)
        run._saved_state = ctx0
    elif mode in ("F_inference", "F_training"):
        run = lambda: (fwd(AutogradCtx(_HEAD_GRAD_FLAGS)),)
    else:
        def run():
            ctx = AutogradCtx(_HEAD_GRAD_FLAGS)
            return (fwd(ctx), *bwd(ctx))

    route.update(
        call="_FusedHead.forward" + ("/_FusedHead.backward" if mode in ("B", "F+B") else ""),
        workspace_bytes=None,
        configuration={
            "vocab": V, "hidden": H, "softcap": SOFTCAP, "chunk": CAND_CHUNK,
            "autocast_bf16": True, "master_weight": "FP32" if mode != "F_inference" else None,
        },
    )
    return run


_run_liger_chunked = _BASE.run_liger_chunked
_verify_liger_loop_matches_autograd = _BASE.verify_liger_loop_matches_autograd
_bind_liger = _BASE.bind_liger


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    return _BASE.prepare(
        manifest, arm, provider=provider, repeat=repeat, modules=modules, source=source,
        copies=copies, rotation_bytes=rotation_bytes, Prepared=Prepared,
        make_inputs_fn=_make_inputs, bind_candidate_fn=_bind_candidate,
    )
