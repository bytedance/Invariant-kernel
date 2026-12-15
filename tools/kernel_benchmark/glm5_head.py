# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""GLM-5.3 selected log-prob chunked LM head family: V=154880, H=6144, chunk=2048.

Candidate (``glm5_selected_head``): exact kernel sequence of ``transformers/glm5/chunked_output.py``:
* Forward plans bounded-memory chunks via ``_chunked_output_base.plan_head_chunks``, computes
  ``[chunk, 154880]`` BF16 logits via SM100 0-ULP ``deep_gemm.bf16_gemm_nt(..., compiled_dims="nk")``
  (``glm5_bf16_linear_into``), and reduces selected log-probs in FP32 via split-tile 0-ULP
  ``common/logprob/sm100_selected.py``.
* Backward recomputes ``[chunk, 154880]`` logits per chunk via ``glm5_bf16_linear_into``, runs the
  fast in-place 2-pass online Triton VJP ``selected_logprob_logits_vjp_fast``, and accumulates
  ``dX`` (BF16) and ``dW`` (FP32) via ``torch.mm`` / ``torch.addmm`` (``beta=0`` on first chunk).

Baselines:
* ``liger_fused_ce``: ``liger_kernel.ops.cross_entropy.liger_cross_entropy_kernel`` sync-free chunked loop
  (``HAS_SOFTCAPPING=False``, ``reduction="none"``, ``accum_dtype=float32``).
* ``quack_fused_ce``: Dao-AILab QuACK SM100 CuTe ``quack.cross_entropy.{cross_entropy_fwd_out,cross_entropy_bwd}``
  sync-free chunked loop (``chunk=4096``, ``inplace_backward=True``).

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

from ._bases import HEAD_CONTROLS, QUACK_FUSED_CE_BASELINE, HeadFamilyBase
from .contract import MODES, TRAINING_MODES, case_rows

CANDIDATE = "glm5_selected_head"
BASELINE = "liger_fused_ce"
QUACK_BASELINE = QUACK_FUSED_CE_BASELINE
BASELINES = (BASELINE, QUACK_BASELINE)
H, V = 6144, 154880
CAND_CHUNK = 2048
ROTATION_BYTES = 8 << 30
DECODE_INPUT_COPIES = 8
LIGER_MAX_FUSED_SIZE = 32768
LIGER_NUM_WARPS = 32

HEAD_SHAPES = {
    "lm_head": {
        "width": H,
        "vocab": V,
        "count": 1,
        "modes": MODES,
        "sources": [
            "src/invariant_kernel/kernels/common/logprob/sm100_selected.py (launch_sm100_selected_logprobs)",
            "src/invariant_kernel/kernels/common/logprob/softmax_backward.py (selected_logprob_logits_vjp_fast)",
            "src/invariant_kernel/integrations/transformers/glm5/modeling.py (glm5_bf16_linear_into)",
            "src/invariant_kernel/integrations/transformers/glm5/chunked_output.py (_glm5_head_spec)",
        ],
    }
}

_CAND_MODS = (
    "invariant_kernel.integrations.transformers.glm5.chunked_output",
    "invariant_kernel.integrations.transformers._chunked_output_base",
    "invariant_kernel.integrations.transformers.glm5.modeling",
    "invariant_kernel.integrations.transformers.glm5.invariant_logprob",
    "invariant_kernel.kernels.common.logprob.sm100_selected",
    "invariant_kernel.kernels.common.logprob.softmax_backward",
    "invariant_kernel.kernels.common.logprob.softmax_split",
    "invariant_kernel.kernels.common.logprob.vocab_ops",
    "deep_gemm",
)

_BASE = HeadFamilyBase(
    model="glm5",
    candidate=CANDIDATE,
    hidden=H,
    vocab=V,
    shape_label="glm5_head.HEAD_SHAPES",
    baseline=BASELINE,
    extra_baselines=(QUACK_BASELINE,),
    softcap=None,
    cand_chunk=CAND_CHUNK,
    rotation_bytes=ROTATION_BYTES,
    decode_input_copies=DECODE_INPUT_COPIES,
    liger_max_fused_size=LIGER_MAX_FUSED_SIZE,
    liger_num_warps=LIGER_NUM_WARPS,
    chunk_logits_divisor=None,
    labels_bytes_per_row=12,
    labels_key="labels_lp",
    inf_mods=_CAND_MODS,
    describe_text=f"hidden {H}, vocab {V}, chunk {CAND_CHUNK}, selected log-prob head (GLM-5.3)",
    bwd_reuse_note=(
        "In backward, both GLM-5.3 `_FusedSelectedHead` and `LigerFusedLinearCrossEntropyFunction` "
        "recompute `[chunk, 154880]` logits from saved activations/weights and overwrite logits "
        "in place via the 2-pass online selected-logprob VJP."
    ),
)

head_cell_id = _BASE.cell_id
head_cells = _BASE.cells
validate_case = _BASE.validate_case
candidate_of = _BASE.candidate_of
baseline_of = _BASE.baseline_of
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


def _generate_head_base_tensors(torch, rows, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = torch.randn((rows, H), generator=g, dtype=torch.float32).to(torch.bfloat16)
    weight_bf16 = (torch.randn((V, H), generator=g, dtype=torch.float32) * (H ** -0.5)).to(torch.bfloat16)
    labels = torch.randint(0, V, (rows,), generator=g, dtype=torch.int64)
    dlp = torch.randn((rows,), generator=g, dtype=torch.float32)
    return {"x": x, "weight_bf16": weight_bf16, "labels": labels, "dlp": dlp}


def _make_inputs(torch, case, seed):
    from ._input_cache import load_or_build_cached_dict

    rows, mode = case_rows(case), case["mode"]
    stem = f"glm5_head_inputs_v1_M{rows}_s{seed}_V{V}_H{H}"
    base = load_or_build_cached_dict(torch, stem, lambda: _generate_head_base_tensors(torch, rows, seed), mmap=True)
    weight = base["weight_bf16"].float() if mode in TRAINING_MODES else base["weight_bf16"]
    inputs = {"x": base["x"], "weight": weight, "labels": base["labels"]}
    if mode in ("B", "F+B"):
        inputs["dlp"] = base["dlp"]
    return inputs


def _bind_candidate(torch, mode, named, d, route):
    x, w, labels, dlp = d["x"], d["weight"], d["labels"], d.get("dlp")
    if mode == "F_inference":
        wire = lambda: w
    elif mode == "B":
        w_bf16_b = w.to(torch.bfloat16)
        wire = lambda: w_bf16_b
    else:
        wire = lambda: w.to(torch.bfloat16)

    base_mod = named["_chunked_output_base"]
    modeling_mod = named["modeling"]
    spec = base_mod.FusedSelectedHeadSpec(
        vocab_size=V,
        hidden_size=H,
        error_prefix="GLM-5.3",
        max_contiguous_4=True,
        linear_into=modeling_mod.glm5_bf16_linear_into,
    )
    fwd_fn = base_mod.fused_selected_head_forward
    bwd_fn = base_mod.fused_selected_head_backward
    plan_fn = base_mod.plan_head_chunks

    if mode in ("F_inference", "F_training"):
        run = lambda: (fwd_fn(x, wire(), labels, spec=spec, chunk_size=CAND_CHUNK),)
        chunks = plan_fn(int(x.shape[0]), CAND_CHUNK, mode="forward", error_prefix="GLM-5.3")
    elif mode == "B":
        w0 = wire()
        run = lambda: bwd_fn(x, w0, labels, dlp, spec=spec, chunk_size=CAND_CHUNK)
        run._saved_state = w0
        chunks = plan_fn(int(x.shape[0]), CAND_CHUNK, mode="backward", error_prefix="GLM-5.3")
    else:
        def run():
            w_bf16 = wire()
            lp = fwd_fn(x, w_bf16, labels, spec=spec, chunk_size=CAND_CHUNK)
            dx, dw = bwd_fn(x, w_bf16, labels, dlp, spec=spec, chunk_size=CAND_CHUNK)
            return lp, dx, dw

        chunks = plan_fn(int(x.shape[0]), CAND_CHUNK, mode="forward", error_prefix="GLM-5.3")

    max_span = max((stop - start for start, stop in chunks), default=0)
    route.update(
        call="fused_selected_head_forward(glm5_bf16_linear_into)"
        + ("/fused_selected_head_backward" if mode in ("B", "F+B") else ""),
        workspace_bytes=max_span * V * 2,
        configuration={
            "vocab": V,
            "hidden": H,
            "chunk": max_span or CAND_CHUNK,
            "softcap": None,
            "master_weight": "FP32" if mode != "F_inference" else None,
        },
    )
    return run


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    return _BASE.prepare(
        manifest,
        arm,
        provider=provider,
        repeat=repeat,
        modules=modules,
        source=source,
        copies=copies,
        rotation_bytes=rotation_bytes,
        Prepared=Prepared,
        make_inputs_fn=_make_inputs,
        bind_candidate_fn=_bind_candidate,
    )
