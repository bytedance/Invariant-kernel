# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.8-Flash-Next selected log-prob chunked LM head family: V=248320, H=2560, chunk=1024.

Candidate (``qwen38_selected_head``): exact kernel sequence of ``transformers/qwen3_8/chunked_output.py``:
* Forward plans bounded-memory chunks (tail-absorbing small remainders, scaling chunk size at large M),
  computes ``[chunk, 248320]`` BF16 logits via SM100 0-ULP ``linear_sm100`` (with fused per-row max
  epilogue on aligned chunks ``>= 512``), and reduces selected log-probs in FP32 via split-tile
  0-ULP ``common/logprob/sm100_selected.py``.
* Backward recomputes ``[chunk, 248320]`` logits per chunk via SM100 ``linear_sm100``, runs the fast
  in-place 2-pass online Triton VJP ``selected_logprob_logits_vjp_fast``, and accumulates ``dX`` (BF16)
  and ``dW`` (FP32) via ``torch.mm`` / ``torch.addmm`` (``beta=0`` on first chunk).

Baselines:
* ``liger_fused_ce``: ``liger_kernel.ops.cross_entropy.liger_cross_entropy_kernel`` sync-free chunked loop
  (``HAS_SOFTCAPPING=False``, ``reduction="none"``, ``accum_dtype=float32``, self-checked on 32 rows against
  ``LigerFusedLinearCrossEntropyFunction.apply`` inside ``prepare()``).
* ``quack_fused_ce``: Dao-AILab QuACK SM100 CuTe ``quack.cross_entropy.{cross_entropy_fwd_out,cross_entropy_bwd}``
  sync-free chunked loop (``chunk=4096``, ``inplace_backward=True``, per-token FP32 ``lp = -loss`` and ``dloss = -dlp``).

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

from ._bases import AutogradCtx, HEAD_CONTROLS, QUACK_FUSED_CE_BASELINE, HeadFamilyBase
from .contract import MODES, TRAINING_MODES, case_rows

CANDIDATE = "qwen38_selected_head"
BASELINE = "liger_fused_ce"
QUACK_BASELINE = QUACK_FUSED_CE_BASELINE
BASELINES = (BASELINE, QUACK_BASELINE)
H, V = 2560, 248320
CAND_CHUNK = 1024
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
            "src/invariant_kernel/kernels/common/logprob/sm100_selected.py:194 (launch_sm100_selected_logprobs)",
            "src/invariant_kernel/kernels/common/logprob/softmax_backward.py:259 (selected_logprob_logits_vjp_fast)",
            "src/invariant_kernel/kernels/qwen38/linear_sm100.py:255 (run_qwen38_head_sm100_linear_into)",
            "src/invariant_kernel/integrations/transformers/qwen3_8/chunked_output.py:72 (qwen38_fused_selected_head_forward)",
        ],
    }
}

_CAND_MODS = (
    "invariant_kernel.integrations.transformers.qwen3_8.chunked_output",
    "invariant_kernel.kernels.qwen38.linear_sm100",
    "invariant_kernel.kernels.common.linear.sm100_core",
    "invariant_kernel.kernels.qwen38.log_softmax",
    "invariant_kernel.kernels.common.logprob.sm100_selected",
    "invariant_kernel.kernels.common.logprob.softmax_backward",
    "invariant_kernel.kernels.common.logprob.softmax_split",
    "invariant_kernel.integrations.transformers.qwen3_8.invariant_logprob",
    "invariant_kernel.kernels.common.training_vision",
    "deep_gemm",
    "quack.gemm_interface",
)

_BASE = HeadFamilyBase(
    model="qwen38",
    candidate=CANDIDATE,
    hidden=H,
    vocab=V,
    shape_label="qwen38_head.HEAD_SHAPES",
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
    describe_text=f"hidden {H}, vocab {V}, chunk {CAND_CHUNK}, selected log-prob head (qwen38_log_softmax)",
    bwd_reuse_note=(
        "In backward, both `_Qwen38FusedSelectedHead` and `LigerFusedLinearCrossEntropyFunction` "
        "recompute `[chunk, 248320]` logits from saved activations/weights and overwrite logits "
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
    stem = f"qwen38_head_inputs_v1_M{rows}_s{seed}_V{V}_H{H}"
    base = load_or_build_cached_dict(torch, stem, lambda: _generate_head_base_tensors(torch, rows, seed), mmap=True)
    weight = base["weight_bf16"].float() if mode in TRAINING_MODES else base["weight_bf16"]
    inputs = {"x": base["x"], "weight": weight, "labels": base["labels"]}
    if mode in ("B", "F+B"):
        inputs["dlp"] = base["dlp"]
    return inputs


def _run_candidate_chunked(torch, mp_fn, lp_fn, bwd_cls, x, w_bf16, labels, *, dlp=None, want_lp=True):
    rows = x.shape[0]
    dev = x.device
    lp_out = torch.empty((rows,), dtype=torch.float32, device=dev) if want_lp else None
    dx = torch.empty_like(x) if dlp is not None else None
    dw = torch.zeros((V, H), dtype=torch.float32, device=dev) if dlp is not None else None
    wt = w_bf16.t()
    for start in range(0, rows, CAND_CHUNK):
        end = min(start + CAND_CHUNK, rows)
        xc = x[start:end]
        yc = labels[start:end]
        logits = mp_fn(xc, wt, block_k=128)
        if want_lp:
            lp_out[start:end] = lp_fn(logits, yc)
        if dlp is not None:
            ctx = AutogradCtx((True, False, False))
            ctx.save_for_backward(logits, yc)
            grad_logits = bwd_cls.backward(ctx, dlp[start:end])[0]
            torch.mm(grad_logits, w_bf16, out=dx[start:end])
            torch.addmm(dw, grad_logits.t(), xc, out_dtype=torch.float32, out=dw)
    if dlp is None:
        return (lp_out,)
    return (lp_out, dx, dw) if want_lp else (dx, dw)


def _bind_candidate(torch, mode, named, d, route):
    x, w, labels, dlp = d["x"], d["weight"], d["labels"], d.get("dlp")
    if mode == "F_inference":
        wire = lambda: w
    elif mode == "B":
        w_bf16_b = w.to(torch.bfloat16)
        wire = lambda: w_bf16_b
    else:
        wire = lambda: w.to(torch.bfloat16)

    use_fused_sm100 = (
        x.is_cuda
        and w.is_cuda
        and x.dtype is torch.bfloat16
        and x.ndim == 2
        and x.shape[1] == 2560
        and tuple(w.shape) == (248320, 2560)
        and "chunked_output" in named
    )
    if use_fused_sm100:
        co = named["chunked_output"]
        fwd_fn = co.qwen38_fused_selected_head_forward
        bwd_fn = co.qwen38_fused_selected_head_backward
        plan_fn = co._plan_head_chunks
        if mode in ("F_inference", "F_training"):
            run = lambda: (fwd_fn(x, wire(), labels, chunk_size=CAND_CHUNK),)
            chunks = plan_fn(int(x.shape[0]), CAND_CHUNK, mode="forward")
        elif mode == "B":
            w0 = wire()
            run = lambda: bwd_fn(x, w0, labels, dlp, chunk_size=CAND_CHUNK)
            run._saved_state = w0
            chunks = plan_fn(int(x.shape[0]), CAND_CHUNK, mode="backward")
        else:
            # Real _Qwen38FusedSelectedHead 4-GEMM contract (transformers/qwen3_8/chunked_output.py),
            # symmetric with LigerFusedLinearCrossEntropyFunction forward + backward recompute.
            def run():
                w_bf16 = wire()
                lp = fwd_fn(x, w_bf16, labels, chunk_size=CAND_CHUNK)
                dx, dw = bwd_fn(x, w_bf16, labels, dlp, chunk_size=CAND_CHUNK)
                return lp, dx, dw

            chunks = plan_fn(int(x.shape[0]), CAND_CHUNK, mode="forward")
        max_span = max((stop - start for start, stop in chunks), default=0)
        route.update(
            call="qwen38_fused_selected_head_forward"
            + ("/qwen38_fused_selected_head_backward" if mode in ("B", "F+B") else ""),
            workspace_bytes=max_span * V * 2,
            configuration={
                "vocab": V, "hidden": H, "chunk": max_span or CAND_CHUNK, "softcap": None,
                "master_weight": "FP32" if mode != "F_inference" else None,
            },
        )
        return run

    mp_fn = named["training_vision"].matmul_persistent
    lp_fn = named["log_softmax"].qwen38_selected_logprobs
    bwd_cls = named["invariant_logprob"]._InvariantSelectedLogprobs
    if mode in ("F_inference", "F_training"):
        run = lambda: _run_candidate_chunked(torch, mp_fn, lp_fn, bwd_cls, x, wire(), labels, dlp=None, want_lp=True)
    elif mode == "B":
        w0 = wire()
        run = lambda: _run_candidate_chunked(torch, mp_fn, lp_fn, bwd_cls, x, w0, labels, dlp=dlp, want_lp=False)
        run._saved_state = w0
    else:
        def run():
            w_bf16 = wire()
            lp = _run_candidate_chunked(torch, mp_fn, lp_fn, bwd_cls, x, w_bf16, labels, dlp=None, want_lp=True)[0]
            dx, dw = _run_candidate_chunked(torch, mp_fn, lp_fn, bwd_cls, x, w_bf16, labels, dlp=dlp, want_lp=False)
            return lp, dx, dw

    route.update(
        call="matmul_persistent(block_k=128)+qwen38_selected_logprobs"
        + ("/_InvariantSelectedLogprobs.backward" if mode in ("B", "F+B") else ""),
        workspace_bytes=min(x.shape[0], CAND_CHUNK) * V * 2,
        configuration={
            "vocab": V, "hidden": H, "chunk": CAND_CHUNK, "softcap": None,
            "master_weight": "FP32" if mode != "F_inference" else None,
        },
    )
    return run


_run_liger_chunked = _BASE.run_liger_chunked
_verify_liger_loop_matches_autograd = _BASE.verify_liger_loop_matches_autograd
_bind_liger = _BASE.bind_liger
_run_quack_chunked = _BASE.run_quack_chunked
_bind_quack = _BASE.bind_quack


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    return _BASE.prepare(
        manifest, arm, provider=provider, repeat=repeat, modules=modules, source=source,
        copies=copies, rotation_bytes=rotation_bytes, Prepared=Prepared,
        make_inputs_fn=_make_inputs, bind_candidate_fn=_bind_candidate,
    )
