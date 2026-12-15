# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.8-Flash-Next routed-MoE family: 4-leaf EP4 SM100 SwiGLU forward + gather backward vs SonicMoE / FlashInfer.

Family boundary: FIXED expert ids ``[T, 10]`` int32 + post-softmax/renorm weights ``[T, 10]`` float32
(identical bytes in both arms) -> routed output ``[T, 2560]`` BF16 across 48 decoder layers.
* Geometry: ``H=2560, E=512 (4x128 EP4 owners), top_k=10, I=640``, SwiGLU activation.
* Single-call cap: ``65536`` tokens (``kernels/qwen38/moe_complete.py:21`` ``QWEN38_MOE.max_tokens = 65536``
  and ``98304 * 10 * 2560 > 2**31 - 1`` int32 indexing ceiling).
* Candidate (``qwen38_moe``):
  - Forward (``F_inference`` / ``F_training``): exact 4-leaf EP4 routed forward of ``qwen38_moe_complete.py:138-149``
    (4 owner slices of ``E=128`` via ``_sm100_moe.sm100_swiglu_moe_forward(..., config=QWEN38_LOCAL_SM100_MOE)``
    with ``quack_cutoff=1024`` + ``qwen38_virtual_ep4_tree``, excluding router & shared expert).
  - Backward (``B`` / ``F+B``): ``_sm100_moe_backward.sm100_swiglu_moe_backward`` on full ``E=512``
    (exact routed VJP of ``transformers/qwen3_8/modeling.py:55-58`` -> ``moe_native_backward.native_moe_vjp``).
* Baselines: ``sonic_moe`` (fixed-K composition), ``sonic_moe_public`` (COO general routing), and
  ``flashinfer_cutlass_moe`` (``F_inference`` only, ``ActivationType.Swiglu``).

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

from ._bases import (
    MoeFamilyBase,
    Unsupported,
    bind_flashinfer_cutlass_moe,
    bind_sonic_moe,
    bind_trtllm_bf16_moe,
    make_moe_routing,
    moe_routing_stats,
    patch_quack_sm100,
)
from ._input_cache import load_or_build_cached_dict
from .contract import (
    MOE_BASELINES,
    MOE_DECODE_INPUT_COPIES,
    MOE_ZIPF_EXPONENT,
    TRAINING_MODES,
    case_rows,
)

CANDIDATE = "qwen38_moe"
FLASHINFER_MOE_BASELINE = "flashinfer_cutlass_moe"
TRTLLM_MOE_BASELINE = "trtllm_moe"
TRAIN_BASELINES = MOE_BASELINES
INFER_BASELINES = (*MOE_BASELINES, FLASHINFER_MOE_BASELINE)
ALL_BASELINES = (*INFER_BASELINES, TRTLLM_MOE_BASELINE)

H, E, K, I = 2560, 512, 10, 640
LOCAL_E = 128
QWEN38_MOE_CALL_CAP = (2**31 - 1) // (K * H)  # 83886 tokens: hardware int32 addressing limit (tokens * 10 * 2560 < 2**31)
QWEN38_MOE_ROTATION_BYTES = 16 << 30
ROUTING_CHUNK = 8192

QWEN38_MOE_NA_REASON = (
    "Qwen3.8 candidate single-call int32 addressing cap 83886 tokens "
    "(98304 * 10 * 2560 exceeds 2**31 - 1; RL max_tokens_per_gpu <= 24576)"
)

QWEN38_MOE_SHAPES = {
    "routed": {
        "hidden": H,
        "width": H,
        "experts": E,
        "local_experts": LOCAL_E,
        "top_k": K,
        "intermediate": I,
        "w13": (E, 2 * I, H),
        "w2": (E, H, I),
        "count": 48,
        "sources": [
            "src/invariant_kernel/kernels/qwen38/moe_complete.py:16-24 (QWEN38_MOE, QWEN38_LOCAL_SM100_MOE)",
            "src/invariant_kernel/kernels/qwen38/moe_complete.py:138-149 (4-leaf EP4 routed forward)",
            "src/invariant_kernel/kernels/qwen38/moe.py:184-224 (qwen38_virtual_ep4_tree)",
            "src/invariant_kernel/kernels/common/moe/sm100_swiglu.py:265 (sm100_swiglu_moe_forward)",
            "src/invariant_kernel/kernels/common/moe/sm100_swiglu_backward.py:553 (sm100_swiglu_moe_backward)",
            "src/invariant_kernel/integrations/transformers/qwen3_8/modeling.py:29-62 (_CompleteMoE)",
        ],
    }
}

_CANDIDATE_INF = (
    "invariant_kernel.kernels.qwen38.moe_complete",
    "invariant_kernel.kernels.qwen38.moe",
    "invariant_kernel.kernels.common.moe.sm100_swiglu",
    "invariant_kernel.kernels.common.moe.triton_sort",
)
_CANDIDATE_F_TRAIN = (
    *_CANDIDATE_INF,
    "quack.gemm_interface",
)
_CANDIDATE_BWD = (
    *_CANDIDATE_F_TRAIN,
    "invariant_kernel.integrations.transformers.moe_native_backward",
    "invariant_kernel.kernels.common.moe.sm100_swiglu_backward",
)
_SONIC = (
    "sonicmoe.functional",
    "sonicmoe.functional.triton_kernels",
    "sonicmoe.functional.forward",
    "sonicmoe.functional.backward",
    "sonicmoe.functional.reduction_over_k_gather",
    "sonicmoe.enums",
    "quack.gemm_interface",
    "quack.autotuner",
)
_FLASHINFER_MOE = ("flashinfer.fused_moe",)


_BASE = MoeFamilyBase(
    model="qwen38",
    candidate=CANDIDATE,
    hidden=H,
    experts=E,
    top_k=K,
    intermediate=I,
    call_cap=QWEN38_MOE_CALL_CAP,
    na_reason=QWEN38_MOE_NA_REASON,
    rotation_bytes=QWEN38_MOE_ROTATION_BYTES,
    pad_align=64,
    shape_label="qwen38_moe.QWEN38_MOE_SHAPES",
    na_kind="call_cap",
    flashinfer_baseline=FLASHINFER_MOE_BASELINE,
    train_baselines=TRAIN_BASELINES,
    infer_baselines=INFER_BASELINES,
    extra_infer_baselines=(TRTLLM_MOE_BASELINE,),
    mae_y=3e-3,
)

moe_cell_id = _BASE.cell_id
qwen38_moe_cells = _BASE.cells
validate_case = _BASE.validate_case
candidate_of = _BASE.candidate_of
baseline_of = _BASE.baseline_of
output_names = _BASE.output_names
expected_outputs = _BASE.expected_outputs


def resource_parts(cell, dims=None):
    del dims
    t, mode = case_rows(cell), cell.get("mode", "F_inference")
    r = t * K
    weights = (E * 2 * I * H + E * H * I) * 2
    parts = {
        "x_out_ids_weights": 2 * t * H * 2 + t * K * 8,
        "weights_bf16": weights,
        "routed_ep4_leaves": 4 * t * H * 2,
        "activation": r * I * 2,
        "metadata": 3 * r * 4,
    }
    if mode != "F_inference":
        parts["fp32_masters"] = 2 * weights
    if mode in ("B", "F+B"):
        parts.update(
            dy=t * H * 2,
            dgrad_weights=weights,
            fc1=r * 2 * I * 2,
            dfc1=r * 2 * I * 2,
            droute=t * K * 4,
        )
    return parts


moe_fidelity = _BASE.fidelity


def make_routing(kind, tokens, seed, *, zipf=MOE_ZIPF_EXPONENT, chunk=ROUTING_CHUNK):
    return make_moe_routing(kind, tokens, seed, experts=E, top_k=K, zipf=zipf, chunk=chunk)


def routing_stats(ids):
    return moe_routing_stats(ids, experts=E, pad_align=64)


def _generate_moe_base_tensors(torch, tokens, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    randn = lambda shape, std: (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)
    x = randn((tokens, H), 1.0)
    w13 = torch.empty((E, 2 * I, H), dtype=torch.bfloat16)
    w2 = torch.empty((E, H, I), dtype=torch.bfloat16)
    for e in range(E):
        w13[e] = randn((2 * I, H), H ** -0.5)
        w2[e] = randn((H, I), I ** -0.5)
    dy = randn((tokens, H), 1.0)
    return x, w13, w2, dy


def _load_or_build_moe_base_tensors(torch, tokens, seed):
    stem = f"qwen38_moe_inputs_v1_T{tokens}_s{seed}_E{E}_I{I}_H{H}"
    d = load_or_build_cached_dict(
        torch,
        stem,
        lambda: dict(zip(("x", "w13", "w2", "dy"), _generate_moe_base_tensors(torch, tokens, seed))),
        required_keys=("x", "w13", "w2", "dy"),
        mmap=True,
    )
    return d["x"], d["w13"], d["w2"], d["dy"]


def make_moe_inputs(case, seed):
    import torch
    tokens, mode = case_rows(case), case["mode"]
    x, w13, w2, dy = _load_or_build_moe_base_tensors(torch, tokens, seed)
    ids, weights = make_routing(case["routing"], tokens, seed + 1)
    inputs = {"x": x, "w13": w13, "w2": w2, "ids": ids, "weights": weights}
    if mode in TRAINING_MODES:
        inputs["w13"], inputs["w2"] = w13.float(), w2.float()
    if mode in ("B", "F+B"):
        inputs["dy"] = dy
    return inputs


extra_copy_bytes = _BASE.extra_copy_bytes


def provider_modules(provider, case):
    base = provider.removesuffix("_twice")
    if base == CANDIDATE:
        mode = case.get("mode", "F_inference")
        if mode == "F_inference":
            return _CANDIDATE_INF
        if mode == "F_training":
            return _CANDIDATE_F_TRAIN
        return _CANDIDATE_BWD
    if base in (FLASHINFER_MOE_BASELINE, TRTLLM_MOE_BASELINE):
        return _FLASHINFER_MOE
    return _SONIC


_PREPARED = set()


def _routed_ep4_forward(torch, sm100_moe, q38_complete, q38_moe, x, w13, w2, weights, ids, *, zero_shared=None, out_buf=None):
    """Exact 4-leaf EP4 routed forward of qwen38_moe_complete.py:138-149 (excluding router & shared expert)."""
    cfg = q38_complete.QWEN38_LOCAL_SM100_MOE
    leaves = []
    for owner in range(4):
        lo = owner * LOCAL_E
        hi = lo + LOCAL_E
        in_owner = (ids >= lo) & (ids < hi)
        local_ids = torch.where(in_owner, ids - lo, -1)
        leaves.append(
            sm100_moe.sm100_swiglu_moe_forward(
                x, w13[lo:hi], w2[lo:hi], weights, local_ids, config=cfg
            )
        )
    stacked = torch.stack(leaves, dim=0)
    zs = torch.zeros_like(stacked) if zero_shared is None else zero_shared
    out = torch.empty((x.shape[0], H), dtype=torch.bfloat16, device=x.device) if out_buf is None else out_buf
    return q38_moe.qwen38_virtual_ep4_tree(stacked, zs, output=out)


def bind_candidate(mode, named, inputs, route):
    import torch
    sm100_moe = named["sm100_swiglu"]
    q38_complete = named["moe_complete"]
    q38_moe = named["moe"]
    bwd_mod = named.get("sm100_swiglu_backward")
    x, w13_m, w2_m, ids, weights, dy = (
        inputs["x"], inputs["w13"], inputs["w2"], inputs["ids"], inputs["weights"], inputs.get("dy")
    )
    if x.shape[0] > QWEN38_MOE_CALL_CAP:
        raise Unsupported(
            f"qwen38 routed MoE call exceeds single-call cap of {QWEN38_MOE_CALL_CAP} tokens"
        )
    if x.device.index not in _PREPARED:
        sm100_moe._patch_quack_sm100()
        _PREPARED.add(x.device.index)

    has_with_state = hasattr(sm100_moe, "sm100_swiglu_moe_forward_with_state") and (
        bwd_mod is None or hasattr(bwd_mod, "sm100_swiglu_moe_backward_from_state")
    )
    has_single_pass_ep4 = hasattr(q38_complete, "QWEN38_COMPLETE_SM100_MOE") or hasattr(
        sm100_moe, "sm100_swiglu_moe_forward_with_state"
    )

    def wire():
        return sm100_moe.sm100_cast_expert_weights_bf16(w13_m, w2_m)

    if has_with_state:
        if mode == "F_inference":
            run = lambda: (sm100_moe.sm100_swiglu_moe_forward(x, w13_m, w2_m, weights, ids),)
            call_desc = "sm100_swiglu_moe_forward(512E single-pass, ep_tree_leaves=4)"
        elif mode == "F_training":
            def run_ftrain():
                w13_b, w2_b = wire()
                out, _state = sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13_b, w2_b, weights, ids)
                return (out,)
            run = run_ftrain
            call_desc = "sm100_cast_expert_weights_bf16/sm100_swiglu_moe_forward_with_state"
        elif mode == "B":
            w13_b0, w2_b0 = wire()
            _out0, state0 = sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13_b0, w2_b0, weights, ids)
            del _out0
            run = lambda: bwd_mod.sm100_swiglu_moe_backward_from_state(
                state0, dy, dw_dtype=torch.bfloat16, droute_dtype=torch.bfloat16, release_state=False,
            )
            run._saved_state = state0
            call_desc = "sm100_swiglu_moe_backward_from_state"
        else:
            def fwd_bwd():
                w13_b, w2_b = wire()
                out, state = sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13_b, w2_b, weights, ids)
                del w13_b, w2_b
                dx, dw13, dw2, droute = bwd_mod.sm100_swiglu_moe_backward_from_state(
                    state, dy, dw_dtype=torch.bfloat16, droute_dtype=torch.bfloat16, release_state=True,
                )
                return (out, dx, dw13, dw2, droute)
            run = fwd_bwd
            call_desc = (
                "sm100_cast_expert_weights_bf16/sm100_swiglu_moe_forward_with_state/"
                "sm100_swiglu_moe_backward_from_state(release_state=True)"
            )
    else:
        fb_zero_shared = torch.zeros((4, x.shape[0], H), dtype=torch.bfloat16, device=x.device)
        fb_out = torch.empty((x.shape[0], H), dtype=torch.bfloat16, device=x.device)

        def forward_fallback(w13, w2):
            if has_single_pass_ep4:
                return sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, weights, ids)
            return _routed_ep4_forward(
                torch, sm100_moe, q38_complete, q38_moe, x, w13, w2, weights, ids,
                zero_shared=fb_zero_shared, out_buf=fb_out,
            )

        def backward_fallback(w13, w2):
            return bwd_mod.sm100_swiglu_moe_backward(
                x, w13, w2, weights.to(torch.bfloat16), dy, ids,
                needs=(True, True, True, True),
                dw13_dtype=torch.bfloat16,
                dw2_dtype=torch.bfloat16,
            )

        if mode == "F_inference":
            run = lambda: (forward_fallback(w13_m, w2_m),)
        elif mode == "F_training":
            run = lambda: (forward_fallback(*wire()),)
        elif mode == "B":
            w13_b0, w2_b0 = wire()
            run = lambda: backward_fallback(w13_b0, w2_b0)
            run._saved_state = (w13_b0, w2_b0)
        else:
            def run():
                w13_b, w2_b = wire()
                return (forward_fallback(w13_b, w2_b), *backward_fallback(w13_b, w2_b))
        run._prepared_buffers = (fb_zero_shared, fb_out)
        call_desc = (
            "4x sm100_swiglu_moe_forward + qwen38_virtual_ep4_tree"
            + ("/sm100_swiglu_moe_backward" if mode in ("B", "F+B") else "")
        )

    quack_cutoff = getattr(
        getattr(sm100_moe, "QWEN38_COMPLETE_SM100_MOE", None),
        "quack_cutoff",
        512 if has_with_state else 1024,
    )
    route.update(
        call=call_desc,
        workspace_bytes=None,
        configuration={
            "top_k": K, "experts": E, "local_experts": LOCAL_E, "hidden": H, "intermediate": I,
            "activation": "swiglu", "quack_cutoff": quack_cutoff, "with_state": has_with_state,
            "master_weight": "FP32" if mode != "F_inference" else None,
            "droute": "BF16 [T, 10]" if mode in ("B", "F+B") else None,
        },
    )
    return run


def bind_sonic(mode, public, named, inputs, route):
    import torch
    patch_quack_sm100()
    w13_m, w2_m = inputs["w13"], inputs["w2"]
    if mode == "F_inference":
        wire = lambda: (w13_m, w2_m)
    elif mode == "B":
        wired = (w13_m.to(torch.bfloat16), w2_m.to(torch.bfloat16))
        wire = lambda: wired
    else:
        wire = lambda: (w13_m.to(torch.bfloat16), w2_m.to(torch.bfloat16))
    return bind_sonic_moe(
        mode, public, named, inputs, route, wire,
        experts=E, top_k=K, hidden=H, intermediate=I,
        activation_attr="SWIGLU", activation_name="swiglu",
    )


def bind_flashinfer_moe(mode, named, inputs, route):
    return bind_flashinfer_cutlass_moe(
        mode, named, inputs, route,
        experts=E, top_k=K, hidden=H, intermediate=I,
        activation_attr="Swiglu",
    )


def bind_trtllm_moe(mode, named, inputs, route):
    return bind_trtllm_bf16_moe(
        mode, named, inputs, route,
        experts=E, top_k=K, hidden=H, intermediate=I,
    )


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    return _BASE.prepare(
        manifest, arm, provider=provider, repeat=repeat, modules=modules, source=source,
        copies=copies, rotation_bytes=rotation_bytes, Prepared=Prepared,
        make_inputs_fn=make_moe_inputs, bind_candidate_fn=bind_candidate,
        bind_flashinfer_fn=bind_flashinfer_moe, bind_sonic_fn=bind_sonic,
        bind_trtllm_fn=bind_trtllm_moe,
    )


MOE_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 16384, "phase": "prefill", "cell": {"routing": "uniform"}},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 16384, "phase": "prefill", "cell": {"routing": "uniform"}},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill", "cell": {"routing": "uniform"}},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 16384, "phase": "prefill", "cell": {"routing": "uniform"}},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode", "cell": {"routing": "uniform"}},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 1, "phase": "decode", "cell": {"routing": "uniform"}},
)

template = _BASE.template
measurement = _BASE.measurement
manifest_fidelity = _BASE.manifest_fidelity


def report_describe(instance):
    shape = QWEN38_MOE_SHAPES[instance]
    return f"{shape['hidden']} hidden, {shape['experts']} experts (4x{shape['local_experts']} EP4), top-{shape['top_k']}, intermediate {shape['intermediate']}, SwiGLU"


def report_info(*, fam, instance, mode, phase, routing="", baseline="", version="", extra="", **_):
    del phase, extra
    describe = report_describe(instance)
    if baseline == FLASHINFER_MOE_BASELINE:
        blurb = (
            f"Baseline: {fam['baseline_name']} {version} (`flashinfer.fused_moe.cutlass_fused_moe`, "
            "`ActivationType.Swiglu`, weights swizzled `[up, gate]` outside timed body)."
        )
        reuse = None
    elif baseline == TRTLLM_MOE_BASELINE:
        blurb = (
            f"Baseline: {fam['baseline_name']} {version} (`flashinfer.fused_moe.trtllm_bf16_routed_moe`, "
            "`ActivationType.Swiglu`, BlockMajorK weights shuffled `[up, gate]` outside timed body)."
        )
        reuse = None
    else:
        variant = (
            "fixed-K composition (TC_topk_router_metadata_triton + _UpProjection + _DownProjection)"
            if baseline == "sonic_moe"
            else "public moe_general_routing_inputs (flat COO routing, varlen-K reduction path)"
        )
        blurb = f"Baseline: {fam['baseline_name']} {version}, {variant} (ActivationType.SWIGLU)."
        reuse = None
        if mode in ("B", "F+B"):
            reuse = (
                "`reuse`: in B and F+B both arms call QuACK grouped GEMMs with different scheduling/epilogues "
                "(candidate 4-leaf EP4 forward + `_sm100_moe_backward` fused dSwiGLU/A_idx dW13/dW2/gather combine vs SonicMoE)."
            )
    return {"describe": describe, "blurb": blurb, "reuse": reuse, "title": f"routing `{routing}` / baseline `{baseline}`"}
