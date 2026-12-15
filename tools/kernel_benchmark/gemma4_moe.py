# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Gemma 4 26B-A4B routed-MoE family: invariant native-schedule + gather backward vs SonicMoE GEGLU.

Family boundary: FIXED expert ids [T, 8] int32 + post-softmax/renorm weights [T, 8] float32 (identical bytes in
both arms) -> routed output [T, 2816] BF16. Included: route metadata/assignment, W13 (128x1408x2816) + GEGLU,
W2 (128x2816x704), route weighting, combine. Excluded: router projection/top-k (measured in `moe_route`) and the
dense MLP branch. Per-call allocations stay inside the timed body.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

from ._bases import (
    MoeFamilyBase,
    Unsupported,
    bind_flashinfer_cutlass_moe,
    bind_sonic_moe,
    make_moe_routing,
    moe_routing_stats,
    patch_quack_sm100 as _patch_quack_sm100,
)
from .contract import (
    MOE_BASELINES,
    MOE_CALL_CAP,
    MOE_DECODE_INPUT_COPIES,
    MOE_NOT_APPLICABLE_REASON,
    MOE_ROTATION_BYTES,
    MOE_ZIPF_EXPONENT,
    TRAINING_MODES,
    case_rows,
)

CANDIDATE = "gemma4_moe"
FLASHINFER_MOE_BASELINE = "flashinfer_cutlass_moe"
TRAIN_BASELINES = MOE_BASELINES
INFER_BASELINES = (*MOE_BASELINES, FLASHINFER_MOE_BASELINE)
ALL_BASELINES = INFER_BASELINES
H, E, K, I = 2816, 128, 8, 704
ROUTING_CHUNK = 8192
TOKEN_CHUNK = 16384
NATIVE_SCHEDULE_MIN_TOKENS = 2048

GEMMA4_MOE_SHAPES = {
    "routed": {
        "hidden": H,
        "width": H,
        "experts": E,
        "top_k": K,
        "intermediate": I,
        "w13": (E, 2 * I, H),
        "w2": (E, H, I),
        "count": 30,
        "sources": [
            "src/invariant_kernel/kernels/gemma4/moe/moe.py:27-35",
            "src/invariant_kernel/kernels/gemma4/moe/backward_gather.py:19-50",
            "src/invariant_kernel/integrations/vllm/gemma4/modeling_text.py:445-448",
            "src/invariant_kernel/integrations/transformers/gemma4/native_schedule_moe.py:25-60",
        ],
    }
}

_CANDIDATE_INF = (
    "invariant_kernel.kernels.gemma4.moe.moe",
    "invariant_kernel.kernels.gemma4.moe.triton",
    "invariant_kernel.kernels.common.moe.triton_sort",
)
_CANDIDATE_F_TRAIN = (
    *_CANDIDATE_INF,
    "invariant_kernel.integrations.transformers.gemma4.native_schedule_moe",
    "quack.gemm_interface",
)
_CANDIDATE_BWD = (
    *_CANDIDATE_F_TRAIN,
    "invariant_kernel.kernels.gemma4.moe.backward_gather",
    "invariant_kernel.kernels.gemma4.moe.backward",
    "invariant_kernel.kernels.common.moe.backward_weight",
    "invariant_kernel.kernels.common.moe.gather_combine",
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
    model="gemma4",
    candidate=CANDIDATE,
    hidden=H,
    experts=E,
    top_k=K,
    intermediate=I,
    call_cap=MOE_CALL_CAP,
    na_reason=MOE_NOT_APPLICABLE_REASON,
    rotation_bytes=MOE_ROTATION_BYTES,
    pad_align=128,
    shape_label="gemma4_moe.GEMMA4_MOE_SHAPES",
    na_kind=None,
    flashinfer_baseline=FLASHINFER_MOE_BASELINE,
    train_baselines=TRAIN_BASELINES,
    infer_baselines=INFER_BASELINES,
    mae_y=2e-3,
)

# --------------------------------------------------------------------------- matrix & contract
moe_cell_id = _BASE.cell_id
gemma4_moe_cells = _BASE.cells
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
        "gate_up_or_h": r * 2 * I * 2,
        "routed_or_y": r * H * 2,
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
            dw_acc=0,
            droute=t * K * 4,
        )
    return parts


moe_fidelity = _BASE.fidelity


# --------------------------------------------------------------------------- deterministic inputs
def make_routing(kind, tokens, seed, *, zipf=MOE_ZIPF_EXPONENT, chunk=ROUTING_CHUNK):
    return make_moe_routing(kind, tokens, seed, experts=E, top_k=K, zipf=zipf, chunk=chunk)


def routing_stats(ids):
    return moe_routing_stats(ids, experts=E, pad_align=128)


def make_moe_inputs(case, seed):
    import torch
    tokens, mode = case_rows(case), case["mode"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    randn = lambda shape, std: (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)
    x = randn((tokens, H), 1.0)
    w13 = torch.empty((E, 2 * I, H), dtype=torch.bfloat16)
    w2 = torch.empty((E, H, I), dtype=torch.bfloat16)
    for e in range(E):
        w13[e] = randn((2 * I, H), H ** -0.5)
        w2[e] = randn((H, I), I ** -0.5)
    ids, weights = make_routing(case["routing"], tokens, seed + 1)
    inputs = {"x": x, "w13": w13, "w2": w2, "ids": ids, "weights": weights}
    if mode in TRAINING_MODES:
        inputs["w13"], inputs["w2"] = w13.float(), w2.float()
    if mode in ("B", "F+B"):
        inputs["dy"] = randn((tokens, H), 1.0)
    return inputs


extra_copy_bytes = _BASE.extra_copy_bytes


# --------------------------------------------------------------------------- providers & bindings
def provider_modules(provider, case):
    base = provider.removesuffix("_twice")
    if base == CANDIDATE:
        mode = case.get("mode", "F_inference")
        if mode == "F_inference":
            return _CANDIDATE_INF
        if mode == "F_training":
            return _CANDIDATE_F_TRAIN
        return _CANDIDATE_BWD
    if base == FLASHINFER_MOE_BASELINE:
        return _FLASHINFER_MOE
    return _SONIC


def bind_candidate(mode, modules, inputs, route):
    import torch
    base_moe = modules["moe"]
    bwd_mod = modules.get("backward_gather")
    x, w13, w2, weights, ids, dy = (
        inputs["x"], inputs["w13"], inputs["w2"], inputs["weights"], inputs["ids"], inputs.get("dy")
    )

    def wire():
        return base_moe.gemma4_cast_expert_weights_bf16(w13, w2)

    def forward_train():
        w13_b, w2_b = wire()
        out, _state = base_moe.gemma4_moe_forward_with_state(x, w13_b, w2_b, weights, ids)
        return out

    if mode == "F_inference":
        run = lambda: (base_moe.gemma4_moe_native_schedule_forward(x, w13, w2, weights, ids),)
    elif mode == "F_training":
        run = lambda: (forward_train(),)
    elif mode == "B":
        w13_b0, w2_b0 = wire()
        _out0, state0 = base_moe.gemma4_moe_forward_with_state(x, w13_b0, w2_b0, weights, ids)
        del _out0
        run = lambda: bwd_mod.gemma4_moe_gather_backward_from_state(
            state0, dy, dw_dtype=torch.bfloat16
        )
        run._saved_state = (w13_b0, w2_b0, state0)
    else:
        def fwd_bwd():
            w13_b, w2_b = wire()
            out, state = base_moe.gemma4_moe_forward_with_state(x, w13_b, w2_b, weights, ids)
            dx, dw13, dw2, droute = bwd_mod.gemma4_moe_gather_backward_from_state(
                state, dy, dw_dtype=torch.bfloat16
            )
            return (out, dx, dw13, dw2, droute)
        run = fwd_bwd

    if mode == "F_inference":
        call = "gemma4_moe_native_schedule_forward"
    elif mode == "F_training":
        call = "gemma4_cast_expert_weights_bf16/gemma4_moe_forward_with_state"
    elif mode == "B":
        call = "gemma4_moe_gather_backward_from_state"
    else:
        call = "gemma4_cast_expert_weights_bf16/gemma4_moe_forward_with_state/gemma4_moe_gather_backward_from_state"

    route.update(
        call=call,
        workspace_bytes=None,
        configuration={
            "top_k": K, "experts": E, "hidden": H, "intermediate": I, "activation": "geglu",
            "token_chunk": None,
            "native_schedule_min_tokens": NATIVE_SCHEDULE_MIN_TOKENS,
            "master_weight": "FP32" if mode != "F_inference" else None,
            "backward_path": "unchunked saved-state gather dX (BF16 dW)" if mode in ("B", "F+B") else None,
            "dw_dtype": "torch.bfloat16" if mode in ("B", "F+B") else None,
            "droute": "FP32 [T, 8]" if mode in ("B", "F+B") else None,
            "quack_tuned": False if mode in ("F_training", "B", "F+B") else None,
        },
    )
    return run


def bind_sonic(mode, public, modules, inputs, route):
    import torch
    w13_m, w2_m = inputs["w13"], inputs["w2"]
    if mode == "F_inference":
        wire = lambda: (w13_m, w2_m)
    elif mode == "B":
        wired = (w13_m.to(torch.bfloat16), w2_m.to(torch.bfloat16))
        wire = lambda: wired
    else:
        wire = lambda: (w13_m.to(torch.bfloat16), w2_m.to(torch.bfloat16))
    return bind_sonic_moe(
        mode, public, modules, inputs, route, wire,
        experts=E, top_k=K, hidden=H, intermediate=I,
        activation_attr="GEGLU", activation_name="geglu",
        extra_config={"sm100_quack_filter": "dropped tile_m==128 and cluster_m==2"},
    )


def bind_flashinfer_moe(mode, modules, inputs, route):
    return bind_flashinfer_cutlass_moe(
        mode, modules, inputs, route,
        experts=E, top_k=K, hidden=H, intermediate=I,
        activation_attr="GegluTanh",
        extra_config={"quant_scales": "[] (BF16)", "output_buffer": "preallocated per copy"},
    )


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    return _BASE.prepare(
        manifest, arm, provider=provider, repeat=repeat, modules=modules, source=source,
        copies=copies, rotation_bytes=rotation_bytes, Prepared=Prepared,
        make_inputs_fn=make_moe_inputs, bind_candidate_fn=bind_candidate,
        bind_flashinfer_fn=bind_flashinfer_moe, bind_sonic_fn=bind_sonic,
        pre_hook=lambda base: _patch_quack_sm100() if base in MOE_BASELINES else None,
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
    shape = GEMMA4_MOE_SHAPES[instance]
    return f"{shape['hidden']} hidden, {shape['experts']} experts, top-{shape['top_k']}, intermediate {shape['intermediate']}, GEGLU"


def report_info(*, fam, instance, mode, phase, routing="", baseline="", version="", extra="", **_):
    describe = report_describe(instance)
    if baseline == FLASHINFER_MOE_BASELINE:
        blurb = (
            f"Baseline: {fam['baseline_name']} {version} (`flashinfer.fused_moe.cutlass_fused_moe`, "
            "`ActivationType.GegluTanh`, weights swizzled `[up, gate]` outside timed body)."
        )
        reuse = None
    else:
        variant = ("fixed-K composition (TC_topk_router_metadata_triton + _UpProjection + _DownProjection)"
                   if baseline == "sonic_moe"
                   else "public moe_general_routing_inputs (flat COO routing, varlen-K reduction path)")
        blurb = f"Baseline: {fam['baseline_name']} {version}, {variant} (ActivationType.GEGLU; SM100 tile_m==128/cluster_m==2 pruned)."
        reuse = None
        if mode in ("B", "F+B"):
            reuse = (
                "`reuse`: in B and F+B both arms call QuACK grouped GEMMs (`tuned=False` in candidate unchunked saved-state gather backward, "
                "bucketed autotune in SonicMoE) with different data movement/epilogues (`gemma4_moe_gather_backward_from_state` "
                "BF16 dW and zero W13 recompute vs SonicMoE BF16 dW)."
            )
    return {"describe": describe, "blurb": blurb, "reuse": reuse, "title": f"routing `{routing}` / baseline `{baseline}`"}
