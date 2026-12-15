# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Gemma 4 26B-A4B dense BF16 linear family: DeepGEMM 2.6.1 vs cuBLAS (`torch.nn.functional.linear`).

Family boundary: one bias-free linear `y = x @ W^T`, x `[M, K]` BF16, W `[N, K]` BF16, y `[M, N]` BF16
(every per-call `torch.empty` stays inside the timed body, in both arms). The candidate is
`gemma4_linear.gemma4_26b_a4b_deepgemm_linear_forward` (10 executable `(K, N)` pairs in
`GEMMA4_26B_DEEP_GEMM_LINEAR_SHAPES`); `n128k2816` is the router projection, declared `not_a_candidate_site`
because Gemma 4 runs the FP32-output CuTe split-K kernel in the `moe_route` family. Training modes drive
`transformers/controlled_linear.ControlledLinear`: B is a `reuse` declaration (two identical cuBLAS `torch.mm`),
and F+B measures the forward-kernel delta diluted by that shared backward.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

from ._bases import LinearFamilyBase, Unsupported, bind_controlled_linear, prepare_rotated_host_inputs, randn_bf16

CANDIDATE = "gemma4_linear"
BASELINE = "cublas_linear"
PROVIDERS = (CANDIDATE, CANDIDATE + "_twice", BASELINE)
DECODE_INPUT_COPIES = 16
ROTATION_BYTES = 8 << 30
OUTPUT_CAP_BYTES = 16 << 30
CHUNK_ROWS = 1 << 24

_GL = "src/invariant_kernel/kernels/gemma4/linear.py"
_GT = "src/invariant_kernel/integrations/vllm/gemma4/modeling_text.py"
_GH = "src/invariant_kernel/integrations/transformers/gemma4"

# Instance keys follow `n<out_features>k<in_features>` (weight [N, K], width = K), matching Qwen3.5 `linear.py`.
# Note `kernels/gemma4/linear.py` keys its dicts by `(in_features, out_features) = (K, N)`.
GEMMA4_LINEAR_SHAPES = {
    "n4224k2816": {
        "n": 4224, "k": 2816, "count": 30, "phases": "rollout P D (dense MLP gate_up_proj)",
        "training": False, "candidate_site": True, "role": "dense MLP fused gate_up_proj",
        "training_reason": "HF training calls split gate_proj and up_proj (`n2112k2816`, count=60); fused 4224x2816 is rollout-only",
        "sources": [f"{_GL}:34 ((2816, 4224): dense_gate_up)", f"{_GT}:250-262 (MergedColumnParallelLinear dense gate_up_proj)"],
    },
    "n2816k4096": {
        "n": 2816, "k": 4096, "count": 25, "phases": "rollout P D, HF F/training",
        "training": True, "candidate_site": True, "role": "sliding attention o_proj (16*256 -> 2816)",
        "sources": [f"{_GL}:35 ((4096, 2816): sliding_o)", f"{_GT}:595-600 (o_proj)", f"{_GH}/invariant_linear.py"],
    },
    "n2816k8192": {
        "n": 2816, "k": 8192, "count": 5, "phases": "rollout P D, HF F/training",
        "training": True, "candidate_site": True, "role": "global attention o_proj (16*512 -> 2816)",
        "sources": [f"{_GL}:36 ((8192, 2816): global_o)", f"{_GT}:595-600 (o_proj)", f"{_GH}/invariant_linear.py"],
    },
    "n8192k2816": {
        "n": 8192, "k": 2816, "count": 5, "phases": "rollout P D, HF F/training",
        "training": True, "candidate_site": True, "role": "global attention q_proj (2816 -> 16*512)",
        "sources": [f"{_GL}:44 ((2816, 8192): global_q)", f"{_GT}:558,563 (split q_proj)", f"{_GH}/invariant_linear.py"],
    },
    "n1024k2816": {
        "n": 1024, "k": 2816, "count": 5, "phases": "rollout P D, HF F/training",
        "training": True, "candidate_site": True, "role": "global attention k_proj (2816 -> 2*512; k_eq_v reuses raw K)",
        "sources": [f"{_GL}:45 ((2816, 1024): global_k)", "src/invariant_kernel/models/gemma4_26b_a4b/contract.py:31 (k_eq_v)"],
    },
    "n4096k2816": {
        "n": 4096, "k": 2816, "count": 25, "phases": "rollout P D, HF F/training",
        "training": True, "candidate_site": True, "role": "sliding attention q_proj (2816 -> 16*256)",
        "sources": [f"{_GL}:46 ((2816, 4096): sliding_q)", f"{_GT}:558,562 (split q_proj)", f"{_GH}/invariant_linear.py"],
    },
    "n2048k2816": {
        "n": 2048, "k": 2816, "count": 50, "phases": "rollout P D, HF F/training",
        "training": True, "candidate_site": True, "role": "sliding attention k_proj / v_proj (2816 -> 8*256)",
        "sources": [f"{_GL}:47 ((2816, 2048): sliding_k_or_v)", f"{_GT}:562 (split k_proj/v_proj)"],
    },
    "n262144k2816": {
        "n": 262144, "k": 2816, "count": 1, "phases": "rollout P D (lm_head), HF F/training (chunked scoring)",
        "training": True, "candidate_site": True, "role": "tied lm_head (vocab 262144)",
        "sources": [f"{_GL}:58 ((2816, 262144): tied_lm_head)", f"{_GT}:1810-1818 (lm_head)", f"{_GH}/chunked_output.py"],
    },
    "n2816k2112": {
        "n": 2816, "k": 2112, "count": 30, "phases": "rollout P D, HF F/training",
        "training": True, "candidate_site": True, "role": "dense MLP down_proj (2112 -> 2816)",
        "sources": [f"{_GL}:59 ((2112, 2816): dense_down)", f"{_GT}:263-269"],
    },
    "n2112k2816": {
        "n": 2112, "k": 2816, "count": 60, "phases": "rollout P D (HF path), HF F/training (split gate/up)",
        "training": True, "candidate_site": True, "role": "dense MLP split gate_proj / up_proj",
        "sources": [f"{_GL}:60 ((2816, 2112): dense_gate_or_up)", f"{_GH}/invariant_linear.py"],
    },
    "n128k2816": {
        "n": 128, "k": 2816, "count": 30, "phases": "rollout & HF use FP32 router projection",
        "training": False, "candidate_site": False, "role": "MoE router projection (FP32 output)",
        "reason": ("Gemma 4 router projection runs the FP32-output CuTe split-K kernel "
                   "(kernels/gemma4/moe/router_projection.py:127) rather than BF16 DeepGEMM; "
                   "benchmarked in the `moe_route` (`projection`) family."),
        "training_reason": "router projection runs in `moe_route` (`projection`) and `_ForwardFp32RouterProjection`",
        "sources": [f"{_GT}:391-395 (GateLinear out_dtype=fp32)", "src/invariant_kernel/kernels/gemma4/moe/router_projection.py:127"],
    },
}

REUSE_REASON = (
    "reuse: backward is two cuBLAS torch.mm (dX = dY W, dW = dY^T X) in BOTH arms "
    "(transformers/controlled_linear.py:61-72 ControlledLinear.backward); the programs are identical, "
    "so a ratio would be 1 by construction. Covered by declaration; F+B measures the forward-kernel delta."
)


_BASE = LinearFamilyBase(
    model="gemma4",
    candidate=CANDIDATE,
    shapes=GEMMA4_LINEAR_SHAPES,
    default_instance="n4096k2816",
    reuse_reason=REUSE_REASON,
    baseline=BASELINE,
    output_cap_bytes=OUTPUT_CAP_BYTES,
    output_cap_note="single-call cap (round-0 outputs are saved and cloned); production scores lm_head in chunked blocks",
    decode_input_copies=DECODE_INPUT_COPIES,
    rotation_bytes=ROTATION_BYTES,
    shape_label="GEMMA4_LINEAR_SHAPES",
    use_protocol_min_for_na=True,
)

instance_n_k = _BASE.instance_n_k
output_bytes = _BASE.output_bytes
linear_fidelity = _BASE.fidelity
linear_cell_id = _BASE.cell_id
applicability = _BASE.applicability
gemma4_linear_cells = _BASE.cells
candidate_of = _BASE.candidate_of
validate_case = _BASE.validate_case
resource_parts = _BASE.resource_parts
expected_outputs_linear = _BASE.expected_outputs


_CANDIDATE = "invariant_kernel.kernels.gemma4.linear"
_SM100 = "invariant_kernel.kernels.gemma4.linear_sm100"
_WRAPPER = "invariant_kernel.integrations.transformers.controlled_linear"


def provider_modules(provider, case):
    training = case.get("mode", "F_inference") != "F_inference"
    wrapper = (_WRAPPER,) if training else ()
    if provider.removesuffix("_twice") == BASELINE:
        return ("torch.nn.functional", *wrapper)
    return (_CANDIDATE, _SM100, *wrapper, "deep_gemm")


def _randn_bf16(shape, std, generator):
    return randn_bf16(shape, std, generator, chunk_rows=CHUNK_ROWS)


def make_linear_inputs(case, seed):
    import torch
    n, k = instance_n_k(case["instance"])
    m, mode = case["length"] * case["concurrency"], case["mode"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = _randn_bf16((m, k), 1.0, g)
    weight = _randn_bf16((n, k), k ** -0.5, g)
    inputs = {"x": x, "weight": weight.float() if mode != "F_inference" else weight}
    if mode == "F+B":
        inputs["dy"] = _randn_bf16((m, n), 1.0, g)
    return inputs


def bind_linear(provider, case, modules, inputs, route):
    import torch
    mode, x, weight, dy = case["mode"], inputs["x"], inputs["weight"], inputs.get("dy")
    if mode == "B":
        raise Unsupported("B is a reuse declaration (identical cuBLAS backward in both arms); no adapter exists")
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
    if provider == BASELINE:
        forward_kernel, call = torch.nn.functional.linear, "torch.nn.functional.linear (cuBLAS)"
    else:
        forward_kernel, call = named["linear"].gemma4_26b_a4b_deepgemm_linear_forward, "gemma4_26b_a4b_deepgemm_linear_forward"
        if getattr(named.get("deep_gemm"), "__version__", None) is not None:
            route["deep_gemm_version"] = named["deep_gemm"].__version__
    n, k = instance_n_k(case["instance"])
    route.update(
        call=call, workspace_bytes=None,
        configuration={
            "n": n, "k": k, "m": x.shape[0], "x_dtype": str(x.dtype), "output_dtype": "torch.bfloat16",
            "kernel": ("DeepGEMM bf16_gemm_nt via gemma4_26b_a4b_deepgemm_linear_forward"
                       if provider != BASELINE else "cuBLAS (torch.nn.functional.linear)"),
            "master_weight": "FP32 (BF16-representable)" if mode != "F_inference" else None,
            "wire_cast": "inside the timed body (ControlledLinear.forward weight.to(bf16))" if mode != "F_inference" else None,
        },
    )
    return bind_controlled_linear(
        mode, named, x, weight, dy, forward_kernel, route,
        backward_desc="ControlledLinear.backward: torch.mm(dY, W), torch.mm(dY^T, X).to(FP32) (cuBLAS, both arms)",
    )


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    base = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=make_linear_inputs,
        bind_fn=lambda _idx, d, route: bind_linear(base, c, modules, d, route), tag="gemma4_linear",
    )


LINEAR_CONTROLS = tuple(
    {"tag": tag, "control": control, "mode": mode, "instance": instance, "n": n, "phase": phase}
    for tag, control, mode, instance, n, phase in (
        ("aa", "aa", "F_inference", "n4096k2816", 16384, "prefill"),
        ("aa", "aa", "F+B", "n4096k2816", 16384, "prefill"),
        ("2x", "known_2x", "F_inference", "n4096k2816", 16384, "prefill"),
        ("2x", "known_2x", "F+B", "n4096k2816", 16384, "prefill"),
        ("aa", "aa", "F_inference", "n4096k2816", 1, "decode"),
        ("2x", "known_2x", "F_inference", "n4096k2816", 1, "decode"),
    )
)

template = _BASE.template
measurement = _BASE.measurement
manifest_fidelity = _BASE.manifest_fidelity
report_describe = _BASE.report_describe


def report_info(*, fam, instance, mode, phase, baseline="", version="", extra="", **_):
    del phase, baseline
    describe = report_describe(instance)
    blurb = (
        f"Baseline: {fam['baseline_name']} (`{fam['baseline']}`, `torch.nn.functional.linear`) "
        f"torch {version}" + (f"; {extra}" if extra else "") + "."
    )
    reuse = None
    if mode == "F+B":
        reuse = (
            "F+B: both arms run `ControlledLinear` (DeepGEMM/cuBLAS forward, then shared `torch.mm` "
            "backward), so the ratio isolates forward arithmetic diluted by shared backward; B is declared reuse."
        )
    return {"describe": describe, "blurb": blurb, "reuse": reuse}
