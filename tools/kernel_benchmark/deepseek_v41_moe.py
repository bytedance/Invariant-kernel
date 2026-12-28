# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1-Flash Pure-FP8 routed SwiGLU MoE family (E_local=48, K=6, H=5120, I=2304, swiglu_limit=10.0).

Benchmarks the EP=8 local routed experts (``E_local=48`` of ``E=384``, ``top_k=6``, ``H=5120``,
``I=2304``, ``ep_tree_leaves=8``, UE8M0 ``1x128/128x128`` Pure-FP8 W8A8):
* Candidate (``dsv41_fp8_moe``): ``sm100_fp8_swiglu_moe_forward`` / ``sm100_fp8_swiglu_moe_autograd``
  with ``swiglu_limit=10.0, ep_tree_leaves=8`` (fused forward gate/up clamping + exact backward clamp
  masking in both SM100 CuTe small-M and DeepGEMM grouped-GEMM paths).
* Baseline (``dsv41_fp8_moe_unclamped``): identical Pure-FP8 SM100 kernel with ``swiglu_limit=0.0``
  (measures the exact incremental cost of DeepSeek-V4.1 ``swiglu_limit=10.0`` clamping across both
  uniform and Zipf-skewed routing distributions).

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

import math

from . import contract
from ._bases import (
    make_moe_routing,
    moe_routing_stats,
    prepare_rotated_host_inputs,
    randn_bf16,
)
from ._input_cache import load_or_build_cached_dict
from .contract import (
    CONCURRENCIES,
    MODES,
    MOE_DECODE_INPUT_COPIES,
    MOE_NOT_APPLICABLE_LENGTHS,
    MOE_OUTPUT_NAMES,
    MOE_PREFILL_LENGTHS,
    MOE_ROTATION_BYTES,
    MOE_ZIPF_EXPONENT,
    ROUTINGS,
    TRAINING_MODES,
    _MODE_SLUG,
    case_rows,
    no_training_decode,
    positive,
    resource_estimate,
    rounds_for,
)

CANDIDATE = "dsv41_fp8_moe"
BASELINE = "dsv41_fp8_moe_unclamped"
ALL_BASELINES = (BASELINE,)

E_LOCAL = 48
K = 6
H = 5120
I = 2304
SWIGLU_LIMIT = 10.0
EP_TREE_LEAVES = 8
CALL_CAP = 65536
ROTATION_BYTES = MOE_ROTATION_BYTES
PAD_ALIGN = 128

_NA_REASON = (
    f"DeepSeek-V4.1 FP8 MoE single-call cap {CALL_CAP} tokens "
    f"(T * {K} * {H} = {CALL_CAP * K * H} < 2**31 and fits single-GPU F+B memory)"
)

DSV41_MOE_SHAPES = {
    "routed_ep8": {
        "width": H,
        "hidden": H,
        "experts": E_LOCAL,
        "top_k": K,
        "intermediate": I,
        "swiglu_limit": SWIGLU_LIMIT,
        "ep_tree_leaves": EP_TREE_LEAVES,
        "count": 40,
        "w13": [E_LOCAL, 2 * I, H],
        "w2": [E_LOCAL, H, I],
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/spec.py (E=384, EP=8 -> E_local=48, K=6, H=5120, I=2304, swiglu_limit=10.0)",
            "src/invariant_kernel/kernels/common/fp8/moe.py (sm100_fp8_swiglu_moe_forward, sm100_fp8_swiglu_moe_autograd)",
            "src/invariant_kernel/kernels/common/fp8/small_m_cute.py (swiglu_limit=10.0 fused CuTe small-M)",
            "src/invariant_kernel/kernels/common/fp8/moe_backward.py (swiglu_limit=10.0 exact backward mask)",
        ],
    }
}

MOE_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 4096, "phase": "prefill", "instance": "routed_ep8", "cell": {"routing": "uniform"}},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 4096, "phase": "prefill", "instance": "routed_ep8", "cell": {"routing": "uniform"}},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 4096, "phase": "prefill", "instance": "routed_ep8", "cell": {"routing": "uniform"}},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 4096, "phase": "prefill", "instance": "routed_ep8", "cell": {"routing": "uniform"}},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode", "instance": "routed_ep8", "cell": {"routing": "uniform"}},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 1, "phase": "decode", "instance": "routed_ep8", "cell": {"routing": "uniform"}},
)

_CAND_FWD_MODS = (
    "invariant_kernel.kernels.common.fp8.moe",
    "invariant_kernel.kernels.common.fp8.small_m_cute",
    "invariant_kernel.kernels.common.fp8.quant",
    "deep_gemm",
)
_CAND_BWD_MODS = (
    *_CAND_FWD_MODS,
    "invariant_kernel.kernels.common.fp8.moe_backward",
)


def moe_cell_id(cell):
    axis = cell["length"] if cell["phase"] == "prefill" else cell["concurrency"]
    head = f"deepseek_v41-moe-routed_ep8-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
    if cell.get("support") == "not_applicable":
        return f"{head}-na"
    bl = cell.get("baseline", BASELINE)
    slug = "self" if bl == CANDIDATE else "unclamped"
    return f"{head}-{cell['routing']}-{slug}"


def moe_cells(*, phase, mode=None, lengths=None, concurrencies=CONCURRENCIES, routings=ROUTINGS, baselines=None):
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    if set(routings) - set(ROUTINGS):
        raise ValueError("unknown routing")
    active_baselines = ALL_BASELINES if baselines is None else tuple(baselines)
    if set(active_baselines) - set(ALL_BASELINES):
        raise ValueError(f"unknown deepseek_v41 moe baseline {active_baselines!r}")
    if lengths is None:
        lengths = (*MOE_PREFILL_LENGTHS[:-1], MOE_PREFILL_LENGTHS[-1], *MOE_NOT_APPLICABLE_LENGTHS)
    modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
    points = [(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]
    for md in modes:
        for n, b in points:
            positive(n, "length")
            positive(b, "concurrency")
            rows = n * b
            base = {
                "family": "moe", "model": "deepseek_v41", "phase": phase, "mode": md, "instance": "routed_ep8",
                "width": H, "length": n, "concurrency": b, "kv_length": None, "window": None,
                "priority": "P0", "candidate": CANDIDATE, "rows": rows, "rounds": rounds_for(rows),
            }
            if rows > CALL_CAP:
                cell = {
                    **base, "routing": None, "baseline": None, "support": "not_applicable",
                    "na_kind": "call_cap", "reason": _NA_REASON, "resource_review": False,
                }
                cell["cell_id"] = moe_cell_id(cell)
                yield cell
                continue
            for routing in routings:
                for bl in active_baselines:
                    cell = {**base, "routing": routing, "baseline": bl, "support": "runtime_probe_required"}
                    cell["cell_id"] = moe_cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > contract.RESOURCE_REVIEW_BYTES
                    yield cell


def validate_case(c, m=None):
    del m
    if c.get("instance") != "routed_ep8" or c["width"] != H or "rows_per_token" in c:
        raise ValueError("deepseek_v41 moe instance/width must match DSV41_MOE_SHAPES")
    if c.get("routing") not in ROUTINGS:
        raise ValueError(f"routing must be one of {ROUTINGS}")
    if c["length"] * c["concurrency"] > CALL_CAP:
        raise ValueError(f"deepseek_v41 moe exceeds single-call cap {CALL_CAP}")
    no_training_decode(c)


def candidate_of(c, m):
    del c
    cand = m["arms"]["candidate"]["provider"]
    if cand != CANDIDATE:
        raise ValueError(f"candidate provider {cand!r} is not valid for deepseek_v41 moe")
    return cand


def baseline_of(c, m):
    del c
    prov = m["arms"]["baseline"]["provider"]
    return prov if prov in ALL_BASELINES else None


def output_names(case):
    return MOE_OUTPUT_NAMES[case.get("mode", "F_inference")]


def expected_outputs(case, provider=None):
    del provider
    rows = case_rows(case)
    specs = {
        "y": ([rows, H], "torch.bfloat16"),
        "dx": ([rows, H], "torch.bfloat16"),
        "dw13": ([E_LOCAL, 2 * I, H], "torch.float32"),
        "dw2": ([E_LOCAL, H, I], "torch.float32"),
        "droute": ([rows, K], "torch.float32"),
    }
    return [{"shape": specs[n][0], "dtype": specs[n][1]} for n in output_names(case)]


def resource_parts(cell, dims=None):
    del dims
    t = case_rows(cell)
    mode = cell.get("mode", "F_inference")
    r = t * K
    w_bf16 = (E_LOCAL * 2 * I * H + E_LOCAL * H * I) * 2
    parts = {
        "x_out_ids_weights": 2 * t * H * 2 + t * K * 8,
        "weights_bf16": w_bf16,
        "routed_tokens": r * H * 2,
        "activation": r * I * 2,
    }
    if mode != "F_inference":
        parts["fp32_masters"] = 2 * w_bf16
    if mode in ("B", "F+B"):
        parts.update(dy=t * H * 2, dw_fp32=2 * w_bf16, fc1_dfc1=2 * r * 2 * I * 2, dx_sorted=r * H * 2)
    return parts


def moe_fidelity(tokens, mode):
    fid = {"mae": 1e-3, "cosine": 0.9999}
    if mode in ("B", "F+B"):
        scale = math.sqrt(max(1.0, tokens * K / E_LOCAL))
        names = output_names({"mode": mode})
        out_mae = {"y": 1e-3, "dx": 1e-3, "dw13": 5e-3 * scale, "dw2": 2e-3 * scale, "droute": 5e-2}
        out_cos = {"y": 0.9999, "dx": 0.9999, "dw13": 0.999, "dw2": 0.999, "droute": 0.999}
        fid["output_mae"] = {k: v for k, v in out_mae.items() if k in names}
        fid["output_cosine"] = {k: v for k, v in out_cos.items() if k in names}
    return fid


def manifest_fidelity(cell, m):
    m["fidelity"] = moe_fidelity(cell["rows"], cell["mode"])


def graph_exact_required(case):
    # Pure-FP8 MoE backward accumulates dw13/dw2 via DeepGEMM k_grouped FP32 TMA reduce-add
    # (1-ULP reduction-order variance even Eager-vs-Eager, while y/dx/droute are 0-ULP exact).
    # Forward output 0 (y) in F+B remains strictly enforced as Graph/eager byte-exact by campaign/runner.
    return case.get("mode") not in ("B", "F+B")


def measurement(cell, meas):
    meas["rotation_bytes"] = ROTATION_BYTES
    if cell["phase"] == "decode":
        meas["input_copies"] = min(4, MOE_DECODE_INPUT_COPIES)


def template(*, model="deepseek_v41", mode="F_inference", instance=None):
    del instance
    from .__main__ import skeleton

    m = skeleton(
        {
            "model": model, "family": "moe", "phase": "prefill", "mode": mode, "length": 1024,
            "concurrency": 1, "width": H, "instance": "routed_ep8", "routing": "uniform", "priority": "P0",
        },
        (CANDIDATE, BASELINE),
    )
    m["measurement"]["rotation_bytes"] = ROTATION_BYTES
    m["fidelity"] = moe_fidelity(1024, mode)
    return m


def provider_modules(provider, case):
    prov = provider.removesuffix("_twice")
    if prov not in (CANDIDATE, BASELINE):
        raise ValueError(f"unknown deepseek_v41 moe provider {provider!r}")
    return _CAND_BWD_MODS if case.get("mode") in ("B", "F+B") else _CAND_FWD_MODS


def _generate_base_tensors(torch, tokens, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    # Keep activations realistic (std=0.5, w13 ~ N(0, H^-0.5)) so pre-clamp std ~ 0.5 << 10.0:
    # both swiglu_limit=10.0 and 0.0 execute their distinct compiled kernels with matched outputs.
    x = randn_bf16((tokens, H), 0.5, g)
    w13 = torch.empty((E_LOCAL, 2 * I, H), dtype=torch.bfloat16)
    w2 = torch.empty((E_LOCAL, H, I), dtype=torch.bfloat16)
    for e_idx in range(E_LOCAL):
        w13[e_idx] = randn_bf16((2 * I, H), H ** -0.5, g)
        w2[e_idx] = randn_bf16((H, I), I ** -0.5, g)
    dy = randn_bf16((tokens, H), 0.5, g)
    return {"x": x, "w13": w13, "w2": w2, "dy": dy}


def make_inputs(case, seed):
    import torch

    tokens = case_rows(case)
    mode = case["mode"]
    stem = f"dsv41_fp8_moe_v1_T{tokens}_s{seed}_E{E_LOCAL}_I{I}_H{H}"
    base = load_or_build_cached_dict(
        torch,
        stem,
        lambda: _generate_base_tensors(torch, tokens, seed),
        required_keys=("x", "w13", "w2", "dy"),
        mmap=True,
    )
    ids, weights = make_moe_routing(
        case["routing"], tokens, seed + 1, experts=E_LOCAL, top_k=K, zipf=MOE_ZIPF_EXPONENT,
    )
    inputs = {
        "x": base["x"],
        "w13": base["w13"].float() if mode != "F_inference" else base["w13"],
        "w2": base["w2"].float() if mode != "F_inference" else base["w2"],
        "ids": ids,
        "weights": weights,
    }
    if mode in ("B", "F+B"):
        inputs["dy"] = base["dy"]
    return inputs


def bind_moe(provider, case, modules, inputs, route):
    import torch

    mode = case["mode"]
    prov = provider.removesuffix("_twice")
    limit = SWIGLU_LIMIT if prov == CANDIDATE else 0.0
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
    moe_mod = named["moe"]
    x, w13, w2, ids, weights = inputs["x"], inputs["w13"], inputs["w2"], inputs["ids"], inputs["weights"]
    dy = inputs.get("dy")

    if mode == "F_inference":
        (w13_q, w13_s), (w2_q, w2_s) = moe_mod.fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)
        run = lambda: (
            moe_mod.sm100_fp8_swiglu_moe_forward(
                x, w13_q, w13_s, w2_q, w2_s, weights, ids,
                use_ue8m0=True, ep_tree_leaves=EP_TREE_LEAVES, swiglu_limit=limit,
            ),
        )
        run._prepared_buffers = (w13_q, w13_s, w2_q, w2_s)
        call = f"sm100_fp8_swiglu_moe_forward(swiglu_limit={limit})"
    elif mode == "F_training":
        run = lambda: (
            moe_mod.sm100_fp8_swiglu_moe_autograd(
                x, w13, w2, weights, ids,
                use_ue8m0=True, ep_tree_leaves=EP_TREE_LEAVES,
                fp8_backward=True, swiglu_limit=limit,
            ),
        )
        call = f"sm100_fp8_swiglu_moe_autograd(F_training, fp8_bwd=True, swiglu_limit={limit})"
    elif mode == "B":
        with torch.inference_mode(False):
            x_r = x.detach().requires_grad_(True)
            w13_r = w13.detach().requires_grad_(True)
            w2_r = w2.detach().requires_grad_(True)
            wt_r = weights.detach().requires_grad_(True)
            with torch.enable_grad():
                y0 = moe_mod.sm100_fp8_swiglu_moe_autograd(
                    x_r, w13_r, w2_r, wt_r, ids,
                    use_ue8m0=True, ep_tree_leaves=EP_TREE_LEAVES,
                    fp8_backward=True, swiglu_limit=limit,
                )
        torch.autograd.graph.set_override_stale_capture_stream(True)

        def run():
            with torch.inference_mode(False), torch.enable_grad():
                return torch.autograd.grad(y0, (x_r, w13_r, w2_r, wt_r), dy, retain_graph=True)

        run._saved_state = y0
        call = f"sm100_fp8_swiglu_moe_autograd.backward(fp8_bwd=True, swiglu_limit={limit})"
    else:
        def run():
            with torch.inference_mode(False), torch.enable_grad():
                x_r = x.detach().requires_grad_(True)
                w13_r = w13.detach().requires_grad_(True)
                w2_r = w2.detach().requires_grad_(True)
                wt_r = weights.detach().requires_grad_(True)
                y = moe_mod.sm100_fp8_swiglu_moe_autograd(
                    x_r, w13_r, w2_r, wt_r, ids,
                    use_ue8m0=True, ep_tree_leaves=EP_TREE_LEAVES,
                    fp8_backward=True, swiglu_limit=limit,
                )
                dx, dw13, dw2, droute = torch.autograd.grad(y, (x_r, w13_r, w2_r, wt_r), dy)
            return y.detach(), dx.detach(), dw13.detach(), dw2.detach(), droute.detach()

        call = f"sm100_fp8_swiglu_moe_autograd(F+B, fp8_bwd=True, swiglu_limit={limit})"

    route.update(
        call=call,
        workspace_bytes=None,
        configuration={
            "experts": E_LOCAL, "top_k": K, "hidden": H, "intermediate": I,
            "swiglu_limit": limit, "ep_tree_leaves": EP_TREE_LEAVES, "use_ue8m0": True,
        },
    )
    return run


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    base = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=make_inputs,
        bind_fn=lambda _idx, d, route: bind_moe(base, c, modules, d, route),
        mut_key_fn=lambda case, d: d["dy"] if case["mode"] == "B" else d["x"],
        tag="dsv41_fp8_moe",
        warmup_inference_mode=(c["mode"] == "F_inference"),
        route_init=lambda route, host: route.__setitem__(
            "routing",
            {"kind": c["routing"], "seed": manifest["seed"] + 1,
             **moe_routing_stats(host["ids"], experts=E_LOCAL, pad_align=PAD_ALIGN)},
        ),
    )


def report_describe(instance=None):
    del instance
    return f"EP=8 local E={E_LOCAL}/384, K={K}, H={H}, I={I}, Pure-FP8 UE8M0, swiglu_limit={SWIGLU_LIMIT}"


def report_info(*, fam, instance, mode, phase, baseline="", version="", **_):
    del fam, mode, phase, baseline, version
    return {
        "describe": report_describe(instance),
        "blurb": (
            "Baseline: `dsv41_fp8_moe_unclamped` (same SM100 Pure-FP8 UE8M0 MoE with `swiglu_limit=0.0`, "
            "isolating the exact incremental cost of DeepSeek-V4.1 `swiglu_limit=10.0` forward clamp + backward mask)."
        ),
        "reuse": None,
    }
