# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.5 routed-MoE family: deterministic inputs/routing and the three arm adapters.

Family boundary (contract draft, docs/implementation/moe.md section 1a): FIXED expert ids + route weights
(identical bytes in both arms) -> routed output. Included: assignment/permute metadata, W13 + SwiGLU, W2, route
weighting, combine. Excluded: the router and the shared expert. Every `torch.empty` an arm performs per call stays
inside the timed body (contract O3).

Importing this module is CPU-only and imports no torch; torch is imported inside functions.
"""
from __future__ import annotations

import sys

from ._bases import (
    Unsupported,
    bind_sonic_moe,
    bind_trtllm_bf16_moe,
    make_moe_routing,
    moe_routing_stats,
    patch_quack_sm100 as _patch_quack_sm100,
    prepare_rotated_host_inputs,
    prepare_trtllm_bf16_weights as _prepare_trtllm_bf16_weights,
    quack_autotune_record,
)
from ._input_cache import _load_verified_dict_entry, load_or_build_cached_dict
from .contract import MOE_ZIPF_EXPONENT, QWEN35_MOE_SHAPES, TRAINING_MODES, case_rows

H, E, K, I = (QWEN35_MOE_SHAPES["routed"][k] for k in ("hidden", "experts", "top_k", "intermediate"))
ROUTING_CHUNK = 8192        # fixed: part of the definition of the byte stream

_K = "invariant_kernel.kernels"
_MOE_CANDIDATE = (f"{_K}.qwen35.moe_cute", f"{_K}.common.moe.sm100_swiglu", f"{_K}.common.moe.sm100_cute_small_m", f"{_K}.common.moe.triton_sort", f"{_K}.qwen35.moe")
_MOE_CANDIDATE_BACKWARD = ("invariant_kernel.integrations.transformers.moe_native_backward", f"{_K}.common.moe.sm100_swiglu_backward",
                           "quack.gemm_interface")
_SONIC = ("sonicmoe.functional", "sonicmoe.functional.triton_kernels", "sonicmoe.functional.forward",
          "sonicmoe.functional.backward", "sonicmoe.functional.reduction_over_k_gather", "sonicmoe.enums",
          "quack.gemm_interface", "quack.autotuner")
_TRTLLM_MOE = ("flashinfer.fused_moe",)


def provider_modules(provider, case):
    if provider.removesuffix("_twice") == "qwen35_moe":
        return _MOE_CANDIDATE + (_MOE_CANDIDATE_BACKWARD if case.get("mode") in ("B", "F+B") else ())
    if provider == "trtllm_moe":
        return _TRTLLM_MOE
    return _SONIC


def _named_modules(modules):
    if isinstance(modules, dict):
        return modules
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
    named.setdefault("functional", sys.modules.get("sonicmoe.functional"))
    named.setdefault("enums", sys.modules.get("sonicmoe.enums"))
    return named


# --------------------------------------------------------------------------- deterministic CPU inputs
def make_routing(kind, tokens, seed, *, zipf=MOE_ZIPF_EXPONENT, chunk=ROUTING_CHUNK):
    """ids[T, 8] int32 (distinct per token), weights[T, 8] float32 (descending, rows sum to 1)."""
    return make_moe_routing(kind, tokens, seed, experts=E, top_k=K, zipf=zipf, chunk=chunk)


def routing_stats(ids):
    """Load statistics and the candidate's 64-row padding overhead (recorded in the route, not a result)."""
    return moe_routing_stats(ids, experts=E, pad_align=64)


def _generate_moe_base_tensors(torch, tokens, seed):
    g = torch.Generator(device="cpu").manual_seed(seed)
    randn = lambda shape, std: (torch.randn(shape, generator=g, dtype=torch.float32) * std).to(torch.bfloat16)
    x = randn((tokens, H), 1.0)
    w13 = torch.empty((E, 2 * I, H), dtype=torch.bfloat16)      # canonical [E, 2I, H]: gate rows 0..I-1, up rows I..2I-1
    w2 = torch.empty((E, H, I), dtype=torch.bfloat16)           # canonical [E, H, I]
    for e in range(E):                                          # per-expert fill bounds the FP32 temporary
        w13[e] = randn((2 * I, H), H ** -0.5)
        w2[e] = randn((H, I), I ** -0.5)
    dy = randn((tokens, H), 1.0)
    return x, w13, w2, dy


def _load_verified_moe_cache(torch, cache_path, meta_path):
    hit = _load_verified_dict_entry(
        torch, cache_path, meta_path, required_keys=("x", "w13", "w2", "dy"), mmap=True
    )
    if hit is None:
        return None
    cached, _meta = hit
    return cached["x"], cached["w13"], cached["w2"], cached["dy"]


def _load_or_build_moe_base_tensors(torch, tokens, seed):
    stem = f"moe_inputs_v1_T{tokens}_s{seed}_E{E}_I{I}_H{H}"
    cached = load_or_build_cached_dict(
        torch,
        stem,
        lambda: dict(zip(("x", "w13", "w2", "dy"), _generate_moe_base_tensors(torch, tokens, seed))),
        required_keys=("x", "w13", "w2", "dy"),
        mmap=True,
    )
    return cached["x"], cached["w13"], cached["w2"], cached["dy"]


def make_moe_inputs(case, seed):
    """Host tensors; F_training/B/F+B weights are FP32 masters of BF16-representable values (like the RMS family)."""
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


def extra_copy_bytes(case):
    """Per-input-copy device bytes beyond the host inputs: B keeps a BF16 wire copy of the masters as saved state."""
    return (E * 2 * I * H + E * H * I) * 2 if case["mode"] == "B" else 0


# --------------------------------------------------------------------------- candidate
def candidate_routed_vjp_from_state(modules, state, dy, *, release_state=False):
    """Routed-only VJP from forward-saved state, matching native_moe_vjp(..., routed_state=...).

    Byte-checked against native_moe_vjp by tools/kernel_benchmark/moe_vjp_probe.py.
    Returns (dx [T,H] BF16, dW13, dW2 canonical BF16, droute [T,8] BF16).
    """
    import torch
    bwd = modules.get("sm100_swiglu_backward")
    if bwd is None:
        from invariant_kernel.kernels.common.moe import sm100_swiglu_backward as bwd
    return bwd.sm100_swiglu_moe_backward_from_state(
        state, dy,
        needs=(True, True, True, True),
        dw_dtype=torch.bfloat16,
        droute_dtype=torch.bfloat16,
        release_state=release_state,
    )


def candidate_routed_vjp(modules, x, w13, w2, ids, weights, dy):
    """Saved-state forward+backward helper matching native_moe_vjp's routed state contract."""
    sm100_moe = modules.get("sm100_swiglu")
    if sm100_moe is None:
        from invariant_kernel.kernels.common.moe import sm100_swiglu as sm100_moe
    _, state = sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13, w2, weights, ids)
    return candidate_routed_vjp_from_state(modules, state, dy, release_state=True)


_PREPARED = set()


def bind_candidate(mode, modules, inputs, route, wire):
    sm100_moe = modules.get("sm100_swiglu")
    if sm100_moe is None:
        from invariant_kernel.kernels.common.moe import sm100_swiglu as sm100_moe
    x, ids, weights, dy = inputs["x"], inputs["ids"], inputs["weights"], inputs.get("dy")
    m = x.shape[0]
    if m > 131071:
        raise Unsupported("candidate canonical MoE: T*8*2048 must stay below 2**31 (at most 131071 tokens per call)")
    if x.device.index not in _PREPARED:
        sm100_moe._patch_quack_sm100()
        _PREPARED.add(x.device.index)

    def forward_infer():
        w13_b, w2_b = wire()
        return sm100_moe.sm100_swiglu_moe_forward(x, w13_b, w2_b, weights, ids)

    def forward_train():
        w13_b, w2_b = wire()
        out, _state = sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13_b, w2_b, weights, ids)
        return out

    if mode == "F_inference":
        run = lambda: (forward_infer(),)
        call = "sm100_swiglu_moe_forward"
    elif mode == "F_training":
        run = lambda: (forward_train(),)
        call = "sm100_cast_expert_weights_bf16/sm100_swiglu_moe_forward_with_state"
    elif mode == "B":
        w13_b0, w2_b0 = wire()
        _out0, state0 = sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13_b0, w2_b0, weights, ids)
        del _out0
        run = lambda: candidate_routed_vjp_from_state(modules, state0, dy)
        run._saved_state = state0
        call = "sm100_swiglu_moe_backward_from_state"
    else:
        def fwd_bwd():
            w13_b, w2_b = wire()
            out, state = sm100_moe.sm100_swiglu_moe_forward_with_state(x, w13_b, w2_b, weights, ids)
            del w13_b, w2_b
            dx, dw13, dw2, droute = candidate_routed_vjp_from_state(
                modules, state, dy, release_state=True,
            )
            return (out, dx, dw13, dw2, droute)

        run = fwd_bwd
        call = "sm100_cast_expert_weights_bf16/sm100_swiglu_moe_forward_with_state/sm100_swiglu_moe_backward_from_state"

    route.update(call=call,
                 workspace_bytes=None,
                 configuration={"top_k": K, "experts": E,
                                "forward": "QuACK SM100 (M>=2048) / CuTe SM100 swapped-AB tcgen05 SwiGLU (M<2048)" if mode == "F_inference"
                                else "QuACK SM100 forward_with_state",
                                "backward": "saved-state fused dSwiGLU epilogue + A_idx dW2/dW13 + gather combine"
                                if mode in ("B", "F+B") else None,
                                "saved": "x, BF16 wire weights, sort indices, fc1[TK,2I] (training modes), sorted_scores",
                                "shared_expert": "excluded",
                                "router": "excluded", "output_clone": "excluded (autograd-wrapper hygiene, both arms)",
                                "droute": "BF16 [T,8] kernel output"})
    return run


# --------------------------------------------------------------------------- SonicMoE
def bind_sonic(mode, public, modules, inputs, route, wire):
    """public=False: fixed-K composition (metadata + _UpProjection + _DownProjection), the primary arm.
    public=True: the public moe_general_routing_inputs entry (flat COO routing, varlen-K reduction path).
    """
    F = modules["functional"]
    if getattr(F, "__name__", "") == "sonicmoe.functional" and hasattr(F, "AutotuneConfig"):
        _patch_quack_sm100()
    return bind_sonic_moe(
        mode, public, modules, inputs, route, wire,
        experts=E, top_k=K, hidden=H, intermediate=I,
        activation_attr="SWIGLU", activation_name="swiglu",
        extra_config={
            "saved": "x, w1, idx, h[TK,2I] (training modes), scores",
            "shared_expert": "excluded",
            "flat_tokens": "routing input built outside the timed body" if public else None,
            "router": "excluded",
            "droute": "FP32 ds [T,8]",
            "forward_entry": (
                "literal moe_general_routing_inputs"
                if public and mode == "F_inference"
                else "Function bodies via stand-in ctx"
            ),
        },
    )


def bind_trtllm_moe(mode, modules, inputs, route):
    """FlashInfer TRTLLM-Gen BF16 MoE (`trtllm_bf16_routed_moe`), matching vLLM 0.32's B200 inference baseline."""
    return bind_trtllm_bf16_moe(
        mode,
        modules,
        inputs,
        route,
        experts=E,
        top_k=K,
        hidden=H,
        intermediate=I,
    )


def bind_moe(provider, case, modules, inputs, route):
    import torch
    modules = _named_modules(modules)
    mode = case["mode"]
    w13, w2 = inputs["w13"], inputs["w2"]
    candidate = provider == "qwen35_moe"
    sm100_moe = modules.get("sm100_swiglu") if candidate else None
    cast_fn = (
        (lambda: sm100_moe.sm100_cast_expert_weights_bf16(w13, w2))
        if sm100_moe is not None
        else (lambda: (w13.to(torch.bfloat16), w2.to(torch.bfloat16)))
    )
    if mode == "F_inference":
        wire = lambda: (w13, w2)
    elif mode == "B":
        # Both arms save the BF16 wire tensors consumed by their forward outside the timed body.
        wired = cast_fn()
        wire = lambda: wired
    else:
        # Both arms cast FP32 masters -> BF16 once inside every training forward, and reuse it in F+B.
        wire = cast_fn
    route.update(master_weight="FP32" if mode != "F_inference" else None,
                 wire_cast=None if mode == "F_inference"
                 else "inside the timed body (forward)" if mode == "F_training"
                 else "inside the timed body (forward); backward uses the forward's BF16" if mode == "F+B"
                 else "outside, saved BF16 state of the forward")
    if candidate:
        return bind_candidate(mode, modules, inputs, route, wire)
    if provider == "trtllm_moe":
        return bind_trtllm_moe(mode, modules, inputs, route)
    return bind_sonic(mode, provider == "sonic_moe_public", modules, inputs, route, wire)


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    prov = provider.removesuffix("_twice")
    named = _named_modules(modules)
    return prepare_rotated_host_inputs(
        manifest,
        arm,
        provider=provider,
        repeat=repeat,
        source=source,
        copies=copies,
        rotation_bytes=rotation_bytes,
        Prepared=Prepared,
        build_inputs_fn=make_moe_inputs,
        bind_fn=lambda _idx, d, route: bind_moe(prov, c, named, d, route),
        extra_copy_bytes_fn=extra_copy_bytes,
        tag="qwen35_moe",
        warmup_inference_mode=True,
        post_warmup_hook=lambda route: route["configuration"].__setitem__(
            "quack_autotune_after_warmup", quack_autotune_record()
        ),
        route_init=lambda route, host: route.__setitem__(
            "routing",
            {"kind": c["routing"], "seed": manifest["seed"] + 1, **routing_stats(host["ids"])},
        ),
    )
