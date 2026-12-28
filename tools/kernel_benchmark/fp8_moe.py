# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""SM100 FP8 W8A8 MoE benchmark adapter and 0-ULP/fidelity helpers (Qwen3.5 & GLM-5.3).

Benchmarks routed SwiGLU MoE (``qwen35``: ``E=256, H=2048, I=512, top_k=8`` + ``complete``;
``glm5``: ``E=256, H=6144, I=2048, top_k=8`` and EP=8 local ``E_local=32, H=6144, I=2048, top_k=8``)
across uniform and Zipf-skewed routing distributions and ``+1`` token counts
(``1, 7, 65, 129, 513, 1025, 2049``):
  - ``qwen35_fp8_moe`` / ``glm5_fp8_moe``: batch-invariant SM100 FP8 W8A8 MoE
    (``sm100_fp8_swiglu_moe_forward`` / ``sm100_fp8_swiglu_moe_autograd`` for routed;
    ``qwen35_fp8_complete_moe_forward`` / ``qwen35_fp8_complete_moe_autograd`` for Qwen3.5 ``complete``)
  - ``qwen35_bf16_moe`` / ``glm5_bf16_moe``: qualified 0-ULP BF16 MoE (``sm100_swiglu_moe_forward`` /
    ``qwen35_canonical_moe_forward``)
  - ``oss_sonic_bf16_moe``: OSS SonicMoE BF16 baseline (routed-only; guarded with ``Unsupported``)
  - ``oss_vllm_deepgemm_fp8_moe`` / ``oss_veomni_deepgemm_fp8_moe``: OSS DeepGEMM FP8 baselines
    (routed-only; guarded with ``Unsupported`` when unavailable or when ``use_ue8m0=False`` on SM100)

Importing this module is strictly CPU-only and never imports ``torch`` or CUDA.
"""
from __future__ import annotations

from typing import Any, Sequence

from ._bases import (
    Unsupported,
    bind_sonic_moe,
    make_moe_routing,
    moe_routing_stats,
    patch_quack_sm100,
    randn_bf16,
)
from ._input_cache import load_or_build_cached_dict
from .contract import MOE_ZIPF_EXPONENT, ROUTINGS, positive
from .fp8_linear import compute_fidelity_vs_bf16, measure_latency_us

H: int = 2048
E: int = 256
K: int = 8
I: int = 512
FP8_MOE_PAD_ALIGN: int = 128
ROUTING_CHUNK: int = 8192

FP8_MOE_CANDIDATE: str = "qwen35_fp8_moe"
FP8_MOE_CANDIDATE_UE8M0: str = "qwen35_fp8_moe_ue8m0"
FP8_MOE_CANDIDATE_FP32SCALE: str = "qwen35_fp8_moe_fp32scale"
FP8_MOE_BF16_INVARIANT: str = "qwen35_bf16_moe"
FP8_MOE_GLM5_CANDIDATE: str = "glm5_fp8_moe"
FP8_MOE_GLM5_BF16_INVARIANT: str = "glm5_bf16_moe"
FP8_MOE_DSV41_CANDIDATE: str = "dsv41_fp8_moe"
FP8_MOE_DSV41_UNCLAMPED: str = "dsv41_fp8_moe_unclamped"
FP8_MOE_OSS_SONIC: str = "oss_sonic_bf16_moe"
FP8_MOE_OSS_VLLM_FP8: str = "oss_vllm_deepgemm_fp8_moe"
FP8_MOE_OSS_VEOMNI_FP8: str = "oss_veomni_deepgemm_fp8_moe"

FP8_MOE_PROVIDERS: tuple[str, ...] = (
    FP8_MOE_CANDIDATE,
    FP8_MOE_BF16_INVARIANT,
    FP8_MOE_OSS_SONIC,
    FP8_MOE_OSS_VLLM_FP8,
    FP8_MOE_OSS_VEOMNI_FP8,
)

FP8_MOE_GLM5_PROVIDERS: tuple[str, ...] = (
    FP8_MOE_GLM5_CANDIDATE,
    FP8_MOE_GLM5_BF16_INVARIANT,
    FP8_MOE_OSS_SONIC,
    FP8_MOE_OSS_VLLM_FP8,
    FP8_MOE_OSS_VEOMNI_FP8,
)

FP8_MOE_DSV41_PROVIDERS: tuple[str, ...] = (
    FP8_MOE_DSV41_CANDIDATE,
    FP8_MOE_DSV41_UNCLAMPED,
)

FP8_MOE_ALL_PROVIDERS: tuple[str, ...] = (
    FP8_MOE_CANDIDATE,
    FP8_MOE_CANDIDATE_UE8M0,
    FP8_MOE_CANDIDATE_FP32SCALE,
    FP8_MOE_BF16_INVARIANT,
    FP8_MOE_GLM5_CANDIDATE,
    FP8_MOE_GLM5_BF16_INVARIANT,
    FP8_MOE_DSV41_CANDIDATE,
    FP8_MOE_DSV41_UNCLAMPED,
    FP8_MOE_OSS_SONIC,
    FP8_MOE_OSS_VLLM_FP8,
    FP8_MOE_OSS_VEOMNI_FP8,
)

FP8_MOE_MODES: tuple[str, ...] = ("F_inference", "F_training", "F+B")
FP8_MOE_DEFAULT_MODES: tuple[str, ...] = ("F_inference",)
FP8_MOE_ROUTINGS: tuple[str, ...] = ROUTINGS
FP8_MOE_M_GRID: tuple[int, ...] = (1, 7, 65, 129, 513, 1025, 2049)
FP8_MOE_DECODE_MAX_M: int = 128

FP8_MOE_SHAPES: dict[str, dict[str, Any]] = {
    "routed": {
        "hidden": H,
        "experts": E,
        "top_k": K,
        "intermediate": I,
        "count": 40,
        "has_shared_expert": False,
        "w13": [E, 2 * I, H],
        "w2": [E, H, I],
        "role": "Qwen3.5 routed SwiGLU experts (E=256, H=2048, I=512, top_k=8; fixed routing inputs)",
        "sources": [
            "src/invariant_kernel/kernels/common/fp8/moe.py (sm100_fp8_swiglu_moe_forward)",
            "src/invariant_kernel/kernels/common/moe/sm100_swiglu.py (sm100_swiglu_moe_forward)",
        ],
    },
    "complete": {
        "hidden": H,
        "experts": E,
        "top_k": K,
        "intermediate": I,
        "count": 40,
        "has_shared_expert": True,
        "router": [E, H],
        "w13": [E, 2 * I, H],
        "w2": [E, H, I],
        "shared_gate": [I, H],
        "shared_up": [I, H],
        "shared_down": [H, I],
        "shared_scalar_gate": [1, H],
        "role": "Qwen3.5 complete MoE (BF16 router + FP8 routed experts + FP8 shared_expert + BF16 scalar gate)",
        "sources": [
            "src/invariant_kernel/kernels/qwen35/moe_fp8.py (qwen35_fp8_complete_moe_forward)",
            "src/invariant_kernel/kernels/qwen35/moe_cute.py (qwen35_canonical_moe_forward)",
        ],
    },
}

GLM5_FP8_MOE_SHAPES: dict[str, dict[str, Any]] = {
    "routed": {
        "hidden": 6144,
        "experts": 256,
        "top_k": 8,
        "intermediate": 2048,
        "count": 75,
        "has_shared_expert": False,
        "w13": [256, 4096, 6144],
        "w2": [256, 6144, 2048],
        "role": "GLM-5.3 full routed SwiGLU experts (E=256, H=6144, I=2048, top_k=8; 75 sparse layers)",
        "sources": [
            "src/invariant_kernel/kernels/common/fp8/moe.py (sm100_fp8_swiglu_moe_forward)",
            "src/invariant_kernel/integrations/transformers/glm5/modeling.py (GlmMoeDsaMoE)",
        ],
    },
    "routed_ep8": {
        "hidden": 6144,
        "experts": 32,
        "top_k": 8,
        "intermediate": 2048,
        "count": 75,
        "has_shared_expert": False,
        "w13": [32, 4096, 6144],
        "w2": [32, 6144, 2048],
        "role": "GLM-5.3 EP=8 local routed SwiGLU experts (E_local=32, H=6144, I=2048, top_k=8; 75 sparse layers)",
        "sources": [
            "src/invariant_kernel/kernels/common/fp8/moe.py (sm100_fp8_swiglu_moe_forward_routed)",
            "src/invariant_kernel/integrations/vllm/glm5/moe.py (EP=8 local 32-expert slice)",
        ],
    },
}

DSV41_FP8_MOE_SHAPES: dict[str, dict[str, Any]] = {
    "routed": {
        "hidden": 5120,
        "experts": 384,
        "top_k": 6,
        "intermediate": 2304,
        "swiglu_limit": 10.0,
        "count": 40,
        "has_shared_expert": False,
        "w13": [384, 4608, 5120],
        "w2": [384, 5120, 2304],
        "role": "DeepSeek-V4.1 full routed SwiGLU experts (E=384, H=5120, I=2304, top_k=6, swiglu_limit=10.0; 40 layers)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/spec.py (DEEPSEEK_V41_FLASH_SPEC)",
            "src/invariant_kernel/kernels/common/fp8/moe.py (sm100_fp8_swiglu_moe_forward)",
        ],
    },
    "routed_ep8": {
        "hidden": 5120,
        "experts": 48,
        "top_k": 6,
        "intermediate": 2304,
        "swiglu_limit": 10.0,
        "count": 40,
        "has_shared_expert": False,
        "w13": [48, 4608, 5120],
        "w2": [48, 5120, 2304],
        "role": "DeepSeek-V4.1 EP=8 local routed SwiGLU experts (E_local=48, H=5120, I=2304, top_k=6, swiglu_limit=10.0; 40 layers)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/spec.py (DEEPSEEK_V41_FLASH_SPEC)",
            "src/invariant_kernel/kernels/common/fp8/moe.py (sm100_fp8_swiglu_moe_forward)",
        ],
    },
}

FP8_MOE_MODEL_SHAPES: dict[str, dict[str, dict[str, Any]]] = {
    "qwen35": FP8_MOE_SHAPES,
    "glm5": GLM5_FP8_MOE_SHAPES,
    "deepseek_v41": DSV41_FP8_MOE_SHAPES,
}

FP8_MOE_MODEL_PROVIDERS: dict[str, tuple[str, ...]] = {
    "qwen35": FP8_MOE_PROVIDERS,
    "glm5": FP8_MOE_GLM5_PROVIDERS,
    "deepseek_v41": FP8_MOE_DSV41_PROVIDERS,
}

_FP8_COMMON = "invariant_kernel.kernels.common.fp8"
_Q35_KERNELS = "invariant_kernel.kernels.qwen35"
_MOE_COMMON = "invariant_kernel.kernels.common.moe"


def get_moe_shapes(*, model: str = "qwen35") -> dict[str, dict[str, Any]]:
    """Return the active FP8 MoE shape table for ``model`` (CPU-only)."""
    if model not in FP8_MOE_MODEL_SHAPES:
        raise ValueError(
            f"unknown fp8_moe model {model!r}; valid={sorted(FP8_MOE_MODEL_SHAPES)}"
        )
    return dict(FP8_MOE_MODEL_SHAPES[model])


def provider_modules(provider: str, case: dict[str, Any]) -> tuple[str, ...]:
    """Return modules executed by ``provider`` for provenance / source pinning."""
    instance = case.get("instance", "routed")
    mode = case.get("mode", "F_inference")
    if provider in (
        FP8_MOE_CANDIDATE,
        FP8_MOE_CANDIDATE_UE8M0,
        FP8_MOE_CANDIDATE_FP32SCALE,
        FP8_MOE_GLM5_CANDIDATE,
        FP8_MOE_DSV41_CANDIDATE,
        FP8_MOE_DSV41_UNCLAMPED,
    ):
        base = (f"{_FP8_COMMON}.moe", f"{_FP8_COMMON}.quant", "deep_gemm")
        if instance == "complete":
            base = (f"{_Q35_KERNELS}.moe_fp8", f"{_FP8_COMMON}.linear", *base)
        if mode == "F+B":
            base = (*base, f"{_MOE_COMMON}.sm100_swiglu_backward")
        return base
    if provider == FP8_MOE_BF16_INVARIANT:
        base = (f"{_Q35_KERNELS}.moe_cute", f"{_MOE_COMMON}.sm100_swiglu", f"{_MOE_COMMON}.triton_sort")
        if mode == "F+B":
            base = (*base, f"{_MOE_COMMON}.sm100_swiglu_backward")
        return base
    if provider == FP8_MOE_GLM5_BF16_INVARIANT:
        base = (f"{_MOE_COMMON}.sm100_swiglu", f"{_MOE_COMMON}.triton_sort")
        if mode == "F+B":
            base = (*base, f"{_MOE_COMMON}.sm100_swiglu_backward")
        return base
    if provider == FP8_MOE_OSS_SONIC:
        return ("sonicmoe.functional", "sonicmoe.enums", "quack.gemm_interface")
    if provider == FP8_MOE_OSS_VLLM_FP8:
        return (
            "vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe",
            "vllm.model_executor.layers.quantization.utils.fp8_utils",
            "deep_gemm",
        )
    if provider == FP8_MOE_OSS_VEOMNI_FP8:
        return (
            "veomni.ops.kernels.moe_experts.standard.deepgemm",
            "veomni.ops.kernels.moe_experts.shared.deepgemm_fp8",
            "deep_gemm",
        )
    raise ValueError(f"unknown fp8_moe provider {provider!r}")


def fp8_moe_cell_id(case: dict[str, Any]) -> str:
    """Stable identifier for one FP8 MoE benchmark case."""
    model = case.get("model", "qwen35")
    scale_slug = "ue8m0" if case.get("use_ue8m0", True) else "fp32s"
    mode_slug = {"F_inference": "finf", "F_training": "ftrain", "F+B": "fb"}[case["mode"]]
    return (
        f"{model}-fp8-moe-{case['instance']}-{mode_slug}-m{case['m']}-"
        f"{case['routing']}-{scale_slug}"
    )


def build_cases(
    *,
    model: str = "qwen35",
    instances: Sequence[str] | None = None,
    m_values: Sequence[int] | None = None,
    routings: Sequence[str] | None = None,
    modes: Sequence[str] = FP8_MOE_DEFAULT_MODES,
    use_ue8m0_values: Sequence[bool] = (True,),
    providers: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build and validate the FP8 MoE benchmark matrix for ``model`` (CPU-only)."""
    all_shapes = get_moe_shapes(model=model)
    active_instances = tuple(all_shapes.keys()) if instances is None else tuple(instances)
    unknown_inst = set(active_instances) - set(all_shapes)
    if unknown_inst:
        raise ValueError(
            f"unknown fp8_moe instance(s) {sorted(unknown_inst)!r}; "
            f"valid={sorted(all_shapes)}"
        )

    active_m = FP8_MOE_M_GRID if m_values is None else tuple(int(m) for m in m_values)
    for m in active_m:
        positive(m, "m")

    active_routings = FP8_MOE_ROUTINGS if routings is None else tuple(routings)
    unknown_rout = set(active_routings) - set(FP8_MOE_ROUTINGS)
    if unknown_rout:
        raise ValueError(f"unknown fp8_moe routing(s) {sorted(unknown_rout)!r}")

    active_modes = tuple(modes)
    unknown_modes = set(active_modes) - set(FP8_MOE_MODES)
    if unknown_modes:
        raise ValueError(f"unknown fp8_moe mode(s) {sorted(unknown_modes)!r}")

    active_ue8m0 = tuple(bool(v) for v in use_ue8m0_values)
    if not active_ue8m0:
        raise ValueError("use_ue8m0_values must be non-empty")

    active_providers = FP8_MOE_MODEL_PROVIDERS[model] if providers is None else tuple(providers)
    unknown_prov = set(active_providers) - set(FP8_MOE_ALL_PROVIDERS)
    if unknown_prov:
        raise ValueError(f"unknown fp8_moe provider(s) {sorted(unknown_prov)!r}")

    cases: list[dict[str, Any]] = []
    for mode in active_modes:
        for inst in active_instances:
            shape = all_shapes[inst]
            inst_routings = ("router",) if inst == "complete" else active_routings
            for routing in inst_routings:
                for use_ue8m0 in active_ue8m0:
                    for m in active_m:
                        phase = "decode" if m <= FP8_MOE_DECODE_MAX_M else "prefill"
                        case = {
                            "family": "fp8_moe",
                            "model": model,
                            "instance": inst,
                            "hidden": int(shape["hidden"]),
                            "experts": int(shape["experts"]),
                            "top_k": int(shape["top_k"]),
                            "intermediate": int(shape["intermediate"]),
                            "m": m,
                            "length": 1 if phase == "decode" else m,
                            "concurrency": m if phase == "decode" else 1,
                            "phase": phase,
                            "mode": mode,
                            "routing": routing,
                            "use_ue8m0": use_ue8m0,
                            "scale_format": "ue8m0" if use_ue8m0 else "fp32",
                            "providers": list(active_providers),
                            "has_shared_expert": bool(shape["has_shared_expert"]),
                            "count": int(shape["count"]),
                            "role": shape["role"],
                        }
                        case["cell_id"] = fp8_moe_cell_id(case)
                        cases.append(case)
    return cases


def list_cases(**kwargs: Any) -> list[dict[str, Any]]:
    """CPU-only dry-run helper returning lightweight descriptors for each planned MoE case."""
    return [
        {
            "cell_id": c["cell_id"],
            "instance": c["instance"],
            "m": c["m"],
            "phase": c["phase"],
            "mode": c["mode"],
            "routing": c["routing"],
            "scale_format": c["scale_format"],
            "providers": list(c["providers"]),
        }
        for c in build_cases(**kwargs)
    ]


def format_cases_summary(cases: Sequence[dict[str, Any]]) -> str:
    """Format a compact human-readable MoE matrix & provider summary (CPU-only)."""
    instances = list(dict.fromkeys(c["instance"] for c in cases))
    routings = list(dict.fromkeys(c["routing"] for c in cases))
    m_vals = list(dict.fromkeys(c["m"] for c in cases))
    modes = list(dict.fromkeys(c["mode"] for c in cases))
    scales = list(dict.fromkeys(c["scale_format"] for c in cases))
    provs = list(dict.fromkeys(p for c in cases for p in c.get("providers", ())))
    geom = list(
        dict.fromkeys(
            (c.get("experts", E), c.get("hidden", H), c.get("intermediate", I), c.get("top_k", K))
            for c in cases
        )
    )
    geom_str = (
        f"E={geom[0][0]}, H={geom[0][1]}, I={geom[0][2]}, top_k={geom[0][3]}"
        if len(geom) == 1
        else ", ".join(f"(E={e},H={h},I={i},K={k})" for e, h, i, k in geom)
    )
    lines = [
        f"[fp8_moe] {len(cases)} cases | {geom_str} | "
        f"instances={instances} | routings={routings}",
        f"  modes={modes} | scales={scales} | M={m_vals}",
        f"  providers ({len(provs)}): {', '.join(provs)}",
    ]
    return "\n".join(lines)


# --------------------------------------------------------------------------- deterministic CPU inputs
def make_routing(
    kind: str,
    tokens: int,
    seed: int,
    *,
    experts: int = E,
    top_k: int = K,
    zipf: float = MOE_ZIPF_EXPONENT,
    chunk: int = ROUTING_CHUNK,
):
    """Build deterministic top-k expert routing via shared ``_bases.make_moe_routing``."""
    return make_moe_routing(kind, tokens, seed, experts=experts, top_k=top_k, zipf=zipf, chunk=chunk)


def routing_stats(ids, *, experts: int = E) -> dict[str, Any]:
    """Load balance & 128-row DeepGEMM FP8 padding overhead statistics."""
    return moe_routing_stats(ids, experts=experts, pad_align=FP8_MOE_PAD_ALIGN)


def _generate_moe_base_tensors(
    torch: Any,
    tokens: int,
    seed: int,
    *,
    include_complete: bool,
    hidden: int = H,
    experts: int = E,
    intermediate: int = I,
) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = randn_bf16((tokens, hidden), 1.0, g)
    w13 = torch.empty((experts, 2 * intermediate, hidden), dtype=torch.bfloat16)
    w2 = torch.empty((experts, hidden, intermediate), dtype=torch.bfloat16)
    for e_idx in range(experts):
        w13[e_idx] = randn_bf16((2 * intermediate, hidden), hidden**-0.5, g)
        w2[e_idx] = randn_bf16((hidden, intermediate), intermediate**-0.5, g)
    dy = randn_bf16((tokens, hidden), 1.0, g)
    payload: dict[str, Any] = {"x": x, "w13": w13, "w2": w2, "dy": dy}
    if include_complete:
        payload.update(
            router=randn_bf16((experts, hidden), hidden**-0.5, g),
            shared_gate=randn_bf16((intermediate, hidden), hidden**-0.5, g),
            shared_up=randn_bf16((intermediate, hidden), hidden**-0.5, g),
            shared_down=randn_bf16((hidden, intermediate), intermediate**-0.5, g),
            shared_scalar_gate=randn_bf16((1, hidden), hidden**-0.5, g),
        )
    return payload


def make_fp8_moe_inputs(case: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    """Build or mmap-load deterministic host tensors via ``_input_cache.py``."""
    import torch

    tokens = int(case["m"])
    mode = case["mode"]
    hidden = int(case.get("hidden", H))
    experts = int(case.get("experts", E))
    intermediate = int(case.get("intermediate", I))
    top_k = int(case.get("top_k", K))
    is_complete = case["instance"] == "complete"
    stem = f"fp8_moe_inputs_v1_{case['instance']}_T{tokens}_s{seed}_E{experts}_I{intermediate}_H{hidden}"
    req = ("x", "w13", "w2", "dy")
    if is_complete:
        req = (*req, "router", "shared_gate", "shared_up", "shared_down", "shared_scalar_gate")
    base = load_or_build_cached_dict(
        torch,
        stem,
        lambda: _generate_moe_base_tensors(
            torch,
            tokens,
            seed,
            include_complete=is_complete,
            hidden=hidden,
            experts=experts,
            intermediate=intermediate,
        ),
        required_keys=req,
        mmap=True,
    )

    inputs: dict[str, Any] = {
        "x": base["x"],
        "w13": base["w13"].float() if mode != "F_inference" else base["w13"],
        "w2": base["w2"].float() if mode != "F_inference" else base["w2"],
    }
    if not is_complete:
        ids, weights = make_routing(case["routing"], tokens, seed + 1, experts=experts, top_k=top_k)
        inputs["ids"] = ids
        inputs["weights"] = weights
    else:
        for key in ("router", "shared_gate", "shared_up", "shared_down", "shared_scalar_gate"):
            inputs[key] = base[key].float() if mode != "F_inference" else base[key]
    if mode == "F+B":
        inputs["dy"] = base["dy"]
    return inputs


def _resolve_use_ue8m0(provider: str, case: dict[str, Any]) -> bool:
    if provider == FP8_MOE_CANDIDATE_UE8M0:
        return True
    if provider == FP8_MOE_CANDIDATE_FP32SCALE:
        return False
    return bool(case.get("use_ue8m0", True))


def bind_fp8_moe(
    provider: str,
    case: dict[str, Any],
    inputs: dict[str, Any],
    route: dict[str, Any] | None = None,
):
    """Bind one FP8/BF16 MoE provider to device inputs; returns zero-arg callable."""
    import torch

    if route is None:
        route = {}
    mode = case["mode"]
    instance = case["instance"]
    is_routed = instance != "complete"
    experts = int(case.get("experts", E))
    hidden = int(case.get("hidden", H))
    intermediate = int(case.get("intermediate", I))
    top_k = int(case.get("top_k", K))
    use_ue8m0 = _resolve_use_ue8m0(provider, case)
    x = inputs["x"]
    w13 = inputs["w13"]
    w2 = inputs["w2"]
    dy = inputs.get("dy")

    if provider in (
        FP8_MOE_CANDIDATE,
        FP8_MOE_CANDIDATE_UE8M0,
        FP8_MOE_CANDIDATE_FP32SCALE,
        FP8_MOE_GLM5_CANDIDATE,
        FP8_MOE_DSV41_CANDIDATE,
        FP8_MOE_DSV41_UNCLAMPED,
    ):
        swiglu_limit = 10.0 if provider == FP8_MOE_DSV41_CANDIDATE else 0.0
        use_fp8_bwd = provider in (FP8_MOE_DSV41_CANDIDATE, FP8_MOE_DSV41_UNCLAMPED)
        if not use_ue8m0:
            raise Unsupported(
                "SM100 DeepGEMM FP8 W8A8 MoE requires UE8M0 hardware scales (use_ue8m0=True)"
            )
        from invariant_kernel.kernels.common.fp8.moe import (
            fp8_moe_prepare_expert_weights,
            sm100_fp8_swiglu_moe_autograd,
            sm100_fp8_swiglu_moe_forward,
        )

        if is_routed:
            ids, weights = inputs["ids"], inputs["weights"]
            if mode == "F_inference":
                (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(
                    w13, w2, use_ue8m0=use_ue8m0
                )
                run = lambda: (
                    sm100_fp8_swiglu_moe_forward(
                        x, w13_q, w13_s, w2_q, w2_s, weights, ids,
                        use_ue8m0=use_ue8m0, swiglu_limit=swiglu_limit,
                    ),
                )
                call = "sm100_fp8_swiglu_moe_forward"
            elif mode == "F_training":
                run = lambda: (
                    sm100_fp8_swiglu_moe_autograd(
                        x, w13, w2, weights, ids,
                        use_ue8m0=use_ue8m0, fp8_backward=use_fp8_bwd, swiglu_limit=swiglu_limit,
                    ),
                )
                call = "sm100_fp8_swiglu_moe_autograd (F_training)"
            else:
                def run():
                    x_r = x.detach().requires_grad_(True)
                    w13_r = w13.detach().requires_grad_(True)
                    w2_r = w2.detach().requires_grad_(True)
                    wt_r = weights.detach().requires_grad_(True)
                    with torch.enable_grad():
                        y = sm100_fp8_swiglu_moe_autograd(
                            x_r, w13_r, w2_r, wt_r, ids,
                            use_ue8m0=use_ue8m0, fp8_backward=use_fp8_bwd, swiglu_limit=swiglu_limit,
                        )
                        dx, dw13, dw2, droute = torch.autograd.grad(y, (x_r, w13_r, w2_r, wt_r), dy)
                    return (y.detach(), dx.detach(), dw13.detach(), dw2.detach(), droute.detach())

                call = (
                    "sm100_fp8_swiglu_moe_autograd (F+B, SM100 FP8 backward)"
                    if use_fp8_bwd
                    else "sm100_fp8_swiglu_moe_autograd (F+B, STE BF16 backward)"
                )
        else:
            from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128
            from invariant_kernel.kernels.qwen35.moe_fp8 import (
                qwen35_fp8_complete_moe_autograd,
                qwen35_fp8_complete_moe_forward,
                qwen35_fp8_complete_moe_from_weights,
            )

            router = inputs["router"]
            sg, su, sd, ss = (
                inputs["shared_gate"],
                inputs["shared_up"],
                inputs["shared_down"],
                inputs["shared_scalar_gate"],
            )
            if mode == "F_inference":
                (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(
                    w13, w2, use_ue8m0=use_ue8m0
                )
                sgu_q, sgu_s = fp8_quantize_weight_128x128(
                    torch.cat([sg, su], dim=0).contiguous(), use_ue8m0=use_ue8m0
                )
                sd_q, sd_s = fp8_quantize_weight_128x128(sd, use_ue8m0=use_ue8m0)
                run = lambda: (
                    qwen35_fp8_complete_moe_forward(
                        x,
                        router,
                        w13_q,
                        w13_s,
                        w2_q,
                        w2_s,
                        None,
                        None,
                        None,
                        None,
                        sd_q,
                        sd_s,
                        ss,
                        use_ue8m0=use_ue8m0,
                        shared_gate_up_fp8=sgu_q,
                        shared_gate_up_scale=sgu_s,
                    )[0],
                )
                call = "qwen35_fp8_complete_moe_forward (packed shared_gate_up)"
            elif mode == "F_training":
                run = lambda: (
                    qwen35_fp8_complete_moe_from_weights(
                        x, router, w13, w2, sg, su, sd, ss, use_ue8m0=use_ue8m0
                    )[0],
                )
                call = "qwen35_fp8_complete_moe_from_weights"
            else:
                def run():
                    x_r = x.detach().requires_grad_(True)
                    r_r = router.detach().requires_grad_(True)
                    w13_r = w13.detach().requires_grad_(True)
                    w2_r = w2.detach().requires_grad_(True)
                    sg_r = sg.detach().requires_grad_(True)
                    su_r = su.detach().requires_grad_(True)
                    sd_r = sd.detach().requires_grad_(True)
                    ss_r = ss.detach().requires_grad_(True)
                    with torch.enable_grad():
                        y = qwen35_fp8_complete_moe_autograd(
                            x_r, r_r, w13_r, w2_r, sg_r, su_r, sd_r, ss_r, use_ue8m0=use_ue8m0
                        )
                        grads = torch.autograd.grad(
                            y, (x_r, r_r, w13_r, w2_r, sg_r, su_r, sd_r, ss_r), dy
                        )
                    return (y.detach(), *(g.detach() for g in grads))

                call = "qwen35_fp8_complete_moe_autograd (F+B, STE BF16 backward)"

        route.update(
            provider=provider,
            call=call,
            configuration={
                "instance": instance,
                "experts": experts,
                "hidden": hidden,
                "intermediate": intermediate,
                "top_k": top_k,
                "mode": mode,
                "use_ue8m0": use_ue8m0,
            },
        )
        return run

    if provider in (FP8_MOE_BF16_INVARIANT, FP8_MOE_GLM5_BF16_INVARIANT):
        from invariant_kernel.kernels.common.moe import (
            sm100_swiglu as sm100_moe,
            sm100_swiglu_backward as sm100_moe_bwd,
        )

        sm100_moe._patch_quack_sm100()

        if is_routed:
            ids, weights = inputs["ids"], inputs["weights"]
            if mode == "F_inference":
                run = lambda: (sm100_moe.sm100_swiglu_moe_forward(x, w13, w2, weights, ids),)
                call = "sm100_swiglu_moe_forward"
            elif mode == "F_training":
                def run():
                    w13_b, w2_b = sm100_moe.sm100_cast_expert_weights_bf16(w13, w2)
                    out, _state = sm100_moe.sm100_swiglu_moe_forward_with_state(
                        x, w13_b, w2_b, weights, ids
                    )
                    return (out,)

                call = "sm100_swiglu_moe_forward_with_state"
            else:
                def run():
                    w13_b, w2_b = sm100_moe.sm100_cast_expert_weights_bf16(w13, w2)
                    out, state = sm100_moe.sm100_swiglu_moe_forward_with_state(
                        x, w13_b, w2_b, weights, ids
                    )
                    del w13_b, w2_b
                    dx, dw13, dw2, droute = sm100_moe_bwd.sm100_swiglu_moe_backward_from_state(
                        state,
                        dy,
                        needs=(True, True, True, True),
                        dw_dtype=torch.bfloat16,
                        droute_dtype=torch.bfloat16,
                        release_state=True,
                    )
                    return (out, dx, dw13, dw2, droute)

                call = "sm100_swiglu_moe_forward_with_state + sm100_swiglu_moe_backward_from_state"
        else:
            from invariant_kernel.kernels.qwen35.moe_cute import (
                qwen35_canonical_moe_forward,
                qwen35_canonical_moe_forward_with_state,
            )

            router = inputs["router"]
            sg, su, sd, ss = (
                inputs["shared_gate"],
                inputs["shared_up"],
                inputs["shared_down"],
                inputs["shared_scalar_gate"],
            )
            if mode == "F_inference":
                run = lambda: (
                    qwen35_canonical_moe_forward(x, router, w13, w2, sg, su, sd, ss)[0],
                )
                call = "qwen35_canonical_moe_forward"
            elif mode == "F_training":
                def run():
                    w13_b, w2_b = sm100_moe.sm100_cast_expert_weights_bf16(w13, w2)
                    out, _, _, _, _ = qwen35_canonical_moe_forward_with_state(
                        x,
                        router.to(torch.bfloat16),
                        w13_b,
                        w2_b,
                        sg.to(torch.bfloat16),
                        su.to(torch.bfloat16),
                        sd.to(torch.bfloat16),
                        ss.to(torch.bfloat16),
                    )
                    return (out,)

                call = "qwen35_canonical_moe_forward_with_state"
            else:
                from invariant_kernel.integrations.transformers.moe_backward import (
                    dispatch_qwen_moe_vjp,
                )

                def run():
                    w13_b, w2_b = sm100_moe.sm100_cast_expert_weights_bf16(w13, w2)
                    out, _, _, ids_out, routed_state = qwen35_canonical_moe_forward_with_state(
                        x,
                        router.to(torch.bfloat16),
                        w13_b,
                        w2_b,
                        sg.to(torch.bfloat16),
                        su.to(torch.bfloat16),
                        sd.to(torch.bfloat16),
                        ss.to(torch.bfloat16),
                    )
                    del w13_b, w2_b
                    grads = dispatch_qwen_moe_vjp(
                        (x, router, w13, w2, sg, su, sd, ss),
                        (True,) * 8,
                        dy,
                        ids_out,
                        routed_state=routed_state,
                    )
                    return (out, *grads)

                call = "qwen35_canonical_moe_forward_with_state + dispatch_qwen_moe_vjp"

        route.update(
            provider=provider,
            call=call,
            configuration={
                "instance": instance,
                "experts": experts,
                "hidden": hidden,
                "intermediate": intermediate,
                "top_k": top_k,
                "mode": mode,
                "dtype": "bfloat16",
            },
        )
        return run

    if provider == FP8_MOE_OSS_SONIC:
        if not is_routed:
            raise Unsupported("oss_sonic_bf16_moe covers routed experts only (no router/shared_expert)")
        try:
            import sonicmoe.enums as sm_enums
            import sonicmoe.functional as sm_functional
        except ImportError as exc:
            raise Unsupported(f"sonicmoe unavailable: {exc}") from exc

        patch_quack_sm100()
        wire = (
            (lambda: (w13, w2))
            if mode == "F_inference"
            else (lambda: (w13.to(torch.bfloat16), w2.to(torch.bfloat16)))
        )
        return bind_sonic_moe(
            mode,
            False,
            {"functional": sm_functional, "enums": sm_enums},
            inputs,
            route,
            wire,
            experts=experts,
            top_k=top_k,
            hidden=hidden,
            intermediate=intermediate,
            activation_attr="SWIGLU",
            activation_name="swiglu",
        )

    if provider == FP8_MOE_OSS_VLLM_FP8:
        if not is_routed:
            raise Unsupported(
                "oss_vllm_deepgemm_fp8_moe covers routed experts only (no router/shared_expert)"
            )
        if mode != "F_inference":
            raise Unsupported("oss_vllm_deepgemm_fp8_moe is an inference-only rollout baseline")
        if not use_ue8m0:
            raise Unsupported("SM100 vLLM DeepGemmExperts requires UE8M0 scaling (use_ue8m0=True)")
        try:
            import deep_gemm
            from vllm.model_executor.layers.fused_moe.experts.deep_gemm_moe import (
                compute_aligned_M_and_alignment,
                deepgemm_moe_permute,
                deepgemm_unpermute_and_reduce,
                fused_silu_mul_fp8_quant_packed,
                mk_alignment_scope,
            )
            from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                per_token_group_quant_fp8,
            )
            from invariant_kernel.kernels.common.fp8.moe import fp8_moe_prepare_expert_weights
        except ImportError as exc:
            raise Unsupported(f"vllm DeepGemmExperts unavailable: {exc}") from exc

        (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=True)
        ids_i32 = inputs["ids"].to(torch.int32).contiguous()
        weights = inputs["weights"]
        m_tokens = int(x.shape[0])

        def run():
            a1q, a1s = per_token_group_quant_fp8(x, 128, use_ue8m0=True)
            m_sum, align_used = compute_aligned_M_and_alignment(m_tokens, top_k, experts, 128, None)
            aq_out = torch.empty((m_sum, hidden), dtype=torch.float8_e4m3fn, device=x.device)
            a1q_p, a1s_p, grouped_layout, inv_perm, align_used = deepgemm_moe_permute(
                aq=a1q,
                aq_scale=a1s,
                topk_ids=ids_i32,
                local_num_experts=experts,
                expert_map=None,
                expert_tokens_meta=None,
                aq_out=aq_out,
                block_size=None,
                use_psum_layout=True,
            )
            mm1_out = torch.empty((m_sum, 2 * intermediate), dtype=torch.bfloat16, device=x.device)
            quant_out = torch.empty((m_sum, intermediate), dtype=torch.float8_e4m3fn, device=x.device)
            mm2_out = torch.empty((m_sum, hidden), dtype=torch.bfloat16, device=x.device)
            output = torch.empty((m_tokens, hidden), dtype=torch.bfloat16, device=x.device)
            with mk_alignment_scope(align_used):
                deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                    (a1q_p, a1s_p),
                    (w13_q, w13_s),
                    mm1_out,
                    grouped_layout,
                    use_psum_layout=True,
                )
                a2q, a2s = fused_silu_mul_fp8_quant_packed(
                    input=mm1_out,
                    output_q=quant_out,
                    group_size=128,
                    clamp_limit=None,
                    alpha=1.0,
                    beta=0.0,
                    expert_ends=grouped_layout,
                    expert_alignment=align_used,
                )
                deep_gemm.m_grouped_fp8_gemm_nt_contiguous(
                    (a2q, a2s),
                    (w2_q, w2_s),
                    mm2_out,
                    grouped_layout,
                    use_psum_layout=True,
                )
            deepgemm_unpermute_and_reduce(
                a=mm2_out,
                topk_ids=ids_i32,
                topk_weights=weights,
                inv_perm=inv_perm,
                expert_map=None,
                output=output,
            )
            return (output,)

        route.update(
            provider=provider,
            call="vllm.DeepGemmExperts (per_token_group_quant_fp8 + use_psum_layout=True + fused_silu_mul_fp8_quant_packed)",
            configuration={
                "instance": instance,
                "experts": experts,
                "hidden": hidden,
                "intermediate": intermediate,
                "top_k": top_k,
                "mode": mode,
                "use_ue8m0": True,
                "use_psum_layout": True,
                "weight_quant": "pre-quantized 128x128",
            },
        )
        return run

    if provider == FP8_MOE_OSS_VEOMNI_FP8:
        if not is_routed:
            raise Unsupported(
                "oss_veomni_deepgemm_fp8_moe covers routed experts only (no router/shared_expert)"
            )
        if not use_ue8m0:
            raise Unsupported(
                "VeOmni deepgemm_fp8 hardcodes use_ue8m0=True on SM100; exact FP32 scale ablation unsupported"
            )
        try:
            import deep_gemm  # noqa: F401
            from veomni.ops.kernels.moe_experts.shared.deepgemm_fp8 import quantize_weights
            from veomni.ops.kernels.moe_experts.shared.fp8_weight import FP8ExpertWeight
            from veomni.ops.kernels.moe_experts.standard import deepgemm as veomni_dg
        except ImportError as exc:
            raise Unsupported(f"veomni deepgemm_fp8 unavailable: {exc}") from exc

        ids_i64 = inputs["ids"].to(torch.int64).contiguous()
        weights = inputs["weights"]
        empty = torch.empty(0, dtype=torch.bfloat16, device=x.device)

        if mode == "F_inference":
            w13_b = w13 if w13.dtype is torch.bfloat16 else w13.to(torch.bfloat16)
            w2_b = w2 if w2.dtype is torch.bfloat16 else w2.to(torch.bfloat16)
            q13, s13, _, _ = quantize_weights(
                w13_b, use_ue8m0=True, store_normal=True, store_transpose=False, round_bf16=True
            )
            q2, s2, _, _ = quantize_weights(
                w2_b, use_ue8m0=True, store_normal=True, store_transpose=False, round_bf16=True
            )
            fw13 = FP8ExpertWeight(q13, s13)
            fw2 = FP8ExpertWeight(q2, s2)
            run = lambda: (
                veomni_dg.wrapper(
                    hidden_states=x,
                    routing_weights=weights,
                    selected_experts=ids_i64,
                    fc1_1_weight=empty,
                    fc1_2_weight=empty,
                    fc2_weight=fw2,
                    fc1_1_2_weight=fw13,
                    num_experts=experts,
                ),
            )
            call = "veomni.ops.kernels.moe_experts.standard.deepgemm.wrapper (pre-quantized FP8ExpertWeight)"
        elif mode == "F_training":
            def run():
                w13_b = w13.to(torch.bfloat16)
                w2_b = w2.to(torch.bfloat16)
                out = veomni_dg.wrapper(
                    hidden_states=x,
                    routing_weights=weights,
                    selected_experts=ids_i64,
                    fc1_1_weight=empty,
                    fc1_2_weight=empty,
                    fc2_weight=w2_b,
                    fc1_1_2_weight=w13_b,
                    num_experts=experts,
                )
                return (out,)

            call = "veomni.ops.kernels.moe_experts.standard.deepgemm.wrapper (F_training)"
        else:
            def run():
                x_r = x.detach().requires_grad_(True)
                w13_r = w13.to(torch.bfloat16).detach().requires_grad_(True)
                w2_r = w2.to(torch.bfloat16).detach().requires_grad_(True)
                wt_r = weights.detach().requires_grad_(True)
                try:
                    with torch.enable_grad():
                        y = veomni_dg.wrapper(
                            hidden_states=x_r,
                            routing_weights=wt_r,
                            selected_experts=ids_i64,
                            fc1_1_weight=empty,
                            fc1_2_weight=empty,
                            fc2_weight=w2_r,
                            fc1_1_2_weight=w13_r,
                            num_experts=experts,
                        )
                        dx, dw13, dw2, droute = torch.autograd.grad(y, (x_r, w13_r, w2_r, wt_r), dy)
                except RuntimeError as exc:
                    if "is_contiguous" in str(exc):
                        raise Unsupported(
                            f"installed veomni deepgemm_fp8 backward hits upstream deep_gemm contiguity error: {exc}"
                        ) from exc
                    raise
                return (y.detach(), dx.detach(), dw13.detach(), dw2.detach(), droute.detach())

            call = "veomni.ops.kernels.moe_experts.standard.deepgemm.wrapper (F+B)"

        route.update(
            provider=provider,
            call=call,
            configuration={
                "instance": instance,
                "experts": experts,
                "hidden": hidden,
                "intermediate": intermediate,
                "top_k": top_k,
                "mode": mode,
                "use_ue8m0": True,
                "cuda_graph_compatible": False,
                "note": "VeOmni GroupedLayout.from_counts performs host sync; weights quantized per call",
            },
        )
        return run

    raise Unsupported(f"unknown fp8_moe provider {provider!r}")


def check_0ulp_invariance(
    *,
    model: str = "qwen35",
    instances: Sequence[str] | None = None,
    m_values: Sequence[int] | None = None,
    routings: Sequence[str] = FP8_MOE_ROUTINGS,
    use_ue8m0: bool = True,
    check_cudagraph: bool = True,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, Any]:
    """Verify 0-ULP batch/position invariance and CUDA Graph replay for FP8 MoE."""
    import torch
    from invariant_kernel.kernels.common.fp8.moe import (
        fp8_moe_prepare_expert_weights,
        sm100_fp8_swiglu_moe_forward,
    )

    shapes = get_moe_shapes(model=model)
    active_instances = tuple(shapes.keys()) if instances is None else tuple(instances)
    active_m = FP8_MOE_M_GRID if m_values is None else tuple(int(m) for m in m_values)
    max_m = max(active_m)
    dev = torch.device(device)

    reports: dict[str, dict[str, Any]] = {}
    all_passed = True

    with torch.inference_mode():
        for inst_idx, inst in enumerate(active_instances):
            shape = shapes[inst]
            hidden = int(shape["hidden"])
            experts = int(shape["experts"])
            intermediate = int(shape["intermediate"])
            top_k = int(shape["top_k"])
            is_complete = inst == "complete"
            base_host = _generate_moe_base_tensors(
                torch,
                max_m,
                seed + inst_idx * 37,
                include_complete=is_complete,
                hidden=hidden,
                experts=experts,
                intermediate=intermediate,
            )
            x_full = base_host["x"].to(dev)
            w13 = base_host["w13"].to(dev)
            w2 = base_host["w2"].to(dev)
            (w13_q, w13_s), (w2_q, w2_s) = fp8_moe_prepare_expert_weights(w13, w2, use_ue8m0=use_ue8m0)

            if not is_complete:
                for routing in routings:
                    ids_h, wts_h = make_routing(routing, max_m, seed + 1, experts=experts, top_k=top_k)
                    ids_full = ids_h.to(dev)
                    wts_full = wts_h.to(dev)
                    ref_m1 = sm100_fp8_swiglu_moe_forward(
                        x_full[:1],
                        w13_q,
                        w13_s,
                        w2_q,
                        w2_s,
                        wts_full[:1],
                        ids_full[:1],
                        use_ue8m0=use_ue8m0,
                    )
                    row0_mismatches: dict[str, int] = {}
                    for m in active_m:
                        out = sm100_fp8_swiglu_moe_forward(
                            x_full[:m],
                            w13_q,
                            w13_s,
                            w2_q,
                            w2_s,
                            wts_full[:m],
                            ids_full[:m],
                            use_ue8m0=use_ue8m0,
                        )
                        diff = int((out[:1].view(torch.uint16) != ref_m1.view(torch.uint16)).sum().item())
                        row0_mismatches[str(m)] = diff
                        if diff != 0:
                            all_passed = False

                    graph_mismatches: int | None = None
                    if check_cudagraph:
                        gm = min(7, max_m)
                        gx, gw, gi = (
                            x_full[:gm].contiguous(),
                            wts_full[:gm].contiguous(),
                            ids_full[:gm].contiguous(),
                        )
                        for _ in range(3):
                            _ = sm100_fp8_swiglu_moe_forward(
                                gx, w13_q, w13_s, w2_q, w2_s, gw, gi, use_ue8m0=use_ue8m0
                            )
                        graph = torch.cuda.CUDAGraph()
                        with torch.cuda.graph(graph):
                            g_out = sm100_fp8_swiglu_moe_forward(
                                gx, w13_q, w13_s, w2_q, w2_s, gw, gi, use_ue8m0=use_ue8m0
                            )
                        g_out.zero_()
                        graph.replay()
                        ref_g = sm100_fp8_swiglu_moe_forward(
                            gx, w13_q, w13_s, w2_q, w2_s, gw, gi, use_ue8m0=use_ue8m0
                        )
                        graph_mismatches = int(
                            (g_out.view(torch.uint16) != ref_g.view(torch.uint16)).sum().item()
                        )
                        if graph_mismatches != 0:
                            all_passed = False

                    key = f"{inst}:{routing}"
                    reports[key] = {
                        "row0_mismatches": row0_mismatches,
                        "cudagraph_mismatches": graph_mismatches,
                        "passed": all(v == 0 for v in row0_mismatches.values())
                        and (graph_mismatches in (None, 0)),
                    }
            else:
                from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128
                from invariant_kernel.kernels.qwen35.moe_fp8 import qwen35_fp8_complete_moe_forward

                router = base_host["router"].to(dev)
                sg_q, sg_s = fp8_quantize_weight_128x128(base_host["shared_gate"].to(dev), use_ue8m0=use_ue8m0)
                su_q, su_s = fp8_quantize_weight_128x128(base_host["shared_up"].to(dev), use_ue8m0=use_ue8m0)
                sd_q, sd_s = fp8_quantize_weight_128x128(base_host["shared_down"].to(dev), use_ue8m0=use_ue8m0)
                ss = base_host["shared_scalar_gate"].to(dev)

                ref_m1, _, _, _ = qwen35_fp8_complete_moe_forward(
                    x_full[:1],
                    router,
                    w13_q,
                    w13_s,
                    w2_q,
                    w2_s,
                    sg_q,
                    sg_s,
                    su_q,
                    su_s,
                    sd_q,
                    sd_s,
                    ss,
                    use_ue8m0=use_ue8m0,
                )
                row0_mismatches = {}
                for m in active_m:
                    out, _, _, _ = qwen35_fp8_complete_moe_forward(
                        x_full[:m],
                        router,
                        w13_q,
                        w13_s,
                        w2_q,
                        w2_s,
                        sg_q,
                        sg_s,
                        su_q,
                        su_s,
                        sd_q,
                        sd_s,
                        ss,
                        use_ue8m0=use_ue8m0,
                    )
                    diff = int((out[:1].view(torch.uint16) != ref_m1.view(torch.uint16)).sum().item())
                    row0_mismatches[str(m)] = diff
                    if diff != 0:
                        all_passed = False

                graph_mismatches = None
                if check_cudagraph:
                    gm = min(7, max_m)
                    gx = x_full[:gm].contiguous()
                    for _ in range(3):
                        _ = qwen35_fp8_complete_moe_forward(
                            gx, router, w13_q, w13_s, w2_q, w2_s, sg_q, sg_s, su_q, su_s, sd_q, sd_s, ss,
                            use_ue8m0=use_ue8m0,
                        )
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph):
                        g_out, _, _, _ = qwen35_fp8_complete_moe_forward(
                            gx, router, w13_q, w13_s, w2_q, w2_s, sg_q, sg_s, su_q, su_s, sd_q, sd_s, ss,
                            use_ue8m0=use_ue8m0,
                        )
                    g_out.zero_()
                    graph.replay()
                    ref_g, _, _, _ = qwen35_fp8_complete_moe_forward(
                        gx, router, w13_q, w13_s, w2_q, w2_s, sg_q, sg_s, su_q, su_s, sd_q, sd_s, ss,
                        use_ue8m0=use_ue8m0,
                    )
                    graph_mismatches = int(
                        (g_out.view(torch.uint16) != ref_g.view(torch.uint16)).sum().item()
                    )
                    if graph_mismatches != 0:
                        all_passed = False

                reports["complete:router"] = {
                    "row0_mismatches": row0_mismatches,
                    "cudagraph_mismatches": graph_mismatches,
                    "passed": all(v == 0 for v in row0_mismatches.values())
                    and (graph_mismatches in (None, 0)),
                }

    return {
        "family": "fp8_moe",
        "model": model,
        "use_ue8m0": use_ue8m0,
        "m_values": list(active_m),
        "reports": reports,
        "passed": all_passed,
    }


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0:
        return None
    return float(num) / float(den)


def run_moe_benchmark(
    *,
    model: str = "qwen35",
    cases: Sequence[dict[str, Any]] | None = None,
    instances: Sequence[str] | None = None,
    m_values: Sequence[int] | None = None,
    routings: Sequence[str] | None = None,
    modes: Sequence[str] = FP8_MOE_DEFAULT_MODES,
    use_ue8m0_values: Sequence[bool] = (True,),
    providers: Sequence[str] | None = None,
    warmup: int = 5,
    iters: int = 20,
    seed: int = 42,
    run_0ulp: bool = True,
) -> dict[str, Any]:
    """Execute the SM100 FP8 W8A8 MoE latency, fidelity, and 0-ULP benchmark for ``model``."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to run fp8_moe benchmark")

    active_cases = (
        list(cases)
        if cases is not None
        else build_cases(
            model=model,
            instances=instances,
            m_values=m_values,
            routings=routings,
            modes=modes,
            use_ue8m0_values=use_ue8m0_values,
            providers=providers,
        )
    )
    active_model = active_cases[0].get("model", model) if active_cases else model

    zero_ulp_reports: list[dict[str, Any]] = []
    if run_0ulp:
        seen_scales = list(dict.fromkeys(bool(c["use_ue8m0"]) for c in active_cases))
        seen_instances = list(dict.fromkeys(c["instance"] for c in active_cases))
        seen_m = list(dict.fromkeys(int(c["m"]) for c in active_cases))
        seen_routings = [r for r in dict.fromkeys(c["routing"] for c in active_cases) if r in FP8_MOE_ROUTINGS]
        for flag in seen_scales:
            zero_ulp_reports.append(
                check_0ulp_invariance(
                    model=active_model,
                    instances=seen_instances,
                    m_values=seen_m,
                    routings=seen_routings or FP8_MOE_ROUTINGS,
                    use_ue8m0=flag,
                    seed=seed,
                )
            )

    results: list[dict[str, Any]] = []
    dev = torch.device("cuda")
    for case in active_cases:
        case_model = case.get("model", active_model)
        cand_prov = FP8_MOE_GLM5_CANDIDATE if case_model == "glm5" else FP8_MOE_CANDIDATE
        bf16_prov = FP8_MOE_GLM5_BF16_INVARIANT if case_model == "glm5" else FP8_MOE_BF16_INVARIANT
        host_inputs = make_fp8_moe_inputs(case, seed=seed)
        r_stats = (
            routing_stats(host_inputs["ids"], experts=int(case.get("experts", E)))
            if "ids" in host_inputs
            else None
        )
        dev_inputs = {k: v.to(dev) for k, v in host_inputs.items()}
        flush_l2 = case["phase"] != "decode"

        provider_results: dict[str, dict[str, Any]] = {}
        ref_outputs: tuple[Any, ...] | None = None
        cand_outputs_map: dict[str, tuple[Any, ...]] = {}

        ordered_provs = list(case["providers"])
        if bf16_prov in ordered_provs:
            ordered_provs.remove(bf16_prov)
            ordered_provs.insert(0, bf16_prov)

        for prov in ordered_provs:
            route: dict[str, Any] = {}
            try:
                fn = bind_fp8_moe(prov, case, dev_inputs, route)
                with torch.inference_mode(case["mode"] == "F_inference"):
                    outs = fn()
                    torch.cuda.synchronize()
                    timing = measure_latency_us(fn, warmup=warmup, iters=iters, flush_l2=flush_l2)
                if prov == bf16_prov:
                    ref_outputs = tuple(t.detach().clone() for t in outs)
                else:
                    cand_outputs_map[prov] = tuple(t.detach().clone() for t in outs)
                provider_results[prov] = {
                    "status": "measured",
                    "timing": timing,
                    "route": route,
                }
            except Unsupported as exc:
                provider_results[prov] = {
                    "status": "unsupported",
                    "reason": str(exc),
                    "route": route,
                }

        if ref_outputs is not None:
            if case["mode"] == "F+B":
                out_names = (
                    ("y", "dx", "dw13", "dw2", "droute")
                    if case["instance"] != "complete"
                    else ("y", "dx", "drouter", "dw13", "dw2", "dsg", "dsu", "dsd", "dss")
                )
            else:
                out_names = ("y",)
            for prov, outs in cand_outputs_map.items():
                if len(outs) == len(ref_outputs):
                    provider_results[prov][f"fidelity_vs_{case_model}_bf16"] = {
                        name: compute_fidelity_vs_bf16(a, b)
                        for name, a, b in zip(out_names, outs, ref_outputs)
                    }

        def _med(p: str) -> float | None:
            rec = provider_results.get(p)
            if rec and rec.get("status") == "measured":
                return rec["timing"]["median_us"]
            return None

        fp8_us = _med(cand_prov)
        bf16_us = _med(bf16_prov)
        sonic_us = _med(FP8_MOE_OSS_SONIC)
        veomni_us = _med(FP8_MOE_OSS_VEOMNI_FP8)

        results.append(
            {
                "case": case,
                "routing_stats": r_stats,
                "providers": provider_results,
                "ratios": {
                    f"fp8_over_{case_model}_bf16": _safe_ratio(fp8_us, bf16_us),
                    "fp8_over_oss_sonic_bf16": _safe_ratio(fp8_us, sonic_us),
                    "fp8_over_oss_veomni_fp8": _safe_ratio(fp8_us, veomni_us),
                    f"speedup_vs_{case_model}_bf16": _safe_ratio(bf16_us, fp8_us),
                    "speedup_vs_oss_sonic_bf16": _safe_ratio(sonic_us, fp8_us),
                },
            }
        )

    return {
        "family": "fp8_moe",
        "model": active_model,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "zero_ulp": zero_ulp_reports,
        "results": results,
    }


__all__ = [
    "E",
    "FP8_MOE_ALL_PROVIDERS",
    "FP8_MOE_BF16_INVARIANT",
    "FP8_MOE_CANDIDATE",
    "FP8_MOE_CANDIDATE_FP32SCALE",
    "FP8_MOE_CANDIDATE_UE8M0",
    "FP8_MOE_DEFAULT_MODES",
    "FP8_MOE_GLM5_BF16_INVARIANT",
    "FP8_MOE_GLM5_CANDIDATE",
    "FP8_MOE_GLM5_PROVIDERS",
    "FP8_MOE_M_GRID",
    "FP8_MOE_MODEL_PROVIDERS",
    "FP8_MOE_MODEL_SHAPES",
    "FP8_MOE_MODES",
    "FP8_MOE_OSS_SONIC",
    "FP8_MOE_OSS_VEOMNI_FP8",
    "FP8_MOE_OSS_VLLM_FP8",
    "FP8_MOE_PAD_ALIGN",
    "FP8_MOE_PROVIDERS",
    "FP8_MOE_ROUTINGS",
    "FP8_MOE_SHAPES",
    "GLM5_FP8_MOE_SHAPES",
    "H",
    "I",
    "K",
    "bind_fp8_moe",
    "build_cases",
    "check_0ulp_invariance",
    "format_cases_summary",
    "fp8_moe_cell_id",
    "get_moe_shapes",
    "list_cases",
    "make_fp8_moe_inputs",
    "make_routing",
    "provider_modules",
    "routing_stats",
    "run_moe_benchmark",
]
