# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""SM100 FP8 W8A8 dense-linear benchmark adapter and 0-ULP/fidelity helpers (Qwen3.5 & GLM-5.3).

Benchmarks FP8-eligible linear matrix shapes across decode and prefill ``+1``
token counts for ``model="qwen35"`` (default) and ``model="glm5"``, comparing:
  - ``qwen35_fp8_linear`` / ``glm5_fp8_linear``: batch-invariant SM100 FP8 W8A8
    (``sm100_fp8_linear_forward`` / ``sm100_fp8_linear_autograd``) with ``use_ue8m0=True``
  - ``qwen35_bf16_linear`` / ``glm5_bf16_linear``: qualified 0-ULP BF16 baseline
    (``qwen35_bf16_linear_forward`` / ``glm5_bf16_linear_forward``)
  - ``cublas_bf16_linear``: native cuBLAS BF16 baseline (``torch.nn.functional.linear``)
  - ``oss_deepgemm_fp8_linear``: OSS DeepGEMM FP8 baseline (``deep_gemm.per_token_cast_to_fp8``
    + ``deep_gemm.fp8_gemm_nt``)

Importing this module is strictly CPU-only and never imports ``torch`` or CUDA.
"""
from __future__ import annotations

import math
import statistics
from typing import Any, Iterable, Sequence

from ._bases import LinearCtx, Unsupported, randn_bf16
from ._input_cache import load_or_build_cached_dict, streaming_numerical_metrics
from .contract import positive

FP8_BLOCK_SIZE: int = 128
FP8_LINEAR_CANDIDATE: str = "qwen35_fp8_linear"
FP8_LINEAR_CANDIDATE_UE8M0: str = "qwen35_fp8_linear_ue8m0"
FP8_LINEAR_CANDIDATE_FP32SCALE: str = "qwen35_fp8_linear_fp32scale"
FP8_LINEAR_BF16_INVARIANT: str = "qwen35_bf16_linear"
FP8_LINEAR_GLM5_CANDIDATE: str = "glm5_fp8_linear"
FP8_LINEAR_GLM5_BF16_INVARIANT: str = "glm5_bf16_linear"
FP8_LINEAR_CUBLAS_BF16: str = "cublas_bf16_linear"
FP8_LINEAR_OSS_DEEPGEMM: str = "oss_deepgemm_fp8_linear"

FP8_LINEAR_PROVIDERS: tuple[str, ...] = (
    FP8_LINEAR_CANDIDATE,
    FP8_LINEAR_BF16_INVARIANT,
    FP8_LINEAR_CUBLAS_BF16,
    FP8_LINEAR_OSS_DEEPGEMM,
)

FP8_LINEAR_GLM5_PROVIDERS: tuple[str, ...] = (
    FP8_LINEAR_GLM5_CANDIDATE,
    FP8_LINEAR_GLM5_BF16_INVARIANT,
    FP8_LINEAR_CUBLAS_BF16,
    FP8_LINEAR_OSS_DEEPGEMM,
)

FP8_LINEAR_ALL_PROVIDERS: tuple[str, ...] = (
    FP8_LINEAR_CANDIDATE,
    FP8_LINEAR_CANDIDATE_UE8M0,
    FP8_LINEAR_CANDIDATE_FP32SCALE,
    FP8_LINEAR_BF16_INVARIANT,
    FP8_LINEAR_GLM5_CANDIDATE,
    FP8_LINEAR_GLM5_BF16_INVARIANT,
    FP8_LINEAR_CUBLAS_BF16,
    FP8_LINEAR_OSS_DEEPGEMM,
)

FP8_LINEAR_MODES: tuple[str, ...] = ("F_inference", "F_training", "F+B")
FP8_LINEAR_DEFAULT_MODES: tuple[str, ...] = ("F_inference",)

# Standard M grid covering decode (M=1, 7, 17, 65), +1 alignment boundaries (129, 513, 1025),
# and dense prefill (4096).
FP8_LINEAR_M_GRID: tuple[int, ...] = (1, 7, 17, 65, 129, 513, 1025, 4096)
FP8_LINEAR_DECODE_MAX_M: int = 128
FP8_LINEAR_CHUNK_ROWS: int = 1 << 24

_FP8_COMMON = "invariant_kernel.kernels.common.fp8"
_Q35_LINEAR = "invariant_kernel.kernels.qwen35.linear"
_Q35_LINEAR_SM100 = "invariant_kernel.kernels.qwen35.linear_sm100"
_GLM5_MODELING = "invariant_kernel.integrations.transformers.glm5.modeling"
_SM100_CORE = "invariant_kernel.kernels.common.linear.sm100_core"
_CONTROLLED_LINEAR = "invariant_kernel.integrations.transformers.controlled_linear"

# Real Qwen3.5-35B-A3B FP8-eligible linear matrix shapes (out_features N, in_features K).
# All satisfy DeepGEMM SM100 FP8 W8A8 eligibility (K % 128 == 0 and N >= 64 and N % 64 == 0).
FP8_LINEAR_SHAPES: dict[str, dict[str, Any]] = {
    "qkv_proj": {
        "n": 9216,
        "k": 2048,
        "count": 10,
        "training": False,
        "bf16_candidate_supported": False,
        "gdn_only": False,
        "role": "rollout packed full-attention QKV (q+gate 8192 + k 512 + v 512; 128-row aligned)",
        "bf16_candidate_reason": (
            "qwen35_bf16_linear_forward rejects packed (9216, 2048); BF16 rollout uses native cuBLAS "
            "and HF runs split (8192, 512, 512)"
        ),
        "sources": [
            "src/invariant_kernel/integrations/vllm/qwen3_5/modeling.py (QKVParallelLinear 9216x2048)",
            "src/invariant_kernel/kernels/common/fp8/linear.py (sm100_fp8_linear_eligible)",
        ],
    },
    "q_proj": {
        "n": 8192,
        "k": 2048,
        "count": 10,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "full-attention q_proj (16 heads x (256 Q + 256 gate))",
        "sources": [
            "src/invariant_kernel/kernels/qwen35/moe_fp8.py (_FP8_TEXT_LINEAR_LEAVES: self_attn.q_proj)",
            "src/invariant_kernel/kernels/qwen35/linear.py ((8192, 2048))",
        ],
    },
    "k_or_v_proj": {
        "n": 512,
        "k": 2048,
        "count": 20,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "full-attention k_proj / v_proj (2 KV heads x 256)",
        "sources": [
            "src/invariant_kernel/kernels/qwen35/moe_fp8.py (_FP8_TEXT_LINEAR_LEAVES: self_attn.k_proj, v_proj)",
            "src/invariant_kernel/kernels/qwen35/linear.py ((512, 2048))",
        ],
    },
    "o_proj": {
        "n": 2048,
        "k": 4096,
        "count": 10,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "full-attention output projection (16 heads x 256 -> 2048)",
        "sources": [
            "src/invariant_kernel/kernels/qwen35/moe_fp8.py (_FP8_TEXT_LINEAR_LEAVES: self_attn.o_proj)",
            "src/invariant_kernel/kernels/qwen35/linear.py ((2048, 4096))",
        ],
    },
    "shared_up_or_gate": {
        "n": 512,
        "k": 2048,
        "count": 80,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "MoE shared_expert gate_proj and up_proj (40 layers x 2)",
        "sources": [
            "src/invariant_kernel/kernels/qwen35/moe_fp8.py (_FP8_TEXT_LINEAR_LEAVES: shared_expert.gate_proj, up_proj)",
            "src/invariant_kernel/kernels/qwen35/linear.py ((512, 2048))",
        ],
    },
    "shared_down": {
        "n": 2048,
        "k": 512,
        "count": 40,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "MoE shared_expert down_proj (40 layers)",
        "sources": [
            "src/invariant_kernel/kernels/qwen35/moe_fp8.py (_FP8_TEXT_LINEAR_LEAVES: shared_expert.down_proj)",
            "src/invariant_kernel/kernels/qwen35/linear.py ((2048, 512))",
        ],
    },
}

# Optional GDN FP8-eligible linear shapes (enabled via include_gdn=True).
# GDN in_proj_a / in_proj_b (32, 2048) are ineligible (N < 64) and stay BF16.
FP8_GDN_LINEAR_SHAPES: dict[str, dict[str, Any]] = {
    "gdn_in_proj_qkv": {
        "n": 8192,
        "k": 2048,
        "count": 30,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": True,
        "role": "GDN in_proj_qkv (30 linear_attn layers; opt-in via include_gdn)",
        "sources": [
            "src/invariant_kernel/kernels/qwen35/moe_fp8.py (_FP8_GDN_LINEAR_LEAVES: linear_attn.in_proj_qkv)",
            "src/invariant_kernel/kernels/qwen35/linear.py ((8192, 2048))",
        ],
    },
    "gdn_in_proj_z": {
        "n": 4096,
        "k": 2048,
        "count": 30,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": True,
        "role": "GDN in_proj_z (30 linear_attn layers; opt-in via include_gdn)",
        "sources": [
            "src/invariant_kernel/kernels/qwen35/moe_fp8.py (_FP8_GDN_LINEAR_LEAVES: linear_attn.in_proj_z)",
            "src/invariant_kernel/kernels/qwen35/linear.py ((4096, 2048))",
        ],
    },
    "gdn_out_proj": {
        "n": 2048,
        "k": 4096,
        "count": 30,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": True,
        "role": "GDN out_proj (30 linear_attn layers; opt-in via include_gdn)",
        "sources": [
            "src/invariant_kernel/kernels/qwen35/moe_fp8.py (_FP8_GDN_LINEAR_LEAVES: linear_attn.out_proj)",
            "src/invariant_kernel/kernels/qwen35/linear.py ((2048, 4096))",
        ],
    },
}


# Real GLM-5.3 (744B MoE + MLA + DSA) FP8-eligible linear matrix shapes (out_features N, in_features K).
# Matches `_FP8_LINEAR_SUFFIXES` in `integrations/transformers/glm5/modeling.py` and TP=8 rollout shards.
GLM5_FP8_LINEAR_SHAPES: dict[str, dict[str, Any]] = {
    "q_a_proj": {
        "n": 2048,
        "k": 6144,
        "count": 78,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "MLA q_a_proj (hidden 6144 -> q_lora_rank 2048; replicated across TP=8)",
        "sources": [
            "src/invariant_kernel/integrations/transformers/glm5/modeling.py (_FP8_LINEAR_SUFFIXES: .self_attn.q_a_proj)",
            "src/invariant_kernel/integrations/vllm/glm5/attention.py (q_a_proj 2048x6144)",
        ],
    },
    "q_b_proj": {
        "n": 16384,
        "k": 2048,
        "count": 78,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "MLA q_b_proj full actor (q_lora_rank 2048 -> 64 heads x 256)",
        "sources": [
            "src/invariant_kernel/integrations/transformers/glm5/modeling.py (_FP8_LINEAR_SUFFIXES: .self_attn.q_b_proj)",
        ],
    },
    "q_b_proj_tp8": {
        "n": 2048,
        "k": 2048,
        "count": 78,
        "training": False,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "MLA q_b_proj TP=8 rollout shard (2048 -> 8 local heads x 256)",
        "sources": [
            "src/invariant_kernel/integrations/vllm/glm5/attention.py (ColumnParallel q_b_proj TP=8)",
        ],
    },
    "o_proj": {
        "n": 6144,
        "k": 16384,
        "count": 78,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "MLA o_proj full actor (64 heads x 256 -> 6144; 8-leaf TP tree)",
        "sources": [
            "src/invariant_kernel/integrations/transformers/glm5/modeling.py (_FP8_LINEAR_SUFFIXES: .self_attn.o_proj)",
        ],
    },
    "o_proj_tp8": {
        "n": 6144,
        "k": 2048,
        "count": 78,
        "training": False,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "MLA o_proj TP=8 rollout local shard (8 heads x 256 -> 6144)",
        "sources": [
            "src/invariant_kernel/integrations/vllm/glm5/attention.py (RowParallel o_proj TP=8)",
        ],
    },
    "dense_gate_or_up": {
        "n": 12288,
        "k": 6144,
        "count": 6,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "dense MLP gate_proj / up_proj (3 dense layers x 2)",
        "sources": [
            "src/invariant_kernel/integrations/transformers/glm5/modeling.py (_FP8_LINEAR_SUFFIXES: .mlp.gate_proj, .mlp.up_proj)",
        ],
    },
    "dense_down": {
        "n": 6144,
        "k": 12288,
        "count": 3,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "dense MLP down_proj (3 dense layers)",
        "sources": [
            "src/invariant_kernel/integrations/transformers/glm5/modeling.py (_FP8_LINEAR_SUFFIXES: .mlp.down_proj)",
        ],
    },
    "shared_gate_or_up": {
        "n": 2048,
        "k": 6144,
        "count": 150,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "MoE shared_experts gate_proj / up_proj (75 sparse layers x 2)",
        "sources": [
            "src/invariant_kernel/integrations/transformers/glm5/modeling.py (_FP8_LINEAR_SUFFIXES: .mlp.shared_experts.gate_proj, up_proj)",
        ],
    },
    "shared_down": {
        "n": 6144,
        "k": 2048,
        "count": 75,
        "training": True,
        "bf16_candidate_supported": True,
        "gdn_only": False,
        "role": "MoE shared_experts down_proj (75 sparse layers)",
        "sources": [
            "src/invariant_kernel/integrations/transformers/glm5/modeling.py (_FP8_LINEAR_SUFFIXES: .mlp.shared_experts.down_proj)",
        ],
    },
}

FP8_LINEAR_MODEL_SHAPES: dict[str, dict[str, dict[str, Any]]] = {
    "qwen35": FP8_LINEAR_SHAPES,
    "glm5": GLM5_FP8_LINEAR_SHAPES,
}

FP8_LINEAR_MODEL_PROVIDERS: dict[str, tuple[str, ...]] = {
    "qwen35": FP8_LINEAR_PROVIDERS,
    "glm5": FP8_LINEAR_GLM5_PROVIDERS,
}


def get_linear_shapes(*, model: str = "qwen35", include_gdn: bool = False) -> dict[str, dict[str, Any]]:
    """Return the active FP8 linear shape table for ``model`` (CPU-only)."""
    if model not in FP8_LINEAR_MODEL_SHAPES:
        raise ValueError(
            f"unknown fp8_linear model {model!r}; valid={sorted(FP8_LINEAR_MODEL_SHAPES)}"
        )
    shapes = dict(FP8_LINEAR_MODEL_SHAPES[model])
    if model == "qwen35" and include_gdn:
        shapes.update(FP8_GDN_LINEAR_SHAPES)
    return shapes


def is_shape_fp8_eligible(n: int, k: int) -> bool:
    """Pure-Python mirror of ``sm100_fp8_linear_eligible(k, n)`` without importing torch."""
    return k > 0 and n > 0 and k % FP8_BLOCK_SIZE == 0 and n >= 64 and n % 64 == 0


def provider_modules(provider: str, case: dict[str, Any]) -> tuple[str, ...]:
    """Return modules executed by ``provider`` for source pinning / provenance."""
    mode = case.get("mode", "F_inference")
    training = mode != "F_inference"
    if provider in (
        FP8_LINEAR_CANDIDATE,
        FP8_LINEAR_CANDIDATE_UE8M0,
        FP8_LINEAR_CANDIDATE_FP32SCALE,
        FP8_LINEAR_GLM5_CANDIDATE,
    ):
        return (f"{_FP8_COMMON}.linear", f"{_FP8_COMMON}.quant", "deep_gemm")
    if provider == FP8_LINEAR_BF16_INVARIANT:
        wrapper = (_CONTROLLED_LINEAR,) if training else ()
        return (_Q35_LINEAR, _Q35_LINEAR_SM100, _SM100_CORE, *wrapper, "deep_gemm")
    if provider == FP8_LINEAR_GLM5_BF16_INVARIANT:
        wrapper = (_CONTROLLED_LINEAR,) if training else ()
        return (_GLM5_MODELING, *wrapper, "deep_gemm")
    if provider == FP8_LINEAR_CUBLAS_BF16:
        wrapper = (_CONTROLLED_LINEAR,) if training else ()
        return ("torch.nn.functional", *wrapper)
    if provider == FP8_LINEAR_OSS_DEEPGEMM:
        return ("deep_gemm",)
    raise ValueError(f"unknown fp8_linear provider {provider!r}")


def fp8_linear_cell_id(case: dict[str, Any]) -> str:
    """Stable identifier for one FP8 linear benchmark case."""
    model = case.get("model", "qwen35")
    scale_slug = "ue8m0" if case.get("use_ue8m0", True) else "fp32s"
    mode_slug = {"F_inference": "finf", "F_training": "ftrain", "F+B": "fb"}[case["mode"]]
    return f"{model}-fp8-linear-{case['instance']}-{mode_slug}-m{case['m']}-{scale_slug}"


def build_cases(
    *,
    model: str = "qwen35",
    instances: Sequence[str] | None = None,
    m_values: Sequence[int] | None = None,
    modes: Sequence[str] = FP8_LINEAR_DEFAULT_MODES,
    use_ue8m0_values: Sequence[bool] = (True,),
    include_gdn: bool = False,
    providers: Sequence[str] | None = None,
) -> list[dict[str, Any]]:
    """Build and validate the FP8 linear benchmark matrix for ``model`` (CPU-only)."""
    all_shapes = get_linear_shapes(model=model, include_gdn=include_gdn)
    active_instances = tuple(all_shapes.keys()) if instances is None else tuple(instances)
    unknown_inst = set(active_instances) - set(all_shapes)
    if unknown_inst:
        raise ValueError(
            f"unknown fp8_linear instance(s) {sorted(unknown_inst)!r}; "
            f"valid={sorted(all_shapes)}"
        )

    active_m = FP8_LINEAR_M_GRID if m_values is None else tuple(int(m) for m in m_values)
    for m in active_m:
        positive(m, "m")

    active_modes = tuple(modes)
    unknown_modes = set(active_modes) - set(FP8_LINEAR_MODES)
    if unknown_modes:
        raise ValueError(f"unknown fp8_linear mode(s) {sorted(unknown_modes)!r}")

    active_ue8m0 = tuple(bool(v) for v in use_ue8m0_values)
    if not active_ue8m0:
        raise ValueError("use_ue8m0_values must be non-empty")

    active_providers = FP8_LINEAR_MODEL_PROVIDERS[model] if providers is None else tuple(providers)
    unknown_prov = set(active_providers) - set(FP8_LINEAR_ALL_PROVIDERS)
    if unknown_prov:
        raise ValueError(f"unknown fp8_linear provider(s) {sorted(unknown_prov)!r}")

    cases: list[dict[str, Any]] = []
    for mode in active_modes:
        for inst in active_instances:
            shape = all_shapes[inst]
            n, k = int(shape["n"]), int(shape["k"])
            if not is_shape_fp8_eligible(n, k):
                raise ValueError(f"shape {inst} ({n}, {k}) is not FP8 W8A8 eligible")
            for use_ue8m0 in active_ue8m0:
                for m in active_m:
                    phase = "decode" if m <= FP8_LINEAR_DECODE_MAX_M else "prefill"
                    case = {
                        "family": "fp8_linear",
                        "model": model,
                        "instance": inst,
                        "n": n,
                        "k": k,
                        "m": m,
                        "length": 1 if phase == "decode" else m,
                        "concurrency": m if phase == "decode" else 1,
                        "phase": phase,
                        "mode": mode,
                        "use_ue8m0": use_ue8m0,
                        "scale_format": "ue8m0" if use_ue8m0 else "fp32",
                        "providers": list(active_providers),
                        "bf16_candidate_supported": bool(shape["bf16_candidate_supported"]),
                        "gdn_only": bool(shape["gdn_only"]),
                        "count": int(shape["count"]),
                        "role": shape["role"],
                    }
                    case["cell_id"] = fp8_linear_cell_id(case)
                    cases.append(case)
    return cases


def list_cases(**kwargs: Any) -> list[dict[str, Any]]:
    """CPU-only dry-run helper returning lightweight descriptors for each planned case."""
    return [
        {
            "cell_id": c["cell_id"],
            "instance": c["instance"],
            "n": c["n"],
            "k": c["k"],
            "m": c["m"],
            "phase": c["phase"],
            "mode": c["mode"],
            "scale_format": c["scale_format"],
            "providers": list(c["providers"]),
            "bf16_candidate_supported": c["bf16_candidate_supported"],
        }
        for c in build_cases(**kwargs)
    ]


def format_cases_summary(cases: Sequence[dict[str, Any]]) -> str:
    """Format a compact human-readable matrix & provider summary (CPU-only)."""
    instances = list(dict.fromkeys((c["instance"], c["n"], c["k"], c["count"]) for c in cases))
    m_vals = list(dict.fromkeys(c["m"] for c in cases))
    modes = list(dict.fromkeys(c["mode"] for c in cases))
    scales = list(dict.fromkeys(c["scale_format"] for c in cases))
    provs = list(dict.fromkeys(p for c in cases for p in c.get("providers", ())))
    lines = [
        f"[fp8_linear] {len(cases)} cases | modes={modes} | scales={scales} | M={m_vals}",
        f"  providers ({len(provs)}): {', '.join(provs)}",
        "  shapes:",
    ]
    for inst, n, k, cnt in instances:
        lines.append(f"    - {inst:18s} N={n:5d} K={k:4d} (layers/sites={cnt})")
    return "\n".join(lines)


# --------------------------------------------------------------------------- GPU inputs & timing
def _generate_fp8_linear_base_tensors(torch: Any, m: int, n: int, k: int, seed: int, need_dy: bool) -> dict[str, Any]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = randn_bf16((m, k), 1.0, g, chunk_rows=FP8_LINEAR_CHUNK_ROWS)
    weight = randn_bf16((n, k), k**-0.5, g, chunk_rows=FP8_LINEAR_CHUNK_ROWS)
    payload: dict[str, Any] = {"x": x, "weight": weight}
    if need_dy:
        payload["dy"] = randn_bf16((m, n), 1.0, g, chunk_rows=FP8_LINEAR_CHUNK_ROWS)
    return payload


def make_fp8_linear_inputs(case: dict[str, Any], seed: int = 42) -> dict[str, Any]:
    """Build or mmap-load deterministic host tensors via ``_input_cache.py``."""
    import torch

    m, n, k = int(case["m"]), int(case["n"]), int(case["k"])
    mode = case["mode"]
    need_dy = mode == "F+B"
    stem = f"fp8_linear_inputs_v1_M{m}_N{n}_K{k}_dy{int(need_dy)}_s{seed}"
    req = ("x", "weight", "dy") if need_dy else ("x", "weight")
    base = load_or_build_cached_dict(
        torch,
        stem,
        lambda: _generate_fp8_linear_base_tensors(torch, m, n, k, seed, need_dy),
        required_keys=req,
        mmap=True,
    )
    inputs: dict[str, Any] = {
        "x": base["x"],
        "weight": base["weight"].float() if mode != "F_inference" else base["weight"],
    }
    if need_dy:
        inputs["dy"] = base["dy"]
    return inputs


def _resolve_use_ue8m0(provider: str, case: dict[str, Any]) -> bool:
    if provider == FP8_LINEAR_CANDIDATE_UE8M0:
        return True
    if provider == FP8_LINEAR_CANDIDATE_FP32SCALE:
        return False
    return bool(case.get("use_ue8m0", True))


def bind_fp8_linear(
    provider: str,
    case: dict[str, Any],
    inputs: dict[str, Any],
    route: dict[str, Any] | None = None,
):
    """Bind one FP8/BF16 linear provider to device inputs; returns zero-arg callable."""
    import torch

    if route is None:
        route = {}
    mode = case["mode"]
    x = inputs["x"]
    weight = inputs["weight"]
    dy = inputs.get("dy")
    m, k = int(x.shape[0]), int(x.shape[1])
    n = int(weight.shape[0])
    use_ue8m0 = _resolve_use_ue8m0(provider, case)

    if provider in (
        FP8_LINEAR_CANDIDATE,
        FP8_LINEAR_CANDIDATE_UE8M0,
        FP8_LINEAR_CANDIDATE_FP32SCALE,
        FP8_LINEAR_GLM5_CANDIDATE,
    ):
        if not use_ue8m0:
            raise Unsupported(
                "SM100 DeepGEMM FP8 W8A8 requires UE8M0 hardware scales (use_ue8m0=True)"
            )
        from invariant_kernel.kernels.common.fp8.linear import (
            sm100_fp8_linear_autograd,
            sm100_fp8_linear_forward,
        )
        from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128

        if mode == "F_inference":
            w_fp8, w_scale = fp8_quantize_weight_128x128(
                weight, use_ue8m0=use_ue8m0, round_bf16=True, transform_for_deepgemm=True
            )
            run = lambda: (sm100_fp8_linear_forward(x, w_fp8, w_scale, use_ue8m0=use_ue8m0),)
            call = "sm100_fp8_linear_forward"
        elif mode == "F_training":
            run = lambda: (sm100_fp8_linear_autograd(x, weight, use_ue8m0=use_ue8m0),)
            call = "sm100_fp8_linear_autograd (F_training)"
        else:
            def run():
                x_req = x.detach().requires_grad_(True)
                w_req = weight.detach().requires_grad_(True)
                with torch.enable_grad():
                    y = sm100_fp8_linear_autograd(x_req, w_req, use_ue8m0=use_ue8m0)
                    dx, dw = torch.autograd.grad(y, (x_req, w_req), dy)
                return (y.detach(), dx.detach(), dw.detach())

            call = "sm100_fp8_linear_autograd (F+B, STE BF16 backward)"

        route.update(
            provider=provider,
            call=call,
            configuration={
                "n": n,
                "k": k,
                "m": m,
                "mode": mode,
                "use_ue8m0": use_ue8m0,
                "weight_quant": "pre-quantized 128x128" if mode == "F_inference" else "per-call 128x128",
            },
        )
        return run

    if provider == FP8_LINEAR_BF16_INVARIANT:
        from invariant_kernel.integrations.transformers import controlled_linear
        from invariant_kernel.kernels.qwen35.linear import (
            QWEN35_BF16_LINEAR_SHAPES,
            qwen35_bf16_linear_forward,
        )

        if (n, k) not in QWEN35_BF16_LINEAR_SHAPES:
            raise Unsupported(
                f"qwen35_bf16_linear_forward does not accept shape ({n}, {k}); "
                "BF16 Qwen3.5 uses split (8192, 512, 512) or cuBLAS"
            )
        if mode == "F_inference":
            run = lambda: (qwen35_bf16_linear_forward(x, weight),)
            call = "qwen35_bf16_linear_forward"
        elif mode == "F_training":
            fn_cls = controlled_linear.ControlledLinear
            run = lambda: (fn_cls.forward(LinearCtx(), x, weight, qwen35_bf16_linear_forward, False),)
            call = "ControlledLinear.forward(qwen35_bf16_linear_forward)"
        else:
            fn_cls = controlled_linear.ControlledLinear

            def run():
                ctx = LinearCtx()
                y = fn_cls.forward(ctx, x, weight, qwen35_bf16_linear_forward, False)
                dx, dw = fn_cls.backward(ctx, dy)[:2]
                return (y, dx, dw)

            call = "ControlledLinear(qwen35_bf16_linear_forward, F+B)"

        route.update(
            provider=provider,
            call=call,
            configuration={"n": n, "k": k, "m": m, "mode": mode, "dtype": "bfloat16"},
        )
        return run

    if provider == FP8_LINEAR_GLM5_BF16_INVARIANT:
        from invariant_kernel.integrations.transformers import controlled_linear
        from invariant_kernel.integrations.transformers.glm5.modeling import (
            glm5_bf16_linear_forward,
        )

        if mode == "F_inference":
            run = lambda: (glm5_bf16_linear_forward(x, weight),)
            call = "glm5_bf16_linear_forward"
        elif mode == "F_training":
            fn_cls = controlled_linear.ControlledLinear
            run = lambda: (fn_cls.forward(LinearCtx(), x, weight, glm5_bf16_linear_forward, False),)
            call = "ControlledLinear.forward(glm5_bf16_linear_forward)"
        else:
            fn_cls = controlled_linear.ControlledLinear

            def run():
                ctx = LinearCtx()
                y = fn_cls.forward(ctx, x, weight, glm5_bf16_linear_forward, False)
                dx, dw = fn_cls.backward(ctx, dy)[:2]
                return (y, dx, dw)

            call = "ControlledLinear(glm5_bf16_linear_forward, F+B)"

        route.update(
            provider=provider,
            call=call,
            configuration={"n": n, "k": k, "m": m, "mode": mode, "dtype": "bfloat16"},
        )
        return run

    if provider == FP8_LINEAR_CUBLAS_BF16:
        from invariant_kernel.integrations.transformers import controlled_linear

        if mode == "F_inference":
            run = lambda: (torch.nn.functional.linear(x, weight),)
            call = "torch.nn.functional.linear (cuBLAS BF16)"
        elif mode == "F_training":
            fn_cls = controlled_linear.ControlledLinear
            run = lambda: (fn_cls.forward(LinearCtx(), x, weight, torch.nn.functional.linear, False),)
            call = "ControlledLinear.forward(cuBLAS BF16)"
        else:
            fn_cls = controlled_linear.ControlledLinear

            def run():
                ctx = LinearCtx()
                y = fn_cls.forward(ctx, x, weight, torch.nn.functional.linear, False)
                dx, dw = fn_cls.backward(ctx, dy)[:2]
                return (y, dx, dw)

            call = "ControlledLinear(cuBLAS BF16, F+B)"

        route.update(
            provider=provider,
            call=call,
            configuration={"n": n, "k": k, "m": m, "mode": mode, "dtype": "bfloat16"},
        )
        return run

    if provider == FP8_LINEAR_OSS_DEEPGEMM:
        if not use_ue8m0:
            raise Unsupported(
                "OSS DeepGEMM FP8 W8A8 on SM100 requires UE8M0 scales (use_ue8m0=True)"
            )
        try:
            import deep_gemm
            from vllm.model_executor.layers.quantization.utils.fp8_utils import (
                per_token_group_quant_fp8_packed_for_deepgemm,
            )
        except ImportError as exc:
            raise Unsupported(f"vllm/deep_gemm production FP8 quant unavailable: {exc}") from exc

        for attr in ("per_block_cast_to_fp8", "transform_sf_into_required_layout", "fp8_gemm_nt"):
            if not hasattr(deep_gemm, attr):
                raise Unsupported(f"installed deep_gemm lacks {attr}")

        try:
            from veomni.ops.kernels.moe_experts.shared.deepgemm_fp8 import (
                quantize_weights as veomni_quantize_weights,
            )
        except ImportError:
            veomni_quantize_weights = None

        use_veomni_wq = veomni_quantize_weights is not None and (n % FP8_BLOCK_SIZE == 0)

        def _prep_w(w_src):
            w_bf16 = w_src if w_src.dtype is torch.bfloat16 else w_src.to(torch.bfloat16)
            if use_veomni_wq:
                wq3, ws3, _, _ = veomni_quantize_weights(
                    w_bf16.unsqueeze(0),
                    use_ue8m0=use_ue8m0,
                    store_normal=True,
                    store_transpose=False,
                    round_bf16=False,
                )
                wq = wq3.squeeze(0)
                ws = ws3.squeeze(0)
            else:
                wq, ws = deep_gemm.per_block_cast_to_fp8(w_bf16, use_ue8m0=use_ue8m0)
            ws_req = deep_gemm.transform_sf_into_required_layout(
                ws.contiguous(),
                mn=n,
                k=k,
                recipe=(1, FP8_BLOCK_SIZE, FP8_BLOCK_SIZE),
                num_groups=None,
                is_sfa=False,
                disable_ue8m0_cast=not use_ue8m0,
            )
            return wq.contiguous(), ws_req

        def _oss_fwd(x_in, wq, ws):
            xq, xs_req = per_token_group_quant_fp8_packed_for_deepgemm(x_in, FP8_BLOCK_SIZE)
            out = torch.empty((x_in.shape[0], n), dtype=torch.bfloat16, device=x_in.device)
            deep_gemm.fp8_gemm_nt(
                (xq, xs_req),
                (wq, ws),
                out,
                compiled_dims="nk",
                disable_ue8m0_cast=False,
            )
            return out

        wq_label = (
            "veomni.quantize_weights" if use_veomni_wq else "deep_gemm.per_block_cast_to_fp8"
        )
        if mode == "F_inference":
            wq0, ws0 = _prep_w(weight)
            run = lambda: (_oss_fwd(x, wq0, ws0),)
            call = "vllm.per_token_group_quant_fp8_packed_for_deepgemm + deep_gemm.fp8_gemm_nt"
        elif mode == "F_training":
            def run():
                wq, ws = _prep_w(weight)
                return (_oss_fwd(x, wq, ws),)

            call = (
                f"{wq_label} + deep_gemm.transform_sf + "
                "vllm.per_token_group_quant_fp8_packed_for_deepgemm + deep_gemm.fp8_gemm_nt"
            )
        else:
            def run():
                wq, ws = _prep_w(weight)
                y = _oss_fwd(x, wq, ws)
                w_bf16 = weight.to(torch.bfloat16)
                dx = torch.mm(dy, w_bf16)
                dw = torch.mm(dy.t(), x).to(weight.dtype)
                return (y, dx, dw)

            call = f"{wq_label} + deep_gemm.fp8_gemm_nt + STE BF16 backward (F+B)"

        route.update(
            provider=provider,
            call=call,
            configuration={
                "n": n,
                "k": k,
                "m": m,
                "mode": mode,
                "use_ue8m0": use_ue8m0,
                "deep_gemm_version": getattr(deep_gemm, "__version__", "unknown"),
            },
        )
        return run

    raise Unsupported(f"unknown fp8_linear provider {provider!r}")


def measure_latency_us(
    fn,
    *,
    warmup: int = 5,
    iters: int = 20,
    flush_l2: bool = True,
    l2_flush_bytes: int = 256 << 20,
) -> dict[str, Any]:
    """Measure GPU latency in microseconds using CUDA events (with optional L2 eviction sweep)."""
    import torch

    flush_buf = (
        torch.empty(l2_flush_bytes // 4, dtype=torch.int32, device="cuda")
        if flush_l2 and l2_flush_bytes > 0
        else None
    )
    for _ in range(warmup):
        if flush_buf is not None:
            flush_buf.zero_()
        fn()
    torch.cuda.synchronize()

    samples_us: list[float] = []
    start = torch.cuda.Event(enable_timing=True)
    end = torch.cuda.Event(enable_timing=True)
    for _ in range(iters):
        if flush_buf is not None:
            flush_buf.zero_()
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        samples_us.append(float(start.elapsed_time(end) * 1000.0))

    ordered = sorted(samples_us)
    p90_idx = min(len(ordered) - 1, int(math.ceil(0.9 * len(ordered))) - 1)
    return {
        "median_us": float(statistics.median(ordered)),
        "mean_us": float(statistics.fmean(ordered)),
        "min_us": float(ordered[0]),
        "p90_us": float(ordered[p90_idx]),
        "iters": len(ordered),
        "flush_l2": bool(flush_buf is not None),
    }


def compute_fidelity_vs_bf16(actual: Any, ref_bf16: Any) -> dict[str, Any]:
    """Full-population FP64 fidelity metrics vs BF16 reference, including SQNR (dB) and relative L2."""
    import torch

    metrics = streaming_numerical_metrics(actual, ref_bf16)
    err_sq = float(
        (actual.detach().to(torch.float64) - ref_bf16.detach().to(torch.float64))
        .square()
        .sum()
        .item()
    )
    ref_sq = float(metrics["expected_l2"]) ** 2
    rel_l2 = math.sqrt(err_sq / ref_sq) if ref_sq > 0.0 else (0.0 if err_sq == 0.0 else math.inf)
    if err_sq == 0.0:
        sqnr_db: float | None = float("inf")
    elif ref_sq == 0.0:
        sqnr_db = 0.0
    else:
        sqnr_db = 10.0 * math.log10(ref_sq / err_sq)
    return {
        "mae": metrics["mae"],
        "max_abs": metrics["max_abs"],
        "cosine": metrics["cosine"],
        "rel_l2": None if not math.isfinite(rel_l2) else rel_l2,
        "sqnr_db": None if (sqnr_db is None or not math.isfinite(sqnr_db)) else sqnr_db,
        "finite": metrics["finite"],
        "count": metrics["count"],
    }


def check_0ulp_invariance(
    *,
    model: str = "qwen35",
    instances: Sequence[str] | None = None,
    m_values: Sequence[int] | None = None,
    use_ue8m0: bool = True,
    include_gdn: bool = False,
    check_packed_qkv: bool | None = None,
    check_cudagraph: bool = True,
    seed: int = 42,
    device: str = "cuda",
) -> dict[str, Any]:
    """Verify 0-ULP batch/position, packed-vs-split QKV (Qwen3.5), and CUDA Graph replay invariance."""
    import torch
    from invariant_kernel.kernels.common.fp8.linear import sm100_fp8_linear_forward
    from invariant_kernel.kernels.common.fp8.quant import fp8_quantize_weight_128x128

    shapes = get_linear_shapes(model=model, include_gdn=include_gdn)
    active_instances = tuple(shapes.keys()) if instances is None else tuple(instances)
    active_m = FP8_LINEAR_M_GRID if m_values is None else tuple(int(m) for m in m_values)
    max_m = max(active_m)
    dev = torch.device(device)
    if check_packed_qkv is None:
        check_packed_qkv = model == "qwen35"

    per_instance: dict[str, dict[str, Any]] = {}
    all_passed = True

    with torch.inference_mode():
        for idx, inst in enumerate(active_instances):
            n, k = int(shapes[inst]["n"]), int(shapes[inst]["k"])
            g = torch.Generator(device="cpu").manual_seed(seed + idx * 101)
            w = randn_bf16((n, k), k**-0.5, g, chunk_rows=FP8_LINEAR_CHUNK_ROWS).to(dev)
            x_full = randn_bf16((max_m, k), 1.0, g, chunk_rows=FP8_LINEAR_CHUNK_ROWS).to(dev)
            w_fp8, w_scale = fp8_quantize_weight_128x128(w, use_ue8m0=use_ue8m0)

            ref_m1 = sm100_fp8_linear_forward(x_full[:1], w_fp8, w_scale, use_ue8m0=use_ue8m0)
            prefix_k = min(7, max_m)
            ref_prefix = sm100_fp8_linear_forward(x_full[:prefix_k], w_fp8, w_scale, use_ue8m0=use_ue8m0)

            row0_mismatches: dict[str, int] = {}
            prefix_mismatches: dict[str, int] = {}
            for m in active_m:
                out = sm100_fp8_linear_forward(x_full[:m], w_fp8, w_scale, use_ue8m0=use_ue8m0)
                diff0 = int((out[:1].view(torch.uint16) != ref_m1.view(torch.uint16)).sum().item())
                row0_mismatches[str(m)] = diff0
                if diff0 != 0:
                    all_passed = False
                if m >= prefix_k:
                    diff_p = int(
                        (out[:prefix_k].view(torch.uint16) != ref_prefix.view(torch.uint16)).sum().item()
                    )
                    prefix_mismatches[str(m)] = diff_p
                    if diff_p != 0:
                        all_passed = False

            graph_mismatches: int | None = None
            if check_cudagraph:
                gm = min(17, max_m)
                gx = x_full[:gm].contiguous()
                static_out = torch.empty((gm, n), dtype=torch.bfloat16, device=dev)
                for _ in range(3):
                    sm100_fp8_linear_forward(gx, w_fp8, w_scale, use_ue8m0=use_ue8m0, out=static_out)
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    sm100_fp8_linear_forward(gx, w_fp8, w_scale, use_ue8m0=use_ue8m0, out=static_out)
                static_out.zero_()
                graph.replay()
                ref_g = sm100_fp8_linear_forward(gx, w_fp8, w_scale, use_ue8m0=use_ue8m0)
                graph_mismatches = int(
                    (static_out.view(torch.uint16) != ref_g.view(torch.uint16)).sum().item()
                )
                if graph_mismatches != 0:
                    all_passed = False

            per_instance[inst] = {
                "shape": [n, k],
                "row0_mismatches": row0_mismatches,
                "prefix_mismatches": prefix_mismatches,
                "cudagraph_mismatches": graph_mismatches,
                "passed": (
                    all(v == 0 for v in row0_mismatches.values())
                    and all(v == 0 for v in prefix_mismatches.values())
                    and (graph_mismatches in (None, 0))
                ),
            }

        packed_qkv_mismatches: int | None = None
        if check_packed_qkv:
            g = torch.Generator(device="cpu").manual_seed(seed + 999)
            wq = randn_bf16((8192, 2048), 2048**-0.5, g).to(dev)
            wk = randn_bf16((512, 2048), 2048**-0.5, g).to(dev)
            wv = randn_bf16((512, 2048), 2048**-0.5, g).to(dev)
            w_cat = torch.cat([wq, wk, wv], dim=0).contiguous()
            wcat_q, wcat_s = fp8_quantize_weight_128x128(w_cat, use_ue8m0=use_ue8m0)
            wq_q, wq_s = fp8_quantize_weight_128x128(wq, use_ue8m0=use_ue8m0)
            wk_q, wk_s = fp8_quantize_weight_128x128(wk, use_ue8m0=use_ue8m0)
            wv_q, wv_s = fp8_quantize_weight_128x128(wv, use_ue8m0=use_ue8m0)
            xq = randn_bf16((129, 2048), 1.0, g).to(dev)
            out_cat = sm100_fp8_linear_forward(xq, wcat_q, wcat_s, use_ue8m0=use_ue8m0)
            out_split = torch.cat(
                [
                    sm100_fp8_linear_forward(xq, wq_q, wq_s, use_ue8m0=use_ue8m0),
                    sm100_fp8_linear_forward(xq, wk_q, wk_s, use_ue8m0=use_ue8m0),
                    sm100_fp8_linear_forward(xq, wv_q, wv_s, use_ue8m0=use_ue8m0),
                ],
                dim=-1,
            )
            packed_qkv_mismatches = int(
                (out_cat.view(torch.uint16) != out_split.view(torch.uint16)).sum().item()
            )
            if packed_qkv_mismatches != 0:
                all_passed = False

    return {
        "family": "fp8_linear",
        "use_ue8m0": use_ue8m0,
        "m_values": list(active_m),
        "per_instance": per_instance,
        "packed_qkv_vs_split_mismatches": packed_qkv_mismatches,
        "passed": all_passed,
    }


def _safe_ratio(num: float | None, den: float | None) -> float | None:
    if num is None or den is None or den <= 0.0:
        return None
    return float(num) / float(den)


def run_linear_benchmark(
    *,
    model: str = "qwen35",
    cases: Sequence[dict[str, Any]] | None = None,
    instances: Sequence[str] | None = None,
    m_values: Sequence[int] | None = None,
    modes: Sequence[str] = FP8_LINEAR_DEFAULT_MODES,
    use_ue8m0_values: Sequence[bool] = (True,),
    include_gdn: bool = False,
    providers: Sequence[str] | None = None,
    warmup: int = 5,
    iters: int = 20,
    seed: int = 42,
    run_0ulp: bool = True,
) -> dict[str, Any]:
    """Execute the SM100 FP8 W8A8 linear latency, fidelity, and 0-ULP benchmark for ``model``."""
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA GPU required to run fp8_linear benchmark")

    active_cases = (
        list(cases)
        if cases is not None
        else build_cases(
            model=model,
            instances=instances,
            m_values=m_values,
            modes=modes,
            use_ue8m0_values=use_ue8m0_values,
            include_gdn=include_gdn,
            providers=providers,
        )
    )
    active_model = active_cases[0].get("model", model) if active_cases else model

    zero_ulp_reports: list[dict[str, Any]] = []
    if run_0ulp:
        seen_scales = list(dict.fromkeys(bool(c["use_ue8m0"]) for c in active_cases))
        seen_instances = list(dict.fromkeys(c["instance"] for c in active_cases))
        seen_m = list(dict.fromkeys(int(c["m"]) for c in active_cases))
        for flag in seen_scales:
            zero_ulp_reports.append(
                check_0ulp_invariance(
                    model=active_model,
                    instances=seen_instances,
                    m_values=seen_m,
                    use_ue8m0=flag,
                    include_gdn=include_gdn,
                    seed=seed,
                )
            )

    results: list[dict[str, Any]] = []
    dev = torch.device("cuda")
    for case in active_cases:
        host_inputs = make_fp8_linear_inputs(case, seed=seed)
        dev_inputs = {k: v.to(dev) for k, v in host_inputs.items()}
        flush_l2 = case["phase"] != "decode"
        flops = 2.0 * case["m"] * case["n"] * case["k"] * (3.0 if case["mode"] == "F+B" else 1.0)

        provider_results: dict[str, dict[str, Any]] = {}
        ref_outputs: tuple[Any, ...] | None = None
        cand_outputs_map: dict[str, tuple[Any, ...]] = {}

        # Run cuBLAS BF16 first when present so every provider can report fidelity vs BF16.
        ordered_provs: list[str] = list(case["providers"])
        if FP8_LINEAR_CUBLAS_BF16 in ordered_provs:
            ordered_provs.remove(FP8_LINEAR_CUBLAS_BF16)
            ordered_provs.insert(0, FP8_LINEAR_CUBLAS_BF16)

        for prov in ordered_provs:
            route: dict[str, Any] = {}
            try:
                fn = bind_fp8_linear(prov, case, dev_inputs, route)
                with torch.inference_mode(case["mode"] == "F_inference"):
                    outs = fn()
                    torch.cuda.synchronize()
                    timing = measure_latency_us(fn, warmup=warmup, iters=iters, flush_l2=flush_l2)
                if prov == FP8_LINEAR_CUBLAS_BF16:
                    ref_outputs = tuple(t.detach().clone() for t in outs)
                else:
                    cand_outputs_map[prov] = tuple(t.detach().clone() for t in outs)
                tflops = (flops / (timing["median_us"] * 1e-6)) / 1e12 if timing["median_us"] > 0 else None
                provider_results[prov] = {
                    "status": "measured",
                    "timing": timing,
                    "tflops": tflops,
                    "route": route,
                }
            except Unsupported as exc:
                provider_results[prov] = {
                    "status": "unsupported",
                    "reason": str(exc),
                    "route": route,
                }

        if ref_outputs is not None:
            out_names = ("y", "dx", "dw") if case["mode"] == "F+B" else ("y",)
            for prov, outs in cand_outputs_map.items():
                if len(outs) == len(ref_outputs):
                    provider_results[prov]["fidelity_vs_cublas_bf16"] = {
                        name: compute_fidelity_vs_bf16(a, b)
                        for name, a, b in zip(out_names, outs, ref_outputs)
                    }

        def _med(p: str) -> float | None:
            rec = provider_results.get(p)
            if rec and rec.get("status") == "measured":
                return rec["timing"]["median_us"]
            return None

        case_model = case.get("model", active_model)
        cand_prov = FP8_LINEAR_GLM5_CANDIDATE if case_model == "glm5" else FP8_LINEAR_CANDIDATE
        bf16_prov = FP8_LINEAR_GLM5_BF16_INVARIANT if case_model == "glm5" else FP8_LINEAR_BF16_INVARIANT
        fp8_us = _med(cand_prov)
        bf16_inv_us = _med(bf16_prov)
        cublas_us = _med(FP8_LINEAR_CUBLAS_BF16)
        oss_dg_us = _med(FP8_LINEAR_OSS_DEEPGEMM)

        results.append(
            {
                "case": case,
                "providers": provider_results,
                "ratios": {
                    f"fp8_over_{case_model}_bf16": _safe_ratio(fp8_us, bf16_inv_us),
                    "fp8_over_cublas_bf16": _safe_ratio(fp8_us, cublas_us),
                    "fp8_over_oss_deepgemm_fp8": _safe_ratio(fp8_us, oss_dg_us),
                    f"speedup_vs_{case_model}_bf16": _safe_ratio(bf16_inv_us, fp8_us),
                    "speedup_vs_cublas_bf16": _safe_ratio(cublas_us, fp8_us),
                },
            }
        )

    return {
        "family": "fp8_linear",
        "model": active_model,
        "device": torch.cuda.get_device_name(0),
        "capability": list(torch.cuda.get_device_capability(0)),
        "zero_ulp": zero_ulp_reports,
        "results": results,
    }


__all__ = [
    "FP8_BLOCK_SIZE",
    "FP8_GDN_LINEAR_SHAPES",
    "FP8_LINEAR_ALL_PROVIDERS",
    "FP8_LINEAR_BF16_INVARIANT",
    "FP8_LINEAR_CANDIDATE",
    "FP8_LINEAR_CANDIDATE_FP32SCALE",
    "FP8_LINEAR_CANDIDATE_UE8M0",
    "FP8_LINEAR_CUBLAS_BF16",
    "FP8_LINEAR_DEFAULT_MODES",
    "FP8_LINEAR_GLM5_BF16_INVARIANT",
    "FP8_LINEAR_GLM5_CANDIDATE",
    "FP8_LINEAR_GLM5_PROVIDERS",
    "FP8_LINEAR_M_GRID",
    "FP8_LINEAR_MODEL_PROVIDERS",
    "FP8_LINEAR_MODEL_SHAPES",
    "FP8_LINEAR_MODES",
    "FP8_LINEAR_OSS_DEEPGEMM",
    "FP8_LINEAR_PROVIDERS",
    "FP8_LINEAR_SHAPES",
    "GLM5_FP8_LINEAR_SHAPES",
    "bind_fp8_linear",
    "build_cases",
    "check_0ulp_invariance",
    "compute_fidelity_vs_bf16",
    "format_cases_summary",
    "fp8_linear_cell_id",
    "get_linear_shapes",
    "is_shape_fp8_eligible",
    "list_cases",
    "make_fp8_linear_inputs",
    "measure_latency_us",
    "provider_modules",
    "run_linear_benchmark",
]
