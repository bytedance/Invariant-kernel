# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Gemma 4 26B-A4B leaf families: fused_add_norm, gated_gelu, rope, moe_route.

Each family owns its Gemma 4 shapes, matrix/cell IDs, deterministic CPU inputs,
provider adapters, CUDA Graph safe resets for in-place baselines, fidelity
thresholds, and campaign report descriptions.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

import inspect
import math
from pathlib import Path

from . import contract
from ._bases import Unsupported
from .contract import (
    CONCURRENCIES,
    MODES,
    PREFILL_LENGTHS,
    TRAINING_MODES,
    _MODE_SLUG,
    case_rows,
    positive,
    resource_estimate,
    rounds_for,
)

EPS = 1e-6
GEMMA4_H = 2816
GEMMA4_MLP_I = 2112
GEMMA4_E = 128
GEMMA4_K = 8

_SLUG = {
    "fused_add_norm": "addnorm",
    "gated_gelu": "geglu",
    "rope": "rope",
    "moe_route": "route",
}

_G4_RMS = "invariant_kernel.kernels.gemma4.rms_norm"
_G4_GELU = "invariant_kernel.kernels.gemma4.gated_gelu"
_G4_ROPE = "invariant_kernel.kernels.gemma4.rope.rope"
_G4_ROPE_CACHED = "invariant_kernel.kernels.gemma4.rope.cached_pair"
_G4_ROPE_DIRECT = "invariant_kernel.kernels.gemma4.rope.direct"
_G4_ROUTER_PROJ = "invariant_kernel.kernels.gemma4.moe.router_projection"
_G4_ROUTING = "invariant_kernel.kernels.gemma4.moe.routing"
_G4_ROUTER_GRAD_KERN = "invariant_kernel.kernels.gemma4.moe.router_gradient"
_G4_ROUTER_INV = "invariant_kernel.integrations.transformers.gemma4.invariant_router"
_G4_ROUTER_STABLE = "invariant_kernel.integrations.transformers.gemma4.stable_router_gradient"

_LIGER_ADD_NORM = "liger_kernel.ops.fused_add_rms_norm"
_LIGER_RMS = "liger_kernel.ops.rms_norm"
_LIGER_GEGLU = "liger_kernel.ops.geglu"
_LIGER_ROPE = "liger_kernel.ops.rope"
_QUACK_TOPK = "quack.topk"
_QUACK_RMS = "quack.rmsnorm"
_QUACK_ROPE = "quack.rotary"

QUACK_TOPK_BASELINE = "quack_topk"
QUACK_ADD_NORM_BASELINE = "quack_add_norm"
QUACK_ROPE_BASELINE = "quack_rope"
MOE_ROUTE_BASELINES = ("torch_gemma4_route", QUACK_TOPK_BASELINE)
FUSED_ADD_NORM_BASELINES = ("liger_add_norm", QUACK_ADD_NORM_BASELINE)
ROPE_BASELINES = ("liger_rope", QUACK_ROPE_BASELINE)
MOE_ROUTE_BASELINE_SLUG = {
    "torch_gemma4_route": "torch",
    QUACK_TOPK_BASELINE: "quack",
    "gemma4_moe_route": "self",
}
_QUACK_ROPE_MAX_DENSE_SEQLEN = 524280  # 65535 * 8 (QuACK RotaryKernel tiler_mn[0]=8 for dim in {256, 512})
_QUACK_ROPE_VARLEN_SEG = 262144

_NO_TRAIN_ADD_NORM = (
    "post-attention / MoE-tail region fusion is rollout inference-only "
    "(kernels/gemma4/rms_norm.py)"
)
_NO_TRAIN_ROPE_ROLLOUT = (
    "cached-pair RoPE is the vLLM rollout inference path; training uses direct RoPE"
)
_NO_INF_ROPE_TRAIN = (
    "direct RoPE is the HF/FSDP training path; rollout uses cached-pair RoPE"
)
_NO_BWD_ROUTER_PROJ = (
    "router projection backward is plain torch.mm (transformers/gemma4/invariant_router.py), "
    "not an invariant kernel"
)

FUSED_ADD_NORM_SHAPES = {
    "post_attention": {
        "width": GEMMA4_H,
        "rows_per_token": 1,
        "count": 30,
        "modes": ("F_inference",),
        "na": {m: _NO_TRAIN_ADD_NORM for m in TRAINING_MODES},
        "sources": [
            "models/gemma4_26b_a4b/contract.py:23-24 (hidden_size=2816, text_layers=30)",
            "kernels/gemma4/rms_norm.py (gemma4_26b_a4b_post_attention_region_forward)",
        ],
    },
    "moe_tail": {
        "width": GEMMA4_H,
        "rows_per_token": 1,
        "count": 30,
        "modes": ("F_inference",),
        "na": {m: _NO_TRAIN_ADD_NORM for m in TRAINING_MODES},
        "sources": [
            "models/gemma4_26b_a4b/contract.py:23-24 (hidden_size=2816, text_layers=30)",
            "kernels/gemma4/rms_norm.py (gemma4_26b_a4b_moe_tail_forward)",
        ],
    },
}

GATED_GELU_SHAPES = {
    "dense_mlp": {
        "width": GEMMA4_MLP_I,
        "rows_per_token": 1,
        "count": 30,
        "modes": MODES,
        "sources": [
            "modeling_gemma4_text.py:317 (dense MLP intermediate_size=2112)",
            "kernels/gemma4/gated_gelu.py (_B200GatedGELU)",
        ],
    },
}

ROPE_SHAPES = {
    "sliding_rollout": {
        "width": 256,
        "rows_per_token": 1,
        "q_heads": 16,
        "kv_heads": 8,
        "rotary_dim": 256,
        "partial": 1.0,
        "base": 10000.0,
        "count": 25,
        "modes": ("F_inference",),
        "na": {m: _NO_TRAIN_ROPE_ROLLOUT for m in TRAINING_MODES},
        "sources": [
            "models/gemma4_26b_a4b/contract.py:41 (sliding_layers=25); head_dim=256, Q=16, KV=8, theta=10000",
            "kernels/gemma4/rope/cached_pair.py (gemma4_rope_cached_pair)",
        ],
    },
    "global_rollout": {
        "width": 512,
        "rows_per_token": 1,
        "q_heads": 16,
        "kv_heads": 2,
        "rotary_dim": 128,
        "partial": 0.25,
        "base": 1000000.0,
        "count": 5,
        "modes": ("F_inference",),
        "na": {m: _NO_TRAIN_ROPE_ROLLOUT for m in TRAINING_MODES},
        "sources": [
            "models/gemma4_26b_a4b/contract.py:41 (global_layers=5); head_dim=512, Q=16, KV=2, proportional partial=0.25, theta=1e6",
            "kernels/gemma4/rope/cached_pair.py (gemma4_rope_cached_pair)",
        ],
    },
    "sliding_train": {
        "width": 256,
        "rows_per_token": 1,
        "q_heads": 16,
        "kv_heads": 8,
        "rotary_dim": 256,
        "partial": 1.0,
        "base": 10000.0,
        "count": 25,
        "modes": TRAINING_MODES,
        "na": {"F_inference": _NO_INF_ROPE_TRAIN},
        "sources": [
            "models/gemma4_26b_a4b/contract.py:41 (sliding_layers=25); head_dim=256, Q=16, KV=8, theta=10000",
            "kernels/gemma4/rope/direct.py (_DirectRoPE / gemma4_rope_direct)",
        ],
    },
    "global_train": {
        "width": 512,
        "rows_per_token": 1,
        "q_heads": 16,
        "kv_heads": 2,
        "rotary_dim": 128,
        "partial": 0.25,
        "base": 1000000.0,
        "count": 5,
        "modes": TRAINING_MODES,
        "na": {"F_inference": _NO_INF_ROPE_TRAIN},
        "sources": [
            "models/gemma4_26b_a4b/contract.py:41 (global_layers=5); head_dim=512, Q=16, KV=2, proportional partial=0.25, theta=1e6",
            "kernels/gemma4/rope/direct.py (_DirectRoPE / gemma4_rope_direct)",
        ],
    },
}

MOE_ROUTE_SHAPES = {
    "projection": {
        "width": GEMMA4_H,
        "rows_per_token": 1,
        "count": 30,
        "modes": ("F_inference", "F_training"),
        "na": {m: _NO_BWD_ROUTER_PROJ for m in ("B", "F+B")},
        "sources": [
            "models/gemma4_26b_a4b/contract.py:23-26 (hidden_size=2816, experts=128, text_layers=30)",
            "kernels/gemma4/moe/router_projection.py (gemma4_26b_a4b_router_projection_forward)",
        ],
    },
    "topk": {
        "width": GEMMA4_E,
        "rows_per_token": 1,
        "count": 30,
        "modes": MODES,
        "sources": [
            "models/gemma4_26b_a4b/contract.py:24-27 (experts=128, top_k=8, text_layers=30)",
            "kernels/gemma4/moe/routing.py (gemma4_26b_a4b_routing_forward)",
            "transformers/gemma4/stable_router_gradient.py (_StableInvariantRouteWeights)",
        ],
    },
}

FAMILIES = {
    "fused_add_norm": {
        "priority": "P1",
        "candidate": "gemma4_fused_add_norm",
        "baseline": "liger_add_norm",
        "shapes": FUSED_ADD_NORM_SHAPES,
    },
    "gated_gelu": {
        "priority": "P1",
        "candidate": "gemma4_gated_gelu",
        "baseline": "liger_geglu",
        "shapes": GATED_GELU_SHAPES,
    },
    "rope": {
        "priority": "P1",
        "candidate": "gemma4_rope",
        "baseline": "liger_rope",
        "shapes": ROPE_SHAPES,
    },
    "moe_route": {
        "priority": "P1",
        "candidate": "gemma4_moe_route",
        "baseline": "torch_gemma4_route",
        "shapes": MOE_ROUTE_SHAPES,
    },
}

CONTROLS = {
    family: tuple(
        {
            "tag": tag,
            "control": control,
            "mode": mode,
            "instance": instance,
            "n": n,
            "phase": phase,
        }
        for tag, control, mode, instance, n, phase in rows
    )
    for family, rows in {
        "fused_add_norm": (
            ("aa", "aa", "F_inference", "post_attention", 1024, "prefill"),
            ("2x", "known_2x", "F_inference", "moe_tail", 65536, "prefill"),
            ("aa", "aa", "F_inference", "post_attention", 1, "decode"),
            ("2x", "known_2x", "F_inference", "post_attention", 16384, "prefill"),
        ),
        "gated_gelu": (
            ("aa", "aa", "F_inference", "dense_mlp", 1024, "prefill"),
            ("aa", "aa", "F+B", "dense_mlp", 1024, "prefill"),
            ("2x", "known_2x", "F_inference", "dense_mlp", 65536, "prefill"),
            ("2x", "known_2x", "F+B", "dense_mlp", 65536, "prefill"),
            ("aa", "aa", "F_inference", "dense_mlp", 1, "decode"),
            ("2x", "known_2x", "F_inference", "dense_mlp", 16384, "prefill"),
        ),
        "rope": (
            ("aa", "aa", "F_inference", "sliding_rollout", 1024, "prefill"),
            ("2x", "known_2x", "F_inference", "sliding_rollout", 65536, "prefill"),
            ("aa", "aa", "F_inference", "global_rollout", 1, "decode"),
            ("2x", "known_2x", "F_inference", "sliding_rollout", 16384, "prefill"),
            ("aa", "aa", "F+B", "sliding_train", 1024, "prefill"),
            ("2x", "known_2x", "F+B", "global_train", 16384, "prefill"),
        ),
        "moe_route": (
            ("aa", "aa", "F_inference", "projection", 1024, "prefill"),
            ("2x", "known_2x", "F_inference", "projection", 65536, "prefill"),
            ("aa", "aa", "F_inference", "projection", 1, "decode"),
            ("2x", "known_2x", "F_inference", "topk", 16384, "prefill"),
            ("aa", "aa", "F+B", "topk", 1024, "prefill"),
            ("2x", "known_2x", "F+B", "topk", 65536, "prefill"),
        ),
    }.items()
}


def _find_shape(instance):
    for family, spec in FAMILIES.items():
        if instance in spec["shapes"]:
            return family, spec["shapes"][instance]
    return None, None


# --------------------------------------------------------------------------- matrix & contract
def allowed_moe_route_baselines(instance):
    return MOE_ROUTE_BASELINES if instance == "topk" else ("torch_gemma4_route",)


def default_moe_route_baseline(instance):
    return QUACK_TOPK_BASELINE if instance == "topk" else "torch_gemma4_route"


def baseline_of(c, m):
    family = c["family"]
    provider = m["arms"]["baseline"]["provider"]
    if family == "moe_route":
        return provider if provider in allowed_moe_route_baselines(c["instance"]) else None
    if family == "fused_add_norm":
        return provider if provider in FUSED_ADD_NORM_BASELINES else None
    if family == "rope":
        return provider if provider in ROPE_BASELINES else None
    return FAMILIES[family]["baseline"]


def leaf_cell_id(family, cell):
    axis = "all" if cell.get("scope") == "all" else (
        cell["length"] if cell["phase"] == "prefill" else cell["concurrency"]
    )
    head = (
        f"gemma4-{_SLUG[family]}-{cell['instance']}-"
        f"{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
    )
    if cell.get("support") == "not_applicable":
        return head + "-na"
    if family == "moe_route" and cell.get("baseline") == QUACK_TOPK_BASELINE:
        return f"{head}-{MOE_ROUTE_BASELINE_SLUG[QUACK_TOPK_BASELINE]}"
    if family == "fused_add_norm" and cell.get("baseline") == QUACK_ADD_NORM_BASELINE:
        return f"{head}-quack"
    if family == "rope" and cell.get("baseline") == QUACK_ROPE_BASELINE:
        return f"{head}-quack"
    return head


def leaf_cells(family, *, phase, mode=None, lengths=None, concurrencies=None, baselines=None):
    if phase not in ("prefill", "decode"):
        raise ValueError("unknown phase")
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    spec = FAMILIES[family]
    allowed_family_baselines = {
        "moe_route": MOE_ROUTE_BASELINES,
        "fused_add_norm": FUSED_ADD_NORM_BASELINES,
        "rope": ROPE_BASELINES,
    }.get(family, (spec["baseline"],))
    if baselines is not None:
        if set(baselines) - set(allowed_family_baselines):
            raise ValueError(f"unknown {family} baseline {baselines!r}")
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    concurrencies = CONCURRENCIES if concurrencies is None else concurrencies
    modes = [mode] if mode else [
        x for x in MODES if phase == "prefill" or x not in TRAINING_MODES
    ]
    for name, shape in spec["shapes"].items():
        for md in modes:
            base = {
                "family": family,
                "model": "gemma4",
                "phase": phase,
                "mode": md,
                "instance": name,
                "width": shape["width"],
                "rows_per_token": shape["rows_per_token"],
                "kv_length": None,
                "window": None,
                "priority": spec["priority"],
                "candidate": spec["candidate"],
            }
            if md not in shape["modes"]:
                n, b = (PREFILL_LENGTHS[0], 1) if phase == "prefill" else (1, CONCURRENCIES[0])
                rows = n * b * shape["rows_per_token"]
                axis_label = "lengths" if phase == "prefill" else "concurrencies"
                cell = {
                    **base,
                    "baseline": None,
                    "length": n,
                    "concurrency": b,
                    "rows": rows,
                    "rounds": rounds_for(rows),
                    "support": "not_applicable",
                    "scope": "all",
                    "axis": "all",
                    "na_kind": "no_call_site",
                    "reason": f"all {axis_label}: {shape['na'][md]}",
                    "resource_review": False,
                }
                cell["cell_id"] = leaf_cell_id(family, cell)
                yield cell
                continue
            if baselines is None:
                active_baselines = (
                    (default_moe_route_baseline(name),) if family == "moe_route" else (spec["baseline"],)
                )
            elif family == "moe_route":
                active_baselines = tuple(bp for bp in allowed_moe_route_baselines(name) if bp in baselines)
            else:
                active_baselines = tuple(bp for bp in allowed_family_baselines if bp in baselines)
            points = [(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]
            for b_prov in active_baselines:
                for n, b in points:
                    positive(n, "length")
                    positive(b, "concurrency")
                    cell = {
                        **base,
                        "baseline": b_prov,
                        "length": n,
                        "concurrency": b,
                        "support": "runtime_probe_required",
                    }
                    cell["rows"] = case_rows(cell)
                    cell["rounds"] = rounds_for(cell["rows"])
                    cell["cell_id"] = leaf_cell_id(family, cell)
                    cell["resource_review"] = (
                        resource_estimate(cell)["lower_bound_bytes"] > contract.RESOURCE_REVIEW_BYTES
                    )
                    yield cell


def validate_case(c, m=None):
    family = c["family"]
    spec = FAMILIES[family]
    shape = spec["shapes"].get(c.get("instance"))
    if shape is None or (c["width"], c.get("rows_per_token", 1)) != (
        shape["width"], shape["rows_per_token"]
    ):
        raise ValueError(
            f"{family} instance/width/rows_per_token must match gemma4_leaves.FAMILIES"
        )
    if c["mode"] not in shape["modes"]:
        raise ValueError(
            f"{family}/{c['instance']}: mode {c['mode']} is not_applicable ({shape['na'][c['mode']]})"
        )
    if c["mode"] in TRAINING_MODES and c["phase"] != "prefill":
        raise ValueError(f"{c['mode']} is a training mode: no decode phase")
    if "kv_length" in c or "routing" in c:
        raise ValueError(f"{family} cases do not carry kv_length or routing")
    if m is not None and m["arms"]["candidate"]["provider"] != spec["candidate"]:
        raise ValueError(
            f"candidate provider {m['arms']['candidate']['provider']!r} is invalid for gemma4/{family}"
        )


def output_names(case):
    family = case["family"]
    mode = case.get("mode", "F_inference")
    inst = case.get("instance")
    if family == "fused_add_norm":
        if inst == "post_attention":
            return ("residual", "dense_in", "router_in", "expert_in")
        return ("y",)
    if family == "gated_gelu":
        return {
            "F_inference": ("y",),
            "F_training": ("y",),
            "B": ("dgate", "dup"),
            "F+B": ("y", "dgate", "dup"),
        }[mode]
    if family == "rope":
        return {
            "F_inference": ("oq", "ok"),
            "F_training": ("oq", "ok"),
            "B": ("dq", "dk"),
            "F+B": ("oq", "ok", "dq", "dk"),
        }[mode]
    if family == "moe_route":
        if inst == "projection":
            return ("logits",)
        return {
            "F_inference": ("weights", "ids"),
            "F_training": ("weights", "ids"),
            "B": ("dlogits", "dscale"),
            "F+B": ("weights", "ids", "dlogits", "dscale"),
        }[mode]
    raise KeyError(family)


def expected_outputs(case, provider=None):
    del provider
    family = case["family"]
    rows = case_rows(case)
    names = output_names(case)
    if family == "fused_add_norm":
        shapes = {n: ([rows, GEMMA4_H], "torch.bfloat16") for n in names}
    elif family == "gated_gelu":
        shapes = {n: ([rows, GEMMA4_MLP_I], "torch.bfloat16") for n in names}
    elif family == "rope":
        shape = ROPE_SHAPES[case["instance"]]
        qh, kh, dim = shape["q_heads"], shape["kv_heads"], shape["width"]
        prefix = [rows] if case["mode"] == "F_inference" else [1, rows]
        shapes = {
            "oq": ([*prefix, qh, dim], "torch.bfloat16"),
            "ok": ([*prefix, kh, dim], "torch.bfloat16"),
            "dq": ([*prefix, qh, dim], "torch.bfloat16"),
            "dk": ([*prefix, kh, dim], "torch.bfloat16"),
        }
    elif family == "moe_route":
        shapes = {
            "logits": ([rows, GEMMA4_E], "torch.float32"),
            "weights": ([rows, GEMMA4_K], "torch.float32"),
            "ids": ([rows, GEMMA4_K], "torch.int32"),
            "dlogits": ([rows, GEMMA4_E], "torch.float32"),
            "dscale": ([GEMMA4_E], "torch.bfloat16"),
        }
    else:
        raise KeyError(family)
    return [{"shape": shapes[n][0], "dtype": shapes[n][1]} for n in names]


def fidelity(cell):
    family = cell["family"]
    if family == "fused_add_norm":
        return {"mae": 5e-3, "cosine": 0.999}
    if family == "gated_gelu":
        return {"mae": 5e-3, "cosine": 0.999}
    if family == "rope":
        return {"mae": 5e-3, "cosine": 0.999}
    if family == "moe_route":
        if cell.get("instance") == "projection":
            return {"mae": 1e-2, "cosine": 0.9999}
        rows = case_rows(cell)
        names = output_names(cell)
        out_mae = {}
        out_cos = {}
        if "ids" in names:
            out_mae["ids"] = 0.0
            out_cos["ids"] = 1.0
        if "dlogits" in names:
            out_mae["dlogits"] = 1e-3
            out_cos["dlogits"] = 0.9999
        if "dscale" in names:
            # Candidate sums BF16 terms in compensated FP32 (FP64-accurate); native PyTorch
            # BF16 scatter_add_ partial sums grow as O(sqrt(rows)), widening BF16 ULP and
            # causing O(rows) MAE and O(rows) cosine deficit above 16K rows.
            out_mae["dscale"] = max(5e-3, 2e-3 * math.sqrt(rows), 1.5e-5 * rows)
            out_cos["dscale"] = 0.999 if rows <= 16384 else 1.0 - 1e-7 * rows
        return {
            "mae": 1e-4,
            "cosine": 0.9999,
            "output_mae": out_mae,
            "output_cosine": out_cos,
        }
    raise KeyError(family)


def manifest_fidelity(cell, m):
    m["fidelity"] = fidelity(cell)


def resource_parts(cell, dims=None):
    del dims
    family = cell["family"]
    rows = case_rows(cell)
    mode = cell.get("mode", "F_inference")
    inst = cell.get("instance")
    if family == "fused_add_norm":
        act = rows * GEMMA4_H * 2
        if inst == "post_attention":
            return {"inputs_2_weights_4": 2 * act + 4 * GEMMA4_H * 2, "outputs_4_plus_intermediates": 6 * act}
        return {"inputs_3_weights_3": 3 * act + 3 * GEMMA4_H * 2, "outputs_plus_intermediates": 4 * act}
    if family == "gated_gelu":
        act = rows * GEMMA4_MLP_I * 2
        parts = {"gate_up": 2 * act}
        if mode in ("F_inference", "F_training", "F+B"):
            parts["output"] = act
        if mode in ("B", "F+B"):
            parts.update(dy_dgate_dup=3 * act, reset_copies=2 * act)
        return parts
    if family == "rope":
        shape = ROPE_SHAPES[inst]
        q_bytes = rows * shape["q_heads"] * shape["width"] * 2
        k_bytes = rows * shape["kv_heads"] * shape["width"] * 2
        qk = q_bytes + k_bytes
        parts = {"q_k_cos_sin": qk + 2 * rows * shape["width"] * 2}
        if mode in ("F_inference", "F_training", "F+B"):
            parts["oq_ok"] = qk
        if mode in ("B", "F+B"):
            parts.update(dq_dk_in_out=2 * qk, reset_work=2 * qk)
        return parts
    if family == "moe_route":
        if inst == "projection":
            return {
                "x_bf16": rows * GEMMA4_H * 2,
                "weight_bf16": GEMMA4_E * GEMMA4_H * 2,
                "logits_fp32": rows * GEMMA4_E * 4,
            }
        parts = {"logits_fp32": rows * GEMMA4_E * 4, "scale_bf16": GEMMA4_E * 2, "weights_ids": rows * GEMMA4_K * 8}
        if mode in ("B", "F+B"):
            parts.update(dweights=rows * GEMMA4_K * 4, dlogits=rows * GEMMA4_E * 4)
        return parts
    raise KeyError(family)


def template(family, *, mode=None, instance=None, model="gemma4"):
    from .__main__ import skeleton

    spec = FAMILIES[family]
    instance = instance or next(iter(spec["shapes"]))
    shape = spec["shapes"][instance]
    mode = mode or shape["modes"][0]
    baseline = default_moe_route_baseline(instance) if family == "moe_route" else spec["baseline"]
    m = skeleton(
        {
            "model": model,
            "family": family,
            "phase": "prefill",
            "mode": mode,
            "length": 1024,
            "concurrency": 1,
            "width": shape["width"],
            "rows_per_token": shape["rows_per_token"],
            "instance": instance,
            "priority": spec["priority"],
        },
        (spec["candidate"], baseline),
    )
    m["fidelity"] = fidelity({**m["case"], "rows": 1024 * shape["rows_per_token"]})
    return m


# --------------------------------------------------------------------------- provider modules
def provider_modules(provider, case):
    prov = provider.removesuffix("_twice")
    family = case.get("family")
    mode = case.get("mode", "F_inference")
    inst = case.get("instance")
    if family == "fused_add_norm":
        if prov == QUACK_ADD_NORM_BASELINE:
            return (_QUACK_RMS,)
        return (_LIGER_ADD_NORM, _LIGER_RMS) if prov == "liger_add_norm" else (_G4_RMS,)
    if family == "gated_gelu":
        return (_LIGER_GEGLU,) if prov == "liger_geglu" else (_G4_GELU,)
    if family == "rope":
        if prov == "liger_rope":
            return (_LIGER_ROPE,)
        if prov == QUACK_ROPE_BASELINE:
            return (_QUACK_ROPE,)
        if mode == "F_inference":
            return (_G4_ROPE_CACHED, _G4_ROPE)
        return (_G4_ROPE_DIRECT, _G4_ROPE)
    if family == "moe_route":
        if prov == "torch_gemma4_route":
            return ("torch",)
        if prov == QUACK_TOPK_BASELINE:
            return (_QUACK_TOPK,)
        if inst == "projection":
            return (_G4_ROUTER_PROJ,)
        if inst == "topk":
            if mode == "F_inference" or mode == "F_training":
                return (_G4_ROUTING,)
            return (_G4_ROUTER_STABLE, _G4_ROUTER_INV, _G4_ROUTER_GRAD_KERN, _G4_ROUTING)
        # Missing instance (e.g. campaign check_envs): return all relevant modules for this mode.
        if mode in ("B", "F+B"):
            return (_G4_ROUTER_STABLE, _G4_ROUTER_INV, _G4_ROUTER_GRAD_KERN, _G4_ROUTING)
        return (_G4_ROUTER_PROJ, _G4_ROUTING)
    raise KeyError(family)


# --------------------------------------------------------------------------- inputs & binding
def _randn_bf16(torch, shape, g, scale=1.0, chunk_rows=8192):
    out = torch.empty(shape, dtype=torch.bfloat16)
    for start in range(0, shape[0], chunk_rows):
        stop = min(start + chunk_rows, shape[0])
        block = torch.randn((stop - start, *shape[1:]), generator=g, dtype=torch.float32) * scale
        out[start:stop] = block.to(torch.bfloat16)
    return out


def make_inputs(case, seed):
    import torch
    from .leaves import make_distinct_bf16

    family = case["family"]
    mode = case["mode"]
    inst = case["instance"]
    rows = case_rows(case)
    g = torch.Generator(device="cpu").manual_seed(seed)

    if family == "fused_add_norm":
        w_scale = 0.25
        if inst == "post_attention":
            return {
                "x": _randn_bf16(torch, (rows, GEMMA4_H), g),
                "residual": _randn_bf16(torch, (rows, GEMMA4_H), g),
                "post_w": _randn_bf16(torch, (GEMMA4_H,), g, scale=w_scale) + 1.0,
                "dense_w": _randn_bf16(torch, (GEMMA4_H,), g, scale=w_scale) + 1.0,
                "router_scale": _randn_bf16(torch, (GEMMA4_H,), g, scale=w_scale) + 1.0,
                "expert_w": _randn_bf16(torch, (GEMMA4_H,), g, scale=w_scale) + 1.0,
                "root_size": torch.tensor([GEMMA4_H ** -0.5], dtype=torch.bfloat16),
            }
        return {
            "x": _randn_bf16(torch, (rows, GEMMA4_H), g),
            "moe_x": _randn_bf16(torch, (rows, GEMMA4_H), g),
            "residual": _randn_bf16(torch, (rows, GEMMA4_H), g),
            "dense_w": _randn_bf16(torch, (GEMMA4_H,), g, scale=w_scale) + 1.0,
            "moe_w": _randn_bf16(torch, (GEMMA4_H,), g, scale=w_scale) + 1.0,
            "final_w": _randn_bf16(torch, (GEMMA4_H,), g, scale=w_scale) + 1.0,
            "layer_scalar": torch.tensor([0.875], dtype=torch.bfloat16),
        }

    if family == "gated_gelu":
        inputs = {
            "x": _randn_bf16(torch, (rows, GEMMA4_MLP_I), g),
            "up": _randn_bf16(torch, (rows, GEMMA4_MLP_I), g),
        }
        if mode in ("B", "F+B"):
            inputs["dy"] = _randn_bf16(torch, (rows, GEMMA4_MLP_I), g)
        return inputs

    if family == "rope":
        from invariant_kernel.kernels.gemma4.rope.rope import build_gemma4_rope_cache

        shape = ROPE_SHAPES[inst]
        qh, kh, dim = shape["q_heads"], shape["kv_heads"], shape["width"]
        max_pos = max(rows, 4096)
        cache = build_gemma4_rope_cache(
            head_dim=dim,
            max_position_embeddings=max_pos,
            base=shape["base"],
            partial_rotary_factor=shape["partial"],
            dtype=torch.bfloat16,
        )
        prefix = (rows,) if mode == "F_inference" else (1, rows)
        inputs = {
            "q": _randn_bf16(torch, (*prefix, qh, dim), g),
            "k": _randn_bf16(torch, (*prefix, kh, dim), g),
        }
        if mode == "F_inference":
            inputs["positions"] = torch.arange(rows, dtype=torch.int64)
            inputs["cache"] = cache
        else:
            half = dim // 2
            cos_h = cache[:rows, :half]
            sin_h = cache[:rows, half:]
            inputs["cos"] = torch.cat((cos_h, cos_h), dim=-1).unsqueeze(0).contiguous()
            inputs["sin"] = torch.cat((sin_h, sin_h), dim=-1).unsqueeze(0).contiguous()
            if mode in ("B", "F+B"):
                inputs["dq"] = _randn_bf16(torch, (1, rows, qh, dim), g)
                inputs["dk"] = _randn_bf16(torch, (1, rows, kh, dim), g)
        return inputs

    if family == "moe_route":
        if inst == "projection":
            return {
                "x": _randn_bf16(torch, (rows, GEMMA4_H), g),
                "weight": _randn_bf16(torch, (GEMMA4_E, GEMMA4_H), g, scale=GEMMA4_H ** -0.5),
            }
        logits_fp32 = torch.empty((rows, GEMMA4_E), dtype=torch.float32)
        for start in range(0, rows, 8192):
            stop = min(start + 8192, rows)
            blk = torch.randn((stop - start, GEMMA4_E), generator=g, dtype=torch.float32).to(torch.bfloat16)
            logits_fp32[start:stop] = make_distinct_bf16(torch, blk).float()
        inputs = {
            "logits": logits_fp32,
            "scale": (1.0 + 0.1 * torch.randn((GEMMA4_E,), generator=g, dtype=torch.float32)).to(torch.bfloat16),
        }
        if mode in ("B", "F+B"):
            inputs["dweights"] = torch.randn((rows, GEMMA4_K), generator=g, dtype=torch.float32)
        return inputs

    raise KeyError(family)


class _StandInCtx:
    """Stand-in autograd context so pure CUDA-graph capture works inside torch.inference_mode()."""

    def __init__(self, needs_input_grad):
        self.needs_input_grad = needs_input_grad
        self.saved_tensors = ()

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors

    def mark_non_differentiable(self, *tensors):
        del tensors

    def set_materialize_grads(self, value):
        del value


def _named(modules):
    return {getattr(m, "__name__", f"module{i}"): m for i, m in enumerate(modules)}


def _bind_fused_add_norm(provider, case, named, d, route):
    import torch

    inst = case["instance"]
    if provider == "gemma4_fused_add_norm":
        mod = named[_G4_RMS]
        if inst == "post_attention":
            fn = mod.gemma4_26b_a4b_post_attention_region_forward
            route.update(
                call="gemma4_26b_a4b_post_attention_region_forward",
                workspace_bytes=0,
                configuration={"region": "post_attention", "outputs": 4, "eps": EPS},
            )
            return lambda: tuple(
                fn(d["x"], d["residual"], d["post_w"], d["dense_w"], d["router_scale"], d["expert_w"], d["root_size"], EPS)
            )
        fn = mod.gemma4_26b_a4b_moe_tail_forward
        route.update(
            call="gemma4_26b_a4b_moe_tail_forward",
            workspace_bytes=0,
            configuration={"region": "moe_tail", "outputs": 1, "eps": EPS},
        )
        return lambda: (
            fn(d["x"], d["dense_w"], d["moe_x"], d["moe_w"], d["final_w"], d["residual"], d["layer_scalar"], EPS, EPS, EPS),
        )

    if provider == QUACK_ADD_NORM_BASELINE:
        rms_mod = named.get(_QUACK_RMS, next(iter(named.values())))
        rms_fwd = rms_mod.rmsnorm_fwd
        if not {"residual", "eps", "store_rstd", "weight_offset"} <= set(inspect.signature(rms_fwd).parameters):
            raise Unsupported("QuACK rmsnorm_fwd ABI differs from pinned adapter")
        if inst == "post_attention":
            route.update(
                call="quack.rmsnorm.rmsnorm_fwd + rmsnorm_fwd(residual=) + rmsnorm_fwd(weightless)*root*scale + rmsnorm_fwd",
                workspace_bytes=0,
                configuration={"eps": EPS, "weight_offset": 0.0},
            )

            def run():
                post = rms_fwd(d["x"], d["post_w"], eps=EPS, store_rstd=False, weight_offset=0.0)[0]
                dense_in, rb = rms_fwd(
                    post, d["dense_w"], residual=d["residual"], eps=EPS, store_rstd=False, weight_offset=0.0
                )[:2]
                normed = rms_fwd(rb, None, eps=EPS, store_rstd=False, weight_offset=0.0)[0]
                router_in = (normed * d["root_size"]) * d["router_scale"]
                expert_in = rms_fwd(rb, d["expert_w"], eps=EPS, store_rstd=False, weight_offset=0.0)[0]
                return rb, dense_in, router_in, expert_in

            return run

        route.update(
            call="2x quack.rmsnorm.rmsnorm_fwd + rmsnorm_fwd(residual=) + residual + layer_scalar",
            workspace_bytes=0,
            configuration={"eps": EPS, "weight_offset": 0.0},
        )

        def run():
            nx = rms_fwd(d["x"], d["dense_w"], eps=EPS, store_rstd=False, weight_offset=0.0)[0]
            nz = rms_fwd(d["moe_x"], d["moe_w"], eps=EPS, store_rstd=False, weight_offset=0.0)[0]
            nf = rms_fwd(nx, d["final_w"], residual=nz, eps=EPS, store_rstd=False, weight_offset=0.0)[0]
            return ((nf + d["residual"]) * d["layer_scalar"],)

        return run

    add_mod = named[_LIGER_ADD_NORM]
    rms_mod = named[_LIGER_RMS]
    add_fwd = add_mod.fused_add_rms_norm_forward
    rms_fwd = rms_mod.rms_norm_forward
    if list(inspect.signature(add_fwd).parameters)[:6] != ["X", "R", "W", "eps", "offset", "casting_mode"]:
        from .moe import Unsupported

        raise Unsupported("Liger fused_add_rms_norm_forward ABI differs from pinned adapter")
    if list(inspect.signature(rms_fwd).parameters) != ["X", "W", "eps", "offset", "casting_mode", "row_mode"]:
        from .moe import Unsupported

        raise Unsupported("Liger rms_norm_forward ABI differs from pinned adapter")

    if inst == "post_attention":
        route.update(
            call="rms_norm + fused_add_rms_norm + rms_norm(weightless)*root*scale + rms_norm",
            workspace_bytes=None,
            configuration={"eps": EPS, "offset": 0.0, "casting_mode": "gemma"},
        )

        def run():
            post = rms_fwd(d["x"], d["post_w"], EPS, 0.0, "gemma", None)[0]
            dense_in, rb = add_fwd(post, d["residual"], d["dense_w"], EPS, 0.0, "gemma")[:2]
            normed = rms_fwd(rb, None, EPS, 0.0, "gemma", None)[0]
            router_in = (normed * d["root_size"]) * d["router_scale"]
            expert_in = rms_fwd(rb, d["expert_w"], EPS, 0.0, "gemma", None)[0]
            return rb, dense_in, router_in, expert_in

        return run

    route.update(
        call="2x rms_norm + fused_add_rms_norm + residual + layer_scalar",
        workspace_bytes=None,
        configuration={"eps": EPS, "offset": 0.0, "casting_mode": "gemma"},
    )

    def run():
        nx = rms_fwd(d["x"], d["dense_w"], EPS, 0.0, "gemma", None)[0]
        nz = rms_fwd(d["moe_x"], d["moe_w"], EPS, 0.0, "gemma", None)[0]
        nf = add_fwd(nx, nz, d["final_w"], EPS, 0.0, "gemma")[0]
        return ((nf + d["residual"]) * d["layer_scalar"],)

    return run


def _bind_gated_gelu(provider, case, named, d, route):
    mode = case["mode"]
    x, up, dy = d["x"], d["up"], d.get("dy")
    if provider == "gemma4_gated_gelu":
        fn_cls = named[_G4_GELU]._B200GatedGELU
        route.update(
            call=f"_B200GatedGELU.{mode}",
            workspace_bytes=0,
            configuration={"width": GEMMA4_MLP_I, "approximate": "tanh"},
        )
        if mode in ("F_inference", "F_training"):
            return lambda: (fn_cls.forward(_StandInCtx((True, True)), x, up),)
        ctx0 = _StandInCtx((True, True))
        if mode == "B":
            fn_cls.forward(ctx0, x, up)
            run = lambda: tuple(fn_cls.backward(ctx0, dy))
            run._saved_state = ctx0
            return run

        def run():
            ctx = _StandInCtx((True, True))
            out = fn_cls.forward(ctx, x, up)
            dgate, dup = fn_cls.backward(ctx, dy)
            return out, dgate, dup

        return run

    mod = named[_LIGER_GEGLU]
    fwd, bwd = mod.geglu_forward, mod.geglu_backward
    route.update(
        call="geglu_forward" if mode in ("F_inference", "F_training") else "geglu_backward (reset restores in-place mutated inputs)",
        workspace_bytes=None,
        configuration={
            "width": GEMMA4_MLP_I,
            "in_place_backward_reset": mode in ("B", "F+B"),
        },
    )
    if mode in ("F_inference", "F_training"):
        return lambda: (fwd(x, up)[2],)

    a_work = x.clone()
    b_work = up.clone()

    def reset():
        a_work.copy_(x)
        b_work.copy_(up)
    reset._reset_state = (a_work, b_work)

    if mode == "B":
        def run():
            da, db = bwd(a_work, b_work, dy)
            return da, db
    else:
        def run():
            a, b, c = fwd(a_work, b_work)
            da, db = bwd(a, b, dy)
            return c, da, db

    run.reset = reset
    return run


def _bind_rope(provider, case, named, d, route):
    mode, inst = case["mode"], case["instance"]
    shape = ROPE_SHAPES[inst]
    qh, kh, dim = shape["q_heads"], shape["kv_heads"], shape["width"]
    rows = case_rows(case)

    if provider == "gemma4_rope":
        if mode == "F_inference":
            fn = named[_G4_ROPE_CACHED].gemma4_rope_cached_pair
            route.update(
                call="gemma4_rope_cached_pair",
                workspace_bytes=0,
                configuration={"head_dim": dim, "q_heads": qh, "kv_heads": kh, "partial": shape["partial"]},
            )
            return lambda: fn(d["q"], d["k"], d["positions"], d["cache"])
        fn_cls = named[_G4_ROPE_DIRECT]._DirectRoPE
        block = 1024
        route.update(
            call=f"_DirectRoPE.{mode}",
            workspace_bytes=0 if mode == "F_training" else 2 * rows * dim * 2,
            configuration={"head_dim": dim, "q_heads": qh, "kv_heads": kh, "partial": shape["partial"], "block": block},
        )
        if mode == "F_training":
            return lambda: (
                fn_cls.forward(_StandInCtx((True, False, False, False)), d["q"], d["cos"], d["sin"], block),
                fn_cls.forward(_StandInCtx((True, False, False, False)), d["k"], d["cos"], d["sin"], block),
            )
        ctx_q = _StandInCtx((True, False, False, False))
        ctx_k = _StandInCtx((True, False, False, False))
        if mode == "B":
            fn_cls.forward(ctx_q, d["q"], d["cos"], d["sin"], block)
            fn_cls.forward(ctx_k, d["k"], d["cos"], d["sin"], block)
            run = lambda: (fn_cls.backward(ctx_q, d["dq"])[0], fn_cls.backward(ctx_k, d["dk"])[0])
            run._saved_state = (ctx_q, ctx_k)
            return run

        def run():
            cq = _StandInCtx((True, False, False, False))
            ck = _StandInCtx((True, False, False, False))
            oq = fn_cls.forward(cq, d["q"], d["cos"], d["sin"], block)
            ok = fn_cls.forward(ck, d["k"], d["cos"], d["sin"], block)
            dq = fn_cls.backward(cq, d["dq"])[0]
            dk = fn_cls.backward(ck, d["dk"])[0]
            return oq, ok, dq, dk

        return run

    if provider == QUACK_ROPE_BASELINE:
        import torch

        rope_mod = named.get(_QUACK_ROPE, next(iter(named.values())))
        apply_rotary = rope_mod.apply_rotary
        req_params = {"interleaved", "inplace", "conjugate", "cu_seqlens", "seqlen_offsets", "max_seqlen"}
        if not req_params <= set(inspect.signature(apply_rotary).parameters):
            raise Unsupported("QuACK apply_rotary ABI differs from pinned adapter")

        half = dim // 2
        if mode == "F_inference":
            pos_cache = d["cache"][d["positions"]]
            cos_h = pos_cache[:, :half].contiguous()
            sin_h = pos_cache[:, half:].contiguous()
        else:
            cos_h = d["cos"][0, :, :half].contiguous()
            sin_h = d["sin"][0, :, :half].contiguous()

        use_varlen = rows > _QUACK_ROPE_MAX_DENSE_SEQLEN
        if use_varlen:
            starts = list(range(0, rows, _QUACK_ROPE_VARLEN_SEG))
            cu_seqlens = torch.tensor([*starts, rows], dtype=torch.int32, device=d["q"].device)
            seqlen_offsets = torch.tensor(starts, dtype=torch.int32, device=d["q"].device)
            max_seg = min(_QUACK_ROPE_VARLEN_SEG, rows)
            prep_bufs = (cos_h, sin_h, cu_seqlens, seqlen_offsets)

            def _apply_one(t, *, conjugate):
                if mode == "F_inference":
                    return apply_rotary(
                        t, cos_h, sin_h,
                        seqlen_offsets=seqlen_offsets, cu_seqlens=cu_seqlens, max_seqlen=max_seg,
                        interleaved=False, inplace=False, conjugate=conjugate,
                    )
                return apply_rotary(
                    t.squeeze(0), cos_h, sin_h,
                    seqlen_offsets=seqlen_offsets, cu_seqlens=cu_seqlens, max_seqlen=max_seg,
                    interleaved=False, inplace=False, conjugate=conjugate,
                ).unsqueeze(0)
        else:
            prep_bufs = (cos_h, sin_h)

            def _apply_one(t, *, conjugate):
                if mode == "F_inference":
                    return apply_rotary(
                        t.unsqueeze(0), cos_h, sin_h,
                        interleaved=False, inplace=False, conjugate=conjugate,
                    ).squeeze(0)
                return apply_rotary(
                    t, cos_h, sin_h,
                    interleaved=False, inplace=False, conjugate=conjugate,
                )

        if mode in ("F_inference", "F_training"):
            run = lambda: (_apply_one(d["q"], conjugate=False), _apply_one(d["k"], conjugate=False))
            call_name = "quack.rotary.apply_rotary(Q) + apply_rotary(K)"
        elif mode == "B":
            run = lambda: (_apply_one(d["dq"], conjugate=True), _apply_one(d["dk"], conjugate=True))
            call_name = "quack.rotary.apply_rotary(dQ, conjugate=True) + apply_rotary(dK, conjugate=True)"
        else:
            def run():
                oq = _apply_one(d["q"], conjugate=False)
                ok = _apply_one(d["k"], conjugate=False)
                dq = _apply_one(d["dq"], conjugate=True)
                dk = _apply_one(d["dk"], conjugate=True)
                return oq, ok, dq, dk

            call_name = "quack.rotary.apply_rotary(Q,K) + apply_rotary(dQ,dK, conjugate=True)"

        run._prepared_buffers = prep_bufs
        route.update(
            call=call_name,
            workspace_bytes=0,
            configuration={
                "head_dim": dim,
                "q_heads": qh,
                "kv_heads": kh,
                "partial": shape["partial"],
                "interleaved": False,
                "inplace": False,
                "varlen_grid_split": use_varlen,
            },
        )
        return run

    rope_mod = named[_LIGER_ROPE]
    fwd, bwd = rope_mod.rope_forward, rope_mod.rope_backward

    def _bind_liger_rope_mode(works, sources, fn, call_desc):
        def reset():
            for dst, src in zip(works, sources):
                dst.copy_(src)

        reset._reset_state = tuple(works)
        run = fn
        run.reset = reset
        route.update(
            call=call_desc,
            workspace_bytes=None,
            configuration={"head_dim": dim, "rotary_dim": None, "in_place_reset": True},
        )
        return run

    if mode == "F_inference":
        half = dim // 2
        pos_cache = d["cache"][d["positions"]]
        cos = pos_cache[:, :half].repeat(1, 2).unsqueeze(0).contiguous()
        sin = pos_cache[:, half:].repeat(1, 2).unsqueeze(0).contiguous()
        q_src = d["q"].unsqueeze(0).transpose(1, 2)
        k_src = d["k"].unsqueeze(0).transpose(1, 2)
        q_work, k_work = q_src.contiguous(), k_src.contiguous()

        def run():
            qo, ko = fwd(q_work, k_work, cos, sin)[:2]
            return qo.transpose(1, 2).squeeze(0), ko.transpose(1, 2).squeeze(0)

        run_bound = _bind_liger_rope_mode(
            (q_work, k_work),
            (q_src, k_src),
            run,
            "rope_forward (rotary_dim=None, full cos/sin [1,T,D] for proportional pairing)",
        )
        run_bound.reset._reset_state = (q_work, k_work, cos, sin)
        return run_bound

    cos, sin = d["cos"], d["sin"]
    q_src, k_src = d["q"].transpose(1, 2), d["k"].transpose(1, 2)
    q_work, k_work = q_src.contiguous(), k_src.contiguous()
    if mode == "F_training":
        return _bind_liger_rope_mode(
            (q_work, k_work),
            (q_src, k_src),
            lambda: tuple(o.transpose(1, 2) for o in fwd(q_work, k_work, cos, sin)[:2]),
            "rope_forward (rotary_dim=None)",
        )

    dq_src, dk_src = d["dq"].transpose(1, 2), d["dk"].transpose(1, 2)
    dq_work, dk_work = dq_src.contiguous(), dk_src.contiguous()
    if mode == "B":
        return _bind_liger_rope_mode(
            (dq_work, dk_work),
            (dq_src, dk_src),
            lambda: tuple(o.transpose(1, 2) for o in bwd(dq_work, dk_work, cos, sin)[:2]),
            "rope_backward (rotary_dim=None)",
        )

    return _bind_liger_rope_mode(
        (q_work, k_work, dq_work, dk_work),
        (q_src, k_src, dq_src, dk_src),
        lambda: (
            *(o.transpose(1, 2) for o in fwd(q_work, k_work, cos, sin)[:2]),
            *(o.transpose(1, 2) for o in bwd(dq_work, dk_work, cos, sin)[:2]),
        ),
        "rope_forward + rope_backward (rotary_dim=None)",
    )


def _bind_moe_route(provider, case, named, d, route):
    import torch
    import torch.nn.functional as F

    inst, mode = case["instance"], case["mode"]
    if inst == "projection":
        if provider == QUACK_TOPK_BASELINE:
            raise Unsupported(f"{QUACK_TOPK_BASELINE} only supports the topk instance, not projection")
        if provider == "gemma4_moe_route":
            fn = named[_G4_ROUTER_PROJ].gemma4_26b_a4b_router_projection_forward
            route.update(
                call="gemma4_26b_a4b_router_projection_forward",
                workspace_bytes=0,
                configuration={"in_features": GEMMA4_H, "out_features": GEMMA4_E, "out_dtype": "float32"},
            )
            return lambda: (fn(d["x"], d["weight"]),)
        route.update(
            call="F.linear(x, weight).float()",
            workspace_bytes=None,
            configuration={"in_features": GEMMA4_H, "out_features": GEMMA4_E, "out_dtype": "float32"},
        )
        return lambda: (F.linear(d["x"], d["weight"]).float(),)

    logits, scale = d["logits"], d["scale"]
    if provider == "gemma4_moe_route":
        if mode in ("F_inference", "F_training"):
            fn = named[_G4_ROUTING].gemma4_26b_a4b_routing_forward
            route.update(
                call="gemma4_26b_a4b_routing_forward",
                workspace_bytes=0,
                configuration={"experts": GEMMA4_E, "top_k": GEMMA4_K},
            )
            return lambda: tuple(fn(logits, scale))
        fn_cls = named[_G4_ROUTER_STABLE]._StableInvariantRouteWeights
        dweights = d["dweights"]
        route.update(
            call=f"_StableInvariantRouteWeights.{mode} (Triton stable_router_scale_gradient)",
            workspace_bytes=None,
            configuration={"experts": GEMMA4_E, "top_k": GEMMA4_K},
        )
        if mode == "B":
            ctx0 = _StandInCtx((True, True, False))
            fn_cls.forward(ctx0, logits, scale, False)
            run = lambda: fn_cls.backward(ctx0, dweights, None)[:2]
            run._saved_state = ctx0
            return run

        def run():
            ctx = _StandInCtx((True, True, False))
            w, ids = fn_cls.forward(ctx, logits, scale, False)
            dl, ds = fn_cls.backward(ctx, dweights, None)[:2]
            return w, ids, dl, ds

        return run

    if provider == QUACK_TOPK_BASELINE:
        topk_mod = named.get(_QUACK_TOPK, next(iter(named.values())))
        topk_fwd, topk_bwd = topk_mod.topk_fwd, topk_mod.topk_bwd
        qconf = {
            "experts": GEMMA4_E,
            "top_k": GEMMA4_K,
            "softmax": True,
            "dscale_accum": "fp32 scatter_add_ -> bf16" if mode in ("B", "F+B") else None,
            "note": (
                "quack.topk encodes indices into low log2(E)=7 mantissa bits (lossless on BF16-origin FP32 logits) "
                "and requires uniform-sign top-k (holds on N(0,1) 128E/8 inputs)"
            ),
        }
        if mode in ("F_inference", "F_training"):
            route.update(
                call="quack.topk.topk_fwd(k=8, softmax=True) * scale[idx]",
                workspace_bytes=None,
                configuration=qconf,
            )

            def run_quack_fwd():
                sel, ids = topk_fwd(logits, GEMMA4_K, softmax=True)
                weights = sel * scale[ids.long()].float()
                return weights, ids

            return run_quack_fwd

        dweights = d["dweights"]
        if mode == "B":
            sel0, ids0 = topk_fwd(logits, GEMMA4_K, softmax=True)
            idx0 = ids0.long()
            route.update(
                call="quack.topk.topk_bwd(k=8, softmax=True) + fp32 dscale scatter_add_",
                workspace_bytes=None,
                configuration={**qconf, "saved_state": "sel + ids + idx_long"},
            )

            def run_quack_b():
                dw = dweights.float()
                d_sel = dw * scale[idx0].float()
                dscale = torch.zeros(GEMMA4_E, dtype=torch.float32, device=scale.device)
                dscale.scatter_add_(0, idx0.reshape(-1), (dw * sel0).reshape(-1))
                dlogits = topk_bwd(d_sel, sel0, ids0, GEMMA4_E, softmax=True)
                return dlogits, dscale.to(scale.dtype)

            run_quack_b._saved_state = (sel0, ids0, idx0)
            return run_quack_b

        route.update(
            call="quack.topk.topk_fwd + topk_bwd(k=8, softmax=True) + per_expert_scale",
            workspace_bytes=None,
            configuration=qconf,
        )

        def run_quack_fb():
            sel, ids = topk_fwd(logits, GEMMA4_K, softmax=True)
            idx = ids.long()
            scale_sel = scale[idx].float()
            weights = sel * scale_sel
            dw = dweights.float()
            d_sel = dw * scale_sel
            dscale = torch.zeros(GEMMA4_E, dtype=torch.float32, device=scale.device)
            dscale.scatter_add_(0, idx.reshape(-1), (dw * sel).reshape(-1))
            dlogits = topk_bwd(d_sel, sel, ids, GEMMA4_E, softmax=True)
            return weights, ids, dlogits, dscale.to(scale.dtype)

        return run_quack_fb

    # Baseline torch_gemma4_route on topk (inference_mode compatible explicit forward/backward)
    def _torch_fwd():
        probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
        top_p, idx = torch.topk(probs, GEMMA4_K, dim=-1)
        denom = top_p.sum(dim=-1, keepdim=True)
        sel = top_p / denom
        weights = sel * scale[idx].float()
        return probs, top_p, idx, denom, sel, weights, idx.to(torch.int32)

    if mode in ("F_inference", "F_training"):
        route.update(
            call="softmax(fp32)+topk(8)+renorm+per_expert_scale",
            workspace_bytes=None,
            configuration={"experts": GEMMA4_E, "top_k": GEMMA4_K},
        )
        return lambda: _torch_fwd()[5:]

    dweights = d["dweights"]

    def _torch_bwd(probs, idx, denom, sel):
        dw = dweights.float()
        d_sel = dw * scale[idx].float()
        dscale = torch.zeros_like(scale)
        dscale.scatter_add_(0, idx.reshape(-1), (dw * sel).to(scale.dtype).reshape(-1))
        corr = (d_sel * sel).sum(dim=-1, keepdim=True)
        d_top = (d_sel - corr) / denom
        d_probs = torch.zeros_like(probs)
        d_probs.scatter_(1, idx, d_top)
        dlogits = torch._softmax_backward_data(d_probs, probs, -1, torch.float32)
        return dlogits, dscale

    if mode == "B":
        probs, _top_p, idx, denom, sel, _w, _ids = _torch_fwd()
        route.update(
            call="explicit HF softmax+topk+renorm+scale backward",
            workspace_bytes=None,
            configuration={"experts": GEMMA4_E, "top_k": GEMMA4_K},
        )
        run = lambda: _torch_bwd(probs, idx, denom, sel)
        run._saved_state = (probs, idx, denom, sel)
        return run

    route.update(
        call="HF softmax+topk+renorm+scale forward + backward",
        workspace_bytes=None,
        configuration={"experts": GEMMA4_E, "top_k": GEMMA4_K},
    )

    def run():
        probs, _top_p, idx, denom, sel, weights, ids = _torch_fwd()
        dlogits, dscale = _torch_bwd(probs, idx, denom, sel)
        return weights, ids, dlogits, dscale

    return run


def mutable(case, device_inputs):
    family = case["family"]
    if family == "rope":
        return device_inputs["dq"] if case["mode"] == "B" else device_inputs["q"]
    if family == "moe_route":
        return device_inputs["logits"] if case["instance"] == "topk" else device_inputs["x"]
    return device_inputs["x"]


def bind(provider, case, modules, inputs, route):
    prov = provider.removesuffix("_twice")
    named = _named(modules)
    family = case["family"]
    if family == "fused_add_norm":
        return _bind_fused_add_norm(prov, case, named, inputs, route)
    if family == "gated_gelu":
        return _bind_gated_gelu(prov, case, named, inputs, route)
    if family == "rope":
        return _bind_rope(prov, case, named, inputs, route)
    if family == "moe_route":
        return _bind_moe_route(prov, case, named, inputs, route)
    raise KeyError(family)


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    from ._bases import prepare_rotated_host_inputs

    c = manifest["case"]
    prov = provider.removesuffix("_twice")
    pfile = str(Path(modules[0].__file__).resolve()) if hasattr(modules[0], "__file__") else source

    def _init_route(route, _host):
        route.update(arm=arm, provider=prov, provider_file=pfile, workspace_bytes=0)

    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=make_inputs,
        bind_fn=lambda _idx, d, route: bind(prov, c, modules, d, route),
        mut_key_fn=mutable, tag=f"gemma4_{c['family']}", route_init=_init_route,
    )


# --------------------------------------------------------------------------- reporting
def report_describe(instance):
    family, shape = _find_shape(instance)
    if shape is None:
        return str(instance)
    if family == "rope":
        return (
            f"head_dim {shape['width']}, Q={shape['q_heads']}, KV={shape['kv_heads']}, "
            f"rotary_dim={shape['rotary_dim']}, {shape['count']} layers"
        )
    if family == "moe_route":
        if instance == "projection":
            return f"hidden {GEMMA4_H} -> {GEMMA4_E} FP32 logits, {shape['count']} layers"
        return f"{GEMMA4_E} experts, top-{GEMMA4_K}, per_expert_scale, {shape['count']} layers"
    return f"width {shape['width']}, {shape['count']} layers"


def report_info(*, fam, instance, mode, phase, baseline="", version="", **_):
    describe = report_describe(instance)
    reuse = None
    family = fam["family"]
    if family == "fused_add_norm":
        if baseline == QUACK_ADD_NORM_BASELINE:
            blurb = (
                "Baseline: Dao-AILab QuACK (`quack_add_norm`: unfused `quack.rmsnorm.rmsnorm_fwd` "
                "+ `rmsnorm_fwd(..., residual=...)`, `weight_offset=0.0`, native weightless support)."
            )
        else:
            blurb = (
                f"Baseline: {fam['baseline_name']} {version} (`liger_add_norm`: unfused "
                "`rms_norm_forward` + `fused_add_rms_norm_forward`, `offset=0.0`, `casting_mode='gemma'`)."
            )
    elif family == "gated_gelu":
        blurb = (
            f"Baseline: {fam['baseline_name']} {version} (`liger_geglu`: `geglu_forward` / `geglu_backward`, "
            "with control-subtracted `run.reset` restoring in-place mutated inputs on backward)."
        )
    elif family == "rope":
        if baseline == QUACK_ROPE_BASELINE:
            blurb = (
                "Baseline: Dao-AILab QuACK (`quack_rope`: `quack.rotary.apply_rotary` on Q and K, "
                "`interleaved=False`, `inplace=False`, `conjugate=True` for backward, proportional half-split cos/sin [T, D/2])."
            )
        else:
            blurb = (
                f"Baseline: {fam['baseline_name']} {version} (`liger_rope`: `rope_forward` / `rope_backward`, "
                "`rotary_dim=None` with full cos/sin [1,T,D] for proportional pairing and control-subtracted layout/in-place resets)."
            )
        if phase == "decode":
            blurb += " Hot L2 decode M=concurrency tokens."
    elif family == "moe_route":
        if instance == "projection":
            blurb = (
                f"Baseline: PyTorch {version} (`torch_gemma4_route`: `F.linear(x, weight).float()`); "
                "candidate accumulates BF16->FP32 via fixed split-K CuTe GEMM."
            )
            if mode == "F_training":
                reuse = "`reuse`: `F_training` runs the exact same projection kernel as `F_inference` prefill (separate row)."
        elif baseline == QUACK_TOPK_BASELINE:
            blurb = (
                f"Baseline: Dao-AILab QuACK {version} (`quack_topk`: `quack.topk.topk_fwd(k={GEMMA4_K}, softmax=True)`"
                " * `scale[idx]`"
                + (" + `quack.topk.topk_bwd` + FP32 `dscale` `scatter_add_`)" if mode in ("B", "F+B") else ").")
            )
            if mode == "F_training":
                reuse = "`reuse`: `F_training` runs the exact same routing kernel as `F_inference` prefill (separate row)."
        else:
            blurb = (
                f"Baseline: PyTorch {version} (`torch_gemma4_route`: tie-free FP32 `softmax` + `topk(8)` + renorm + `per_expert_scale`"
                + (", explicit `_softmax_backward_data` backward)" if mode in ("B", "F+B") else ").")
            )
            if mode == "F_training":
                reuse = "`reuse`: `F_training` runs the exact same routing kernel as `F_inference` prefill (separate row)."
    else:
        blurb = f"Baseline: {fam['baseline_name']} {version}."
    out = {"describe": describe, "blurb": blurb, "reuse": reuse}
    if family in ("moe_route", "fused_add_norm", "rope") and baseline:
        out["title"] = f"baseline `{baseline}`"
    return out
