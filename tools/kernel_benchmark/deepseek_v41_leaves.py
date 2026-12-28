# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1-Flash leaf families: ``mhc``, ``engram``, ``rope``, and ``moe_route``.

* ``mhc`` (instances ``mixes``, ``pre_collapse``, ``post_expand``): SM100 0-ULP single-pass mHC
  (``hc_mult=4, H=5120, hc_dim=20480, mix_dim=24, sinkhorn_iters=20``) vs VeOmni Triton mHC
  (``veomni.ops.kernels.mhc.vendor.triton_mhc``) across ``F_inference``, ``F_training``, ``B``, ``F+B``.
* ``engram`` (instance ``gate``): SM100 0-ULP fused Engram signed-sqrt gate (``hc_mult=4, H=5120,
  eps=1e-20, clamp_min=1e-6``) vs PyTorch FP32 reference across ``F_inference``, ``F_training``, ``B``, ``F+B``.
* ``rope`` (instances ``fwd``, ``inv``): SM100 0-ULP Dual Interleaved RoPE-64 (``H=64, rotary_dim=64``,
  forward and inverse conjugate rotation) vs PyTorch FP32 interleaved RoPE across all 4 modes.
* ``moe_route`` (instance ``topk``): SM100 0-ULP VL-aware ``sqrtsoftplus`` NoAux-TC Top-6 Router
  (``E=384, K=6, scale=1.5``) vs PyTorch FP32 reference across all 4 modes.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

import math

from . import contract
from ._bases import prepare_rotated_host_inputs, randn_bf16
from ._input_cache import load_or_build_cached_dict
from .contract import (
    CONCURRENCIES,
    MODES,
    PREFILL_LENGTHS,
    TRAINING_MODES,
    _MODE_SLUG,
    case_rows,
    no_training_decode,
    positive,
    resource_estimate,
    rounds_for,
)

H = 5120
HC_MULT = 4
HC_DIM = HC_MULT * H  # 20480
MIX_DIM = (2 + HC_MULT) * HC_MULT  # 24
SINKHORN_ITERS = 20
HC_EPS = 1e-6
NORM_EPS = 1e-20
ENGRAM_CLAMP = 1e-6
ROPE_HEADS = 64
ROPE_DIM = 64
ROUTE_E = 384
ROUTE_K = 6
ROUTE_SCALE = 1.5

_SLUG = {
    "mhc": "mhc",
    "engram": "engram",
    "rope": "rope",
    "moe_route": "route",
}

_MOD_MHC = "invariant_kernel.kernels.deepseek_v41.mhc"
_MOD_TRITON_MHC = "veomni.ops.kernels.mhc.vendor.triton_mhc"
_MOD_ENGRAM = "invariant_kernel.kernels.deepseek_v41.engram"
_MOD_ROUTER_ROPE = "invariant_kernel.kernels.deepseek_v41.router_rope"

MHC_SHAPES = {
    "mixes": {
        "width": HC_DIM, "rows_per_token": 1, "count": 80, "modes": MODES,
        "role": "mHC single-pass unweighted RMSNorm + [20480->24] linear + split/sigmoid + 20-iter Sinkhorn (80 sites)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/mhc.py (mhc_mixes)",
            "veomni/ops/kernels/mhc/vendor/triton_mhc.py (unweighted_rms_norm, mhc_mix_tail, sinkhorn_normalize)",
        ],
    },
    "pre_collapse": {
        "width": HC_DIM, "rows_per_token": 1, "count": 80, "modes": MODES,
        "role": "mHC 4-stream weighted collapse [T, 4, 5120] -> [T, 5120] (80 sites)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/mhc.py (mhc_pre_collapse)",
            "veomni/ops/kernels/mhc/vendor/triton_mhc.py (hc_collapse)",
        ],
    },
    "post_expand": {
        "width": HC_DIM, "rows_per_token": 1, "count": 80, "modes": MODES,
        "role": "mHC 4-stream post-expand residual update [T, 5120] + [T, 4, 5120] -> [T, 4, 5120] (80 sites)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/mhc.py (mhc_post_expand)",
            "veomni/ops/kernels/mhc/vendor/triton_mhc.py (hc_post_mix)",
        ],
    },
}

ENGRAM_SHAPES = {
    "gate": {
        "width": HC_DIM, "rows_per_token": 1, "count": 2, "modes": MODES,
        "role": "Engram signed-sqrt normalized-dot gate + residual stream update (layers 1 & 14, hc=4, H=5120)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/engram.py (engram_gate)",
        ],
    },
}

ROPE_SHAPES = {
    "fwd": {
        "width": ROPE_DIM, "rows_per_token": 1, "count": 40, "modes": MODES, "inverse": False,
        "role": "Dual Interleaved RoPE-64 forward rotation [T, 64, 64] (SWA theta=10K / YaRN theta=160K)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/router_rope.py (dsv41_interleaved_rope)",
        ],
    },
    "inv": {
        "width": ROPE_DIM, "rows_per_token": 1, "count": 38, "modes": MODES, "inverse": True,
        "role": "Dual Interleaved RoPE-64 inverse conjugate rotation on attention output [T, 64, 64]",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/router_rope.py (dsv41_interleaved_rope, inverse=True)",
        ],
    },
}

MOE_ROUTE_SHAPES = {
    "topk": {
        "width": ROUTE_E, "rows_per_token": 1, "count": 40, "modes": ("F_inference", "F_training"),
        "na": {
            "B": "dsv41_noaux_tc_routing is forward selection; full router backward runs via instance `full_router`",
            "F+B": "dsv41_noaux_tc_routing is forward selection; full router F+B runs via instance `full_router`",
        },
        "role": "VL-aware sqrtsoftplus NoAux-TC Top-6 selection (E=384, K=6, scale=1.5; 40 MoE layers)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/router_rope.py (dsv41_noaux_tc_routing)",
        ],
    },
    "full_router": {
        "width": H, "rows_per_token": 1, "count": 40, "modes": MODES,
        "role": "Full DeepSeek-V4.1 Top-6 Router (SM100 Lean FP32 linear H=5120->384 + VL sqrtsoftplus Top-6 + backward)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/router_rope.py (dsv41_topk_router)",
        ],
    },
}

FAMILIES = {
    "mhc": {"priority": "P0", "candidate": "dsv41_mhc", "baseline": "veomni_triton_mhc", "shapes": MHC_SHAPES},
    "engram": {"priority": "P1", "candidate": "dsv41_engram", "baseline": "torch_dsv41_engram", "shapes": ENGRAM_SHAPES},
    "rope": {"priority": "P1", "candidate": "dsv41_rope", "baseline": "torch_dsv41_rope", "shapes": ROPE_SHAPES},
    "moe_route": {"priority": "P1", "candidate": "dsv41_route", "baseline": "torch_dsv41_route", "shapes": MOE_ROUTE_SHAPES},
}

CONTROLS = {
    fam: tuple(
        {"tag": tag, "control": ctrl, "mode": mode, "instance": inst, "n": n, "phase": phase}
        for tag, ctrl, mode, inst, n, phase in rows
    )
    for fam, rows in {
        "mhc": (
            ("aa", "aa", "F_inference", "mixes", 1024, "prefill"),
            ("2x", "known_2x", "F_inference", "mixes", 16384, "prefill"),
            ("aa", "aa", "F+B", "mixes", 1024, "prefill"),
            ("2x", "known_2x", "F+B", "mixes", 16384, "prefill"),
            ("aa", "aa", "F_inference", "mixes", 1, "decode"),
            ("2x", "known_2x", "F_inference", "post_expand", 16384, "prefill"),
        ),
        "engram": (
            ("aa", "aa", "F_inference", "gate", 1024, "prefill"),
            ("2x", "known_2x", "F_inference", "gate", 16384, "prefill"),
            ("aa", "aa", "F+B", "gate", 1024, "prefill"),
            ("2x", "known_2x", "F+B", "gate", 16384, "prefill"),
            ("aa", "aa", "F_inference", "gate", 1, "decode"),
        ),
        "rope": (
            ("aa", "aa", "F_inference", "fwd", 1024, "prefill"),
            ("2x", "known_2x", "F_inference", "fwd", 16384, "prefill"),
            ("aa", "aa", "F+B", "fwd", 1024, "prefill"),
            ("2x", "known_2x", "F+B", "inv", 16384, "prefill"),
            ("aa", "aa", "F_inference", "fwd", 1, "decode"),
        ),
        "moe_route": (
            ("aa", "aa", "F_inference", "topk", 1024, "prefill"),
            ("2x", "known_2x", "F_inference", "topk", 65536, "prefill"),
            ("aa", "aa", "F+B", "full_router", 1024, "prefill"),
            ("2x", "known_2x", "F+B", "full_router", 16384, "prefill"),
            ("aa", "aa", "F_inference", "topk", 1, "decode"),
        ),
    }.items()
}


def leaf_cell_id(family, cell):
    axis = "all" if cell.get("scope") == "all" else (
        cell["length"] if cell["phase"] == "prefill" else cell["concurrency"]
    )
    head = f"deepseek_v41-{_SLUG[family]}-{cell['instance']}-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
    return head + "-na" if cell.get("support") == "not_applicable" else head


def leaf_cells(family, *, phase, mode=None, lengths=None, concurrencies=None):
    if phase not in ("prefill", "decode"):
        raise ValueError("unknown phase")
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    spec = FAMILIES[family]
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    concurrencies = CONCURRENCIES if concurrencies is None else concurrencies
    modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
    points = [(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]
    for name, shape in spec["shapes"].items():
        for md in modes:
            base = {
                "family": family, "model": "deepseek_v41", "phase": phase, "mode": md, "instance": name,
                "width": shape["width"], "rows_per_token": shape["rows_per_token"],
                "kv_length": None, "window": None, "priority": spec["priority"],
                "candidate": spec["candidate"],
            }
            if md not in shape["modes"]:
                n, b = (PREFILL_LENGTHS[0], 1) if phase == "prefill" else (1, CONCURRENCIES[0])
                rows = n * b * shape["rows_per_token"]
                cell = {
                    **base, "baseline": None, "length": n, "concurrency": b, "rows": rows,
                    "rounds": rounds_for(rows), "support": "not_applicable", "scope": "all", "axis": "all",
                    "na_kind": "no_call_site", "reason": shape["na"][md], "resource_review": False,
                }
                cell["cell_id"] = leaf_cell_id(family, cell)
                yield cell
                continue
            for n, b in points:
                positive(n, "length")
                positive(b, "concurrency")
                cell = {
                    **base, "baseline": spec["baseline"],
                    "length": n, "concurrency": b, "support": "runtime_probe_required",
                }
                cell["rows"] = case_rows(cell)
                cell["rounds"] = rounds_for(cell["rows"])
                cell["cell_id"] = leaf_cell_id(family, cell)
                cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > contract.RESOURCE_REVIEW_BYTES
                yield cell


def validate_case(c, m=None):
    family = c["family"]
    spec = FAMILIES[family]
    shape = spec["shapes"].get(c.get("instance"))
    if shape is None or (c["width"], c.get("rows_per_token", 1)) != (shape["width"], shape["rows_per_token"]):
        raise ValueError(f"deepseek_v41/{family} instance/width must match deepseek_v41_leaves.FAMILIES")
    if c["mode"] not in shape["modes"]:
        raise ValueError(f"deepseek_v41/{family}/{c['instance']} does not run mode {c['mode']}")
    no_training_decode(c)
    if "kv_length" in c or "routing" in c:
        raise ValueError(f"{family} cases do not carry kv_length or routing")
    if m is not None and m["arms"]["candidate"]["provider"] != spec["candidate"]:
        raise ValueError(f"candidate provider {m['arms']['candidate']['provider']!r} invalid for deepseek_v41/{family}")
    if m is not None and m.get("control", "none") == "none" and m["arms"]["baseline"]["provider"] != spec["baseline"]:
        raise ValueError(f"baseline provider {m['arms']['baseline']['provider']!r} invalid for deepseek_v41/{family}")


def output_names(case):
    family, inst, mode = case["family"], case.get("instance"), case.get("mode", "F_inference")
    if family == "mhc":
        if inst == "mixes":
            fwd = ("pre", "post", "comb")
            bwd = ("dx", "d_fn", "d_scale", "d_base")
        elif inst == "pre_collapse":
            fwd = ("y",)
            bwd = ("dx", "d_pre")
        else:
            fwd = ("y",)
            bwd = ("dx", "d_res", "d_post", "d_comb")
        return {"F_inference": fwd, "F_training": fwd, "B": bwd, "F+B": (*fwd, *bwd)}[mode]
    if family == "engram":
        fwd = ("y",)
        bwd = ("dh", "dkey", "dval", "dqw", "dkw")
        return {"F_inference": fwd, "F_training": fwd, "B": bwd, "F+B": (*fwd, *bwd)}[mode]
    if family == "rope":
        return {"F_inference": ("y",), "F_training": ("y",), "B": ("dx",), "F+B": ("y", "dx")}[mode]
    # moe_route
    if inst == "topk":
        return ("weights", "ids")
    fwd = ("weights", "ids")
    bwd = ("dx", "dw")
    return {"F_inference": fwd, "F_training": fwd, "B": bwd, "F+B": (*fwd, *bwd)}[mode]


def expected_outputs(case, provider=None):
    del provider
    t = case_rows(case)
    family, inst = case["family"], case.get("instance")
    if family == "mhc":
        if inst == "mixes":
            specs = {
                "pre": ([t, HC_MULT], "torch.float32"),
                "post": ([t, HC_MULT], "torch.float32"),
                "comb": ([t, HC_MULT, HC_MULT], "torch.float32"),
                "dx": ([t, HC_MULT, H], "torch.bfloat16"),
                "d_fn": ([MIX_DIM, HC_DIM], "torch.float32"),
                "d_scale": ([3], "torch.float32"),
                "d_base": ([MIX_DIM], "torch.float32"),
            }
        elif inst == "pre_collapse":
            specs = {
                "y": ([t, H], "torch.bfloat16"),
                "dx": ([t, HC_MULT, H], "torch.bfloat16"),
                "d_pre": ([t, HC_MULT], "torch.float32"),
            }
        else:
            specs = {
                "y": ([t, HC_MULT, H], "torch.bfloat16"),
                "dx": ([t, H], "torch.bfloat16"),
                "d_res": ([t, HC_MULT, H], "torch.bfloat16"),
                "d_post": ([t, HC_MULT], "torch.float32"),
                "d_comb": ([t, HC_MULT, HC_MULT], "torch.float32"),
            }
    elif family == "engram":
        specs = {
            "y": ([t, HC_MULT, H], "torch.bfloat16"),
            "dh": ([t, HC_MULT, H], "torch.bfloat16"),
            "dkey": ([t, HC_MULT, H], "torch.bfloat16"),
            "dval": ([t, H], "torch.bfloat16"),
            "dqw": ([HC_MULT, H], "torch.bfloat16"),
            "dkw": ([HC_MULT, H], "torch.bfloat16"),
        }
    elif family == "rope":
        specs = {
            "y": ([t, ROPE_HEADS, ROPE_DIM], "torch.bfloat16"),
            "dx": ([t, ROPE_HEADS, ROPE_DIM], "torch.bfloat16"),
        }
    else:
        specs = {
            "weights": ([t, ROUTE_K], "torch.float32"),
            "ids": ([t, ROUTE_K], "torch.int32"),
            "dx": ([t, H], "torch.bfloat16"),
            "dw": ([ROUTE_E, H], "torch.float32"),
        }
    return [{"shape": specs[n][0], "dtype": specs[n][1]} for n in output_names(case)]


def fidelity(cell):
    family, mode = cell["family"], cell["mode"]
    t = cell.get("rows", case_rows(cell))
    if family == "mhc":
        fid = {"mae": 1e-3, "cosine": 0.9999}
        if mode in ("B", "F+B"):
            scale = math.sqrt(max(1.0, t))
            names = output_names(cell)
            out_mae = {
                "pre": 1e-3, "post": 1e-3, "comb": 1e-3, "y": 2e-3,
                "dx": 2e-3, "d_res": 2e-3, "d_pre": 5e-3, "d_post": 5e-3, "d_comb": 5e-3,
                "d_fn": max(5e-3, 1e-3 * scale), "d_scale": max(5e-3, 1e-2 * scale), "d_base": max(5e-3, 1e-2 * scale),
            }
            out_cos = {k: 0.999 for k in names}
            fid["output_mae"] = {k: out_mae[k] for k in names}
            fid["output_cosine"] = out_cos
        return fid
    if family == "engram":
        fid = {"mae": 2e-3, "cosine": 0.9999}
        if mode in ("B", "F+B"):
            scale = math.sqrt(max(1.0, t))
            names = output_names(cell)
            if t >= 65536:
                # At T>=65536 (262K streams), a single row landing within ~1e-7 of |dot|=1e-6 crosses
                # the clamp_min(1e-6) derivative step discontinuity (0 vs 500.0) between Triton/PyTorch
                # reduction orders, adding a 1-row spike into summed dqw/dkw while dh/dkey MAE stays ~1.5e-4.
                out_mae = {"y": 2e-3, "dh": 2e-3, "dkey": 2e-3, "dval": 2e-3, "dqw": 12.0, "dkw": 12.0}
                out_cos = {"y": 0.9999, "dh": 0.99, "dkey": 0.97, "dval": 0.9999, "dqw": 0.97, "dkw": 0.97}
            else:
                out_mae = {"y": 2e-3, "dh": 2e-3, "dkey": 2e-3, "dval": 2e-3, "dqw": 2e-3 * scale, "dkw": 2e-3 * scale}
                out_cos = {k: 0.999 for k in names}
            fid["output_mae"] = {k: out_mae[k] for k in names}
            fid["output_cosine"] = {k: out_cos[k] for k in names}
        return fid
    if family == "rope":
        return {"mae": 2e-3, "cosine": 0.9999}
    # moe_route
    inst = cell.get("instance")
    if inst == "topk":
        # Candidate uses deterministic ascending-ID tie-break while GPU torch.topk is unstable on exact ties
        # (e.g., 1 exact-tie pair out of 32,768 rows at T=32768 -> ids mae=0.0013, cos=0.999999).
        return {
            "mae": 1e-4,
            "cosine": 0.9999,
            "output_mae": {"weights": 1e-4, "ids": 0.05},
            "output_cosine": {"weights": 0.9999, "ids": 0.9999},
        }
    # full_router compares BF16x3 SM100 Tensor Core router GEMM vs FP32 cuBLAS F.linear;
    # ~1e-5 logit ULP diffs at large T can flip an occasional top-6 tie boundary (~0.01% of rows).
    fid = {
        "mae": 1e-3,
        "cosine": 0.9999,
        "output_mae": {"weights": 1e-3, "ids": 1.0},
        "output_cosine": {"weights": 0.9999, "ids": 0.999},
    }
    if mode in ("B", "F+B"):
        scale = math.sqrt(max(1.0, t))
        names = output_names(cell)
        out_mae = {"weights": 1e-3, "ids": 1.0, "dx": 5e-3, "dw": max(1e-2, 5e-3 * scale)}
        out_cos = {"weights": 0.9999, "ids": 0.999, "dx": 0.998, "dw": 0.998}
        fid["output_mae"] = {k: out_mae[k] for k in names}
        fid["output_cosine"] = {k: out_cos[k] for k in names}
    return fid


def manifest_fidelity(cell, m):
    m["fidelity"] = fidelity(cell)


def resource_parts(cell, dims=None):
    del dims
    t = case_rows(cell)
    family, mode = cell["family"], cell.get("mode", "F_inference")
    if family == "mhc":
        stream = t * HC_DIM * 2
        return {"streams": stream * (4 if mode in ("B", "F+B") else 2)}
    if family == "engram":
        stream = t * HC_DIM * 2
        return {"h_key_val_out": stream * (6 if mode in ("B", "F+B") else 3)}
    if family == "rope":
        act = t * ROPE_HEADS * ROPE_DIM * 2
        return {"x_y": act * (4 if mode in ("B", "F+B") else 2)}
    return {"logits": t * ROUTE_E * (4 if mode in ("B", "F+B") else 2)}


def template(family, *, mode="F_inference", instance=None, model="deepseek_v41"):
    from .__main__ import skeleton

    spec = FAMILIES[family]
    if instance in spec["shapes"] and mode in spec["shapes"][instance]["modes"]:
        inst = instance
    else:
        inst = next((k for k, v in spec["shapes"].items() if mode in v["modes"]), next(iter(spec["shapes"])))
    shape = spec["shapes"][inst]
    m = skeleton(
        {
            "model": model, "family": family, "phase": "prefill", "mode": mode, "length": 1024,
            "concurrency": 1, "width": shape["width"], "rows_per_token": shape["rows_per_token"],
            "instance": inst, "priority": spec["priority"],
        },
        (spec["candidate"], spec["baseline"]),
    )
    m["fidelity"] = fidelity({**m["case"], "rows": 1024})
    return m


def provider_modules(provider, case):
    prov = provider.removesuffix("_twice")
    family = case.get("family")
    if family == "mhc":
        if prov == "dsv41_mhc":
            return (_MOD_MHC,)
        if prov == "veomni_triton_mhc":
            return (_MOD_TRITON_MHC, "torch.nn.functional")
    elif family == "engram":
        if prov == "dsv41_engram":
            return (_MOD_ENGRAM,)
        if prov == "torch_dsv41_engram":
            return ("torch",)
    elif family == "rope":
        if prov == "dsv41_rope":
            return (_MOD_ROUTER_ROPE,)
        if prov == "torch_dsv41_rope":
            return ("torch",)
    elif family == "moe_route":
        if prov == "dsv41_route":
            return (_MOD_ROUTER_ROPE,)
        if prov == "torch_dsv41_route":
            return ("torch.nn.functional",)
    raise ValueError(f"unknown deepseek_v41/{family} provider {provider!r}")


def _make_inputs(case, seed):
    import torch

    t = case_rows(case)
    family, inst, mode = case["family"], case["instance"], case["mode"]
    need_bwd = mode in ("B", "F+B")

    if family == "mhc":
        def _gen():
            g = torch.Generator(device="cpu").manual_seed(seed)
            if inst == "mixes":
                return {
                    "x": randn_bf16((t, HC_MULT, H), 1.0, g),
                    "hc_fn": (torch.randn((MIX_DIM, HC_DIM), generator=g, dtype=torch.float32) * (HC_DIM ** -0.5)),
                    "hc_scale": torch.full((3,), 0.01, dtype=torch.float32),
                    "hc_base": torch.randn((MIX_DIM,), generator=g, dtype=torch.float32) * 0.1,
                    "d_pre": torch.randn((t, HC_MULT), generator=g, dtype=torch.float32),
                    "d_post": torch.randn((t, HC_MULT), generator=g, dtype=torch.float32),
                    "d_comb": torch.randn((t, HC_MULT, HC_MULT), generator=g, dtype=torch.float32),
                }
            if inst == "pre_collapse":
                return {
                    "x": randn_bf16((t, HC_MULT, H), 1.0, g),
                    "pre": torch.softmax(torch.randn((t, HC_MULT), generator=g, dtype=torch.float32), dim=-1),
                    "dy": randn_bf16((t, H), 1.0, g),
                }
            return {
                "x": randn_bf16((t, H), 1.0, g),
                "residual": randn_bf16((t, HC_MULT, H), 1.0, g),
                "post": torch.sigmoid(torch.randn((t, HC_MULT), generator=g, dtype=torch.float32)) * 2.0,
                "comb": torch.softmax(torch.randn((t, HC_MULT, HC_MULT), generator=g, dtype=torch.float32), dim=-1),
                "dy": randn_bf16((t, HC_MULT, H), 1.0, g),
            }

        raw = load_or_build_cached_dict(torch, f"dsv41_mhc_{inst}_v1_T{t}_s{seed}", _gen, mmap=True)
        if not need_bwd:
            return {k: v for k, v in raw.items() if k not in ("dy", "d_pre", "d_post", "d_comb")}
        return dict(raw)

    if family == "engram":
        def _gen():
            g = torch.Generator(device="cpu").manual_seed(seed)
            return {
                "x": randn_bf16((t, HC_MULT, H), 1.0, g),
                "key": randn_bf16((t, HC_MULT, H), 1.0, g),
                "value": randn_bf16((t, H), 1.0, g),
                "q_weight": (torch.ones((HC_MULT, H), dtype=torch.float32) + 0.1 * torch.randn((HC_MULT, H), generator=g)).to(torch.bfloat16),
                "k_weight": (torch.ones((HC_MULT, H), dtype=torch.float32) + 0.1 * torch.randn((HC_MULT, H), generator=g)).to(torch.bfloat16),
                "dy": randn_bf16((t, HC_MULT, H), 1.0, g),
            }

        raw = load_or_build_cached_dict(torch, f"dsv41_engram_gate_v1_T{t}_s{seed}", _gen, mmap=True)
        return dict(raw) if need_bwd else {k: v for k, v in raw.items() if k != "dy"}

    if family == "rope":
        def _gen():
            from invariant_kernel.kernels.deepseek_v41.router_rope import dsv41_build_rope_cos_sin_cache

            g = torch.Generator(device="cpu").manual_seed(seed)
            max_pos = max(t + 64, 4096)
            cache = dsv41_build_rope_cos_sin_cache(
                max_position_embeddings=max_pos, rotary_dim=ROPE_DIM,
                rope_theta=160000.0, original_max_position_embeddings=65536,
                factor=16.0, beta_fast=32.0, beta_slow=1.0,
                device="cpu",
            )
            return {
                "x": randn_bf16((t, ROPE_HEADS, ROPE_DIM), 1.0, g),
                "positions": torch.arange(t, dtype=torch.int64),
                "cos_sin": cache,
                "dy": randn_bf16((t, ROPE_HEADS, ROPE_DIM), 1.0, g),
            }

        raw = load_or_build_cached_dict(torch, f"dsv41_rope_v1_T{t}_s{seed}", _gen, mmap=True)
        return dict(raw) if need_bwd else {k: v for k, v in raw.items() if k != "dy"}

    # moe_route
    if inst == "topk":
        def _gen():
            g = torch.Generator(device="cpu").manual_seed(seed)
            logits = (torch.randn((t, ROUTE_E), generator=g, dtype=torch.float32) * 2.0).to(torch.bfloat16)
            bias = torch.randn((ROUTE_E,), generator=g, dtype=torch.float32) * 0.2
            bias_vl = torch.randn((ROUTE_E,), generator=g, dtype=torch.float32) * 0.2
            image_mask = (torch.arange(t, dtype=torch.int32) % 4) == 0
            return {"x": logits, "bias": bias, "bias_vl": bias_vl, "image_mask": image_mask}

        return dict(load_or_build_cached_dict(torch, f"dsv41_route_topk_v1_T{t}_s{seed}", _gen, mmap=True))

    def _gen_full():
        g = torch.Generator(device="cpu").manual_seed(seed)
        x = randn_bf16((t, H), 1.0, g)
        weight = (torch.randn((ROUTE_E, H), generator=g, dtype=torch.float32) * (H ** -0.5) * 2.0)
        bias = torch.randn((ROUTE_E,), generator=g, dtype=torch.float32) * 0.2
        bias_vl = torch.randn((ROUTE_E,), generator=g, dtype=torch.float32) * 0.2
        image_mask = (torch.arange(t, dtype=torch.int32) % 4) == 0
        d_weights = torch.randn((t, ROUTE_K), generator=g, dtype=torch.float32)
        return {"x": x, "weight": weight, "bias": bias, "bias_vl": bias_vl, "image_mask": image_mask, "d_weights": d_weights}

    raw = load_or_build_cached_dict(torch, f"dsv41_route_full_v1_T{t}_s{seed}", _gen_full, mmap=True)
    return dict(raw) if need_bwd else {k: v for k, v in raw.items() if k != "d_weights"}


def _bind_autograd_op(torch, mode, fwd_inputs_fn, grad_targets_fn, fwd_fn, grad_outputs):
    """Unified F_inference / F_training / B / F+B binder for autograd ops with explicit `_saved_state`."""
    if mode in ("F_inference", "F_training"):
        def run_fwd():
            out = fwd_fn(*fwd_inputs_fn(False))
            return out if isinstance(out, tuple) else (out,)

        return run_fwd

    if mode == "B":
        with torch.inference_mode(False):
            inps = fwd_inputs_fn(True)
            targets = grad_targets_fn(inps)
            with torch.enable_grad():
                y0 = fwd_fn(*inps)
            y0_tup = y0 if isinstance(y0, tuple) else (y0,)
        torch.autograd.graph.set_override_stale_capture_stream(True)

        def run_bwd():
            with torch.inference_mode(False), torch.enable_grad():
                return torch.autograd.grad(y0_tup, targets, grad_outputs, retain_graph=True)

        run_bwd._saved_state = y0_tup
        return run_bwd

    def run_fb():
        with torch.inference_mode(False), torch.enable_grad():
            inps = fwd_inputs_fn(True)
            targets = grad_targets_fn(inps)
            y = fwd_fn(*inps)
            y_tup = y if isinstance(y, tuple) else (y,)
            grads = torch.autograd.grad(y_tup, targets, grad_outputs)
        return (*(t.detach() for t in y_tup), *(g.detach() for g in grads))

    return run_fb


def _torch_engram_gate(torch, h, key, value, qw, kw):
    hf, kf = h.float(), key.float()
    weight = qw.float() * kw.float()
    rstd = torch.rsqrt(hf.square().mean(-1) + NORM_EPS) * torch.rsqrt(kf.square().mean(-1) + NORM_EPS)
    dot = (hf * weight * kf).sum(-1) * rstd * (H ** -0.5)
    gate = torch.sigmoid(torch.copysign(dot.abs().clamp_min(ENGRAM_CLAMP).sqrt(), dot))
    return (hf + gate.unsqueeze(-1) * value.float().unsqueeze(-2)).to(h.dtype)


def _torch_interleaved_rope(torch, x, positions, cos_sin, inverse):
    cs = cos_sin.index_select(0, positions)  # [T, 64]
    cos = cs[:, : ROPE_DIM // 2].unsqueeze(1)
    sin = cs[:, ROPE_DIM // 2 :].unsqueeze(1)
    xf = x.float()
    x_even, x_odd = xf[..., 0::2], xf[..., 1::2]
    if inverse:
        y_even = x_even * cos + x_odd * sin
        y_odd = -x_even * sin + x_odd * cos
    else:
        y_even = x_even * cos - x_odd * sin
        y_odd = x_even * sin + x_odd * cos
    return torch.stack((y_even, y_odd), dim=-1).flatten(-2).to(x.dtype)


def _torch_dsv41_route(torch, F, logits, bias, bias_vl, image_mask):
    scores = F.softplus(logits.float()).sqrt()
    eff_bias = torch.where(image_mask.unsqueeze(-1), bias_vl.unsqueeze(0), bias.unsqueeze(0))
    biased = scores + eff_bias
    _, idx = torch.topk(biased, ROUTE_K, dim=-1, sorted=True)
    w = scores.gather(1, idx)
    w = (w / (w.sum(dim=-1, keepdim=True) + 1e-20)) * ROUTE_SCALE
    return w, idx.to(torch.int32)


def bind_leaf(provider, case, modules, d, route):
    import torch

    family, inst, mode = case["family"], case["instance"], case["mode"]
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}

    if family == "mhc":
        is_cand = provider == "dsv41_mhc"
        if inst == "mixes":
            x, fn, scale, base = d["x"], d["hc_fn"], d["hc_scale"], d["hc_base"]
            grad_out = (d["d_pre"], d["d_post"], d["d_comb"]) if mode in ("B", "F+B") else None
            if is_cand:
                mhc_mod = named["mhc"]
                fwd = lambda tx, tfn, ts, tb: mhc_mod.mhc_mixes(
                    tx, tfn, ts, tb, norm_eps=NORM_EPS, hc_mult=HC_MULT, sinkhorn_iters=SINKHORN_ITERS, hc_eps=HC_EPS,
                )
                call = "mhc.mhc_mixes"
            else:
                tmhc, F = named["triton_mhc"], named["functional"]

                def fwd(tx, tfn, ts, tb):
                    xn = tmhc.unweighted_rms_norm(tx.reshape(tx.shape[0], HC_DIM), NORM_EPS)
                    raw = F.linear(xn, tfn)
                    pre, post, comb = tmhc.mhc_mix_tail(raw, ts, tb, HC_MULT, 2.0, HC_EPS)
                    comb = tmhc.sinkhorn_normalize(comb, SINKHORN_ITERS, HC_EPS)
                    return pre, post, comb

                call = "triton_mhc.(unweighted_rms_norm+F.linear+mhc_mix_tail+sinkhorn_normalize)"
            route.update(call=call, workspace_bytes=None, configuration={"instance": inst, "hc_mult": HC_MULT, "H": H})
            return _bind_autograd_op(
                torch, mode,
                lambda rg: (x.detach().requires_grad_(rg), fn.detach().requires_grad_(rg),
                            scale.detach().requires_grad_(rg), base.detach().requires_grad_(rg)),
                lambda inps: inps,
                fwd, grad_out,
            )

        if inst == "pre_collapse":
            x, pre = d["x"], d["pre"]
            grad_out = (d["dy"],) if mode in ("B", "F+B") else None
            if is_cand:
                fn_op, call = named["mhc"].mhc_pre_collapse, "mhc.mhc_pre_collapse"
            else:
                fn_op, call = named["triton_mhc"].hc_collapse, "triton_mhc.hc_collapse"
            route.update(call=call, workspace_bytes=0, configuration={"instance": inst, "hc_mult": HC_MULT, "H": H})
            return _bind_autograd_op(
                torch, mode,
                lambda rg: (x.detach().requires_grad_(rg), pre.detach().requires_grad_(rg)),
                lambda inps: inps,
                fn_op, grad_out,
            )

        # post_expand
        x, res, post, comb = d["x"], d["residual"], d["post"], d["comb"]
        grad_out = (d["dy"],) if mode in ("B", "F+B") else None
        if is_cand:
            mhc_mod = named["mhc"]
            fwd = lambda tx, tr, tp, tc: mhc_mod.mhc_post_expand(tx, tr, tp, tc)
            call = "mhc.mhc_post_expand"
        else:
            tmhc = named["triton_mhc"]
            # VeOmni triton_mhc.hc_post_mix takes (residual, output, post, comb)
            fwd = lambda tx, tr, tp, tc: tmhc.hc_post_mix(tr, tx, tp, tc)
            call = "triton_mhc.hc_post_mix"
        route.update(call=call, workspace_bytes=0, configuration={"instance": inst, "hc_mult": HC_MULT, "H": H})
        return _bind_autograd_op(
            torch, mode,
            lambda rg: (x.detach().requires_grad_(rg), res.detach().requires_grad_(rg),
                        post.detach().requires_grad_(rg), comb.detach().requires_grad_(rg)),
            lambda inps: inps,
            fwd, grad_out,
        )

    if family == "engram":
        h, key, val, qw, kw = d["x"], d["key"], d["value"], d["q_weight"], d["k_weight"]
        grad_out = (d["dy"],) if mode in ("B", "F+B") else None
        if provider == "dsv41_engram":
            eg = named["engram"]
            fwd = lambda th, tk, tv, tq, tkw: eg.engram_gate(th, tk, tv, tq, tkw, eps=NORM_EPS, clamp_min=ENGRAM_CLAMP)
            call = "engram.engram_gate"
        else:
            fwd = lambda th, tk, tv, tq, tkw: _torch_engram_gate(torch, th, tk, tv, tq, tkw)
            call = "torch_dsv41_engram_ref"
        route.update(call=call, workspace_bytes=0, configuration={"hc_mult": HC_MULT, "H": H, "eps": NORM_EPS})
        return _bind_autograd_op(
            torch, mode,
            lambda rg: (h.detach().requires_grad_(rg), key.detach().requires_grad_(rg),
                        val.detach().requires_grad_(rg), qw.detach().requires_grad_(rg), kw.detach().requires_grad_(rg)),
            lambda inps: inps,
            fwd, grad_out,
        )

    if family == "rope":
        inv = bool(ROPE_SHAPES[inst]["inverse"])
        x, pos, cs = d["x"], d["positions"], d["cos_sin"]
        grad_out = (d["dy"],) if mode in ("B", "F+B") else None
        if provider == "dsv41_rope":
            rr = named["router_rope"]
            if mode == "F_inference":
                route.update(call=f"dsv41_interleaved_rope_forward(inverse={inv})", workspace_bytes=0,
                             configuration={"heads": ROPE_HEADS, "rotary_dim": ROPE_DIM, "inverse": inv})
                return lambda: (rr.dsv41_interleaved_rope_forward(x, pos, cs, inverse=inv),)
            fwd = lambda tx: rr.dsv41_interleaved_rope(tx, pos, cs, inverse=inv)
            call = f"dsv41_interleaved_rope(inverse={inv})"
        else:
            fwd = lambda tx: _torch_interleaved_rope(torch, tx, pos, cs, inv)
            call = f"torch_dsv41_rope(inverse={inv})"
        route.update(call=call, workspace_bytes=0, configuration={"heads": ROPE_HEADS, "rotary_dim": ROPE_DIM, "inverse": inv})
        return _bind_autograd_op(
            torch, mode,
            lambda rg: (x.detach().requires_grad_(rg),),
            lambda inps: inps,
            fwd, grad_out,
        )

    # moe_route
    bias, bias_vl, image_mask = d["bias"], d["bias_vl"], d["image_mask"]
    if inst == "topk":
        logits = d["x"]
        if provider == "dsv41_route":
            rr = named["router_rope"]
            route.update(call="dsv41_noaux_tc_routing", workspace_bytes=0,
                         configuration={"E": ROUTE_E, "K": ROUTE_K, "scale": ROUTE_SCALE})
            return lambda: rr.dsv41_noaux_tc_routing(
                logits, bias, bias_vl, image_mask, top_k=ROUTE_K, norm_topk_prob=True, routed_scaling_factor=ROUTE_SCALE,
            )
        F = named["functional"]
        route.update(call="torch_dsv41_route(sqrtsoftplus+noaux_tc+topk6)", workspace_bytes=0,
                     configuration={"E": ROUTE_E, "K": ROUTE_K, "scale": ROUTE_SCALE})
        return lambda: _torch_dsv41_route(torch, F, logits, bias, bias_vl, image_mask)

    # full_router: hidden [T, 5120] x weight [384, 5120] -> topk_weights [T, 6], topk_ids [T, 6]
    x, weight = d["x"], d["weight"]
    d_weights = d.get("d_weights")
    if provider == "dsv41_route":
        rr = named["router_rope"]
        fwd = lambda tx, tw: rr.dsv41_topk_router(
            tx, tw, bias, bias_vl, image_mask, top_k=ROUTE_K, norm_topk_prob=True, routed_scaling_factor=ROUTE_SCALE,
        )[1:]
        call = "dsv41_topk_router"
    else:
        F = named["functional"]

        def fwd(tx, tw):
            lg = F.linear(tx.float(), tw.float())
            return _torch_dsv41_route(torch, F, lg, bias, bias_vl, image_mask)

        call = "torch_dsv41_full_router(F.linear+sqrtsoftplus+topk6)"
    route.update(call=call, workspace_bytes=0, configuration={"E": ROUTE_E, "K": ROUTE_K, "H": H, "scale": ROUTE_SCALE})
    if mode in ("F_inference", "F_training"):
        return lambda: fwd(x, weight)
    if mode == "B":
        with torch.inference_mode(False):
            xr = x.detach().requires_grad_(True)
            wr = weight.detach().requires_grad_(True)
            with torch.enable_grad():
                w0, ids0 = fwd(xr, wr)
        torch.autograd.graph.set_override_stale_capture_stream(True)

        def run_b():
            with torch.inference_mode(False), torch.enable_grad():
                return torch.autograd.grad((w0,), (xr, wr), (d_weights,), retain_graph=True)

        run_b._saved_state = (w0, ids0)
        return run_b

    def run_fb():
        with torch.inference_mode(False), torch.enable_grad():
            xr = x.detach().requires_grad_(True)
            wr = weight.detach().requires_grad_(True)
            w, ids = fwd(xr, wr)
            dx, dw = torch.autograd.grad((w,), (xr, wr), (d_weights,))
        return w.detach(), ids.detach(), dx.detach(), dw.detach()

    return run_fb


def _mut_key(case, d):
    family, inst, mode = case["family"], case.get("instance"), case["mode"]
    if mode == "B":
        if family == "mhc" and inst == "mixes":
            return d["d_pre"]
        if family == "moe_route":
            return d["d_weights"]
        return d["dy"]
    return d["x"]


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    base = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=_make_inputs,
        bind_fn=lambda _idx, d, route: bind_leaf(base, c, modules, d, route),
        mut_key_fn=_mut_key,
        tag=f"dsv41_{c['family']}",
        warmup_inference_mode=(c["mode"] == "F_inference"),
    )


def report_describe(family, instance):
    return FAMILIES[family]["shapes"][instance]["role"]


def report_info(family, *, fam, instance, mode, phase, baseline="", version="", **_):
    del fam, mode, phase, baseline, version
    blurb = {
        "mhc": "Baseline: VeOmni Triton mHC (`veomni.ops.kernels.mhc.vendor.triton_mhc`).",
        "engram": "Baseline: PyTorch FP32 Engram signed-sqrt normalized-dot gate reference.",
        "rope": "Baseline: PyTorch FP32 interleaved RoPE-64 forward/inverse reference.",
        "moe_route": "Baseline: PyTorch FP32 `sqrt(softplus)` VL-aware NoAux-TC Top-6 router reference.",
    }[family]
    return {"describe": report_describe(family, instance), "blurb": blurb, "reuse": None}
