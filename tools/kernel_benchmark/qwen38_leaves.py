# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.8-Flash-Next leaf families: ``moe_route`` (E=512, K=10) and ``rope`` (QSA fused Q/K RMSNorm + partial RoPE-64 + gate).

* ``moe_route`` (instance ``topk``): ``moe_routing.ordered_topk(logits, 10)`` across 48 MoE layers (``E=512, K=10``)
  vs vLLM ``vllm._custom_ops.topk_softmax(..., renormalize=True)`` (``vllm_route``) and HF PyTorch
  ``softmax(fp32) + topk(10) + renorm`` (``torch_qwen38_route``).
* ``rope`` (instance ``qsa_qk_gate``): ``qwen38_qsa_contiguous.qwen38_qsa_contiguous_qk_gate`` across 12 QSA layers
  (fusing zero-centered Q/K RMSNorm width 256, partial RoPE ``rotary_dim=64``, and ``[T, 24, 256]`` gate extraction)
  vs PyTorch ATen ``F.rms_norm`` + partial RoPE-64 + split composition.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

import math

from . import contract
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
QWEN38_E, QWEN38_K = 512, 10
QSA_Q_HEADS, QSA_KV_HEADS, QSA_HEAD_DIM, QSA_ROTARY_DIM = 24, 2, 256, 64

_SLUG = {
    "moe_route": "route",
    "rope": "rope",
}

_MOD_ROUTING = "invariant_kernel.kernels.common.moe.routing"
_MOD_QSA_CONTIG = "invariant_kernel.kernels.qwen38.qsa.contiguous"
_MOD_VLLM_OPS = "vllm._custom_ops"

VLLM_ROUTE_BASELINE = "vllm_route"
TORCH_ROUTE_BASELINE = "torch_qwen38_route"
MOE_ROUTE_BASELINES = (VLLM_ROUTE_BASELINE, TORCH_ROUTE_BASELINE)
MOE_ROUTE_BASELINE_SLUG = {
    VLLM_ROUTE_BASELINE: "vllm",
    TORCH_ROUTE_BASELINE: "torch",
    "qwen38_route": "self",
}

_NO_BWD_ROUTE = (
    "router backward is native PyTorch autograd math on the saved top-10 ids inside the MoE VJP "
    "(integrations/transformers/moe_native_backward.py:78-83), not a standalone kernel"
)
_NO_BWD_QK_GATE = (
    "HF/FSDP QSA backward runs an eager PyTorch autograd surrogate for q_norm/k_norm + partial RoPE "
    "(integrations/transformers/qwen3_8/qsa_backward.py:9-16,46-54); no fused backward kernel is wired yet"
)

MOE_ROUTE_SHAPES = {
    "topk": {
        "width": QWEN38_E,
        "rows_per_token": 1,
        "count": 48,
        "modes": ("F_inference", "F_training"),
        "na": {m: _NO_BWD_ROUTE for m in ("B", "F+B")},
        "sources": [
            "src/invariant_kernel/kernels/qwen38/moe_complete.py:48 (ordered_topk(logits, 10))",
            "src/invariant_kernel/kernels/common/moe/routing.py:47-64 (ordered_topk E=512, K=10)",
        ],
    }
}

ROPE_SHAPES = {
    "qsa_qk_gate": {
        "width": QSA_HEAD_DIM,
        "rows_per_token": 1,
        "count": 12,
        "modes": ("F_inference", "F_training"),
        "na": {m: _NO_BWD_QK_GATE for m in ("B", "F+B")},
        "sources": [
            "src/invariant_kernel/kernels/qwen38/qsa/contiguous.py:270 (_qwen38_qsa_contiguous_qk_gate_kernel)",
            "src/invariant_kernel/kernels/qwen38/qsa/contiguous.py:372 (qwen38_qsa_contiguous_qk_gate)",
            "src/invariant_kernel/integrations/transformers/qwen3_8/qsa_backward.py:46-54",
        ],
    }
}

FAMILIES = {
    "moe_route": {
        "priority": "P1",
        "candidate": "qwen38_route",
        "baseline": TORCH_ROUTE_BASELINE,
        "baselines": MOE_ROUTE_BASELINES,
        "shapes": MOE_ROUTE_SHAPES,
    },
    "rope": {
        "priority": "P1",
        "candidate": "qwen38_qk_gate",
        "baseline": "torch_qwen38_qk_gate",
        "shapes": ROPE_SHAPES,
    },
}

CONTROLS = {
    family: tuple(
        {"tag": tag, "control": control, "mode": mode, "instance": instance, "n": n, "phase": phase}
        for tag, control, mode, instance, n, phase in rows
    )
    for family, rows in {
        "moe_route": (
            ("aa", "aa", "F_inference", "topk", 1024, "prefill"),
            ("aa", "aa", "F_training", "topk", 1024, "prefill"),
            ("2x", "known_2x", "F_inference", "topk", 65536, "prefill"),
            ("aa", "aa", "F_inference", "topk", 1, "decode"),
            ("2x", "known_2x", "F_inference", "topk", 1, "decode"),
        ),
        "rope": (
            ("aa", "aa", "F_inference", "qsa_qk_gate", 1024, "prefill"),
            ("aa", "aa", "F_training", "qsa_qk_gate", 1024, "prefill"),
            ("2x", "known_2x", "F_inference", "qsa_qk_gate", 16384, "prefill"),
            ("aa", "aa", "F_inference", "qsa_qk_gate", 1, "decode"),
            ("2x", "known_2x", "F_inference", "qsa_qk_gate", 1, "decode"),
        ),
    }.items()
}


def leaf_cell_id(family, cell):
    axis = "all" if cell.get("scope") == "all" else (
        cell["length"] if cell["phase"] == "prefill" else cell["concurrency"]
    )
    head = f"qwen38-{_SLUG[family]}-{cell['instance']}-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
    if cell.get("support") == "not_applicable":
        return head + "-na"
    if family == "moe_route" and cell.get("baseline") == VLLM_ROUTE_BASELINE:
        return f"{head}-{MOE_ROUTE_BASELINE_SLUG[VLLM_ROUTE_BASELINE]}"
    return head


def leaf_cells(family, *, phase, mode=None, lengths=None, concurrencies=None, baselines=None):
    if phase not in ("prefill", "decode"):
        raise ValueError("unknown phase")
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    spec = FAMILIES[family]
    allowed_baselines = spec.get("baselines", (spec["baseline"],))
    if baselines is not None:
        bl_tuple = tuple(baselines)
        unknown = set(bl_tuple) - set(allowed_baselines)
        if unknown:
            raise ValueError(f"unknown qwen38 {family} baseline(s): {sorted(unknown)}")
    else:
        bl_tuple = (spec["baseline"],)
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    concurrencies = CONCURRENCIES if concurrencies is None else concurrencies
    modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
    for name, shape in spec["shapes"].items():
        for md in modes:
            base = {
                "family": family, "model": "qwen38", "phase": phase, "mode": md, "instance": name,
                "width": shape["width"], "rows_per_token": shape["rows_per_token"],
                "kv_length": None, "window": None, "priority": spec["priority"], "candidate": spec["candidate"],
            }
            if md not in shape["modes"]:
                n, b = (PREFILL_LENGTHS[0], 1) if phase == "prefill" else (1, CONCURRENCIES[0])
                rows = n * b * shape["rows_per_token"]
                cell = {
                    **base, "baseline": None, "length": n, "concurrency": b, "rows": rows,
                    "rounds": rounds_for(rows), "support": "not_applicable", "scope": "all", "axis": "all",
                    "na_kind": "no_call_site",
                    "reason": f"all {'lengths' if phase == 'prefill' else 'concurrencies'}: {shape['na'][md]}",
                    "resource_review": False,
                }
                cell["cell_id"] = leaf_cell_id(family, cell)
                yield cell
                continue
            points = [(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]
            for n, b in points:
                positive(n, "length")
                positive(b, "concurrency")
                for bl in bl_tuple:
                    cell = {
                        **base, "baseline": bl, "length": n, "concurrency": b,
                        "support": "runtime_probe_required",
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
        raise ValueError(f"{family} instance/width/rows_per_token must match qwen38_leaves.FAMILIES")
    if c["mode"] not in shape["modes"]:
        raise ValueError(f"{family}/{c['instance']}: mode {c['mode']} is not_applicable ({shape['na'][c['mode']]})")
    if c["mode"] in TRAINING_MODES and c["phase"] != "prefill":
        raise ValueError(f"{c['mode']} is a training mode: no decode phase")
    if "kv_length" in c or "routing" in c:
        raise ValueError(f"{family} cases do not carry kv_length or routing")
    if m is not None and m["arms"]["candidate"]["provider"] != spec["candidate"]:
        raise ValueError(f"candidate provider {m['arms']['candidate']['provider']!r} is invalid for qwen38/{family}")
    if m is not None and m.get("control", "none") == "none":
        allowed = spec.get("baselines", (spec["baseline"],))
        if m["arms"]["baseline"]["provider"] not in allowed:
            raise ValueError(
                f"baseline provider {m['arms']['baseline']['provider']!r} is invalid for qwen38/{family} "
                f"(allowed: {list(allowed)})"
            )


def baseline_of(c, m):
    spec = FAMILIES[c["family"]]
    provider = m["arms"]["baseline"]["provider"]
    allowed = spec.get("baselines", (spec["baseline"],))
    return provider if provider in allowed else None


def output_names(case):
    if case["family"] == "moe_route":
        return ("weights", "ids")
    return ("q", "k", "gate")


def expected_outputs(case, provider=None):
    del provider
    rows = case_rows(case)
    if case["family"] == "moe_route":
        return [
            {"shape": [rows, QWEN38_K], "dtype": "torch.float32"},
            {"shape": [rows, QWEN38_K], "dtype": "torch.int32"},
        ]
    return [
        {"shape": [rows, QSA_Q_HEADS, QSA_HEAD_DIM], "dtype": "torch.bfloat16"},
        {"shape": [rows, QSA_KV_HEADS, QSA_HEAD_DIM], "dtype": "torch.bfloat16"},
        {"shape": [rows, QSA_Q_HEADS, QSA_HEAD_DIM], "dtype": "torch.bfloat16"},
    ]


def fidelity(cell):
    if cell["family"] == "moe_route":
        return {"mae": 1e-6, "cosine": 0.999999, "output_mae": {"ids": 0.0}}
    return {"mae": 3e-3, "cosine": 0.9999}


def manifest_fidelity(cell, m):
    m["fidelity"] = fidelity(cell)


def resource_parts(cell, dims=None):
    del dims
    rows = case_rows(cell)
    if cell["family"] == "moe_route":
        return {"logits_bf16": rows * QWEN38_E * 2, "weights_ids": rows * QWEN38_K * 8, "softmax_fp32": rows * QWEN38_E * 4}
    q_gate = rows * 2 * QSA_Q_HEADS * QSA_HEAD_DIM * 2
    k_bytes = rows * QSA_KV_HEADS * QSA_HEAD_DIM * 2
    return {"q_raw_k_raw": q_gate + k_bytes, "outputs_q_k_gate": q_gate + k_bytes, "cos_sin": 2 * rows * 32 * 4}


def template(family, *, mode=None, instance=None, model="qwen38", baseline=None):
    from .__main__ import skeleton
    spec = FAMILIES[family]
    inst = instance or next(iter(spec["shapes"]))
    shape = spec["shapes"][inst]
    md = mode or shape["modes"][0]
    allowed = spec.get("baselines", (spec["baseline"],))
    bl = spec["baseline"] if baseline is None else baseline
    if bl not in allowed:
        raise ValueError(f"unknown qwen38 {family} baseline {bl!r} (allowed: {list(allowed)})")
    m = skeleton(
        {
            "model": model, "family": family, "phase": "prefill", "mode": md, "length": 1024,
            "concurrency": 1, "width": shape["width"], "rows_per_token": shape["rows_per_token"],
            "instance": inst, "priority": spec["priority"],
        },
        (spec["candidate"], bl),
    )
    m["fidelity"] = fidelity({**m["case"], "rows": 1024})
    return m


def provider_modules(provider, case):
    prov = provider.removesuffix("_twice")
    family = case.get("family")
    if family == "moe_route":
        if prov == "qwen38_route":
            return (_MOD_ROUTING,)
        if prov == VLLM_ROUTE_BASELINE:
            return (_MOD_VLLM_OPS,)
        if prov == TORCH_ROUTE_BASELINE:
            return ("torch",)
        raise ValueError(f"unknown qwen38 moe_route provider {provider!r}")
    if family == "rope":
        if prov == "qwen38_qk_gate":
            return (_MOD_QSA_CONTIG,)
        if prov == "torch_qwen38_qk_gate":
            return ("torch.nn.functional",)
        raise ValueError(f"unknown qwen38 rope provider {provider!r}")
    raise KeyError(family)


def _randn_bf16(torch, shape, g, scale=1.0, chunk_rows=8192):
    out = torch.empty(shape, dtype=torch.bfloat16)
    cols = math.prod(shape[1:])
    flat = out.view(shape[0], cols)
    for start in range(0, shape[0], chunk_rows):
        stop = min(start + chunk_rows, shape[0])
        blk = torch.randn((stop - start, cols), generator=g, dtype=torch.float32) * scale
        flat[start:stop] = blk.to(torch.bfloat16)
    return out


def make_inputs(case, seed):
    import torch
    from .leaves import make_route_logits

    rows = case_rows(case)
    if case["family"] == "moe_route":
        return {"x": make_route_logits(rows, seed, experts=QWEN38_E)}
    g = torch.Generator(device="cpu").manual_seed(seed)
    pos = torch.arange(rows, dtype=torch.float32).unsqueeze(1)
    inv_freq = 1.0 / (1000000.0 ** (torch.arange(0, QSA_ROTARY_DIM, 2, dtype=torch.float32) / QSA_ROTARY_DIM))
    freqs = pos * inv_freq.unsqueeze(0)
    freqs2 = torch.cat([freqs, freqs], dim=-1)
    return {
        "x": _randn_bf16(torch, (rows, 2 * QSA_Q_HEADS * QSA_HEAD_DIM), g),
        "k_raw": _randn_bf16(torch, (rows, QSA_KV_HEADS * QSA_HEAD_DIM), g),
        "q_weight": _randn_bf16(torch, (QSA_HEAD_DIM,), g, scale=0.25),
        "k_weight": _randn_bf16(torch, (QSA_HEAD_DIM,), g, scale=0.25),
        "cos": torch.cos(freqs2).to(torch.bfloat16).contiguous(),
        "sin": torch.sin(freqs2).to(torch.bfloat16).contiguous(),
    }


def _apply_partial_rope_torch(torch, x, cos, sin):
    # Half-split rotary_dim=64 on [rows, H, 256], leaving [..., 64:] unchanged.
    rot, passthrough = x[..., :QSA_ROTARY_DIM], x[..., QSA_ROTARY_DIM:]
    x1, x2 = rot[..., :32].float(), rot[..., 32:64].float()
    c, s = cos[..., :32].float().unsqueeze(1), sin[..., :32].float().unsqueeze(1)
    r1 = (x1 * c - x2 * s).to(torch.bfloat16)
    r2 = (x2 * c + x1 * s).to(torch.bfloat16)
    return torch.cat([r1, r2, passthrough], dim=-1)


def bind_leaf(provider, case, modules, d, route):
    import torch

    family = case["family"]
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
    if family == "moe_route":
        logits = d["x"]
        if provider == "qwen38_route":
            fn = named["routing"].ordered_topk
            route.update(
                call="ordered_topk(logits, 10)",
                workspace_bytes=0,
                configuration={"experts": QWEN38_E, "top_k": QWEN38_K},
            )
            return lambda: fn(logits, QWEN38_K)
        if provider == VLLM_ROUTE_BASELINE:
            fn = named["_custom_ops"].topk_softmax
            rows = logits.shape[0]
            route.update(
                call="vllm._custom_ops.topk_softmax(weights, ids, token_expert_indices, logits, renormalize=True)",
                workspace_bytes=rows * QWEN38_K * 4,
                configuration={
                    "experts": QWEN38_E,
                    "top_k": QWEN38_K,
                    "renormalize": True,
                    "input_dtype": str(logits.dtype),
                    "outputs": "weights FP32, ids int32",
                },
            )

            def run_vllm_route():
                weights = torch.empty((rows, QWEN38_K), dtype=torch.float32, device=logits.device)
                ids = torch.empty((rows, QWEN38_K), dtype=torch.int32, device=logits.device)
                token_expert_indices = torch.empty((rows, QWEN38_K), dtype=torch.int32, device=logits.device)
                fn(weights, ids, token_expert_indices, logits, renormalize=True)
                return weights, ids

            return run_vllm_route
        if provider != TORCH_ROUTE_BASELINE:
            raise ValueError(f"unknown qwen38 moe_route provider {provider!r}")
        route.update(
            call="softmax(fp32)+topk(10)+renorm+int32",
            workspace_bytes=None,
            configuration={"experts": QWEN38_E, "top_k": QWEN38_K},
        )

        def run_route_base():
            probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
            vals, idx = torch.topk(probs, QWEN38_K, dim=-1)
            vals = vals / vals.sum(dim=-1, keepdim=True)
            return vals, idx.to(torch.int32)

        return run_route_base

    # rope: qsa_qk_gate
    q_raw, k_raw, qw, kw, cos, sin = d["x"], d["k_raw"], d["q_weight"], d["k_weight"], d["cos"], d["sin"]
    rows = q_raw.shape[0]
    if provider == "qwen38_qk_gate":
        fn = named["contiguous"].qwen38_qsa_contiguous_qk_gate
        route.update(
            call="qwen38_qsa_contiguous_qk_gate",
            workspace_bytes=0,
            configuration={"q_heads": QSA_Q_HEADS, "kv_heads": QSA_KV_HEADS, "head_dim": QSA_HEAD_DIM, "rotary_dim": QSA_ROTARY_DIM},
        )
        return lambda: fn(q_raw, k_raw, cos, sin, qw, kw, eps=EPS)

    F = named["functional"]
    route.update(
        call="F.rms_norm(1+w) + partial_rope_64 + gate_split",
        workspace_bytes=0,
        configuration={"q_heads": QSA_Q_HEADS, "kv_heads": QSA_KV_HEADS, "head_dim": QSA_HEAD_DIM, "rotary_dim": QSA_ROTARY_DIM},
    )

    def run_qk_base():
        q_and_gate = q_raw.view(rows, QSA_Q_HEADS, 2 * QSA_HEAD_DIM)
        q_in, gate = q_and_gate[..., :QSA_HEAD_DIM], q_and_gate[..., QSA_HEAD_DIM:].contiguous()
        k_in = k_raw.view(rows, QSA_KV_HEADS, QSA_HEAD_DIM)
        qn = F.rms_norm(q_in, (QSA_HEAD_DIM,), eps=EPS) * (1.0 + qw).to(torch.bfloat16)
        kn = F.rms_norm(k_in, (QSA_HEAD_DIM,), eps=EPS) * (1.0 + kw).to(torch.bfloat16)
        return _apply_partial_rope_torch(torch, qn, cos, sin), _apply_partial_rope_torch(torch, kn, cos, sin), gate

    return run_qk_base


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    from ._bases import prepare_rotated_host_inputs

    c = manifest["case"]
    base = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=make_inputs,
        bind_fn=lambda _idx, d, route: bind_leaf(base, c, modules, d, route),
        tag=f"qwen38_{c['family']}",
    )


def report_describe(instance):
    if instance == "topk":
        return f"MoE top-{QWEN38_K} of {QWEN38_E} ordered routing (48 layers)"
    return f"QSA fused Q/K RMSNorm (width {QSA_HEAD_DIM}) + partial RoPE-{QSA_ROTARY_DIM} + gate split (12 layers)"


def report_info(*, fam, instance, mode, phase, baseline="", version="", **_):
    del phase
    describe = report_describe(instance)
    if instance == "topk":
        eff_base = baseline or fam.get("baseline", TORCH_ROUTE_BASELINE)
        if eff_base == VLLM_ROUTE_BASELINE:
            blurb = (
                f"Baseline: {fam['baseline_name']} {version} "
                "(`vllm._custom_ops.topk_softmax(..., renormalize=True)`)."
            )
        else:
            blurb = f"Baseline: {fam['baseline_name']} {version} (`torch.softmax(fp32) + topk(10) + renorm`)."
    else:
        blurb = f"Baseline: {fam['baseline_name']} {version} (`F.rms_norm` zero-centered + partial RoPE-64 + gate split)."
    reuse = "`reuse`: F_training executes the same forward kernel as F_inference prefill." if mode == "F_training" else None
    out = {"describe": describe, "blurb": blurb, "reuse": reuse}
    if instance == "topk" and baseline:
        out["title"] = f"baseline `{baseline}`"
    return out
