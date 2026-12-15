# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.5 small-kernel ("leaf") families: strided q/k HEADS RMSNorm, GDN gated RMSNorm, MoE ordered top-8 routing,
fused-add zero-centred RMSNorm.

Everything family-specific lives here (shapes with sources, matrices, inputs, adapters, fidelity, controls); the shared
harness files only dispatch into this module. Importing it is CPU-only and imports no torch (torch is imported inside
functions). `contract` is imported at module level, so `contract` imports this module lazily, inside functions.

Families (manifest `case.family`):

* ``rms_norm`` + the four *HEADS-layout* instances (``q_norm_rollout`` ...): the real 3-D strided q/k views the model
  passes to the norm kernel. They extend the existing RMSNorm family (same providers, same Liger baseline).
* ``gdn_gated_norm``: ``qwen35_gdn_gated_rms_norm_forward`` and the training VJP ``native_gated_norm_vjp`` versus FLA
  ``fla.modules.fused_norm_gate`` (pinned FLA source checkout, see ``fla_source``).
* ``moe_route``: ``moe_routing._ordered_topk_kernel`` (E=256, K=8) versus the HF/torch softmax + topk + renorm composition.
* ``fused_add_norm``: ``qwen35_fused_add_zero_centered_rms_norm_forward`` versus (torch add +) Liger ``fused_add_rms_norm``.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys

from . import registry
from ._bases import Unsupported, prepare_rotated_host_inputs


_TRAINING = ("F_training", "B", "F+B")      # == contract.TRAINING_MODES (checked by tests); no contract import at module level


def _contract():
    from . import contract
    return contract


def case_rows(case):
    return _contract().case_rows(case)


def rounds_for(rows):
    return _contract().rounds_for(rows)

EPS = 1e-6                      # QWEN35_SHAPES eps (transformers/qwen3_5/modeling.py:308 fallback)
_S = "src/invariant_kernel/integrations"
_K = "src/invariant_kernel/kernels"
_NORM = "invariant_kernel.kernels.qwen35.norm_rope"
_HF = "invariant_kernel.integrations.transformers.qwen3_5.modeling"
_NATIVE_BWD = "invariant_kernel.integrations.transformers.qwen3_5.native_backward"
_GATED_STATS = "invariant_kernel.kernels.gdn.gated_norm_stats"
_ROUTING = "invariant_kernel.kernels.common.moe.routing"
_QWEN35_MOE = "invariant_kernel.kernels.qwen35.moe"
_FLA_MODULE = "fla.modules.fused_norm_gate"
_QUACK_TOPK = "quack.topk"
_QUACK_RMS = "quack.rmsnorm"
QUACK_TOPK_BASELINE = "quack_topk"
QUACK_ADD_NORM_BASELINE = "quack_add_norm"
MOE_ROUTE_BASELINES = ("torch_route", QUACK_TOPK_BASELINE)
MOE_ROUTE_BASELINE_SLUG = {"torch_route": "torch", QUACK_TOPK_BASELINE: "quack", "qwen35_route": "self"}
FUSED_ADD_NORM_BASELINES = ("liger_add_norm", QUACK_ADD_NORM_BASELINE)
FUSED_ADD_NORM_BASELINE_SLUG = {"liger_add_norm": "liger", QUACK_ADD_NORM_BASELINE: "quack", "qwen35_add_norm": "self"}
FLA_REVISION = "ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0"        # fla_backward.py:_QUALIFIED_FLA_REVISION
FLA_SOURCE_ENV = "KBENCH_FLA_SOURCE"
FLA_SOURCE_DEFAULT = str(Path("~/.cache/invariant_kernel/fla-source").expanduser())

LEAF_FAMILIES = registry.LEAF_FAMILIES
LEAF_PROVIDERS = {"qwen35_gated_norm", "qwen35_gated_norm_twice", "fla_gated_norm",
                  "qwen35_route", "qwen35_route_twice", "torch_route", QUACK_TOPK_BASELINE,
                  "qwen35_add_norm", "qwen35_add_norm_twice", "liger_add_norm", QUACK_ADD_NORM_BASELINE}
ROUTE_E, ROUTE_K = registry.ROUTE_E, registry.ROUTE_K


def fla_source():
    return os.environ.get(FLA_SOURCE_ENV, "").strip() or FLA_SOURCE_DEFAULT


def fla_revision():
    """Git revision of the FLA checkout (evidence only); None when it is not a git checkout."""
    try:
        return subprocess.run(["git", "-C", fla_source(), "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=30, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        return None


def ensure_paths(case):
    """Make the pinned FLA checkout importable for the families that use it (a no-op once it is on sys.path)."""
    if case.get("family") == "gdn_gated_norm" and fla_source() not in sys.path:
        sys.path.insert(0, fla_source())


def extra_roots(case):
    """Source roots (besides src/ and site-packages) searched when pinning this case's provider modules."""
    return (Path(fla_source()),) if case.get("family") == "gdn_gated_norm" else ()


# --------------------------------------------------------------------------- shapes (sourced)
# The sourced tables live in `registry`, keyed by (family, model); these are the leaf views of them.
RMS_HEADS_SHAPES = registry.RMS_HEADS_SHAPES
GATED_SHAPES = registry.value(registry.entry("gdn_gated_norm", "qwen35"), "shapes")
ROUTE_SHAPES = registry.value(registry.entry("moe_route", "qwen35"), "shapes")
ADD_NORM_SHAPES = registry.value(registry.entry("fused_add_norm", "qwen35"), "shapes")

# Slug, candidate, baseline, shapes and priority of each leaf family: a view of the registry entries.
FAMILIES = {family: registry.ENTRIES[(family, "qwen35")] for family in LEAF_FAMILIES}
_MODE_SLUG = {"F_inference": "finf", "F_training": "ftrain", "B": "b", "F+B": "fb"}
BASELINE_NAME = {"gdn_gated_norm": "FLA fused_norm_gate", "moe_route": "torch softmax+topk (HF Qwen3_5MoeTopKRouter)",
                 "fused_add_norm": "Liger fused_add_rms_norm", "rms_norm": "Liger-Kernel"}
BASELINE_PACKAGE = {"gdn_gated_norm": "flash-linear-attention", "moe_route": "torch", "fused_add_norm": "liger-kernel"}


def is_heads(case):
    return (case.get("model", "qwen35") == "qwen35"
            and case.get("family") == "rms_norm" and case.get("instance") in RMS_HEADS_SHAPES)


def handles(case):
    return case.get("model", "qwen35") == "qwen35" and (case.get("family") in FAMILIES or is_heads(case))


# --------------------------------------------------------------------------- matrix
def na_cell(base, reason):
    cell = {**base, "support": "not_applicable", "reason": reason, "resource_review": False, "axis": "all"}
    return cell


def leaf_cell_id_of(family, cell):
    return leaf_cell_id(family, cell)


def baseline_of(c, m):
    family = c["family"]
    provider = m["arms"]["baseline"]["provider"]
    if family == "moe_route":
        return provider if provider in MOE_ROUTE_BASELINES else None
    if family == "fused_add_norm":
        return provider if provider in FUSED_ADD_NORM_BASELINES else None
    return FAMILIES[family]["baseline"]


def leaf_cell_id(family, cell):
    axis = cell["length"] if cell["phase"] == "prefill" else cell["concurrency"]
    head = f"qwen35-{FAMILIES[family]['slug']}-{cell['instance']}-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
    if cell.get("support") == "not_applicable":
        return head + "-na"
    if family == "moe_route" and cell.get("baseline") == QUACK_TOPK_BASELINE:
        return f"{head}-{MOE_ROUTE_BASELINE_SLUG[QUACK_TOPK_BASELINE]}"
    if family == "fused_add_norm" and cell.get("baseline") == QUACK_ADD_NORM_BASELINE:
        return f"{head}-{FUSED_ADD_NORM_BASELINE_SLUG[QUACK_ADD_NORM_BASELINE]}"
    return head


def leaf_cells(family, *, phase, mode=None, lengths=None, concurrencies=None, baselines=None):
    """Required cells of one leaf family.

    F_inference: prefill (B=1, M = L x rows/token) and decode (M = concurrency x rows/token). Training modes: prefill only
    (decode for them is a contract error). An (instance, mode, phase) that cannot exist is ONE explicit declaration
    (support=not_applicable, `axis`="all"), never silently absent.
    """
    c = _contract()
    spec = FAMILIES[family]
    allowed_baselines = (
        MOE_ROUTE_BASELINES
        if family == "moe_route"
        else (FUSED_ADD_NORM_BASELINES if family == "fused_add_norm" else (spec["baseline"],))
    )
    if baselines is not None:
        if set(baselines) - set(allowed_baselines):
            raise ValueError(f"unknown {family} baseline {baselines!r}")
    lengths = c.PREFILL_LENGTHS if lengths is None else lengths
    concurrencies = c.CONCURRENCIES if concurrencies is None else concurrencies
    MODES, TRAINING_MODES, positive, resource_estimate = c.MODES, c.TRAINING_MODES, c.positive, c.resource_estimate
    if phase not in ("prefill", "decode"):
        raise ValueError("unknown phase")
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
    active_baselines = (
        (spec["baseline"],)
        if baselines is None
        else tuple(bp for bp in allowed_baselines if bp in baselines)
    )
    for name, shape in spec["shapes"].items():
        for md in modes:
            base = {"family": family, "model": "qwen35", "phase": phase, "mode": md, "instance": name,
                    "width": shape["width"], "rows_per_token": shape["rows_per_token"], "kv_length": None, "window": None,
                    "priority": spec["priority"], "candidate": spec["candidate"], "baseline": spec["baseline"]}
            if md not in shape["modes"]:
                n, b = (c.PREFILL_LENGTHS[0], 1) if phase == "prefill" else (1, 1)
                cell = na_cell({**base, "length": n, "concurrency": b, "rows": n * b * shape["rows_per_token"],
                                "rounds": rounds_for(n * b * shape["rows_per_token"])}, shape["na"][md])
                cell["cell_id"] = leaf_cell_id(family, cell)
                yield cell
                continue
            for b_prov in active_baselines:
                for n, b in ([(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]):
                    positive(n, "length"); positive(b, "concurrency")
                    cell = {**base, "baseline": b_prov, "length": n, "concurrency": b, "support": "runtime_probe_required"}
                    cell["rows"] = case_rows(cell)
                    cell["rounds"] = rounds_for(cell["rows"])
                    cell["cell_id"] = leaf_cell_id(family, cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > c.RESOURCE_REVIEW_BYTES
                    yield cell


# --------------------------------------------------------------------------- manifest-level checks
def validate_case(c, m):
    """Case-level checks of a leaf-family manifest (called from contract.validate_manifest)."""
    spec = FAMILIES[c["family"]]
    shape = spec["shapes"].get(c.get("instance"))
    if shape is None or (c["width"], c.get("rows_per_token")) != (shape["width"], shape["rows_per_token"]):
        raise ValueError(f"{c['family']} instance/width/rows_per_token must match leaves.FAMILIES shapes")
    if c["mode"] not in shape["modes"]:
        raise ValueError(f"{c['family']}/{c['instance']}: mode {c['mode']} is not_applicable ({shape['na'][c['mode']]})")
    if c["mode"] in _TRAINING and c["phase"] != "prefill":
        raise ValueError(f"{c['mode']} is a training mode: no decode phase")
    candidate = m["arms"]["candidate"]["provider"]
    if candidate != spec["candidate"]:
        raise ValueError(f"candidate provider {candidate!r} is not valid for the {c['family']} family")


def check_rms_heads(c):
    shape = RMS_HEADS_SHAPES[c["instance"]]
    if c["mode"] not in shape["modes"]:
        raise ValueError(f"rms_norm/{c['instance']}: mode {c['mode']} is not_applicable ({shape['na'][c['mode']]})")


def output_names(case):
    family, mode = case["family"], case.get("mode", "F_inference")
    if family == "gdn_gated_norm":
        return {"F_inference": ("y",), "F_training": ("y",), "B": ("dx", "dg", "dw"), "F+B": ("y", "dx", "dg", "dw")}[mode]
    if family == "moe_route":
        return ("logits", "weights", "ids") if case.get("instance", "route") == "route" else ("weights", "ids")
    return ("y", "added")


# Native dW dtype per provider (candidate returns the FP32 master dtype; FLA keeps the BF16 wire weight dtype).
GATED_DW_DTYPE = {"qwen35_gated_norm": "torch.float32", "fla_gated_norm": "torch.bfloat16"}


def expected_outputs(case, provider=None):
    provider = (provider or FAMILIES[case["family"]]["candidate"]).removesuffix("_twice")
    rows, width = case_rows(case), case["width"]
    family = case["family"]
    if family == "gdn_gated_norm":
        shapes = {"y": ([rows, 128], "torch.bfloat16"), "dx": ([rows, 128], "torch.bfloat16"),
                  "dg": ([rows, 128], "torch.bfloat16"), "dw": ([128], GATED_DW_DTYPE[provider])}
    elif family == "moe_route":
        shapes = {"logits": ([rows, ROUTE_E], "torch.float32"), "weights": ([rows, ROUTE_K], "torch.float32"),
                  "ids": ([rows, ROUTE_K], "torch.int32")}
    else:
        shapes = {"y": ([rows, width], "torch.bfloat16"), "added": ([rows, width], "torch.bfloat16")}
    return [{"shape": shapes[n][0], "dtype": shapes[n][1]} for n in output_names(case)]


def fidelity(cell):
    """Declared tolerances (PROPOSAL; calibrate on the first pilot before freezing). Justification in the runbook."""
    family = cell["family"]
    if family == "gdn_gated_norm":
        # y = ((x*rstd).bf16 * w).bf16 * silu(g) in the candidate vs one FP32 expression in FLA: up to ~2 BF16 roundings of a
        # value of magnitude ~0.5, i.e. MAE ~ 1e-3. dW sums rows x 32 terms of magnitude ~0.6, so it grows with sqrt(rows).
        f = {"mae": 3e-3, "cosine": 0.9999}
        if cell["mode"] in ("B", "F+B"):
            f["dw_mae"] = 3e-3 * math.sqrt(cell["rows"])
        return f
    if family == "moe_route":
        # tie-free BF16 logits (inputs are constructed distinct): ids/logits must match exactly; weights are FP32 renorms
        # computed by different (fused vs full-softmax) expressions: ~1e-7 relative, limit 1e-6 absolute on values <= 1.
        names = output_names(cell)
        return {"mae": 1e-6, "cosine": 0.999999, "output_mae": {n: 0.0 for n in ("ids", "logits") if n in names}}
    # fused add + norm: Liger gemma mode matches candidate's BF16 residual rounding (mae <= 1e-3);
    # QuACK rmsnorm_fwd(residual=) normalizes FP32 X+R directly (~1 BF16 rounding -> mae ~1.2e-3, cos ~0.999996).
    if cell.get("baseline") == QUACK_ADD_NORM_BASELINE:
        return {"mae": 3e-3, "cosine": 0.9999}
    return {"mae": 1e-3, "cosine": 0.9999}


def resource_parts(cell, dims=None):
    """Single invocation lower-bound parts (no workspace claim)."""
    family, rows, mode = cell["family"], case_rows(cell), cell.get("mode", "F_inference")
    t = cell["concurrency"] * cell["length"]
    if family == "gdn_gated_norm":
        act = rows * 128 * 2
        parts = {"x_gate_out": 3 * act, "weight": 128 * 6}
        if cell["instance"] == "rollout":
            parts["packed_qkvzba_backing"] = t * 12352 * 2
        if mode != "F_inference" and mode != "F_training":
            parts.update(dy_dx_dg=3 * act, fla_contiguous_copies=3 * act, rstd=rows * 4, dw_partials=2048 * 128 * 4)
        return parts
    if family == "moe_route":
        parts = {"logits_bf16": rows * ROUTE_E * 2, "weights_ids": rows * ROUTE_K * 8}
        if cell["instance"] == "route":
            parts["logits_fp32"] = rows * ROUTE_E * 4
        parts["baseline_softmax_fp32"] = rows * ROUTE_E * 4
        return parts
    act = rows * 2048 * 2
    return {"x_residual_out_added": 4 * act + (act if cell["instance"] == "moe_add_norm" else 0), "weight": 2048 * 2}


def rms_heads_backing_bytes(cell):
    lay = RMS_HEADS_SHAPES[cell["instance"]]["layout"]
    return cell["concurrency"] * cell["length"] * lay["backing_cols"] * 2


# --------------------------------------------------------------------------- provider modules
def provider_modules(provider, case):
    """Modules whose files must all be pinned; the first is the reported provider_file."""
    family, mode = case.get("family"), case.get("mode", "F_inference")
    if family == "gdn_gated_norm":
        if provider == "fla_gated_norm":
            return (_FLA_MODULE,)
        if mode == "F_inference":
            return (_NORM,)
        return (_HF, _NORM) if mode == "F_training" else (_HF, _NORM, _NATIVE_BWD, _GATED_STATS, _FLA_MODULE)
    if family == "moe_route":
        prov = provider.removesuffix("_twice")
        if prov == "torch_route":
            return ("torch",)                      # the baseline is plain torch ops (torch/__init__.py is pinned anyway)
        if prov == QUACK_TOPK_BASELINE:
            return (_QUACK_TOPK,)
        return (_ROUTING, _QWEN35_MOE) if case.get("instance") == "route" else (_ROUTING,)
    if family == "fused_add_norm":
        prov = provider.removesuffix("_twice")
        if prov == "liger_add_norm":
            return ("liger_kernel.ops.fused_add_rms_norm",)
        if prov == QUACK_ADD_NORM_BASELINE:
            return (_QUACK_RMS,)
        return (_NORM, "invariant_kernel.kernels.common.rms_norm")
    raise KeyError(family)


# --------------------------------------------------------------------------- inputs (deterministic, CPU)
def _randn_bf16(torch, shape, generator, chunk_rows=8192):
    out = torch.empty(shape, dtype=torch.bfloat16)
    for start in range(0, shape[0], chunk_rows):
        stop = min(start + chunk_rows, shape[0])
        out[start:stop] = torch.randn((stop - start, *shape[1:]), generator=generator, dtype=torch.float32).to(torch.bfloat16)
    return out


def strided_view(base, tokens, heads, width, head_stride, offset):
    """The kernel-facing logical [tokens, heads, width] view of a [tokens, backing_cols] buffer."""
    return base.as_strided((tokens, heads, width), (base.stride(0), head_stride, 1), base.storage_offset() + offset)


def make_heads_inputs(case, seed):
    """Backing [T, cols] buffer (columns the norm never reads hold zeros), weight and (B / F+B) the upstream gradient."""
    import torch
    lay = RMS_HEADS_SHAPES[case["instance"]]["layout"]
    tokens, width, heads = case["concurrency"] * case["length"], case["width"], lay["heads"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    base = torch.zeros((tokens, lay["backing_cols"]), dtype=torch.bfloat16)
    view = strided_view(base, tokens, heads, width, lay["head_stride"], lay["offset"])
    for start in range(0, tokens, 8192):
        stop = min(start + 8192, tokens)
        view[start:stop] = torch.randn((stop - start, heads, width), generator=g, dtype=torch.float32).to(torch.bfloat16)
    w = torch.randn((width,), generator=g, dtype=torch.float32).to(torch.bfloat16)
    inputs = {"x": base, "weight": w}
    if case["mode"] != "F_inference":
        inputs["weight"] = w.float()            # FP32 master, BF16-representable (both arms see identical values)
        if case["mode"] in ("B", "F+B"):
            inputs["dy"] = _randn_bf16(torch, (tokens, heads, width), g)
    return inputs


def make_gated_inputs(case, seed):
    import torch
    shape = GATED_SHAPES[case["instance"]]
    tokens = case["concurrency"] * case["length"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    x = _randn_bf16(torch, (tokens, 32, 128), g)
    if shape["layout"]["gate"] == "slice":
        lay = shape["layout"]
        z = torch.zeros((tokens, lay["backing_cols"]), dtype=torch.bfloat16)
        view = strided_view(z, tokens, 32, 128, 128, lay["offset"])
        for start in range(0, tokens, 8192):
            stop = min(start + 8192, tokens)
            view[start:stop] = torch.randn((stop - start, 32, 128), generator=g, dtype=torch.float32).to(torch.bfloat16)
    else:
        z = _randn_bf16(torch, (tokens, 32, 128), g)
    w = torch.randn((128,), generator=g, dtype=torch.float32).to(torch.bfloat16)
    inputs = {"x": x, "gate": z, "weight": w}
    if case["mode"] != "F_inference":
        inputs["weight"] = w.float()
        if case["mode"] in ("B", "F+B"):
            inputs["dy"] = _randn_bf16(torch, (tokens, 32, 128), g)
    return inputs


def make_distinct_bf16(torch, x):
    """Make every row of the BF16 matrix `x` tie-free (in place) by bumping later duplicates one ulp in magnitude.

    Ordered top-k tie semantics differ between providers (increasing id vs unspecified), so the benchmark input is
    constructed tie-free: any visible difference is then a semantic one, not a tie-order artefact.
    """
    bits = x.view(torch.int16)
    for _ in range(256):
        sv, si = x.float().sort(dim=1, stable=True)
        dup = sv[:, 1:] == sv[:, :-1]
        if not bool(dup.any()):
            return x
        rows, cols = dup.nonzero(as_tuple=True)
        bits[rows, si[rows, cols + 1]] += 1          # sign-magnitude: +1 is one ulp further from zero for either sign
    raise RuntimeError("could not make the router logits tie-free")


def make_route_logits(rows, seed, *, experts=ROUTE_E, chunk=8192):
    """[rows, 256] BF16 router logits, N(0,1) rounded to BF16, then made tie-free per row. A pure function of (rows, seed)."""
    import torch
    g = torch.Generator(device="cpu").manual_seed(seed)
    out = torch.empty((rows, experts), dtype=torch.bfloat16)
    for start in range(0, rows, chunk):
        stop = min(start + chunk, rows)
        block = torch.randn((stop - start, experts), generator=g, dtype=torch.float32).to(torch.bfloat16)
        out[start:stop] = make_distinct_bf16(torch, block)
    return out


def make_inputs(case, seed):
    import torch
    family = case["family"]
    if family == "rms_norm":
        return make_heads_inputs(case, seed)
    if family == "gdn_gated_norm":
        return make_gated_inputs(case, seed)
    rows = case_rows(case)
    if family == "moe_route":
        return {"logits": make_route_logits(rows, seed)}
    g = torch.Generator(device="cpu").manual_seed(seed)
    inputs = {name: _randn_bf16(torch, (rows, 2048), g) for name in ("x", "residual")}
    if case["instance"] == "moe_add_norm":
        inputs["extra"] = _randn_bf16(torch, (rows, 2048), g)
    inputs["weight"] = torch.randn((2048,), generator=g, dtype=torch.float32).to(torch.bfloat16)
    return inputs


def mutable(case, device_inputs):
    """1-D contiguous tensor whose element 0 is read by the kernel (the harness mutates it for the changed-input check)."""
    if is_heads(case):
        return device_inputs["x"].reshape(-1)[RMS_HEADS_SHAPES[case["instance"]]["layout"]["offset"]:]
    return device_inputs["logits" if case["family"] == "moe_route" else "x"]


# --------------------------------------------------------------------------- adapters
class _TrainCtx:
    """Stand-in for torch.autograd's ctx so the real Function.forward/backward bodies run unchanged (3 differentiable inputs)."""
    def __init__(self):
        self.needs_input_grad, self.saved_tensors = (True, True, True, False), ()

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors


def _named(modules):
    return {getattr(m, "__name__", f"module{i}"): m for i, m in enumerate(modules)}


def bind_rms_heads(provider, case, modules, inputs, route):
    """The existing RMSNorm adapter on the real strided HEADS view.

    Candidate: receives the 3-D strided view exactly as the model passes it (kernel HEADS path, zero copies).
    Liger: receives `x.reshape(-1, 256)` -- what a Liger user must pass because `rms_norm_forward` does `X.view(-1, dim)`.
    That is a free view where torch can view (HF training q: token stride 8192 = 16 x 512) and a packing copy, counted
    inside Liger's timed body, where it cannot (rollout q/k: token stride 9216; HF training k is dense 3-D).
    Both arms present [rows, 256] outputs (a free view for the candidate's dense 3-D result).
    """
    import functools
    import torch
    from .rms_norm import bind_qwen35
    lay = RMS_HEADS_SHAPES[case["instance"]]["layout"]
    tokens, width, rows = case["concurrency"] * case["length"], case["width"], case_rows(case)
    view = strided_view(inputs["x"], tokens, lay["heads"], width, lay["head_stride"], lay["offset"])
    derived = {**inputs, "x": view}
    shim = modules
    if provider == "liger_rms":
        real = modules[0]
        reshaped = types_namespace(real)

        @functools.wraps(real.rms_norm_forward)
        def rms_norm_forward(X, *args):
            return real.rms_norm_forward(X.reshape(-1, width), *args)

        reshaped.rms_norm_forward = rms_norm_forward
        shim = [reshaped]
        if "dy" in derived:
            derived["dy"] = derived["dy"].reshape(rows, width)
    elif provider == "quack_rms":
        real = modules[0]
        reshaped = types_namespace(real)

        @functools.wraps(real.rmsnorm_fwd)
        def rmsnorm_fwd(X, *args, **kwargs):
            return real.rmsnorm_fwd(X.reshape(-1, width).contiguous(), *args, **kwargs)

        @functools.wraps(real.rmsnorm_bwd)
        def rmsnorm_bwd(X, *args, **kwargs):
            return real.rmsnorm_bwd(X.reshape(-1, width).contiguous(), *args, **kwargs)

        reshaped.rmsnorm_fwd = rmsnorm_fwd
        reshaped.rmsnorm_bwd = rmsnorm_bwd
        shim = [reshaped]
        if "dy" in derived:
            derived["dy"] = derived["dy"].reshape(rows, width)
    run = bind_qwen35(provider, case["mode"], shim, derived, route)
    flat = lambda o: o.reshape(rows, width) if o.ndim == 3 else o
    route.setdefault("configuration", {}).update(
        layout=dict(lay, token_stride=int(view.stride(0)), row_stride=int(view.stride(1)), logical=list(view.shape),
                    is_view_mergeable=bool(view.stride(0) == view.shape[1] * view.stride(1))),
        liger_input=(
            "x.reshape(-1, 256) (view if mergeable, else a copy inside the timed body)"
            if provider == "liger_rms"
            else (
                "x.reshape(-1, 256).contiguous() (free view if dense, else packing copy inside the timed body)"
                if provider == "quack_rms"
                else "strided 3-D view, kernel HEADS path"
            )
        ))
    wrapped = lambda: tuple(flat(o) for o in run())
    if hasattr(run, "_saved_state"):
        wrapped._saved_state = run._saved_state
    return wrapped


def types_namespace(module):
    import types
    ns = types.SimpleNamespace()
    for name in ("rms_norm_forward", "rms_norm_backward", "rmsnorm_fwd", "rmsnorm_bwd", "__name__", "__file__"):
        if hasattr(module, name):
            setattr(ns, name, getattr(module, name))
    return ns


def bind_gated(provider, case, modules, inputs, route):
    import torch
    mode, rows, eps = case["mode"], case_rows(case), EPS
    tokens = case["concurrency"] * case["length"]
    shape = GATED_SHAPES[case["instance"]]
    x, w, dy = inputs["x"], inputs["weight"], inputs.get("dy")
    lay = shape["layout"]
    z = (strided_view(inputs["gate"], tokens, 32, 128, 128, lay["offset"]) if lay["gate"] == "slice" else inputs["gate"])
    flat = lambda t: t.reshape(rows, 128)
    named = _named(modules)
    route_conf = {"eps": eps, "gate_layout": ("packed qkvzba slice, token stride %d" % z.stride(0)) if lay["gate"] == "slice"
                  else "dense", "weight": "BF16" if mode == "F_inference" else "FP32 master, BF16 wire cast inside the forward"}
    if provider == "qwen35_gated_norm":
        if mode == "F_inference":
            fwd = named[_NORM].qwen35_gdn_gated_rms_norm_forward
            route.update(call="qwen35_gdn_gated_rms_norm_forward", workspace_bytes=0, configuration=route_conf)
            return lambda: (flat(fwd(x, z, w, eps)),)
        G = named[_HF]._GatedNorm
        ctx0 = _TrainCtx()
        if mode == "B":
            G.forward(ctx0, x, z, w, eps)       # saved state of this arm's own forward, built outside the timed body

        def backward(ctx):
            dx, dg, dw = G.backward(ctx, dy)[:3]
            return flat(dx), flat(dg), dw

        if mode == "F_training":
            run = lambda: (flat(G.forward(_TrainCtx(), x, z, w, eps)),)
        elif mode == "B":
            run = lambda: backward(ctx0)
            run._saved_state = ctx0
        else:
            def run():
                ctx = _TrainCtx()
                return (flat(G.forward(ctx, x, z, w, eps)), *backward(ctx))
        if mode in ("B", "F+B"):
            with torch.no_grad():                   # warm FLA's autotuner so the timed body takes its steady-state path
                run()
            route_conf.update(backward="native_gated_norm_vjp -> FLA layer_norm_gated_bwd (default; the only backward)",
                              reuse="B and F+B call the same FLA layer_norm_gated_bwd kernel as the baseline: the ratio "
                                    "measures the candidate's saved-state/stat recompute and glue, not a different "
                                    "backward kernel",
                              stats_path=_gated_stats_path(named, x.shape[0] * 32),
                              saved="x, gate, master weight (rstd recomputed inside B)")
        route.update(call="_GatedNorm.forward" + ("/native_gated_norm_vjp" if mode in ("B", "F+B") else ""),
                     workspace_bytes=None, configuration=route_conf)
        return run
    fng = modules[0]
    Fn = fng.LayerNormGatedFunction
    wire = (lambda: w) if mode == "F_inference" else (lambda: w.to(torch.bfloat16))
    forward = lambda ctx: Fn.forward(ctx, x, z, wire(), None, "swish", None, eps, False, False, True)
    ctx0 = _TrainCtx()
    if mode == "B":
        forward(ctx0)                               # FLA's own saved (x, g, w, rstd), built outside the timed body

    def backward(ctx):
        dx, dg, dw = Fn.backward(ctx, dy)[:3]
        return flat(dx), flat(dg), dw

    if mode in ("F_inference", "F_training"):
        run = lambda: (flat(forward(_TrainCtx())),)
    elif mode == "B":
        run = lambda: backward(ctx0)
        run._saved_state = ctx0
    else:
        def run():
            ctx = _TrainCtx()
            return (flat(forward(ctx)), *backward(ctx))
    route_conf.update(activation="swish", is_rms_norm=True, entry="LayerNormGatedFunction.forward/backward via stand-in ctx "
                      "(public rms_norm_gated path: input_guard makes every input contiguous inside the timed body)",
                      fla_revision=fla_revision(), fla_source=fla_source(),
                      dw_dtype="BF16 (weight.dtype of the BF16 wire weight)")
    route.update(call="LayerNormGatedFunction.forward" + ("/backward" if mode in ("B", "F+B") else ""),
                 workspace_bytes=None, configuration=route_conf)
    return run


def _gated_stats_path(named, rows):
    """Which rstd source native_gated_norm_vjp takes in steady state (evidence for the report; best effort)."""
    try:
        native = named[_NATIVE_BWD].get_fla_auxiliary_backward("gated_norm")
        tuner = getattr(getattr(native, "layer_norm_gated_fwd_kernel", None), "fn", None)
        import torch
        key = (128, (rows + 65535) // 65536, True, False, False, True, str(torch.bfloat16), str(torch.bfloat16),
               str(torch.bfloat16), str(torch.bfloat16), str(torch.float32))
        config = tuner.cache.get(key)
        if config is None:
            return "FLA layer_norm_gated_fwd (autotune key cold)"
        return f"qwen35_gated_norm_stats.native_gated_rms_rstd (warm key: BT={config.kwargs.get('BT')}, warps={config.num_warps})"
    except Exception as exc:       # evidence only
        return f"unknown ({exc!r})"


def bind_route(provider, case, modules, inputs, route):
    import torch
    logits, m = inputs["logits"], inputs["logits"].shape[0]
    full = case["instance"] == "route"
    conf = {"experts": ROUTE_E, "top_k": ROUTE_K, "input": "BF16 logits [M,256], tie-free by construction",
            "outputs": "logits FP32 (expanded), weights FP32, ids int32" if full else "weights FP32, ids int32"}
    if provider == "qwen35_route":
        routing = modules[0]
        if full:
            def run():     # the exact launch of qwen35_moe.qwen35_route (kernels/qwen35/moe.py:128-146)
                expanded = torch.empty_like(logits, dtype=torch.float32)
                weights = torch.empty((m, ROUTE_K), dtype=torch.float32, device=logits.device)
                ids = torch.empty((m, ROUTE_K), dtype=torch.int32, device=logits.device)
                routing._ordered_topk_kernel[(m,)](logits, weights, ids, logits.stride(0), E=ROUTE_E, K=ROUTE_K,
                                                   expanded_logits_ptr=expanded, num_warps=8, num_stages=1)
                return expanded, weights, ids
            route.update(call="_ordered_topk_kernel (qwen35_route launch, with expanded FP32 logits store)")
        else:
            def run():
                weights, ids = routing.ordered_topk(logits, ROUTE_K)
                return weights, ids
            route.update(call="ordered_topk(logits, 8) (public wrapper, no expanded logits)")
        conf.update(num_warps=8, num_stages=1, reuse=("F_training runs the same program as F_inference prefill (separate row)"
                                                      if case["mode"] == "F_training" else None))
    elif provider == QUACK_TOPK_BASELINE:
        topk_mod = _named(modules).get(_QUACK_TOPK, modules[0])
        topk_fwd = topk_mod.topk_fwd
        if full:
            def run():
                expanded = logits.to(torch.float32)
                weights, ids = topk_fwd(expanded, ROUTE_K, softmax=True)
                return expanded, weights, ids
            route.update(call="quack.topk.topk_fwd(logits.float(), k=8, softmax=True) (with expanded FP32 logits)",
                         workspace_bytes=None)
        else:
            def run():
                weights, ids = topk_fwd(logits.to(torch.float32), ROUTE_K, softmax=True)
                return weights, ids
            route.update(call="quack.topk.topk_fwd(logits.float(), k=8, softmax=True)", workspace_bytes=None)
        conf.update(
            softmax=True,
            logits_cast=(
                "BF16 -> FP32 inside the timed body: quack.topk.topk_fwd emits values in input dtype, "
                "so FP32 input is required for the FP32 weights ABI & 1e-6 fidelity gate (also output 0 for `route`)"
            ),
            note=(
                "quack.topk encodes indices into low log2(E)=8 mantissa bits (lossless on BF16-origin FP32 logits) "
                "and requires uniform-sign top-k (holds on N(0,1) 256E/8 inputs)"
            ),
            reuse=("F_training runs the same program as F_inference prefill (separate row)"
                   if case["mode"] == "F_training" else None),
        )
    else:
        def run():
            probs = torch.softmax(logits, dim=-1, dtype=torch.float32)
            values, indices = torch.topk(probs, ROUTE_K, dim=-1)
            values /= values.sum(dim=-1, keepdim=True)
            ids = indices.to(torch.int32)
            return (logits.to(torch.float32), values, ids) if full else (values, ids)
        conf.update(semantics="HF Qwen3_5MoeTopKRouter (transformers v5.12.1 modeling_qwen3_5_moe.py:784-792): FP32 softmax over "
                    "all 256 experts, torch.topk (sorted, default tie handling), renorm by the selected sum in FP32",
                    omitted="HF's final .to(router_logits.dtype) (BF16) cast: the candidate ABI keeps FP32 weights, which is "
                    "what the expert GEMM consumes",
                    ids_cast="int64 -> int32 inside the timed body (candidate emits int32)",
                    logits_cast="BF16 -> FP32 expansion inside the timed body (candidate stores it in-kernel)" if full else None,
                    vllm_topk_softmax="not benchmarked: vLLM's C++ topk_softmax op is not in this environment (TODO second baseline)")
        route.update(call="softmax(dtype=fp32)+topk+renorm+int32 cast", workspace_bytes=None)
    route["configuration"] = conf
    return run


def bind_add_norm(provider, case, modules, inputs, route):
    import inspect
    import torch
    x, residual, w, extra = inputs["x"], inputs["residual"], inputs["weight"], inputs.get("extra")
    if provider == "qwen35_add_norm":
        fn = modules[0].qwen35_fused_add_zero_centered_rms_norm_forward
        route.update(call="qwen35_fused_add_zero_centered_rms_norm_forward" + ("(extra=)" if extra is not None else ""),
                     workspace_bytes=0, configuration={"eps": EPS, "extra": extra is not None})
        return lambda: tuple(fn(x, residual, w, EPS, extra=extra))
    if provider == QUACK_ADD_NORM_BASELINE:
        fwd = modules[0].rmsnorm_fwd
        if not {"residual", "eps", "store_rstd", "weight_offset"} <= set(inspect.signature(fwd).parameters):
            raise Unsupported("QuACK rmsnorm_fwd ABI differs from the pinned adapter")

        def run():
            summand = x if extra is None else torch.add(x, extra)
            out, res_out, _ = fwd(summand, w, residual=residual, eps=EPS, store_rstd=False, weight_offset=1.0)
            return out, res_out

        route.update(
            call="quack.rmsnorm.rmsnorm_fwd(residual=)" + (" after torch.add(x, extra)" if extra is not None else ""),
            workspace_bytes=0,
            configuration={
                "eps": EPS,
                "weight_offset": 1.0,
                "residual_add": "FP32 X+R stored as BF16 residual_out (native QuACK)",
                "extra_summand": "separate torch.add kernel inside the timed body" if extra is not None else None,
            },
        )
        return run
    fwd = modules[0].fused_add_rms_norm_forward
    if list(inspect.signature(fwd).parameters) != ["X", "R", "W", "eps", "offset", "casting_mode"]:
        raise Unsupported("Liger fused_add_rms_norm_forward ABI differs from the pinned adapter")

    def run():
        summand = x if extra is None else torch.add(x, extra)      # Liger has no 3-way add: BF16 add first (candidate rounds identically)
        result = fwd(summand, residual, w, EPS, 1.0, "gemma")
        return result[0], result[1]
    route.update(call="fused_add_rms_norm_forward" + (" after torch.add(x, extra)" if extra is not None else ""),
                 workspace_bytes=None,
                 configuration={"eps": EPS, "offset": 1.0, "casting_mode": "gemma", "residual_add": "BF16 X+R stored as S (native)",
                                "extra_summand": "separate torch.add kernel inside the timed body" if extra is not None else None})
    return run


def bind(provider, case, modules, inputs, route):
    family = case["family"]
    if family == "rms_norm":
        return bind_rms_heads(provider, case, modules, inputs, route)
    return {"gdn_gated_norm": bind_gated, "moe_route": bind_route, "fused_add_norm": bind_add_norm}[family](
        provider, case, modules, inputs, route)


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    """Shared rotated-copy prepare() for Qwen3.5 leaf families via `_bases` + `_input_cache`."""
    c = manifest["case"]
    prov = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest,
        arm,
        provider=provider,
        repeat=repeat,
        source=source,
        copies=copies,
        rotation_bytes=rotation_bytes,
        Prepared=Prepared,
        build_inputs_fn=make_inputs,
        bind_fn=lambda _idx, d, route: bind(prov, c, modules, d, route),
        mut_key_fn=mutable,
        tag=f"qwen35_{c['family']}",
        warmup_inference_mode=(c.get("mode", "F_inference") == "F_inference"),
    )


# --------------------------------------------------------------------------- manifests, controls, reporting
# (tag, control, mode, instance, rows-axis n, phase): decode controls are M = 1, hot L2 (contract.DECODE_CACHE_POLICY).
CONTROLS = {family: tuple({"tag": tag, "control": control, "mode": mode, "instance": instance, "n": n, "phase": phase}
                          for tag, control, mode, instance, n, phase in rows)
            for family, rows in {
    "gdn_gated_norm": (("aa", "aa", "F_inference", "rollout", 1024, "prefill"), ("aa", "aa", "F+B", "train", 1024, "prefill"),
                       ("2x", "known_2x", "F_inference", "rollout", 16384, "prefill"),
                       ("2x", "known_2x", "F+B", "train", 16384, "prefill"),
                       ("aa", "aa", "F_inference", "rollout", 1, "decode"), ("2x", "known_2x", "F_inference", "rollout", 1, "decode")),
    "moe_route": (("aa", "aa", "F_inference", "route", 1024, "prefill"), ("aa", "aa", "F_training", "route", 1024, "prefill"),
                  ("2x", "known_2x", "F_inference", "route", 65536, "prefill"),
                  ("aa", "aa", "F_inference", "route", 1, "decode"), ("2x", "known_2x", "F_inference", "route", 1, "decode")),
    "fused_add_norm": (("aa", "aa", "F_inference", "add_norm", 1024, "prefill"),
                       ("2x", "known_2x", "F_inference", "moe_add_norm", 65536, "prefill"),
                       ("aa", "aa", "F_inference", "add_norm", 1, "decode"),
                       ("2x", "known_2x", "F_inference", "add_norm", 16384, "prefill")),
}.items()}
def template(family, *, mode=None, instance=None, model="qwen35"):
    from .__main__ import skeleton
    spec = FAMILIES[family]
    instance = instance or next(iter(spec["shapes"]))
    shape = spec["shapes"][instance]
    mode = mode or shape["modes"][0]
    m = skeleton({"model": model, "family": family, "phase": "prefill", "mode": mode, "length": 1024, "concurrency": 1,
                  "width": shape["width"], "rows_per_token": shape["rows_per_token"], "instance": instance,
                  "priority": spec["priority"]}, (spec["candidate"], spec["baseline"]))
    m["fidelity"] = fidelity({**m["case"], "rows": 1024 * shape["rows_per_token"], "baseline": spec["baseline"]})
    return m


def manifest_fidelity(cell, m):
    base = cell.get("baseline") or (m.get("arms", {}).get("baseline", {}) or {}).get("provider")
    m["fidelity"] = fidelity({**m["case"], "rows": cell["rows"], "baseline": base})


def report_info(family, instance, mode, baseline=None):
    """(shape description, baseline blurb, reuse note or None) for the campaign report headers."""
    shape = FAMILIES[family]["shapes"][instance]
    describe = f"width {shape['width']}, rows/token {shape['rows_per_token']}, {shape['count']} modules"
    reuse = None
    if family == "gdn_gated_norm":
        blurb = ("Baseline: FLA `fla.modules.fused_norm_gate` (`LayerNormGatedFunction`, activation swish, RMS) at source "
                 f"revision {FLA_REVISION[:8]}; FLA sees the gate view as the model holds it and makes it contiguous inside "
                 "its own input guard (counted).")
        if mode in ("B", "F+B"):
            reuse = ("`reuse`: the candidate backward IS FLA `layer_norm_gated_bwd` (native_gated_norm_vjp); the baseline calls the "
                     "same kernel with FLA's own saved rstd. The ratio measures the candidate's stat recompute and glue, not a "
                     "different backward kernel.")
    elif family == "moe_route":
        if baseline == QUACK_TOPK_BASELINE:
            blurb = (
                "Baseline: Dao-AILab QuACK (`quack_topk`: `quack.topk.topk_fwd(logits.float(), k=8, softmax=True)` "
                "producing FP32 weights and int32 ids; `route` returns the expanded FP32 logits as output 0). "
                "Inputs are tie-free by construction."
            )
        else:
            blurb = ("Baseline: HF `Qwen3_5MoeTopKRouter` composition in torch: FP32 softmax over 256, `torch.topk`, renorm, int32 "
                     "cast (HF's final BF16 weight cast omitted). Inputs are tie-free by construction.")
        if mode == "F_training":
            reuse = "`reuse`: F_training is the same program as F_inference prefill (separate row)."
    else:
        if baseline == QUACK_ADD_NORM_BASELINE:
            blurb = (
                "Baseline: Dao-AILab QuACK (`quack_add_norm`: `quack.rmsnorm.rmsnorm_fwd(..., residual=..., "
                "weight_offset=1.0)`); `moe_add_norm` adds a torch BF16 add first."
            )
        else:
            blurb = "Baseline: Liger `fused_add_rms_norm` (offset 1.0, gemma casting); `moe_add_norm` adds a torch BF16 add first."
    return describe, blurb, reuse
