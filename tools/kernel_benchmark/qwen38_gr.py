# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.8-Flash-Next 4-stream Gated Residual (GR) + Virtual-S10 + PLE family (97 GR + 1 PLE modules).

Covers every device kernel inside Qwen3.8's 4-stream hyper-connection Gated Residual and PLE stack:
* Virtual-S10 ``K=10240`` projections (``qwen38_gr_virtual.gr_gemm``: QuACK ``split_k=10`` at small ``M``,
  SM100 CuTe ``VirtualGemmSm100`` 10-region register/TMEM fold at medium/large ``M``) vs cuBLAS ``F.linear``:
  - ``gr_down_n320k10240``: ``[M, 10240] x [320, 10240]^T -> [M, 320]`` (97 HF, 1 rollout final mixer)
  - ``gr_inject_n4k10240``: ``[M, 10240] x [4, 10240]^T -> [M, 4]`` (96 HF combine modules)
  - ``gr_merged_n336k10240``: ``[M, 10240] x [336, 10240]^T -> [M, 336]`` (96 rollout combine modules)
* Short-K ``gr_up_n10240k320``: ``[M, 320] x [10240, 320]^T -> [M, 10240]`` (97 modules, persistent Triton
  ``BLOCK_K=64``) vs cuBLAS ``F.linear``.
* 4-stream grouped zero-centered RMSNorm ``hc_norm``: ``[M, 10240]`` with ``weight [4, 2560]`` across 100
  modules (97 GR + 3 PLE), ``_qwen38_gr_grouped_rms_norm_op`` / ``_Qwen38GroupedRmsNorm`` (F/B/F+B) vs
  ATen ``F.rms_norm`` per-stream composition (``pytorch_gr``) or Dao-AILab QuACK ``quack.rmsnorm``
  per-head ``(M, 4, 2560)`` with ``weight_offset=1.0`` (``quack_hc_norm``).
* Fused rollout GR glue kernels: ``gr_combine_norm`` (``qwen38_gr_glue.combine_norm``, 95 inter-block fusions)
  and ``gr_gate_pdl`` (``qwen38_gr_gate_pdl.gr_gate_pdl``, 97 modules) vs PyTorch eager baselines.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

import math

from .contract import (
    CONCURRENCIES,
    MODES,
    PREFILL_LENGTHS,
    TRAINING_MODES,
    _MODE_SLUG,
    positive,
    resource_estimate,
    rounds_for,
)
from .moe import Unsupported

CANDIDATE = "qwen38_gr"
BASELINE = "pytorch_gr"
QUACK_HC_NORM_BASELINE = "quack_hc_norm"
BASELINES = (BASELINE, QUACK_HC_NORM_BASELINE)
BASELINE_SLUG = {BASELINE: "torch", QUACK_HC_NORM_BASELINE: "quack", CANDIDATE: "self"}
EPS = 1e-6
DECODE_INPUT_COPIES = 16
ROTATION_BYTES = 8 << 30
CHUNK_ROWS = 1 << 24

_KG = "src/invariant_kernel/kernels/qwen38/gr/gated_residual.py"
_KV = "src/invariant_kernel/kernels/qwen38/gr/virtual/__init__.py"
_KGL = "src/invariant_kernel/kernels/qwen38/gr/glue.py"
_KGP = "src/invariant_kernel/kernels/qwen38/gr/gate_pdl.py"
_VG = "src/invariant_kernel/integrations/vllm/qwen3_8/gr.py"
_HG = "src/invariant_kernel/integrations/transformers/qwen3_8/gated_residual.py"
_HP = "src/invariant_kernel/integrations/transformers/qwen3_8/ple.py"

REUSE_LINEAR_BWD = (
    "reuse: GR linear backward is two cuBLAS torch.mm (dX = dY W, dW = dY^T X) in BOTH arms "
    "(transformers/controlled_linear.py:61-72 ControlledLinear.backward); covered by declaration; "
    "F+B measures the Virtual-S10 / persistent-Triton forward delta."
)
NO_TRAIN_MERGED = (
    "HF/FSDP training executes split `gr_down_n320k10240` and `gr_inject_n4k10240`; "
    "the padded merged 336x10240 projection is rollout-only (vllm/qwen3_8/gr.py)"
)
NO_TRAIN_GLUE = (
    "rollout-only fused Triton glue; HF/FSDP training runs unfused PyTorch autograd ops "
    "(transformers/qwen3_8/gated_residual.py:203,222)"
)

GR_SHAPES = {
    "gr_down_n320k10240": {
        "kind": "linear", "n": 320, "k": 10240, "width": 10240, "count": 97,
        "modes": ("F_inference", "F_training", "F+B"),
        "na": {"B": ("reuse", REUSE_LINEAR_BWD)},
        "role": "GR hc_down_proj [M,10240]->[M,320] (Virtual-S10 split-10 QuACK / Sm100 CuTe)",
        "sources": [f"{_KG}:49 ((320, 10240))", f"{_KV}:103 (gr_gemm)", f"{_HG}:218"],
    },
    "gr_inject_n4k10240": {
        "kind": "linear", "n": 4, "k": 10240, "width": 10240, "count": 96,
        "modes": ("F_inference", "F_training", "F+B"),
        "na": {"B": ("reuse", REUSE_LINEAR_BWD)},
        "role": "GR residual_inject_proj [M,10240]->[M,4] (Virtual-S10 split-10 QuACK / Sm100 CuTe)",
        "sources": [f"{_KG}:50 ((4, 10240))", f"{_KV}:103 (gr_gemm)", f"{_HG}:224"],
    },
    "gr_merged_n336k10240": {
        "kind": "linear", "n": 336, "k": 10240, "width": 10240, "count": 96,
        "modes": ("F_inference",),
        "na": {m: ("no_training_site", NO_TRAIN_MERGED) for m in TRAINING_MODES},
        "role": "rollout merged GR down(320)+inject(4)+pad(12) [M,10240]->[M,336] (Virtual-S10)",
        "sources": [f"{_KG}:51 ((336, 10240))", f"{_KV}:103 (gr_gemm)", f"{_VG}:172-186"],
    },
    "gr_up_n10240k320": {
        "kind": "linear", "n": 10240, "k": 320, "width": 320, "count": 97,
        "modes": ("F_inference", "F_training", "F+B"),
        "na": {"B": ("reuse", REUSE_LINEAR_BWD)},
        "role": "GR hc_up_proj [M,320]->[M,10240] (persistent Triton BLOCK_K=64)",
        "sources": [f"{_KG}:52 ((10240, 320))", f"{_KG}:108 (_qwen38_gr_persistent_matmul_kernel)", f"{_HG}:220"],
    },
    "hc_norm": {
        "kind": "hc_norm", "width": 10240, "count": 100,
        "modes": MODES,
        "na": {},
        "role": "4-stream grouped zero-centered RMSNorm [M, 4, 2560] (97 GR + 3 PLE modules)",
        "sources": [f"{_KG}:59 (_qwen38_gr_grouped_rms_norm_kernel)", f"{_KG}:319 (_Qwen38GroupedRmsNorm)", f"{_HP}:72-96"],
    },
    "gr_combine_norm": {
        "kind": "combine_norm", "width": 10240, "count": 95,
        "modes": ("F_inference",),
        "na": {m: ("no_training_site", NO_TRAIN_GLUE) for m in TRAINING_MODES},
        "role": "rollout fused stream combine + 4-group zero-centered RMSNorm (qwen38_gr_glue.combine_norm)",
        "sources": [f"{_KGL}:12 (_combine_norm)", f"{_KGL}:63 (combine_norm)", f"{_VG}:205-235"],
    },
    "gr_gate_pdl": {
        "kind": "gate_pdl", "width": 10240, "count": 97,
        "modes": ("F_inference",),
        "na": {m: ("no_training_site", NO_TRAIN_GLUE) for m in TRAINING_MODES},
        "role": "rollout fused 4-stream sigmoid gate + mean reduction (qwen38_gr_gate_pdl.gr_gate_pdl)",
        "sources": [f"{_KGP}:15 (_gr_gate_pdl_kernel)", f"{_KGP}:50 (gr_gate_pdl)", f"{_VG}:190-204"],
    },
}

_MOD_GR = "invariant_kernel.kernels.qwen38.gr.gated_residual"
_MOD_VIRT = "invariant_kernel.kernels.qwen38.gr.virtual"
_MOD_GLUE = "invariant_kernel.kernels.qwen38.gr.glue"
_MOD_GATE = "invariant_kernel.kernels.qwen38.gr.gate_pdl"
_WRAPPER = "invariant_kernel.integrations.transformers.controlled_linear"


def allowed_baselines(instance):
    return (BASELINE, QUACK_HC_NORM_BASELINE) if GR_SHAPES[instance]["kind"] == "hc_norm" else (BASELINE,)


def default_baseline(instance):
    return QUACK_HC_NORM_BASELINE if GR_SHAPES[instance]["kind"] == "hc_norm" else BASELINE


def gr_cell_id(cell):
    axis = "all" if cell.get("scope") == "all" else (cell["length"] if cell["phase"] == "prefill" else cell["concurrency"])
    head = f"qwen38-gr-{cell['instance']}-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
    if cell.get("support") == "not_applicable":
        return f"{head}-na"
    baseline = cell.get("baseline")
    if baseline == QUACK_HC_NORM_BASELINE:
        return f"{head}-{BASELINE_SLUG[baseline]}"
    return head


def gr_cells(*, phase, mode=None, lengths=None, concurrencies=CONCURRENCIES, instances=None, baselines=None):
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    if instances is not None and set(instances) - set(GR_SHAPES):
        raise ValueError("unknown gated_residual instance")
    if baselines is not None and set(baselines) - set(BASELINES):
        raise ValueError(f"unknown gated_residual baseline {baselines!r}")
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
    points = [(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]
    for md in modes:
        for name, shape in GR_SHAPES.items():
            if instances is not None and name not in instances:
                continue
            base = {
                "family": "gated_residual", "model": "qwen38", "phase": phase, "mode": md, "instance": name,
                "width": shape["width"], "kv_length": None, "window": None, "priority": "P0",
                "candidate": CANDIDATE, "resource_review": False,
            }
            if md not in shape["modes"]:
                na_kind, reason = shape["na"][md]
                n, b = (PREFILL_LENGTHS[0], 1) if phase == "prefill" else (1, CONCURRENCIES[0])
                cell = {
                    **base, "length": n, "concurrency": b, "rows": n * b, "rounds": rounds_for(n * b),
                    "baseline": None, "support": "not_applicable", "scope": "all", "na_kind": na_kind,
                    "reason": f"all {'lengths' if phase == 'prefill' else 'concurrencies'}: {reason}",
                }
                cell["cell_id"] = gr_cell_id(cell)
                yield cell
                continue
            active_baselines = (
                (default_baseline(name),) if baselines is None else tuple(bp for bp in allowed_baselines(name) if bp in baselines)
            )
            for b_prov in active_baselines:
                for n, b in points:
                    positive(n, "length")
                    positive(b, "concurrency")
                    cell = {
                        **base, "length": n, "concurrency": b, "rows": n * b, "rounds": rounds_for(n * b),
                        "baseline": b_prov, "support": "runtime_probe_required",
                    }
                    cell["cell_id"] = gr_cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > (150 << 30)
                    yield cell


def candidate_of(c, m):
    del c
    candidate = m["arms"]["candidate"]["provider"]
    if candidate != CANDIDATE:
        raise ValueError(f"candidate provider {candidate!r} is not valid for qwen38 gated_residual")
    return candidate


def baseline_of(c, m):
    provider = m["arms"]["baseline"]["provider"]
    return provider if provider in allowed_baselines(c["instance"]) else None


def validate_case(c, m=None):
    del m
    shape = GR_SHAPES.get(c.get("instance"))
    if shape is None or c["width"] != shape["width"] or "rows_per_token" in c or "routing" in c:
        raise ValueError("qwen38 gated_residual instance/width must match GR_SHAPES")
    if c["mode"] not in shape["modes"]:
        na_kind, reason = shape["na"][c["mode"]]
        raise ValueError(f"gated_residual/{c['instance']}: mode {c['mode']} is {na_kind} ({reason})")
    if c["mode"] in TRAINING_MODES and c["phase"] != "prefill":
        raise ValueError(f"{c['mode']} is a training mode: no decode phase")


def output_names(case):
    kind = GR_SHAPES[case["instance"]]["kind"]
    mode = case.get("mode", "F_inference")
    if kind == "combine_norm":
        return ("streams_next", "normed")
    if kind == "gate_pdl":
        return ("y",)
    return {"F_inference": ("y",), "F_training": ("y",), "B": ("dx", "dw"), "F+B": ("y", "dx", "dw")}[mode]


def expected_outputs(case, provider=None):
    del provider
    shape = GR_SHAPES[case["instance"]]
    kind = shape["kind"]
    m = case["length"] * case["concurrency"]
    if kind == "linear":
        n, k = shape["n"], shape["k"]
        spec = {"y": ([m, n], "torch.bfloat16"), "dx": ([m, k], "torch.bfloat16"), "dw": ([n, k], "torch.float32")}
    elif kind == "hc_norm":
        spec = {"y": ([m, 10240], "torch.bfloat16"), "dx": ([m, 10240], "torch.bfloat16"), "dw": ([10240], "torch.float32")}
    elif kind == "combine_norm":
        spec = {"streams_next": ([m, 10240], "torch.bfloat16"), "normed": ([m, 10240], "torch.bfloat16")}
    else:
        spec = {"y": ([m, 2560], "torch.bfloat16")}
    return [{"shape": spec[name][0], "dtype": spec[name][1]} for name in output_names(case)]


def resource_parts(cell, dims=None):
    del dims
    shape = GR_SHAPES[cell["instance"]]
    kind, m, mode = shape["kind"], cell["length"] * cell["concurrency"], cell.get("mode", "F_inference")
    if kind == "linear":
        n, k = shape["n"], shape["k"]
        parts = {"x": m * k * 2, "weight_bf16": n * k * 2, "y": m * n * 2}
        if mode != "F_inference":
            parts["fp32_master"] = n * k * 4
        if mode == "F+B":
            parts.update(dy=m * n * 2, dx=m * k * 2, dw_fp32=n * k * 4)
        return parts
    if kind == "hc_norm":
        act = m * 10240 * 2
        parts = {"x_y": 2 * act, "weight": 4 * 2560 * 6}
        if mode in ("B", "F+B"):
            parts.update(dy_dx=2 * act, fp32_temporaries=2 * m * 10240 * 4)
        return parts
    if kind == "combine_norm":
        return {"streams_in_out_normed": 3 * m * 10240 * 2, "block_out": m * 2560 * 2, "inject": m * 4 * 2}
    return {"up_normed": 2 * m * 10240 * 2, "y": m * 2560 * 2}


def gr_fidelity(instance, rows, mode):
    shape = GR_SHAPES[instance]
    kind = shape["kind"]
    if kind == "linear":
        n, k = shape["n"], shape["k"]
        # Virtual-S10 rounds 10 K=1024 splits or persistent tiles vs single cuBLAS accumulation.
        mae = 2e-3 if k == 10240 else 2e-4
        fidelity = {"mae": mae, "cosine": 0.9999}
        if mode == "F+B":
            fidelity["output_mae"] = {"y": mae, "dx": 1e-4 * math.sqrt(n / k), "dw": 1e-4 * math.sqrt(rows)}
            fidelity["output_cosine"] = {"y": 0.9999, "dx": 0.99999, "dw": 0.99999}
        return fidelity
    if kind == "hc_norm":
        fidelity = {"mae": 2e-3, "cosine": 0.9999}
        if mode in ("B", "F+B"):
            names = output_names({"instance": instance, "mode": mode})
            out_mae = {"y": 2e-3, "dx": 2e-3, "dw": max(2e-3, 1e-4 * math.sqrt(rows))}
            fidelity["output_mae"] = {k: v for k, v in out_mae.items() if k in names}
            fidelity["output_cosine"] = {k: 0.9999 for k in names}
        return fidelity
    return {"mae": 2e-3, "cosine": 0.9999}


def provider_modules(provider, case):
    training = case.get("mode", "F_inference") != "F_inference"
    instance = case.get("instance")
    prov = provider.removesuffix("_twice")
    if prov == QUACK_HC_NORM_BASELINE:
        return ("quack.rmsnorm",)
    if prov == BASELINE:
        if training and (instance is None or GR_SHAPES[instance]["kind"] == "linear"):
            return ("torch.nn.functional", _WRAPPER)
        return ("torch.nn.functional",)
    if instance is None:
        base = (
            _MOD_GR,
            _MOD_VIRT,
            f"{_MOD_VIRT}.sm100",
            f"{_MOD_VIRT}.explicit_pdl",
            f"{_MOD_VIRT}.reduce_pdl",
            _MOD_GLUE,
            _MOD_GATE,
            "quack.gemm_interface",
        )
        return (*base, _WRAPPER) if training else base
    kind = GR_SHAPES[instance]["kind"]
    if kind == "linear":
        virt = (
            (_MOD_VIRT, f"{_MOD_VIRT}.sm100", f"{_MOD_VIRT}.explicit_pdl", f"{_MOD_VIRT}.reduce_pdl", "quack.gemm_interface")
            if GR_SHAPES[instance]["k"] == 10240
            else ()
        )
        return (_MOD_GR, *virt, *((_WRAPPER,) if training else ()))
    if kind == "hc_norm":
        return (_MOD_GR,)
    if kind == "combine_norm":
        return (_MOD_GLUE,)
    return (_MOD_GATE,)


def _randn_bf16(shape, std, generator):
    import torch
    cols = math.prod(shape[1:])
    out = torch.empty(shape, dtype=torch.bfloat16)
    flat = out.view(shape[0], cols)
    rows_per_chunk = max(1, CHUNK_ROWS // cols)
    for start in range(0, shape[0], rows_per_chunk):
        stop = min(shape[0], start + rows_per_chunk)
        flat[start:stop] = (torch.randn((stop - start, cols), generator=generator, dtype=torch.float32) * std).to(torch.bfloat16)
    return out


def _generate_gr_base_tensors(instance, m, seed):
    import torch
    shape = GR_SHAPES[instance]
    kind = shape["kind"]
    g = torch.Generator(device="cpu").manual_seed(seed)
    if kind == "linear":
        n, k = shape["n"], shape["k"]
        return {
            "x": _randn_bf16((m, k), 1.0, g),
            "w_bf16": _randn_bf16((n, k), k ** -0.5, g),
            "dy": _randn_bf16((m, n), 1.0, g),
        }
    if kind == "hc_norm":
        return {
            "x": _randn_bf16((m, 10240), 1.0, g),
            "w_bf16": _randn_bf16((10240,), 0.25, g),
            "dy": _randn_bf16((m, 10240), 1.0, g),
        }
    if kind == "combine_norm":
        return {
            "x": _randn_bf16((m, 10240), 1.0, g),
            "block_out": _randn_bf16((m, 2560), 1.0, g),
            "inject": _randn_bf16((m, 4), 1.0, g),
            "weight": _randn_bf16((10240,), 0.25, g),
        }
    return {
        "x": _randn_bf16((m, 10240), 1.0, g),
        "normed": _randn_bf16((m, 10240), 1.0, g),
    }


def make_inputs(case, seed):
    import torch
    from ._input_cache import load_or_build_cached_dict

    instance = case["instance"]
    shape = GR_SHAPES[instance]
    kind, m, mode = shape["kind"], case["length"] * case["concurrency"], case["mode"]
    stem = f"qwen38_gr_inputs_v2_{instance}_M{m}_s{seed}"
    base = load_or_build_cached_dict(torch, stem, lambda: _generate_gr_base_tensors(instance, m, seed), mmap=True)
    if kind == "linear":
        inputs = {"x": base["x"], "weight": base["w_bf16"].float() if mode != "F_inference" else base["w_bf16"]}
        if mode == "F+B":
            inputs["dy"] = base["dy"]
        return inputs
    if kind == "hc_norm":
        inputs = {"x": base["x"], "weight": base["w_bf16"].float() if mode != "F_inference" else base["w_bf16"]}
        if mode in ("B", "F+B"):
            inputs["dy"] = base["dy"]
        return inputs
    return dict(base)


class _LinearCtx:
    def __init__(self):
        self.needs_input_grad, self.saved_tensors = (True, True, False, False), ()

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors


class _NormCtx:
    def __init__(self):
        self.needs_input_grad, self.saved_tensors, self.eps = (True, True, False), (), EPS

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors


def bind_gr(provider, case, modules, d, route):
    import torch
    import torch.nn.functional as F

    instance, mode = case["instance"], case["mode"]
    shape = GR_SHAPES[instance]
    kind = shape["kind"]
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}

    if provider == QUACK_HC_NORM_BASELINE and kind != "hc_norm":
        raise Unsupported(f"{QUACK_HC_NORM_BASELINE} only supports hc_norm (got {instance!r})")

    if kind == "linear":
        if mode == "B":
            raise Unsupported("GR linear B is a reuse declaration")
        x, weight, dy = d["x"], d["weight"], d.get("dy")
        if provider == BASELINE:
            fwd_kernel, call = F.linear, "torch.nn.functional.linear (cuBLAS)"
        else:
            fwd_kernel = named["gated_residual"].qwen38_gr_linear_forward
            call = "qwen38_gr_linear_forward"
        route.update(
            call=call, workspace_bytes=None,
            configuration={"instance": instance, "n": shape["n"], "k": shape["k"], "m": x.shape[0]},
        )
        if mode == "F_inference":
            return lambda: (fwd_kernel(x, weight),)
        cls = named["controlled_linear"].ControlledLinear
        if mode == "F_training":
            return lambda: (cls.forward(_LinearCtx(), x, weight, fwd_kernel, False),)

        def run_fb():
            ctx = _LinearCtx()
            y = cls.forward(ctx, x, weight, fwd_kernel, False)
            dx, dw = cls.backward(ctx, dy)[:2]
            return y, dx, dw

        return run_fb

    if kind == "hc_norm":
        x, w, dy = d["x"], d["weight"], d.get("dy")
        m = x.shape[0]
        if provider == CANDIDATE:
            gr_mod = named["gated_residual"]
            if mode == "F_inference":
                op = gr_mod._qwen38_gr_grouped_rms_norm_op
                route.update(call="_qwen38_gr_grouped_rms_norm_op", workspace_bytes=0, configuration={"eps": EPS})
                return lambda: (op(x, w, EPS),)
            fn_cls = gr_mod._Qwen38GroupedRmsNorm

            def fwd_cand(ctx):
                return fn_cls.forward(ctx, x, w.to(torch.bfloat16), EPS)

            def bwd_cand(ctx):
                with torch.inference_mode(False):
                    dx, dw_bf16 = fn_cls.backward(ctx, dy)[:2]
                return dx, dw_bf16.float()

            ctx0 = _NormCtx()
            if mode == "B":
                fwd_cand(ctx0)
                run = lambda: bwd_cand(ctx0)
                run._saved_state = ctx0
            elif mode == "F_training":
                run = lambda: (fwd_cand(_NormCtx()),)
            else:
                def run():
                    ctx = _NormCtx()
                    return (fwd_cand(ctx), *bwd_cand(ctx))
            route.update(call="_Qwen38GroupedRmsNorm.forward/backward", workspace_bytes=None, configuration={"eps": EPS})
            return run

        if provider == QUACK_HC_NORM_BASELINE:
            rms_mod = named.get("rmsnorm", modules[0])
            fwd_fn, bwd_fn = rms_mod.rmsnorm_fwd, rms_mod.rmsnorm_bwd
            xv = x.view(m, 4, 2560)
            if mode == "F_inference":
                wv = w.view(4, 2560)
                route.update(
                    call="quack.rmsnorm.rmsnorm_fwd(M,4,2560, weight_offset=1.0)",
                    workspace_bytes=0,
                    configuration={
                        "eps": EPS, "weight_offset": 1.0, "streams": 4, "stream_dim": 2560, "store_rstd": False,
                    },
                )

                def run_quack_inf():
                    y, _, _ = fwd_fn(xv, wv, eps=EPS, store_rstd=False, weight_offset=1.0)
                    return (y.view(m, 10240),)

                return run_quack_inf

            if mode == "F_training":
                route.update(
                    call="quack.rmsnorm.rmsnorm_fwd(M,4,2560, store_rstd=True, weight_offset=1.0)",
                    workspace_bytes=0,
                    configuration={
                        "eps": EPS, "weight_offset": 1.0, "streams": 4, "stream_dim": 2560,
                        "store_rstd": True, "weight_wire_dtype": "bfloat16",
                    },
                )

                def run_quack_ftrain():
                    wb = w.to(torch.bfloat16).view(4, 2560)
                    y, _, _ = fwd_fn(xv, wb, eps=EPS, store_rstd=True, weight_offset=1.0)
                    return (y.view(m, 10240),)

                return run_quack_ftrain

            dyv = dy.view(m, 4, 2560)
            if mode == "B":
                wb0 = w.to(torch.bfloat16).view(4, 2560)
                _y0, _, rstd0 = fwd_fn(xv, wb0, eps=EPS, store_rstd=True, weight_offset=1.0)
                del _y0
                route.update(
                    call="quack.rmsnorm.rmsnorm_bwd(M,4,2560, weight_offset=1.0)",
                    workspace_bytes=None,
                    configuration={
                        "eps": EPS, "weight_offset": 1.0, "streams": 4, "stream_dim": 2560,
                        "weight_wire_dtype": "bfloat16", "saved_state": "bf16 wire weight + rstd",
                    },
                )

                def run_quack_b():
                    dx, dw, _, _ = bwd_fn(xv, wb0, dyv, rstd0, weight_offset=1.0)
                    return dx.view(m, 10240), dw.view(10240).float()

                run_quack_b._saved_state = (wb0, rstd0)
                return run_quack_b

            route.update(
                call="quack.rmsnorm.rmsnorm_fwd + rmsnorm_bwd(M,4,2560, weight_offset=1.0)",
                workspace_bytes=None,
                configuration={
                    "eps": EPS, "weight_offset": 1.0, "streams": 4, "stream_dim": 2560,
                    "weight_wire_dtype": "bfloat16",
                },
            )

            def run_quack_fb():
                wb = w.to(torch.bfloat16).view(4, 2560)
                y, _, rstd = fwd_fn(xv, wb, eps=EPS, store_rstd=True, weight_offset=1.0)
                dx, dw, _, _ = bwd_fn(xv, wb, dyv, rstd, weight_offset=1.0)
                return y.view(m, 10240), dx.view(m, 10240), dw.view(10240).float()

            return run_quack_fb

        # Baseline: ATen vectorized F.rms_norm per stream (4 x 2560) with zero-centered (1 + w) scale.
        if mode == "F_inference":
            route.update(call="F.rms_norm(4x2560) * (1 + weight)", workspace_bytes=0, configuration={"eps": EPS})

            def run_base_inf():
                xv = x.view(m, 4, 2560)
                y = F.rms_norm(xv, (2560,), eps=EPS).view(m, 10240) * (1.0 + w).to(torch.bfloat16)
                return (y,)

            return run_base_inf

        if mode == "F_training":
            route.update(call="F.rms_norm(4x2560) * (1 + weight.bf16())", workspace_bytes=0, configuration={"eps": EPS})

            def run_base_ftrain():
                xv = x.view(m, 4, 2560)
                wb = w.to(torch.bfloat16)
                y = F.rms_norm(xv, (2560,), eps=EPS).view(m, 10240) * (1.0 + wb)
                return (y,)

            return run_base_ftrain

        if mode == "B":
            with torch.inference_mode(False), torch.enable_grad():
                xg = x.detach().requires_grad_(True)
                wg = w.detach().requires_grad_(True)
                yg0 = F.rms_norm(xg.view(m, 4, 2560), (2560,), eps=EPS).view(m, 10240) * (1.0 + wg.to(torch.bfloat16))
            torch.autograd.graph.set_override_stale_capture_stream(True)
            route.update(call="autograd.grad(F.rms_norm)", workspace_bytes=0, configuration={"eps": EPS})

            def run_base_b():
                with torch.inference_mode(False), torch.enable_grad():
                    return torch.autograd.grad(yg0, (xg, wg), dy, retain_graph=True)

            run_base_b._saved_state = yg0
            return run_base_b

        with torch.inference_mode(False):
            xg = x.detach().requires_grad_(True)
            wg = w.detach().requires_grad_(True)
        route.update(call="F.rms_norm + autograd.grad", workspace_bytes=0, configuration={"eps": EPS})

        def run_base_fb():
            with torch.inference_mode(False), torch.enable_grad():
                yg = F.rms_norm(xg.view(m, 4, 2560), (2560,), eps=EPS).view(m, 10240) * (1.0 + wg.to(torch.bfloat16))
                dx, dw = torch.autograd.grad(yg, (xg, wg), dy)
            return yg.detach(), dx, dw

        return run_base_fb

    if kind == "combine_norm":
        streams, block_out, inject, weight = d["x"], d["block_out"], d["inject"], d["weight"]
        m = streams.shape[0]
        if provider == CANDIDATE:
            fn = named["glue"].combine_norm
            route.update(call="qwen38_gr_glue.combine_norm", workspace_bytes=0, configuration={"eps": EPS})
            return lambda: fn(streams, block_out, inject, weight, EPS)
        route.update(call="eager stream combine + F.rms_norm", workspace_bytes=0, configuration={"eps": EPS})

        def run_combine_base():
            gate = (2.0 * torch.sigmoid(inject.float() * 0.25)).to(torch.bfloat16)
            combined = (streams.view(m, 4, 2560) + block_out.unsqueeze(1) * gate.unsqueeze(-1)).view(m, 10240)
            normed = F.rms_norm(combined.view(m, 4, 2560), (2560,), eps=EPS).view(m, 10240) * (1.0 + weight)
            return combined, normed

        return run_combine_base

    # gate_pdl
    up, normed = d["x"], d["normed"]
    m = up.shape[0]
    if provider == CANDIDATE:
        fn = named["gate_pdl"].gr_gate_pdl
        route.update(call="qwen38_gr_gate_pdl.gr_gate_pdl", workspace_bytes=0, configuration={"streams": 4})
        return lambda: (fn(normed, up),)
    route.update(call="eager (sigmoid(up) * normed).mean(dim=1)", workspace_bytes=0, configuration={"streams": 4})

    def run_gate_base():
        gated = torch.sigmoid(up.view(m, 4, 2560)) * normed.view(m, 4, 2560)
        return (gated.mean(dim=1).to(torch.bfloat16),)

    return run_gate_base


from ._bases import patch_quack_sm100 as _patch_quack_sm100, prepare_rotated_host_inputs


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    _patch_quack_sm100()
    base = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=make_inputs,
        bind_fn=lambda _idx, d, route: bind_gr(base, c, modules, d, route),
        mut_key_fn=lambda case, d: d["dy" if case["mode"] == "B" else "x"],
        tag="qwen38_gr", warmup_inference_mode=False,
    )


GR_CONTROLS = tuple(
    {"tag": tag, "control": control, "mode": mode, "instance": instance, "n": n, "phase": phase}
    for tag, control, mode, instance, n, phase in (
        ("aa", "aa", "F_inference", "gr_down_n320k10240", 16384, "prefill"),
        ("2x", "known_2x", "F_inference", "gr_down_n320k10240", 16384, "prefill"),
        ("aa", "aa", "F+B", "hc_norm", 4096, "prefill"),
        ("2x", "known_2x", "F+B", "hc_norm", 4096, "prefill"),
        ("aa", "aa", "F_inference", "gr_merged_n336k10240", 1, "decode"),
        ("2x", "known_2x", "F_inference", "gr_merged_n336k10240", 1, "decode"),
    )
)


def template(*, model="qwen38", mode="F_inference", instance=None):
    from .__main__ import skeleton
    inst = instance if instance in GR_SHAPES else ("hc_norm" if mode == "B" else "gr_down_n320k10240")
    m = skeleton(
        {"model": model, "family": "gated_residual", "phase": "prefill", "mode": mode, "length": 1024,
         "concurrency": 1, "width": GR_SHAPES[inst]["width"], "instance": inst, "priority": "P0"},
        (CANDIDATE, default_baseline(inst)),
    )
    m["fidelity"] = gr_fidelity(inst, 1024, mode)
    return m


def measurement(cell, m):
    if cell["phase"] == "decode":
        m.update(input_copies=DECODE_INPUT_COPIES, rotation_bytes=ROTATION_BYTES)


def manifest_fidelity(cell, m):
    m["fidelity"] = gr_fidelity(cell["instance"], cell["concurrency"] * cell["length"], cell["mode"])


def report_describe(instance):
    return GR_SHAPES[instance]["role"]


def report_info(*, fam, instance, mode, phase, baseline="", version="", extra="", **_):
    del phase, extra
    kind = GR_SHAPES[instance]["kind"]
    if kind == "linear":
        blurb = f"Baseline: {fam['baseline_name']} (`F.linear` cuBLAS) torch {version}."
        reuse = (
            "F+B: both arms share `ControlledLinear.backward` (two cuBLAS `torch.mm`), isolating "
            "the Virtual-S10 / persistent-Triton forward delta; B is declared reuse."
        ) if mode == "F+B" else None
    elif kind == "hc_norm":
        if baseline == QUACK_HC_NORM_BASELINE:
            blurb = (
                f"Baseline: Dao-AILab QuACK {version} (`quack_hc_norm`: `quack.rmsnorm.rmsnorm_fwd`/`rmsnorm_bwd` "
                "per-head `(M, 4, 2560)`, `eps=1e-6`, `weight_offset=1.0`)."
            )
        else:
            blurb = f"Baseline: PyTorch {version} ATen `F.rms_norm` per stream `(M, 4, 2560)` with `(1 + w)` scale."
        reuse = None
    else:
        blurb = f"Baseline: PyTorch {version} eager 4-stream hyper-connection composition."
        reuse = None
    out = {"describe": report_describe(instance), "blurb": blurb, "reuse": reuse}
    if kind == "hc_norm" and baseline:
        out["title"] = f"baseline `{baseline}`"
    return out
