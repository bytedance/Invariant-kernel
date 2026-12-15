# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Shared FamilyAdapter bases for linear, MoE, attention, and selected-head benchmark families.

Importing this module is CPU-only and imports no torch or vllm (torch is imported inside functions).
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import math
import os

from . import contract
from ._input_cache import load_or_build_cached_dict, load_or_build_cell_inputs, load_or_build_cell_kv_pages
from .contract import (
    CONCURRENCIES,
    DECODE_CACHE_POLICY,
    DROUTE_DTYPE,
    KV_LENGTHS,
    MODES,
    MOE_BASELINES,
    MOE_BASELINE_SLUG,
    MOE_DECODE_INPUT_COPIES,
    MOE_NOT_APPLICABLE_LENGTHS,
    MOE_OUTPUT_NAMES,
    MOE_PREFILL_LENGTHS,
    MOE_ZIPF_EXPONENT,
    PREFILL_LENGTHS,
    ROUTINGS,
    TRAINING_MODES,
    _MODE_SLUG,
    case_rows,
    no_training_decode,
    positive,
    resource_estimate,
    rounds_for,
    swa_kv_lengths,
)


class Unsupported(RuntimeError):
    """Raised by adapters when a provider or shape is unsupported (maps to status `unsupported`)."""


class AutogradCtx:
    """Stand-in for ``torch.autograd`` ctx so Function forward/backward bodies run unchanged."""

    def __init__(self, needs_input_grad: tuple[bool, ...] = (True,) * 19):
        self.needs_input_grad = needs_input_grad
        self.saved_tensors = ()
        self.non_diff = ()
        self.options = None
        self.autocast_options = None

    def save_for_backward(self, *tensors):
        self.saved_tensors = tensors

    def mark_non_differentiable(self, *tensors):
        self.non_diff = tensors

    def set_materialize_grads(self, value):
        del value


class LinearCtx(AutogradCtx):
    """Stand-in for torch.autograd's ctx so ControlledLinear.forward/backward run unchanged."""

    def __init__(self):
        super().__init__((True, True, False, False))


class MoeCtx(AutogradCtx):
    """Stand-in for torch.autograd's ctx so SonicMoE Function bodies run unchanged."""

    def __init__(self):
        super().__init__((True,) * 14)


def randn_bf16(shape, std, generator, *, chunk_rows: int = 1 << 24):
    """Deterministic BF16 N(0, std^2) tensor filled in fixed element chunks (bounds FP32 scratch)."""
    import torch

    out = torch.empty(shape, dtype=torch.bfloat16)
    cols = shape[1] if len(shape) > 1 else 1
    rows_per_chunk = max(1, chunk_rows // max(cols, 1))
    for start in range(0, shape[0], rows_per_chunk):
        stop = min(shape[0], start + rows_per_chunk)
        chunk_shape = (stop - start, *shape[1:])
        vals = torch.randn(chunk_shape, generator=generator, dtype=torch.float32)
        if std != 1.0:
            vals = vals * std
        out[start:stop] = vals.to(torch.bfloat16)
    return out


def patch_quack_sm100():
    """Exclude incompatible (tile_m=128, cluster_m=2) configs from QuACK SM100."""
    try:
        import quack.gemm_config as _gc
        import quack.gemm_interface as _gi
        from quack.autotuner import AutotuneConfig
    except Exception:
        return

    orig = _gc._get_sm100_configs
    if not getattr(orig, "_sm100_quack_filtered", False):

        def _filtered(*a, **kw):
            return [c for c in orig(*a, **kw) if not (c.tile_m == 128 and c.cluster_m == 2)]

        _filtered._sm100_quack_filtered = True
        _gc._get_sm100_configs = _filtered
        if hasattr(_gi, "gemm_tuned"):
            _gi.gemm_tuned.configs = [AutotuneConfig(config=c) for c in _gc.get_all_configs()]
        try:
            import quack.gemm_runtime.autotune as _quack_rt_at

            for tuner in getattr(_quack_rt_at, "_MOD_TUNERS", {}).values():
                tuner.configs = [
                    cfg
                    for cfg in tuner.configs
                    if not (
                        getattr(cfg.config, "tile_m", None) == 128
                        and getattr(cfg.config, "cluster_m", None) == 2
                    )
                ]
        except Exception:
            pass


def quack_autotune_record():
    """Best-effort snapshot of every QuACK autotuner cache in this process (key -> chosen config)."""
    try:
        import quack.gemm_interface as gi

        record = {}
        for name, value in vars(gi).items():
            cache = getattr(value, "cache", None)
            if isinstance(cache, dict) and hasattr(value, "configs"):
                record[name] = {str(k): str(getattr(v, "config", v)) for k, v in cache.items()}
        return record
    except Exception as exc:  # evidence only; never fail a cell over it
        return {"unavailable": repr(exc)}


def prepare_rotated_host_inputs(
    manifest,
    arm,
    *,
    provider,
    repeat,
    source,
    copies,
    rotation_bytes,
    Prepared,
    build_inputs_fn,
    bind_fn,
    mut_key_fn=lambda _case, d: d["x"],
    extra_copy_bytes_fn=None,
    tag=None,
    warmup_inference_mode=True,
    post_warmup_hook=None,
    route_init=None,
):
    """Shared host-input prepare() helper using the universal cell-scoped NVMe mmap=True cache."""
    import torch

    c = manifest["case"]
    host_inputs, input_digest = load_or_build_cell_inputs(
        c, manifest["seed"], lambda: build_inputs_fn(c, manifest["seed"]), tag=tag
    )
    route = {"provider": provider, "call": None, "configuration": {}, "workspace_bytes": None}
    if route_init is not None:
        route_init(route, host_inputs)
    copy_bytes = sum(t.numel() * t.element_size() for t in host_inputs.values())
    if extra_copy_bytes_fn is not None:
        copy_bytes += int(extra_copy_bytes_fn(c))
    copies = max(1, min(copies, rotation_bytes // max(copy_bytes, 1)))
    bound, devices = [], []
    for idx in range(copies):
        device_inputs = {k: v.cuda() for k, v in host_inputs.items()}
        devices.append(device_inputs)
        bound.append(bind_fn(idx, device_inputs, route))
    route["input_copies"] = copies
    ctx_mgr = torch.inference_mode() if warmup_inference_mode else torch.inference_mode(False)
    with ctx_mgr:
        for run in bound:
            rst = getattr(run, "reset", None)
            if rst is not None:
                rst()
            run()
            if rst is not None:
                rst()
    torch.cuda.synchronize()
    if post_warmup_hook is not None:
        post_warmup_hook(route)
    if repeat > 1:
        route.update(provider=manifest["arms"][arm]["provider"], control_repeat=repeat)
    resets = [getattr(run, "reset", None) for run in bound]
    mutables = [mut_key_fn(c, d) for d in devices]
    saved_states = [getattr(run, "_saved_state", None) for run in bound]
    workspaces = [getattr(run, "_workspaces", None) for run in bound]
    prep_buffers = [getattr(run, "_prepared_buffers", None) for run in bound]
    reset_bufs = [getattr(rst, "_reset_state", None) for rst in resets] if all(resets) else None
    return Prepared(
        bound[0],
        devices[0],
        mutables[0],
        route,
        source,
        input_digest,
        runs=bound,
        mutable_inputs=mutables,
        repeat=repeat,
        resets=resets if all(resets) else None,
        all_inputs=devices,
        saved_state=saved_states[0] if any(s is not None for s in saved_states) else None,
        saved_states=saved_states if any(s is not None for s in saved_states) else None,
        workspaces=workspaces if any(w is not None for w in workspaces) else None,
        reset_buffers=reset_bufs if (reset_bufs and any(b is not None for b in reset_bufs)) else None,
        prepared_buffers=prep_buffers if any(b is not None for b in prep_buffers) else None,
    )


def bind_controlled_linear(mode, named, x, weight, dy, forward_kernel, route, *, backward_desc):
    """Shared F_inference / F_training / F+B ControlledLinear binding for dense linear families."""
    if mode == "F_inference":
        return lambda: (forward_kernel(x, weight),)
    function = named["controlled_linear"].ControlledLinear

    def forward(ctx):
        return function.forward(ctx, x, weight, forward_kernel, False)

    if mode == "F_training":
        return lambda: (forward(LinearCtx()),)

    def run():
        ctx = LinearCtx()
        y = forward(ctx)
        dx, dw = function.backward(ctx, dy)[:2]
        return y, dx, dw

    route["configuration"]["backward"] = backward_desc
    return run


# =========================================================================== LinearFamilyBase
@dataclass(frozen=True)
class LinearFamilyBase:
    """Shared contract, matrix, fidelity, and manifest logic for dense BF16 linear families."""

    model: str
    candidate: str
    shapes: dict
    default_instance: str
    reuse_reason: str
    family: str = "linear"
    slug: str = "linear"
    baseline: str = "cublas_linear"
    output_cap_bytes: int | None = 16 << 30
    output_cap_note: str = ""
    decode_input_copies: int = 16
    rotation_bytes: int = 8 << 30
    shape_label: str = ""
    candidate_label: str = ""
    use_protocol_min_for_na: bool = True
    y_mae: float = 1e-4
    y_cosine: float = 0.99999
    fb_include_y_dx_cosine: bool = False
    set_template_fidelity: bool = False

    def instance_n_k(self, instance):
        shape = self.shapes[instance]
        return shape["n"], shape["k"]

    def output_bytes(self, instance, rows, mode):
        n, k = self.instance_n_k(instance)
        total = rows * n * 2
        if mode == "F+B":
            total += rows * k * 2 + n * k * 4
        return total

    def fidelity(self, instance, rows, mode):
        n, k = self.instance_n_k(instance)
        fid = {"mae": self.y_mae, "cosine": self.y_cosine}
        if mode == "F+B":
            fid["output_mae"] = {
                "y": self.y_mae,
                "dx": 1e-4 * math.sqrt(n / k),
                "dw": 1e-4 * math.sqrt(rows),
            }
            if self.fb_include_y_dx_cosine:
                fid["output_cosine"] = {"y": self.y_cosine, "dx": 0.99999, "dw": 0.99999}
            else:
                fid["output_cosine"] = {"dw": 0.99999}
        return fid

    def cell_id(self, cell):
        axis = cell["length"] if cell["phase"] == "prefill" else cell["concurrency"]
        if cell.get("scope") == "all":
            axis = "all"
        head = f"{self.model}-{self.slug}-{cell['instance']}-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
        return f"{head}-na" if cell.get("support") == "not_applicable" else head

    def applicability(self, instance, mode, phase):
        del phase
        shape = self.shapes[instance]
        if not shape.get("candidate_site", True):
            return "not_a_candidate_site", shape["reason"]
        if mode in TRAINING_MODES and not shape.get("training", True):
            return "no_training_site", shape["training_reason"]
        if mode == "B":
            return "reuse", self.reuse_reason
        return None

    def cells(self, *, phase, mode=None, lengths=None, concurrencies=CONCURRENCIES, instances=None):
        if mode is not None and mode not in MODES:
            raise ValueError("unknown mode")
        if phase == "decode" and mode in TRAINING_MODES:
            raise ValueError(f"{mode} is a training mode: no decode phase")
        if instances is not None and set(instances) - set(self.shapes):
            raise ValueError(f"unknown {self.model} {self.family} instance")
        lengths = PREFILL_LENGTHS if lengths is None else lengths
        modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
        points = [(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]
        for md in modes:
            for name, shape in self.shapes.items():
                if instances is not None and name not in instances:
                    continue
                base = {
                    "family": self.family, "model": self.model, "phase": phase, "mode": md, "instance": name,
                    "width": shape["k"], "n": shape["n"], "k": shape["k"], "kv_length": None, "window": None,
                    "priority": "P0", "candidate": self.candidate, "resource_review": False,
                }
                declared = self.applicability(name, md, phase)
                if declared is not None:
                    if self.use_protocol_min_for_na:
                        n, b = (PREFILL_LENGTHS[0], 1) if phase == "prefill" else (1, CONCURRENCIES[0])
                    else:
                        n, b = points[0]
                    cell = {
                        **base, "length": n, "concurrency": b, "rows": n * b, "rounds": rounds_for(n * b),
                        "baseline": None, "support": "not_applicable", "scope": "all", "na_kind": declared[0],
                        "reason": f"all {'lengths' if phase == 'prefill' else 'concurrencies'}: {declared[1]}",
                    }
                    cell["cell_id"] = self.cell_id(cell)
                    yield cell
                    continue
                for n, b in points:
                    positive(n, "length")
                    positive(b, "concurrency")
                    cell = {**base, "length": n, "concurrency": b, "rows": n * b, "rounds": rounds_for(n * b)}
                    if self.output_cap_bytes is not None and self.output_bytes(name, n * b, md) > self.output_cap_bytes:
                        gib = self.output_bytes(name, n * b, md) / 2**30
                        cell.update(
                            baseline=None, support="not_applicable", na_kind="output_cap",
                            reason=(
                                f"output {gib:.1f} GiB exceeds the {self.output_cap_bytes >> 30} GiB "
                                f"{self.output_cap_note}"
                            ),
                        )
                        cell["cell_id"] = self.cell_id(cell)
                        yield cell
                        continue
                    cell.update(baseline=self.baseline, support="runtime_probe_required")
                    cell["cell_id"] = self.cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > (150 << 30)
                    yield cell

    def candidate_of(self, c, m):
        del c
        cand = m["arms"]["candidate"]["provider"]
        if cand != self.candidate:
            label = self.candidate_label or f"{self.model} {self.family}"
            raise ValueError(f"candidate provider {cand!r} is not valid for {label}")
        return cand

    def validate_case(self, c, m=None):
        del m
        shape = self.shapes.get(c.get("instance"))
        label = self.shape_label or f"{self.model} {self.family} shapes"
        if shape is None or c["width"] != shape["k"] or "rows_per_token" in c or "routing" in c:
            raise ValueError(f"{self.model} {self.family} instance/width must match {label} (width = K)")
        if self.applicability(c["instance"], c["mode"], c["phase"]) is not None:
            raise ValueError(f"{c['instance']} {c['mode']} is a declaration (not_applicable/reuse): no manifest exists")
        no_training_decode(c)
        if self.output_cap_bytes is not None:
            rows = c["length"] * c["concurrency"]
            if self.output_bytes(c["instance"], rows, c["mode"]) > self.output_cap_bytes:
                raise ValueError("linear output exceeds the single-call cap (declared not_applicable; no manifest exists)")

    def resource_parts(self, cell, dims=None):
        del dims
        n, k = self.instance_n_k(cell["instance"])
        m, mode = cell["concurrency"] * cell["length"], cell.get("mode", "F_inference")
        parts = {"x": m * k * 2, "weight_bf16": n * k * 2, "y": m * n * 2}
        if mode != "F_inference":
            parts["fp32_master"] = n * k * 4
        if mode == "F+B":
            parts.update(dy=m * n * 2, dx=m * k * 2, dw_fp32=n * k * 4, dw_bf16_mm_out=n * k * 2)
        return parts

    def expected_outputs(self, case, provider=None):
        del provider
        n, k = self.instance_n_k(case["instance"])
        m = case["length"] * case["concurrency"]
        shapes = {"y": ([m, n], "torch.bfloat16"), "dx": ([m, k], "torch.bfloat16"), "dw": ([n, k], "torch.float32")}
        names = {"F_inference": ("y",), "F_training": ("y",), "B": ("dx", "dw"), "F+B": ("y", "dx", "dw")}[case["mode"]]
        return [{"shape": shapes[x][0], "dtype": shapes[x][1]} for x in names]

    def template(self, *, model=None, mode="F_inference", instance=None):
        from .__main__ import skeleton

        inst = instance if instance in self.shapes else self.default_instance
        m = skeleton(
            {"model": model or self.model, "family": self.family, "phase": "prefill", "mode": mode, "length": 1024,
             "concurrency": 1, "width": self.shapes[inst]["k"], "instance": inst, "priority": "P0"},
            (self.candidate, self.baseline),
        )
        if self.set_template_fidelity:
            m["fidelity"] = self.fidelity(inst, 1024, mode)
        return m

    def measurement(self, cell, meas):
        if cell["phase"] == "decode":
            meas.update(input_copies=self.decode_input_copies, rotation_bytes=self.rotation_bytes)

    def manifest_fidelity(self, cell, m):
        m["fidelity"] = self.fidelity(cell["instance"], cell["concurrency"] * cell["length"], cell["mode"])

    def report_describe(self, instance):
        shape = self.shapes[instance]
        return f"N={shape['n']}, K={shape['k']}; {shape['role']}"


# =========================================================================== HeadFamilyBase
LIGER_HEAD_MODS: tuple[str, ...] = (
    "liger_kernel.ops.fused_linear_cross_entropy",
    "liger_kernel.ops.cross_entropy",
)

HEAD_CONTROLS: tuple[dict, ...] = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 4096, "phase": "prefill"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 4096, "phase": "prefill"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 1, "phase": "decode"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 1, "phase": "decode"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 4096, "phase": "prefill"},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 4096, "phase": "prefill"},
)


QUACK_FUSED_CE_BASELINE = "quack_fused_ce"
QUACK_HEAD_MODS = ("quack.cross_entropy",)


@dataclass(frozen=True)
class HeadFamilyBase:
    """Shared contract, matrix, fidelity, and sync-free Liger/QuACK chunked CE baselines for selected_head families."""

    model: str
    candidate: str
    hidden: int
    vocab: int
    shape_label: str
    baseline: str = "liger_fused_ce"
    extra_baselines: tuple[str, ...] = ()
    softcap: float | None = None
    cand_chunk: int = 1024
    quack_chunk: int = 4096
    rotation_bytes: int = 8 << 30
    decode_input_copies: int = 8
    liger_max_fused_size: int = 32768
    liger_num_warps: int = 32
    chunk_logits_divisor: int | None = None
    labels_bytes_per_row: int = 12
    labels_key: str = "labels_lp"
    inf_mods: tuple[str, ...] = ()
    bwd_mods: tuple[str, ...] = ()
    describe_text: str = ""
    bwd_reuse_note: str = ""

    def allowed_baselines(self) -> tuple[str, ...]:
        return (self.baseline, *self.extra_baselines)

    def baseline_of(self, c, m):
        del c
        prov = m["arms"]["baseline"]["provider"]
        return prov if prov in self.allowed_baselines() else None

    def provider_modules(self, provider, case):
        base = provider.removesuffix("_twice")
        if base == self.candidate:
            return (self.bwd_mods or self.inf_mods) if case.get("mode") in ("B", "F+B") else self.inf_mods
        if base == self.baseline:
            return LIGER_HEAD_MODS
        if base == QUACK_FUSED_CE_BASELINE and QUACK_FUSED_CE_BASELINE in self.extra_baselines:
            return QUACK_HEAD_MODS
        raise ValueError(f"unknown {self.model} selected_head provider {provider!r}")

    def report_describe(self, instance=None):
        del instance
        return self.describe_text

    def report_info(self, *, fam, instance, mode, phase, baseline="", version="", **_):
        del phase
        if baseline == QUACK_FUSED_CE_BASELINE:
            blurb = (
                "Baseline: Dao-AILab QuACK (`quack_fused_ce`: sync-free chunked cuBLAS `torch.mm` + "
                "`quack.cross_entropy.cross_entropy_fwd_out` / `cross_entropy_bwd(..., inplace_backward=True)` "
                f"with chunk={self.quack_chunk}, per-token FP32 `lp = -loss` and `dloss = -dlp`)."
            )
            reuse = (
                "In backward, both candidate and `quack_fused_ce` recompute `[chunk, vocab]` logits from "
                "saved activations/weights and overwrite logits in place before `dx`/`dw` GEMMs."
                if mode in ("B", "F+B")
                else None
            )
            out = {"describe": self.report_describe(instance), "blurb": blurb, "reuse": reuse}
            if self.extra_baselines:
                out["title"] = f"baseline `{baseline}`"
            return out
        softcap_part = f"softcap={self.softcap}, " if self.softcap is not None else ""
        blurb = (
            f"Baseline: {fam['baseline_name']} {version} sync-free chunked `liger_cross_entropy_kernel` "
            f"({softcap_part}reduction=none, accum_dtype=float32, 32-row self-checked against "
            f"`LigerFusedLinearCrossEntropyFunction.apply`)."
        )
        reuse = self.bwd_reuse_note if (mode in ("B", "F+B") and self.bwd_reuse_note) else None
        out = {"describe": self.report_describe(instance), "blurb": blurb, "reuse": reuse}
        if self.extra_baselines and baseline:
            out["title"] = f"baseline `{baseline}`"
        return out

    def cell_id(self, cell):
        axis = cell["length"] if cell["phase"] == "prefill" else cell["concurrency"]
        head = f"{self.model}-head-lm_head-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
        if cell.get("baseline") == QUACK_FUSED_CE_BASELINE:
            return f"{head}-quack"
        return head

    def cells(self, *, phase, mode=None, lengths=None, concurrencies=CONCURRENCIES, baselines=None):
        if mode is not None and mode not in MODES:
            raise ValueError("unknown mode")
        if phase == "decode" and mode in TRAINING_MODES:
            raise ValueError(f"{mode} is a training mode: no decode phase")
        allowed = self.allowed_baselines()
        if baselines is not None and set(baselines) - set(allowed):
            raise ValueError(f"unknown {self.model} selected_head baseline {baselines!r}")
        active_baselines = (self.baseline,) if baselines is None else tuple(b for b in allowed if b in baselines)
        lengths = PREFILL_LENGTHS if lengths is None else lengths
        modes = [mode] if mode else (MODES if phase == "prefill" else ("F_inference",))
        points = [(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]
        for md in modes:
            for b_prov in active_baselines:
                for n, b in points:
                    positive(n, "length")
                    positive(b, "concurrency")
                    cell = {
                        "family": "selected_head", "model": self.model, "phase": phase, "mode": md,
                        "instance": "lm_head", "width": self.hidden, "length": n, "concurrency": b,
                        "kv_length": None, "window": None, "priority": "P0",
                        "candidate": self.candidate, "baseline": b_prov,
                        "rows": n * b, "rounds": rounds_for(n * b),
                        "support": "runtime_probe_required",
                    }
                    cell["cell_id"] = self.cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > contract.RESOURCE_REVIEW_BYTES
                    yield cell

    def validate_case(self, c, m=None):
        del m
        if c.get("instance") != "lm_head" or c["width"] != self.hidden or "rows_per_token" in c or "routing" in c:
            raise ValueError(f"{self.model} selected_head instance/width must match {self.shape_label}")
        no_training_decode(c)

    def candidate_of(self, c, m):
        del c
        cand = m["arms"]["candidate"]["provider"]
        if cand != self.candidate:
            raise ValueError(f"candidate provider {cand!r} is not valid for {self.model} selected_head")
        return cand

    def output_names(self, case):
        return {
            "F_inference": ("lp",),
            "F_training": ("lp",),
            "B": ("dx", "dw"),
            "F+B": ("lp", "dx", "dw"),
        }[case.get("mode", "F_inference")]

    def expected_outputs(self, case, provider=None):
        del provider
        m = case_rows(case)
        shapes = {
            "lp": ([m], "torch.float32"),
            "dx": ([m, self.hidden], "torch.bfloat16"),
            "dw": ([self.vocab, self.hidden], "torch.float32"),
        }
        return [{"shape": shapes[n][0], "dtype": shapes[n][1]} for n in self.output_names(case)]

    def resource_parts(self, cell, dims=None):
        del dims
        m, mode = case_rows(cell), cell.get("mode", "F_inference")
        w_bf16 = self.vocab * self.hidden * 2
        if self.chunk_logits_divisor is not None:
            chunk_rows = min(m, max(1, m // self.chunk_logits_divisor))
        else:
            chunk_rows = min(m, self.cand_chunk)
        parts = {
            "x": m * self.hidden * 2,
            "weight_bf16": w_bf16,
            self.labels_key: m * self.labels_bytes_per_row,
            "chunk_logits": chunk_rows * self.vocab * 2,
        }
        if mode != "F_inference":
            parts["weight_fp32"] = self.vocab * self.hidden * 4
        if mode in ("B", "F+B"):
            parts.update(dlp=m * 4, dx=m * self.hidden * 2, dw=self.vocab * self.hidden * 4)
        return parts

    def fidelity(self, rows, mode):
        fid = {"mae": 5e-3, "cosine": 0.9999}
        if mode in ("B", "F+B"):
            names = self.output_names({"mode": mode})
            out_mae = {"lp": 5e-3, "dx": 2e-4, "dw": max(2e-4, 2e-4 * math.sqrt(rows))}
            out_cos = {"lp": 0.9999, "dx": 0.99999, "dw": 0.9999}
            fid["output_mae"] = {k: v for k, v in out_mae.items() if k in names}
            fid["output_cosine"] = {k: v for k, v in out_cos.items() if k in names}
        return fid

    def manifest_fidelity(self, cell, m):
        m["fidelity"] = self.fidelity(cell["rows"], cell["mode"])

    def measurement(self, cell, meas):
        meas["rotation_bytes"] = self.rotation_bytes
        if cell["phase"] == "decode":
            meas["input_copies"] = self.decode_input_copies

    def template(self, *, model=None, mode="F_inference", instance=None):
        del instance
        from .__main__ import skeleton

        m = skeleton(
            {"model": model or self.model, "family": "selected_head", "phase": "prefill", "mode": mode, "length": 1024,
             "concurrency": 1, "width": self.hidden, "instance": "lm_head", "priority": "P0"},
            (self.candidate, self.baseline),
        )
        m["measurement"]["rotation_bytes"] = self.rotation_bytes
        m["fidelity"] = self.fidelity(1024, mode)
        return m

    def run_liger_chunked(self, torch, ce_kernel, x, w_bf16, labels, *, chunk_size, dlp=None):
        rows = x.shape[0]
        need_grad = dlp is not None
        dev = x.device
        loss_1d = torch.empty((rows,), dtype=torch.float32, device=dev)
        logits_buf = torch.empty((min(chunk_size, rows), self.vocab), dtype=torch.bfloat16, device=dev)
        dx = torch.empty_like(x) if need_grad else None
        dw = torch.zeros((self.vocab, self.hidden), dtype=torch.float32, device=dev) if need_grad else None
        has_softcap = self.softcap is not None
        softcap_val = float(self.softcap) if has_softcap else 0.0
        for start in range(0, rows, chunk_size):
            end = min(start + chunk_size, rows)
            span = end - start
            logits_chunk = logits_buf[:span]
            torch.mm(x[start:end], w_bf16.t(), out=logits_chunk)
            ce_kernel[(span,)](
                X_ptr=logits_chunk,
                X_stride=logits_chunk.stride(-2),
                Y_ptr=labels[start:end],
                Y_stride=labels[start:end].stride(-1),
                weight_ptr=None,
                loss_ptr=loss_1d[start:end],
                z_loss_ptr=None,
                loss_stride=loss_1d[start:end].stride(-1),
                token_accuracy_ptr=None,
                token_accuracy_stride=0,
                predicted_tokens_ptr=None,
                predicted_tokens_stride=0,
                n_cols=self.vocab,
                n_non_ignore=rows,
                sum_non_ignore_weight=float(rows),
                weight_sum=0.0,
                ignore_index=-100,
                lse_square_scale=0.0,
                label_smoothing=0.0,
                reduction="none",
                softcap=softcap_val,
                RETURN_Z_LOSS=False,
                RETURN_TOKEN_ACCURACY=False,
                RETURN_PREDICTED_TOKENS=False,
                HAS_WEIGHT=False,
                HAS_SOFTCAPPING=has_softcap,
                HAS_GRADIENTS=need_grad,
                BLOCK_SIZE=self.liger_max_fused_size,
                num_warps=self.liger_num_warps,
            )
            if need_grad:
                grad_logits = logits_chunk * (-dlp[start:end]).unsqueeze(-1).to(torch.bfloat16)
                torch.mm(grad_logits, w_bf16, out=dx[start:end])
                torch.addmm(dw, grad_logits.t(), x[start:end], out_dtype=torch.float32, out=dw)
        lp = -loss_1d
        return (lp, dx, dw) if need_grad else (lp,)

    def verify_liger_loop_matches_autograd(self, torch, named, d):
        flce_cls = named["fused_linear_cross_entropy"].LigerFusedLinearCrossEntropyFunction
        ce_kernel = named["cross_entropy"].liger_cross_entropy_kernel
        m = min(32, d["x"].shape[0])
        x_s = d["x"][:m].detach().clone()
        w_s = d["weight"].detach().float().clone()
        y_s = d["labels"][:m].detach().clone()
        dlp_s = d["dlp"][:m].detach().clone() if "dlp" in d else torch.ones((m,), dtype=torch.float32, device=x_s.device)

        with torch.inference_mode(False), torch.enable_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            xr = x_s.detach().requires_grad_(True)
            wr = w_s.detach().requires_grad_(True)
            loss, *_ = flce_cls.apply(
                xr, wr, y_s, None, None, -100, 0.0, 0.0, "none", self.softcap, False, torch.float32,
            )
            ref_lp = -loss.detach()
            ref_dx, ref_dw = torch.autograd.grad(loss, (xr, wr), -dlp_s)

        lp, dx, dw = self.run_liger_chunked(
            torch, ce_kernel, x_s, w_s.to(torch.bfloat16), y_s, chunk_size=1, dlp=dlp_s,
        )
        if (lp - ref_lp).abs().max().item() > 1e-4:
            raise RuntimeError("sync-free Liger loop diverged from LigerFusedLinearCrossEntropyFunction lp")
        if (dx - ref_dx).abs().max().item() > 1e-4 or (dw - ref_dw).abs().max().item() > 1e-3:
            raise RuntimeError("sync-free Liger loop diverged from LigerFusedLinearCrossEntropyFunction grads")

    def bind_liger(self, torch, mode, named, d, route, *, verify=False):
        import triton

        ce_kernel = named["cross_entropy"].liger_cross_entropy_kernel
        x, w, labels, dlp = d["x"], d["weight"], d["labels"], d.get("dlp")
        rows = x.shape[0]
        inc_factor = triton.cdiv(self.vocab, self.hidden)
        chunk_size = min(rows, triton.next_power_of_2(triton.cdiv(rows, inc_factor)))
        if verify:
            self.verify_liger_loop_matches_autograd(torch, named, d)
        if mode == "F_inference":
            wire = lambda: w
        elif mode == "B":
            w_bf16_b = w.to(torch.bfloat16)
            wire = lambda: w_bf16_b
        else:
            wire = lambda: w.to(torch.bfloat16)
        if mode in ("F_inference", "F_training"):
            run = lambda: self.run_liger_chunked(torch, ce_kernel, x, wire(), labels, chunk_size=chunk_size)
        elif mode == "B":
            w0 = wire()

            def run():
                _, dx, dw = self.run_liger_chunked(
                    torch, ce_kernel, x, w0, labels, chunk_size=chunk_size, dlp=dlp,
                )
                return dx, dw

            run._saved_state = w0
        else:
            def run():
                w_bf16 = wire()
                lp = self.run_liger_chunked(torch, ce_kernel, x, w_bf16, labels, chunk_size=chunk_size)[0]
                _, dx, dw = self.run_liger_chunked(
                    torch, ce_kernel, x, w_bf16, labels, chunk_size=chunk_size, dlp=dlp,
                )
                return lp, dx, dw
        route.update(
            call="liger_cross_entropy_kernel" + ("/dx+dw" if mode in ("B", "F+B") else ""),
            workspace_bytes=chunk_size * self.vocab * 2,
            configuration={
                "vocab": self.vocab, "hidden": self.hidden, "softcap": self.softcap, "chunk_size": chunk_size,
                "block_size": self.liger_max_fused_size, "num_warps": self.liger_num_warps,
                "accum_dtype": "torch.float32", "sync_free": True,
                "self_check_32_rows": verify,
            },
        )
        return run

    def run_quack_chunked(self, torch, ce_fwd_out, ce_bwd, x, w_bf16, labels, *, chunk_size, dlp=None):
        rows = x.shape[0]
        need_grad = dlp is not None
        dev = x.device
        cap = min(chunk_size, rows)
        logits_buf = torch.empty((cap, self.vocab), dtype=torch.bfloat16, device=dev)
        if not need_grad:
            loss_1d = torch.empty((rows,), dtype=torch.float32, device=dev)
            wt = w_bf16.t()
            for start in range(0, rows, chunk_size):
                end = min(start + chunk_size, rows)
                span = end - start
                logits_chunk = logits_buf[:span]
                torch.mm(x[start:end], wt, out=logits_chunk)
                ce_fwd_out(logits_chunk, labels[start:end], None, loss_1d[start:end], None, None, None, -100)
            return (-loss_1d,)

        loss_buf = torch.empty((cap,), dtype=torch.float32, device=dev)
        lse_buf = torch.empty((cap,), dtype=torch.float32, device=dev)
        dx = torch.empty_like(x)
        dw = torch.zeros((self.vocab, self.hidden), dtype=torch.float32, device=dev)
        wt = w_bf16.t()
        for start in range(0, rows, chunk_size):
            end = min(start + chunk_size, rows)
            span = end - start
            logits_chunk = logits_buf[:span]
            torch.mm(x[start:end], wt, out=logits_chunk)
            ce_fwd_out(logits_chunk, labels[start:end], None, loss_buf[:span], lse_buf[:span], None, None, -100)
            grad_logits = ce_bwd(logits_chunk, labels[start:end], -dlp[start:end], lse_buf[:span], inplace_backward=True)
            torch.mm(grad_logits, w_bf16, out=dx[start:end])
            torch.addmm(dw, grad_logits.t(), x[start:end], out_dtype=torch.float32, out=dw)
        return (None, dx, dw)

    def bind_quack(self, torch, mode, named, d, route):
        if self.softcap is not None:
            raise Unsupported(f"quack.cross_entropy does not support logit softcap={self.softcap}")
        ce_mod = named["cross_entropy"]
        ce_fwd_out, ce_bwd = ce_mod.cross_entropy_fwd_out, ce_mod.cross_entropy_bwd
        x, w, labels, dlp = d["x"], d["weight"], d["labels"], d.get("dlp")
        rows = x.shape[0]
        chunk_size = min(rows, self.quack_chunk)
        if mode == "F_inference":
            wire = lambda: w
        elif mode == "B":
            w_bf16_b = w.to(torch.bfloat16)
            wire = lambda: w_bf16_b
        else:
            wire = lambda: w.to(torch.bfloat16)
        if mode in ("F_inference", "F_training"):
            run = lambda: self.run_quack_chunked(torch, ce_fwd_out, ce_bwd, x, wire(), labels, chunk_size=chunk_size)
        elif mode == "B":
            w0 = wire()

            def run():
                _, dx, dw = self.run_quack_chunked(
                    torch, ce_fwd_out, ce_bwd, x, w0, labels, chunk_size=chunk_size, dlp=dlp,
                )
                return dx, dw

            run._saved_state = w0
        else:
            def run():
                w_bf16 = wire()
                lp = self.run_quack_chunked(torch, ce_fwd_out, ce_bwd, x, w_bf16, labels, chunk_size=chunk_size)[0]
                _, dx, dw = self.run_quack_chunked(
                    torch, ce_fwd_out, ce_bwd, x, w_bf16, labels, chunk_size=chunk_size, dlp=dlp,
                )
                return lp, dx, dw
        route.update(
            call="quack.cross_entropy.cross_entropy_fwd_out"
            + ("/cross_entropy_bwd(inplace)+dx+dw" if mode in ("B", "F+B") else ""),
            workspace_bytes=chunk_size * self.vocab * 2,
            configuration={
                "vocab": self.vocab,
                "hidden": self.hidden,
                "softcap": None,
                "chunk_size": chunk_size,
                "accum_dtype": "torch.float32",
                "inplace_backward": True,
                "sync_free": True,
            },
        )
        return run

    def prepare(self, manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared,
                make_inputs_fn, bind_candidate_fn):
        import torch

        c = manifest["case"]
        base = provider.removesuffix("_twice")
        named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
        return prepare_rotated_host_inputs(
            manifest,
            arm,
            provider=provider,
            repeat=repeat,
            source=source,
            copies=copies,
            rotation_bytes=rotation_bytes,
            Prepared=Prepared,
            build_inputs_fn=lambda case, seed: make_inputs_fn(torch, case, seed),
            bind_fn=lambda idx, d, route: (
                bind_candidate_fn(torch, c["mode"], named, d, route)
                if base == self.candidate
                else (
                    self.bind_quack(torch, c["mode"], named, d, route)
                    if base == QUACK_FUSED_CE_BASELINE
                    else self.bind_liger(torch, c["mode"], named, d, route, verify=(idx == 0))
                )
            ),
            tag=f"{self.model}_head",
            warmup_inference_mode=False,
        )


# =========================================================================== MoeFamilyBase
def make_moe_routing(kind, tokens, seed, *, experts, top_k, zipf=MOE_ZIPF_EXPONENT, chunk=8192):
    """Deterministic CPU top-k routing: uniform or Zipf-skewed Gumbel top-k without replacement."""
    import torch

    if kind not in ROUTINGS:
        raise ValueError(f"unknown routing {kind!r}")
    g = torch.Generator(device="cpu").manual_seed(seed)
    logp = torch.zeros(experts)
    if kind == "skewed":
        ranks = 1 + torch.randperm(experts, generator=g)
        logp = -zipf * torch.log(ranks.to(torch.float32))
    ids = torch.empty((tokens, top_k), dtype=torch.int32)
    weights = torch.empty((tokens, top_k), dtype=torch.float32)
    for start in range(0, tokens, chunk):
        n = min(chunk, tokens - start)
        u = torch.rand((n, experts), generator=g).clamp_(1e-12, 1 - 1e-7)
        ids[start : start + n] = (logp - torch.log(-torch.log(u))).topk(top_k, dim=-1).indices.to(torch.int32)
        logits = torch.sort(torch.randn((n, top_k), generator=g), dim=-1, descending=True).values
        weights[start : start + n] = torch.softmax(logits, dim=-1)
    return ids, weights


def moe_routing_stats(ids, *, experts, pad_align=64):
    """Load statistics and padded-row alignment overhead for a routed-MoE trace."""
    import torch

    counts = torch.bincount(ids.reshape(-1).long(), minlength=experts).to(torch.float32)
    padded = (torch.ceil(counts / pad_align) * pad_align).sum() - counts.sum()
    return {
        "max_expert_share": float(counts.max() / counts.sum()),
        "expert_count_cv": float(counts.std() / counts.mean()),
        "empty_experts": int((counts == 0).sum()),
        "max_group": int(counts.max()),
        f"padded_rows_{pad_align}": int(padded),
        "sha256_ids": hashlib.sha256(ids.numpy().tobytes()).hexdigest(),
    }


def bind_sonic_moe(
    mode,
    public,
    modules,
    inputs,
    route,
    wire,
    *,
    experts,
    top_k,
    hidden,
    intermediate,
    activation_attr,
    activation_name,
    extra_config=None,
):
    """Shared SonicMoE fixed-K / general-routing COO binding across Qwen3.5, Gemma 4, and Qwen3.8."""
    import torch

    F = modules["functional"]
    act = getattr(modules["enums"].ActivationType, activation_attr)
    x, ids, weights, dy = inputs["x"], inputs["ids"], inputs["weights"], inputs.get("dy")
    m, training = x.shape[0], mode != "F_inference"
    w13_ref, w2_ref = wire()
    for tensor, shape in ((w13_ref, (experts, 2 * intermediate, hidden)), (w2_ref, (experts, hidden, intermediate))):
        if tuple(tensor.shape) != shape or not tensor.is_contiguous():
            raise Unsupported("SonicMoE zero-copy weight views need contiguous canonical expert weights")
    del w13_ref, w2_ref
    flat_scores = weights.reshape(-1)
    flat_tokens = torch.arange(m, dtype=torch.int32, device=x.device).repeat_interleave(top_k) if public else None

    def views(w13, w2):
        return w13.permute(1, 2, 0), w2.permute(1, 2, 0)

    def metadata():
        tk, dev = m * top_k, x.device
        scatter, reverse, gather = (torch.empty(tk, dtype=torch.int32, device=dev) for _ in range(3))
        freq = torch.empty(experts, dtype=torch.int32, device=dev)
        offset = torch.empty(experts + 1, dtype=torch.int32, device=dev)
        if not public:
            F.TC_topk_router_metadata_triton(ids, experts, freq, offset, gather, scatter, reverse)
            return offset, gather, scatter, reverse, None
        per_token = torch.empty(m + 1, dtype=torch.int32, device=dev)
        F.general_routing_router_metadata_triton(
            flat_tokens, ids.reshape(-1), m, experts, freq, offset, gather, scatter, reverse, per_token
        )
        return offset, gather, scatter, reverse, per_token

    def forward(cu, cd, w13, w2):
        w1v, w2v = views(w13, w2)
        offset, gather, scatter, reverse, per_token = metadata()
        a, h = F._UpProjection.forward(
            cu, x, w1v, None, offset, m * top_k, None if public else top_k,
            gather, scatter, reverse, per_token, public, act, not training, True,
        )
        return F._DownProjection.forward(
            cd, a, h, w2v, None, flat_scores if public else weights, offset, m,
            None if public else top_k, gather, scatter, reverse, per_token, public, act,
        )

    def backward(cu, cd):
        _, dh, dw2, _, ds = F._DownProjection.backward(cd, dy)[:5]
        dx, dw1 = F._UpProjection.backward(cu, None, dh)[:2]
        return dx, dw1.permute(2, 0, 1), dw2.permute(2, 0, 1), ds.reshape(m, top_k)

    if mode == "F_inference" and public:
        def run():
            w13, w2 = wire()
            w1v, w2v = views(w13, w2)
            o, _ = F.moe_general_routing_inputs(
                x, flat_scores, flat_tokens, ids.reshape(-1), w1v, None, w2v, None,
                experts, None, act, True, concat_layout=True,
            )
            return (o,)
    elif mode in ("F_inference", "F_training"):
        run = lambda: (forward(MoeCtx(), MoeCtx(), *wire()),)
    elif mode == "B":
        cu0, cd0, saved = MoeCtx(), MoeCtx(), wire()
        forward(cu0, cd0, *saved)
        run = lambda: backward(cu0, cd0)
        run._saved_state = (cu0, cd0, saved)
    else:
        def run():
            cu, cd = MoeCtx(), MoeCtx()
            return (forward(cu, cd, *wire()), *backward(cu, cd))

    entry = (
        "moe_general_routing_inputs (public API)"
        if public
        else "TC_topk_router_metadata_triton+_UpProjection+_DownProjection"
    )
    cfg = {
        "concat_layout": True,
        "activation": activation_name,
        "inference_flag": not training,
        "variant": "public general-routing COO (varlen-K)" if public else "fixed-K composition",
        "experts": experts,
        "top_k": top_k,
        "hidden": hidden,
        "intermediate": intermediate,
        "master_weight": "FP32" if training else None,
        "dw_dtype": "torch.bfloat16" if mode in ("B", "F+B") else None,
        "droute": f"FP32 ds [T, {top_k}]" if mode in ("B", "F+B") else None,
        "quack_env": {k: os.environ.get(k) for k in ("QUACK_CACHE_DIR", "QUACK_CACHE_AUTOTUNING", "QUACK_HOME")},
    }
    if extra_config:
        cfg.update(extra_config)
    route.update(call=entry + ("/backward" if mode in ("B", "F+B") else ""), workspace_bytes=None, configuration=cfg)
    return run


def bind_flashinfer_cutlass_moe(
    mode,
    modules,
    inputs,
    route,
    *,
    experts,
    top_k,
    hidden,
    intermediate,
    activation_attr,
    extra_config=None,
):
    """Shared FlashInfer `cutlass_fused_moe` F_inference binding (swizzles [gate, up] -> [up, gate])."""
    import torch

    if mode != "F_inference":
        raise Unsupported("flashinfer_cutlass_moe only supports F_inference")
    fi = modules["fused_moe"]
    x, w13, w2, ids, weights = inputs["x"], inputs["w13"], inputs["w2"], inputs["ids"], inputs["weights"]
    w13_fi = torch.cat([w13[:, intermediate:, :], w13[:, :intermediate, :]], dim=1).contiguous()
    ids_i32 = ids.to(torch.int32).contiguous()
    out_buf = torch.empty_like(x)
    act = getattr(fi.ActivationType, activation_attr)

    def run():
        res = fi.cutlass_fused_moe(
            x, ids_i32, weights, w13_fi, w2, torch.bfloat16,
            quant_scales=[], output=out_buf, activation_type=act,
        )
        return (res[0] if isinstance(res, (list, tuple)) else res,)

    cfg = {
        "activation": activation_attr,
        "experts": experts,
        "top_k": top_k,
        "hidden": hidden,
        "intermediate": intermediate,
        "weight_layout": "swizzled [up, gate] outside timed body",
    }
    if extra_config:
        cfg.update(extra_config)
    route.update(call="flashinfer.fused_moe.cutlass_fused_moe", workspace_bytes=None, configuration=cfg)
    run._prepared_buffers = (w13_fi, ids_i32, out_buf)
    return run


def prepare_trtllm_bf16_weights(torch, w13, w2):
    """Shuffle canonical [E, 2I, H] ([gate, up]) and [E, H, I] BF16 weights into TRTLLM-Gen BlockMajorK."""
    from flashinfer.fused_moe.core import (
        _maybe_get_cached_w3_w1_permute_indices,
        get_w2_permute_indices_with_cache,
    )

    num_experts = int(w13.shape[0])
    cache = {}
    epilogue_tile_m = 128
    block_k_bytes = 128

    def _shuffle_one(w, *, is_w13: bool):
        w_out = w.clone()
        rows, cols_bytes = w_out[0].view(torch.uint8).shape
        block_shape = (num_experts, cols_bytes // block_k_bytes, rows, block_k_bytes)
        scratch = torch.empty(block_shape[1:], dtype=torch.uint8, device=w_out.device)
        for i in range(num_experts):
            eu = w_out[i].view(torch.uint8)
            if is_w13:
                pi = _maybe_get_cached_w3_w1_permute_indices(
                    cache, eu, epilogue_tile_m, is_gated_act_gemm=True,
                )
                # Canonical w13 stores [gate, up]; TRTLLM-Gen expects [up, gate].
                pi = (pi + eu.shape[0] // 2) % eu.shape[0]
            else:
                pi = get_w2_permute_indices_with_cache(cache, eu, epilogue_tile_m)
            eb = eu.view(eu.shape[0], scratch.shape[0], block_k_bytes).permute(1, 0, 2)
            torch.index_select(eb, 1, pi.to(eu.device), out=scratch)
            eu.view(-1).copy_(scratch.view(-1))
        bk_el = block_k_bytes // w_out.element_size()
        return w_out.view(num_experts, w_out.shape[2] // bk_el, w_out.shape[1], bk_el)

    return _shuffle_one(w13, is_w13=True), _shuffle_one(w2, is_w13=False)


def bind_trtllm_bf16_moe(
    mode,
    modules,
    inputs,
    route,
    *,
    experts,
    top_k,
    hidden,
    intermediate,
    extra_config=None,
):
    """Shared FlashInfer TRTLLM-Gen BF16 MoE (`trtllm_bf16_routed_moe`) F_inference binding."""
    import torch

    if mode != "F_inference":
        raise Unsupported("trtllm_moe only supports F_inference")
    fi = modules.get("fused_moe")
    if fi is None:
        import flashinfer.fused_moe as fi
    x, w13, w2, ids, weights = inputs["x"], inputs["w13"], inputs["w2"], inputs["ids"], inputs["weights"]
    w13_trt, w2_trt = prepare_trtllm_bf16_weights(torch, w13, w2)
    ids_i32 = ids.to(torch.int32).contiguous()
    out_buf = torch.empty_like(x)
    weight_layout = fi.WeightLayout.BlockMajorK
    act_val = fi.ActivationType.Swiglu.value

    def run():
        res = fi.trtllm_bf16_routed_moe(
            topk_ids=(ids_i32, weights),
            hidden_states=x,
            gemm1_weights=w13_trt,
            gemm2_weights=w2_trt,
            num_experts=experts,
            top_k=top_k,
            n_group=None,
            topk_group=None,
            intermediate_size=intermediate,
            local_expert_offset=0,
            local_num_experts=experts,
            routed_scaling_factor=None,
            routing_method_type=1,
            use_shuffled_weight=True,
            weight_layout=weight_layout,
            do_finalize=True,
            activation_type=act_val,
            output=out_buf,
        )
        return (res[0] if isinstance(res, (list, tuple)) else res,)

    cfg = {
        "activation": "Swiglu",
        "experts": experts,
        "top_k": top_k,
        "hidden": hidden,
        "intermediate": intermediate,
        "weight_layout": "TRTLLM-Gen BlockMajorK shuffled outside timed body (matching vLLM 0.32 TrtLlmGenExperts)",
        "shared_expert": "excluded",
        "router": "excluded",
    }
    if extra_config:
        cfg.update(extra_config)
    route.update(call="flashinfer.fused_moe.trtllm_bf16_routed_moe", workspace_bytes=None, configuration=cfg)
    run._prepared_buffers = (w13_trt, w2_trt, ids_i32, out_buf)
    return run


@dataclass(frozen=True)
class MoeFamilyBase:
    """Shared contract, matrix, fidelity, and prepare scaffolding for routed-MoE families."""

    model: str
    candidate: str
    hidden: int
    experts: int
    top_k: int
    intermediate: int
    call_cap: int
    na_reason: str
    rotation_bytes: int
    pad_align: int
    shape_label: str
    na_kind: str | None = None
    flashinfer_baseline: str = "flashinfer_cutlass_moe"
    train_baselines: tuple = MOE_BASELINES
    infer_baselines: tuple = (*MOE_BASELINES, "flashinfer_cutlass_moe")
    extra_infer_baselines: tuple = ()
    mae_y: float = 2e-3
    mae_dx: float = 3e-3
    mae_dw13_scale: float = 6e-3
    mae_dw2_scale: float = 3e-3

    @property
    def all_baselines(self):
        return (*self.infer_baselines, *self.extra_infer_baselines)

    def cell_id(self, cell):
        axis = cell["length"] if cell["phase"] == "prefill" else cell["concurrency"]
        head = f"{self.model}-moe-routed-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
        if cell.get("support") == "not_applicable":
            return f"{head}-na"
        return f"{head}-{cell['routing']}-{MOE_BASELINE_SLUG[cell['baseline']]}"

    def cells(self, *, phase, mode=None, lengths=None, concurrencies=CONCURRENCIES, routings=ROUTINGS, baselines=None):
        baselines = self.infer_baselines if baselines is None else tuple(baselines)
        if mode is not None and mode not in MODES:
            raise ValueError("unknown mode")
        if phase == "decode" and mode in TRAINING_MODES:
            raise ValueError(f"{mode} is a training mode: no decode phase")
        if set(routings) - set(ROUTINGS) or set(baselines) - set(self.all_baselines):
            raise ValueError("unknown routing or baseline")
        lengths = (*MOE_PREFILL_LENGTHS, *MOE_NOT_APPLICABLE_LENGTHS) if lengths is None else lengths
        modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
        for md in modes:
            eligible = self.all_baselines if md == "F_inference" else self.train_baselines
            md_baselines = tuple(b for b in eligible if b in baselines)
            if not md_baselines:
                continue
            for n, b in ([(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]):
                positive(n, "length")
                positive(b, "concurrency")
                base = {
                    "family": "moe", "model": self.model, "phase": phase, "mode": md, "instance": "routed",
                    "width": self.hidden, "length": n, "concurrency": b, "kv_length": None, "window": None,
                    "priority": "P0", "candidate": self.candidate, "rows": n * b, "rounds": rounds_for(n * b),
                }
                if n * b > self.call_cap:
                    cell = {
                        **base, "routing": None, "baseline": None, "support": "not_applicable",
                        "reason": self.na_reason, "resource_review": False,
                    }
                    if self.na_kind is not None:
                        cell["na_kind"] = self.na_kind
                    cell["cell_id"] = self.cell_id(cell)
                    yield cell
                    continue
                for routing in routings:
                    for baseline in md_baselines:
                        cell = {**base, "routing": routing, "baseline": baseline, "support": "runtime_probe_required"}
                        cell["cell_id"] = self.cell_id(cell)
                        cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > contract.RESOURCE_REVIEW_BYTES
                        yield cell

    def validate_case(self, c, m=None):
        del m
        if c.get("instance") != "routed" or c["width"] != self.hidden or "rows_per_token" in c:
            raise ValueError(f"{self.model} routed-MoE instance/width must match {self.shape_label}")
        if c.get("routing") not in ROUTINGS:
            raise ValueError(f"routing must be one of {ROUTINGS}")
        if c["length"] * c["concurrency"] > self.call_cap:
            raise ValueError(f"{self.model} routed MoE call exceeds single-call cap of {self.call_cap} tokens")
        no_training_decode(c)

    def candidate_of(self, c, m):
        del c
        cand = m["arms"]["candidate"]["provider"]
        if cand != self.candidate:
            raise ValueError(f"candidate provider {cand!r} is not valid for {self.model} moe")
        return cand

    def baseline_of(self, c, m):
        provider = m["arms"]["baseline"]["provider"]
        if provider not in self.all_baselines:
            return None
        if provider in (self.flashinfer_baseline, *self.extra_infer_baselines) and c.get("mode") != "F_inference":
            return None
        return provider

    def output_names(self, case):
        return MOE_OUTPUT_NAMES[case.get("mode", "F_inference")]

    def expected_outputs(self, case, provider=None):
        t = case_rows(case)
        p = (provider or self.candidate).removesuffix("_twice")
        droute_dtype = DROUTE_DTYPE[p]
        shapes = {
            "y": ([t, self.hidden], "torch.bfloat16"),
            "dx": ([t, self.hidden], "torch.bfloat16"),
            "dw13": ([self.experts, 2 * self.intermediate, self.hidden], "torch.bfloat16"),
            "dw2": ([self.experts, self.hidden, self.intermediate], "torch.bfloat16"),
            "droute": ([t, self.top_k], droute_dtype),
        }
        return [{"shape": shapes[n][0], "dtype": shapes[n][1]} for n in self.output_names(case)]

    def fidelity(self, tokens, mode):
        fid = {"mae": self.mae_y, "cosine": 0.9999}
        if mode in ("B", "F+B"):
            scale = math.sqrt(tokens * self.top_k / self.experts)
            fid["output_mae"] = {
                "dx": self.mae_dx,
                "dw13": self.mae_dw13_scale * scale,
                "dw2": self.mae_dw2_scale * scale,
                "droute": 0.1,
            }
            fid["output_cosine"] = {"dw13": 0.999, "dw2": 0.999}
        return fid

    def extra_copy_bytes(self, case):
        return (self.experts * 2 * self.intermediate * self.hidden + self.experts * self.hidden * self.intermediate) * 2 if case["mode"] == "B" else 0

    def template(self, *, model=None, mode="F_inference", instance=None):
        del instance
        from .__main__ import skeleton

        m = skeleton(
            {"model": model or self.model, "family": "moe", "phase": "prefill", "mode": mode, "length": 1024,
             "concurrency": 1, "width": self.hidden, "instance": "routed", "routing": "uniform", "priority": "P0"},
            (self.candidate, MOE_BASELINES[0]),
        )
        m["measurement"]["rotation_bytes"] = self.rotation_bytes
        m["fidelity"] = self.fidelity(1024, mode)
        return m

    def measurement(self, cell, meas):
        meas["rotation_bytes"] = self.rotation_bytes
        if cell["phase"] == "decode":
            meas["input_copies"] = MOE_DECODE_INPUT_COPIES

    def manifest_fidelity(self, cell, m):
        m["fidelity"] = self.fidelity(cell["rows"], cell["mode"])

    def prepare(self, manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared,
                make_inputs_fn, bind_candidate_fn, bind_flashinfer_fn, bind_sonic_fn, pre_hook=None,
                bind_trtllm_fn=None):
        c = manifest["case"]
        base = provider.removesuffix("_twice")
        if pre_hook is not None:
            pre_hook(base)
        named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}

        def _bind(_idx, d, route):
            if base == self.candidate:
                return bind_candidate_fn(c["mode"], named, d, route)
            if base == self.flashinfer_baseline:
                return bind_flashinfer_fn(c["mode"], named, d, route)
            if base == "trtllm_moe" and bind_trtllm_fn is not None:
                return bind_trtllm_fn(c["mode"], named, d, route)
            return bind_sonic_fn(c["mode"], base == "sonic_moe_public", named, d, route)

        def _post(route):
            if base in MOE_BASELINES or (base == self.candidate and c["mode"] in ("F_training", "B", "F+B")):
                route["configuration"]["quack_autotune_after_warmup"] = quack_autotune_record()

        return prepare_rotated_host_inputs(
            manifest,
            arm,
            provider=provider,
            repeat=repeat,
            source=source,
            copies=copies,
            rotation_bytes=rotation_bytes,
            Prepared=Prepared,
            build_inputs_fn=make_inputs_fn,
            bind_fn=_bind,
            extra_copy_bytes_fn=self.extra_copy_bytes,
            tag=f"{self.model}_moe",
            warmup_inference_mode=True,
            post_warmup_hook=_post,
            route_init=lambda route, host: route.__setitem__(
                "routing",
                {
                    "kind": c["routing"],
                    "seed": manifest["seed"] + 1,
                    **moe_routing_stats(host["ids"], experts=self.experts, pad_align=self.pad_align),
                },
            ),
        )


# =========================================================================== AttentionFamilyBase
def stream_kv_to_copies(
    torch,
    kv_tokens: int,
    seed: int,
    copies: int,
    device,
    *,
    page_size: int,
    kv_heads: int,
    head_dim: int,
    chunk: int = 8192,
    tag: str = "kv",
):
    """Build or mmap-load paged KV cache copies on GPU and return `(k_caches, v_caches, kv_digest_bytes)`."""
    pages = kv_tokens // page_size
    k_caches = [torch.empty((pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device=device) for _ in range(copies)]
    v_caches = [torch.empty((pages, page_size, kv_heads, head_dim), dtype=torch.bfloat16, device=device) for _ in range(copies)]
    cached = load_or_build_cell_kv_pages(
        torch,
        kv_tokens=kv_tokens,
        page_size=page_size,
        kv_heads=kv_heads,
        head_dim=head_dim,
        seed=seed,
        chunk=chunk,
        tag=tag,
    )
    if cached is not None:
        k_host, v_host, kv_hex = cached
        chunk_pages = max(1, chunk // page_size)
        for p0 in range(0, pages, chunk_pages):
            p1 = min(pages, p0 + chunk_pages)
            k_view = k_host[p0:p1].to(device, non_blocking=False)
            v_view = v_host[p0:p1].to(device, non_blocking=False)
            for kc, vc in zip(k_caches, v_caches):
                kc[p0:p1].copy_(k_view)
                vc[p0:p1].copy_(v_view)
        return k_caches, v_caches, bytes.fromhex(kv_hex)
    g = torch.Generator(device="cpu").manual_seed(seed)
    h = hashlib.sha256()
    for start in range(0, kv_tokens, chunk):
        n = min(chunk, kv_tokens - start)
        k_chunk = torch.randn((n, kv_heads, head_dim), generator=g, dtype=torch.float32).to(torch.bfloat16)
        v_chunk = torch.randn((n, kv_heads, head_dim), generator=g, dtype=torch.float32).to(torch.bfloat16)
        h.update(k_chunk.view(torch.uint8).numpy().tobytes())
        h.update(v_chunk.view(torch.uint8).numpy().tobytes())
        p0, pn = start // page_size, n // page_size
        k_view = k_chunk.view(pn, page_size, kv_heads, head_dim).to(device, non_blocking=False)
        v_view = v_chunk.view(pn, page_size, kv_heads, head_dim).to(device, non_blocking=False)
        for kc, vc in zip(k_caches, v_caches):
            kc[p0 : p0 + pn].copy_(k_view)
            vc[p0 : p0 + pn].copy_(v_view)
    return k_caches, v_caches, h.digest()


@dataclass(frozen=True)
class AttentionFamilyBase:
    """Shared KV-budget, decode-copy, cell-ID, and case-validation helpers for attention families."""

    model: str
    family: str
    slug: str
    candidate: str
    shapes: dict
    baselines: tuple
    baseline_slug: dict
    head_dim: int
    page_size: int
    kv_bytes_per_token_layer: int
    kv_bytes_per_token_model: int
    kv_pool_budget_bytes: int
    decode_rotation_target_bytes: int
    decode_copy_cap: int
    shape_label: str
    gdn_state_bytes_per_req: int = 0
    prefill_length_divisor: int = 1
    allow_twice_candidate: bool = False

    def kv_cache_bytes(self, concurrency, kv_length):
        return concurrency * kv_length * self.kv_bytes_per_token_layer

    def engine_kv_bytes(self, concurrency, kv_length):
        return concurrency * kv_length * self.kv_bytes_per_token_model + concurrency * self.gdn_state_bytes_per_req

    def fits_kv_budget(self, concurrency, kv_length):
        return self.engine_kv_bytes(concurrency, kv_length) <= self.kv_pool_budget_bytes

    def decode_copies(self, concurrency, kv_length):
        size = self.kv_cache_bytes(concurrency, kv_length)
        return max(1, min(self.decode_copy_cap, -(-self.decode_rotation_target_bytes // size)))

    def cell_id(self, cell):
        axis = "all" if cell.get("scope") == "all" else (cell["length"] if cell["phase"] == "prefill" else cell["concurrency"])
        head = f"{self.model}-{self.slug}-{cell['instance']}-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
        if cell.get("scope") == "all":
            return f"{head}-na"
        if cell["phase"] == "decode":
            head += f"-kv{cell['kv_length']}"
        if cell.get("support") == "not_applicable":
            return f"{head}-na"
        return f"{head}-{self.baseline_slug.get(cell.get('baseline'), 'self')}"

    def validate_case(self, c, m=None, *, budget_label="100 GiB model KV budget"):
        del m
        inst = c.get("instance")
        shape = self.shapes.get(inst)
        if shape is None or not shape.get("runnable", True) or c["width"] != self.head_dim or "rows_per_token" in c or "routing" in c:
            raise ValueError(f"{self.model} {self.family} instance/width must match {self.shape_label}")
        if c["mode"] not in shape["modes"]:
            raise ValueError(f"{self.family}/{self.model}/{inst}: mode {c['mode']} is not_applicable")
        no_training_decode(c)
        if c["phase"] == "decode":
            kv = c.get("kv_length")
            if kv is None or kv <= 0 or kv % self.page_size != 0:
                raise ValueError(f"decode kv_length must be a positive multiple of page_size={self.page_size}")
            if not self.fits_kv_budget(c["concurrency"], kv):
                raise ValueError(f"decode batch exceeds the {budget_label}")
        else:
            if c.get("kv_length") is not None:
                raise ValueError("prefill must not declare kv_length")
            if self.prefill_length_divisor > 1 and c["length"] % self.prefill_length_divisor != 0:
                raise ValueError(f"{self.family} prefill length must be a multiple of {self.prefill_length_divisor}")

    def candidate_of(self, c, m):
        del c
        cand = m["arms"]["candidate"]["provider"]
        allowed = (self.candidate, self.candidate + "_twice") if self.allow_twice_candidate else (self.candidate,)
        if cand not in allowed:
            raise ValueError(f"candidate provider {cand!r} is not valid for {self.model} {self.family}")
        return cand

    def describe_not_applicable_simple(self, fam, na, *, kv_budget_header):
        lines = []
        whole = [c for c in na if c.get("scope") == "all"]
        kv_na = [c for c in na if c.get("na_kind") == "kv_budget"]
        if whole:
            by_inst = {}
            for c in whole:
                by_inst.setdefault(c["instance"], []).append(f"{c['mode']} {c['phase']}")
            for inst, scopes in sorted(by_inst.items()):
                lines.append(f"[{fam['name']}] not_applicable whole-scope `{inst}` ({', '.join(sorted(scopes))}): "
                             f"{whole[0]['reason']}")
        if kv_na:
            lines.append(f"[{fam['name']}] not_applicable decode KV budget ({kv_budget_header}): "
                         f"{len(kv_na)} cells excluded.")
        return lines


# =========================================================================== Gemma4AttentionFamilyBase
GEMMA4_Q_HEADS = 16
GEMMA4_SM_SCALE = 1.0
GEMMA4_SLIDING_LAYERS = 25
GEMMA4_GLOBAL_LAYERS = 5
GEMMA4_KV_BYTES_PER_TOKEN_MODEL = (
    GEMMA4_SLIDING_LAYERS * (2 * 8 * 256 * 2) + GEMMA4_GLOBAL_LAYERS * (2 * 2 * 512 * 2)
)
GEMMA4_KV_POOL_BUDGET_BYTES = 100 << 30
GEMMA4_L2_REFERENCE_BYTES = 128 << 20
GEMMA4_DECODE_ROTATION_FACTOR = 4
GEMMA4_DECODE_ROTATION_TARGET_BYTES = GEMMA4_DECODE_ROTATION_FACTOR * GEMMA4_L2_REFERENCE_BYTES
GEMMA4_DECODE_COPY_CAP = 512
GEMMA4_DECODE_ROTATION_BYTES = 2 * GEMMA4_DECODE_ROTATION_TARGET_BYTES + (64 << 20)
GEMMA4_FLASHINFER_WORKSPACE_BYTES = 128 << 20

_UNSET = object()


def _attn_randn_bf16(torch, shape, g, scale=1.0):
    t = torch.randn(shape, generator=g, dtype=torch.float32)
    if scale != 1.0:
        t = t * scale
    return t.to(torch.bfloat16)


@dataclass(frozen=True)
class Gemma4AttentionFamilyBase(AttentionFamilyBase):
    """Shared contract, matrix, input generation, FlashInfer binding, and prepare() for Gemma 4 attention families."""

    q_heads: int = GEMMA4_Q_HEADS
    kv_heads: int = 2
    sm_scale: float = GEMMA4_SM_SCALE
    window: int | None = None
    prefill_baseline: str = ""
    decode_baseline: str = ""
    train_baseline: str = ""
    train_baselines: tuple[str, ...] = ()
    f_training_default_baseline: str | None = None
    train_fwd_outputs: tuple[str, ...] = ("o",)
    dq_bwd_mae: float = 1e-2
    kv_cache_tag: str = "gemma4_kv"
    train_cache_tag: str = "gemma4_train"
    err_label: str = ""
    decode_rotation_bytes: int = GEMMA4_DECODE_ROTATION_BYTES
    flashinfer_workspace_bytes: int = GEMMA4_FLASHINFER_WORKSPACE_BYTES
    long_prefill_overrides: bool = False

    @property
    def q_pre_scale(self) -> float:
        return self.head_dim ** -0.5

    @property
    def window_left(self) -> int | None:
        return None if self.window is None else self.window - 1

    def kv_budget_reason(self, concurrency, kv_length):
        gib = self.engine_kv_bytes(concurrency, kv_length) / (1 << 30)
        return (
            f"b={concurrency} x kv={kv_length} full model KV is {gib:.1f} GiB (225,280 B/tok over 25 sliding + "
            f"5 global layers), exceeding the {self.kv_pool_budget_bytes >> 30} GiB B200 KV budget"
        )

    def allowed_baseline(self, phase, mode):
        if mode == "F_inference":
            return self.decode_baseline if phase == "decode" else self.prefill_baseline
        if mode == "F_training" and self.f_training_default_baseline is not None:
            return self.f_training_default_baseline
        return self.train_baseline

    def allowed_baselines(self, phase, mode):
        if mode == "F_inference":
            return (self.decode_baseline if phase == "decode" else self.prefill_baseline,)
        return self.train_baselines or (self.train_baseline,)

    def cells(self, *, phase, mode=None, lengths=None, concurrencies=None, kv_lengths=None,
              instances=None, baselines=None, window=_UNSET):
        win = self.window if window is _UNSET else window
        label = self.err_label or f"{self.model} {self.family}"
        if phase not in ("prefill", "decode"):
            raise ValueError("unknown phase")
        if mode is not None and mode not in MODES:
            raise ValueError("unknown mode")
        if phase == "decode" and mode in TRAINING_MODES:
            raise ValueError(f"{mode} is a training mode: no decode phase")
        if instances is not None and set(instances) - set(self.shapes):
            raise ValueError(f"unknown {label} instance")
        if baselines is not None and set(baselines) - set(self.baselines):
            raise ValueError(f"unknown {label} baseline {baselines!r}")
        lengths = PREFILL_LENGTHS if lengths is None else lengths
        concurrencies = CONCURRENCIES if concurrencies is None else concurrencies
        raw_kv = KV_LENGTHS if kv_lengths is None else kv_lengths
        kv_list = swa_kv_lengths(win, raw_kv) if win is not None else raw_kv
        modes = [mode] if mode else (MODES if phase == "prefill" else ("F_inference",))
        insts = tuple(self.shapes) if instances is None else instances
        for inst in insts:
            shape = self.shapes[inst]
            for md in modes:
                if md not in shape["modes"]:
                    length = PREFILL_LENGTHS[0] if phase == "prefill" else 1
                    conc = 1
                    cell = {
                        "family": self.family, "model": self.model, "phase": phase, "mode": md,
                        "instance": inst, "width": self.head_dim, "length": length, "concurrency": conc,
                        "kv_length": ((win if win is not None else kv_list[0]) if phase == "decode" else None),
                        "window": win, "priority": "P0", "candidate": self.candidate, "baseline": None,
                        "rows": length * conc, "rounds": rounds_for(length * conc), "support": "not_applicable",
                        "scope": "all", "axis": "all", "na_kind": "no_call_site",
                        "reason": shape["na"][md], "resource_review": False,
                    }
                    cell["cell_id"] = self.cell_id(cell)
                    yield cell
                    continue
                if baselines is None:
                    cell_baselines = (self.allowed_baseline(phase, md),)
                else:
                    cell_baselines = tuple(b for b in self.allowed_baselines(phase, md) if b in baselines)
                    if not cell_baselines:
                        continue
                if phase == "prefill":
                    for n in lengths:
                        positive(n, "length")
                        rounds = 4 if (self.long_prefill_overrides and md in TRAINING_MODES and n >= 131072) else rounds_for(n)
                        for baseline in cell_baselines:
                            cell = {
                                "family": self.family, "model": self.model, "phase": "prefill", "mode": md,
                                "instance": inst, "width": self.head_dim, "length": n, "concurrency": 1,
                                "kv_length": None, "window": win, "priority": "P0",
                                "candidate": self.candidate, "baseline": baseline,
                                "rows": n, "rounds": rounds, "support": "runtime_probe_required",
                            }
                            cell["cell_id"] = self.cell_id(cell)
                            cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > 150 << 30
                            yield cell
                else:
                    for b in concurrencies:
                        positive(b, "concurrency")
                        for kv in kv_list:
                            positive(kv, "kv_length")
                            point = {
                                "family": self.family, "model": self.model, "phase": "decode", "mode": md,
                                "instance": inst, "width": self.head_dim, "length": 1, "concurrency": b,
                                "kv_length": kv, "window": win, "priority": "P0",
                                "candidate": self.candidate, "rows": b, "rounds": rounds_for(b),
                            }
                            if not self.fits_kv_budget(b, kv):
                                cell = {
                                    **point, "baseline": None, "support": "not_applicable",
                                    "na_kind": "kv_budget", "reason": self.kv_budget_reason(b, kv),
                                    "resource_review": False,
                                }
                                cell["cell_id"] = self.cell_id(cell)
                                cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > 150 << 30
                                yield cell
                            else:
                                for baseline in cell_baselines:
                                    cell = {**point, "baseline": baseline, "support": "runtime_probe_required"}
                                    cell["cell_id"] = self.cell_id(cell)
                                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > 150 << 30
                                    yield cell

    def baseline_of(self, c, m):
        provider = m["arms"]["baseline"]["provider"]
        return provider if provider in self.allowed_baselines(c["phase"], c["mode"]) else None

    def output_names(self, case):
        mode = case.get("mode", "F_inference")
        if case.get("instance") == "rollout" or mode == "F_inference":
            return ("o",)
        if mode == "F_training":
            return self.train_fwd_outputs
        return {"B": ("dq", "dk", "dv"), "F+B": ("o", "dq", "dk", "dv")}[mode]

    def expected_outputs(self, case, provider=None):
        del provider
        phase, mode = case["phase"], case.get("mode", "F_inference")
        if phase == "decode" or mode == "F_inference":
            tokens = case["concurrency"] if phase == "decode" else case["length"]
            return [{"shape": [tokens, self.q_heads, self.head_dim], "dtype": "torch.bfloat16"}]
        length = case["length"]
        shapes = {
            "o": ([1, self.q_heads, length, self.head_dim], "torch.bfloat16"),
            "lse": ([1, self.q_heads, length], "torch.float32"),
            "dq": ([1, self.q_heads, length, self.head_dim], "torch.bfloat16"),
            "dk": ([1, self.kv_heads, length, self.head_dim], "torch.bfloat16"),
            "dv": ([1, self.kv_heads, length, self.head_dim], "torch.bfloat16"),
        }
        return [{"shape": shapes[n][0], "dtype": shapes[n][1]} for n in self.output_names(case)]

    def resource_parts(self, cell, dims=None):
        del dims
        phase, mode = cell["phase"], cell.get("mode", "F_inference")
        b, n, kv = cell["concurrency"], cell["length"], cell.get("kv_length")
        q_tok = b if phase == "decode" else n
        kv_tok = b * kv if phase == "decode" else n
        q_bytes = q_tok * self.q_heads * self.head_dim * 2
        kv_bytes = kv_tok * self.kv_bytes_per_token_layer
        parts = {"q_out": 2 * q_bytes, "kv": kv_bytes, "lse": q_tok * self.q_heads * 4}
        if mode in ("B", "F+B"):
            parts.update(do=q_bytes, dq=q_bytes, dk_dv=kv_bytes, delta=q_tok * self.q_heads * 4)
        return parts

    def manifest_fidelity(self, cell, m):
        mode = cell.get("mode", "F_inference")
        if mode == "F_inference":
            m["fidelity"] = {"mae": 2e-3, "cosine": 0.9999}
        elif mode == "F_training":
            if "lse" in self.train_fwd_outputs:
                m["fidelity"] = {
                    "mae": 2e-3, "cosine": 0.9999,
                    "output_mae": {"o": 2e-3, "lse": 1e-4},
                    "output_cosine": {"o": 0.9999, "lse": 0.9999},
                }
            else:
                m["fidelity"] = {"mae": 2e-3, "cosine": 0.9999}
        elif mode == "B":
            m["fidelity"] = {
                "mae": 2e-3, "cosine": 0.999,
                "output_mae": {"dq": self.dq_bwd_mae, "dk": 5e-3, "dv": 5e-3},
                "output_cosine": {"dq": 0.999, "dk": 0.999, "dv": 0.999},
            }
        else:
            m["fidelity"] = {
                "mae": 2e-3, "cosine": 0.999,
                "output_mae": {"o": 2e-3, "dq": self.dq_bwd_mae, "dk": 5e-3, "dv": 5e-3},
                "output_cosine": {"o": 0.9999, "dq": 0.999, "dk": 0.999, "dv": 0.999},
            }

    def measurement(self, cell, meas):
        if cell["phase"] == "decode":
            meas.update(
                input_copies=self.decode_copies(cell["concurrency"], cell["kv_length"]),
                rotation_bytes=self.decode_rotation_bytes,
            )
            return
        if not self.long_prefill_overrides:
            return
        if cell["length"] >= 65536:
            meas["timeout_s"] = 3600
        if cell.get("mode", "F_inference") in TRAINING_MODES and cell["length"] >= 131072:
            # O(L^2) D=512 global backward reaches ~90s per call at L=262144; 4 rounds x 5 samples keeps runtime tractable.
            meas.update(rounds=4, samples=5, warmup=3, invocations_per_sample=1)
        elif cell["length"] >= 65536:
            meas.update(samples=9, warmup=3, invocations_per_sample=1)

    def template(self, *, model="gemma4", mode="F_inference", instance=None, baseline=None):
        from .__main__ import skeleton

        inst = instance or ("rollout" if mode == "F_inference" else "train")
        chosen = baseline or self.allowed_baseline("prefill", mode)
        m = skeleton(
            {"model": model, "family": self.family, "phase": "prefill", "mode": mode, "length": 1024,
             "concurrency": 1, "width": self.head_dim, "instance": inst, "priority": "P0"},
            (self.candidate, chosen),
        )
        self.manifest_fidelity({"mode": mode}, m)
        return m

    def make_controls(self):
        return (
            {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 16384, "phase": "prefill",
             "instance": "rollout", "cell": {"candidate": self.candidate}},
            {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill",
             "instance": "rollout", "cell": {"candidate": self.candidate}},
            {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 16, "phase": "decode",
             "instance": "rollout", "cell": {"kv_length": 8192, "candidate": self.candidate}},
            {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16, "phase": "decode",
             "instance": "rollout", "cell": {"kv_length": 8192, "candidate": self.candidate}},
            {"tag": "aa", "control": "aa", "mode": "F+B", "n": 16384, "phase": "prefill",
             "instance": "train", "cell": {"candidate": self.candidate}},
            {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 16384, "phase": "prefill",
             "instance": "train", "cell": {"candidate": self.candidate}},
        )

    def describe_not_applicable(self, fam, na):
        return self.describe_not_applicable_simple(fam, na, kv_budget_header=">100 GiB @ 225,280 B/tok")

    def report_describe(self, instance):
        shape = self.shapes[instance]
        layout = (
            f"paged page-{self.page_size} NHD [blocks,{self.page_size},{self.kv_heads},{self.head_dim}]"
            if instance == "rollout"
            else f"contiguous BNSD [1,H,L,{self.head_dim}]"
        )
        kind = f"window {self.window}" if self.window is not None else "causal"
        return (
            f"{self.q_heads} Q heads, {self.kv_heads} KV heads, head_dim {self.head_dim}, {kind}, "
            f"scale {self.sm_scale}, {shape['count']} layers ({layout})"
        )

    def stream_kv(self, torch, kv_tokens, seed, copies, device, *, chunk=8192):
        return stream_kv_to_copies(
            torch, kv_tokens, seed, copies, device,
            page_size=self.page_size, kv_heads=self.kv_heads, head_dim=self.head_dim,
            chunk=chunk, tag=self.kv_cache_tag,
        )

    def bind_flashinfer_paged_prefill(self, torch, named, d, shared, route):
        q, kc, vc = d["q"], d["k_cache"], d["v_cache"]
        length = q.shape[0]
        pages = kc.shape[0]
        fi = named["prefill"]
        wrapper = shared.get("wrapper")
        if wrapper is None:
            ws = torch.empty(self.flashinfer_workspace_bytes, dtype=torch.uint8, device=q.device)
            wrapper = fi.BatchPrefillWithPagedKVCacheWrapper(ws, kv_layout="NHD", backend="trtllm-gen")
            q_indptr = torch.tensor([0, length], dtype=torch.int32)
            kv_indptr = torch.tensor([0, pages], dtype=torch.int32)
            kv_indices = torch.arange(pages, dtype=torch.int32)
            last_len = torch.full((1,), self.page_size, dtype=torch.int32)
            plan_kw = {
                "causal": True, "sm_scale": self.sm_scale,
                "q_data_type": torch.bfloat16, "kv_data_type": torch.bfloat16,
            }
            if self.window_left is not None:
                plan_kw["window_left"] = self.window_left
            wrapper.plan(
                q_indptr, kv_indptr, kv_indices, last_len,
                self.q_heads, self.kv_heads, self.head_dim, self.page_size, **plan_kw,
            )
            shared["wrapper"] = wrapper
        cfg = {
            "flashinfer_backend": "trtllm-gen", "kv_layout": "NHD", "page_size": self.page_size,
            "sm_scale": self.sm_scale, "causal": True, "plan": "outside timed body",
        }
        if self.window_left is not None:
            cfg["window_left"] = self.window_left
        route.update(
            call="BatchPrefillWithPagedKVCacheWrapper.run",
            workspace_bytes=self.flashinfer_workspace_bytes,
            configuration=cfg,
        )
        return lambda: (wrapper.run(q, (kc, vc), return_lse=False),)

    def bind_flashinfer_paged_decode(self, torch, named, d, shared, route, *, concurrency, kv_length):
        pages_per_req = kv_length // self.page_size
        total_pages = concurrency * pages_per_req
        q, kc, vc = d["q"], d["k_cache"], d["v_cache"]
        fi = named["decode"]
        wrapper = shared.get("wrapper")
        if wrapper is None:
            ws = torch.empty(self.flashinfer_workspace_bytes, dtype=torch.uint8, device=q.device)
            wrapper = fi.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD", backend="trtllm-gen")
            kv_indptr = torch.arange(0, total_pages + 1, pages_per_req, dtype=torch.int32)
            kv_indices = torch.arange(total_pages, dtype=torch.int32)
            last_len = torch.full((concurrency,), self.page_size, dtype=torch.int32)
            plan_kw = {
                "sm_scale": self.sm_scale, "logits_soft_cap": 0.0,
                "q_data_type": torch.bfloat16, "kv_data_type": torch.bfloat16,
            }
            if self.window_left is not None:
                plan_kw["window_left"] = self.window_left
            wrapper.plan(
                kv_indptr, kv_indices, last_len,
                self.q_heads, self.kv_heads, self.head_dim, self.page_size, **plan_kw,
            )
            shared["wrapper"] = wrapper
        cfg = {
            "backend": getattr(wrapper, "_backend", "trtllm-gen"),
            "kv_layout": "NHD", "page_size": self.page_size,
            "sm_scale": self.sm_scale, "logits_soft_cap": 0.0, "plan": "outside timed body",
        }
        if self.window_left is not None:
            cfg["window_left"] = self.window_left
        route.update(
            call="BatchDecodeWithPagedKVCacheWrapper.run",
            workspace_bytes=self.flashinfer_workspace_bytes,
            configuration=cfg,
        )
        return lambda: (wrapper.run(q, (kc, vc)),)

    def prepare(self, manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared,
                bind_decode_fn, bind_prefill_fn, bind_train_fn):
        import torch

        c = manifest["case"]
        base = provider.removesuffix("_twice")
        named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
        phase, mode, seed = c["phase"], c["mode"], manifest["seed"]
        route = {"provider": provider, "call": None, "configuration": {}, "workspace_bytes": None}
        shared = {}
        device = torch.device("cuda")
        bound, devices = [], []
        h = hashlib.sha256()

        if phase == "decode":
            b, kv = c["concurrency"], c["kv_length"]
            q_host = _attn_randn_bf16(torch, (b, self.q_heads, self.head_dim), torch.Generator(device="cpu").manual_seed(seed), self.q_pre_scale)
            h.update(q_host.view(torch.uint8).numpy().tobytes())
            copy_bytes = b * self.q_heads * self.head_dim * 2 + self.kv_cache_bytes(b, kv)
            copies = max(1, min(copies, max(rotation_bytes, copy_bytes) // max(copy_bytes, 1)))
            k_caches, v_caches, kv_digest = self.stream_kv(torch, b * kv, seed + 1, copies, device)
            h.update(kv_digest)
            input_digest = h.hexdigest()
            for kc, vc in zip(k_caches, v_caches):
                d = {"q": q_host.to(device), "k_cache": kc, "v_cache": vc}
                devices.append(d)
                bound.append(bind_decode_fn(torch, base, named, d, shared, route, concurrency=b, kv_length=kv))
            route["kv_rotation"] = {
                "kv_bytes_per_copy": self.kv_cache_bytes(b, kv),
                "copies": copies,
                "target_bytes": self.decode_rotation_target_bytes,
                "cache_policy": DECODE_CACHE_POLICY,
            }
        elif c["instance"] == "rollout":
            length = c["length"]
            q_host = _attn_randn_bf16(torch, (length, self.q_heads, self.head_dim), torch.Generator(device="cpu").manual_seed(seed), self.q_pre_scale)
            h.update(q_host.view(torch.uint8).numpy().tobytes())
            copy_bytes = length * self.q_heads * self.head_dim * 2 + length * self.kv_bytes_per_token_layer
            copies = max(1, min(copies, rotation_bytes // max(copy_bytes, 1)))
            k_caches, v_caches, kv_digest = self.stream_kv(torch, length, seed + 1, copies, device)
            h.update(kv_digest)
            input_digest = h.hexdigest()
            for kc, vc in zip(k_caches, v_caches):
                d = {"q": q_host.to(device), "k_cache": kc, "v_cache": vc}
                devices.append(d)
                bound.append(bind_prefill_fn(torch, base, named, d, shared, route))
        else:
            length = c["length"]

            def _build_train_host():
                g = torch.Generator(device="cpu").manual_seed(seed)
                built = {
                    "q": _attn_randn_bf16(torch, (1, self.q_heads, length, self.head_dim), g, self.q_pre_scale),
                    "k": _attn_randn_bf16(torch, (1, self.kv_heads, length, self.head_dim), g),
                    "v": _attn_randn_bf16(torch, (1, self.kv_heads, length, self.head_dim), g),
                }
                if mode in ("B", "F+B"):
                    built["do"] = _attn_randn_bf16(torch, (1, self.q_heads, length, self.head_dim), g)
                return built

            host, input_digest = load_or_build_cell_inputs(c, seed, _build_train_host, tag=self.train_cache_tag)
            copy_bytes = sum(t.numel() * t.element_size() for t in host.values())
            copies = max(1, min(copies, rotation_bytes // max(copy_bytes, 1)))
            train_state = {}
            for _ in range(copies):
                d = {name: tensor.to(device) for name, tensor in host.items()}
                devices.append(d)
                bound.append(bind_train_fn(torch, base, mode, named, d, shared, route, train_state))

        route["input_copies"] = copies
        with torch.inference_mode(False):
            for run in bound:
                run()
        torch.cuda.synchronize()
        if repeat > 1:
            route.update(provider=manifest["arms"][arm]["provider"], control_repeat=repeat)
        mut_key = "do" if mode == "B" else "q"
        saved_states = [getattr(run, "_saved_state", None) for run in bound]
        prep_buffers = [getattr(run, "_prepared_buffers", None) for run in bound]
        return Prepared(
            bound[0], devices[0], devices[0][mut_key], route, source, input_digest,
            runs=bound, mutable_inputs=[d[mut_key] for d in devices], repeat=repeat,
            all_inputs=devices,
            saved_state=saved_states[0] if any(s is not None for s in saved_states) else None,
            saved_states=saved_states if any(s is not None for s in saved_states) else None,
            workspaces=list(shared.values()) or None,
            prepared_buffers=prep_buffers if any(p is not None for p in prep_buffers) else None,
        )


# =========================================================================== GdnFamilyBase
GDN_BASELINES: tuple[str, ...] = ("fla_gdn", "vllm_gdn", "flash_qla_gdn")
GDN_BWD_NAMES: tuple[str, ...] = ("dq", "dk", "dv", "da", "db", "dalog", "ddtbias")
GDN_OUTPUT_NAMES: dict[str, tuple[str, ...]] = {
    "F_inference": ("y", "state"),
    "F_training": ("y",),
    "B": GDN_BWD_NAMES,
    "F+B": ("y", *GDN_BWD_NAMES),
}
GDN_CHUNK = 64
GDN_HD = 128
GDN_DECODE_INPUT_COPIES = 64
GDN_ROTATION_BYTES = 8 << 30
GDN_CHUNK_ELEMS = 1 << 24


def gdn_baselines_for(mode, phase):
    del mode
    return ("fla_gdn", "vllm_gdn") if phase == "decode" else ("fla_gdn", "flash_qla_gdn")


def gdn_randn(shape, std, generator, dtype, *, chunk_elems: int = GDN_CHUNK_ELEMS):
    import torch

    out = torch.empty(shape, dtype=dtype)
    cols = math.prod(shape[1:]) if len(shape) > 1 else 1
    rows = max(1, chunk_elems // cols)
    for start in range(0, shape[0], rows):
        stop = min(shape[0], start + rows)
        out[start:stop] = (
            torch.randn((stop - start, *shape[1:]), generator=generator, dtype=torch.float32) * std
        ).to(dtype)
    return out


@dataclass(frozen=True)
class GdnFamilyBase:
    """Shared contract, matrix, fidelity, inputs, and manifest logic for Qwen3.5 / Qwen3.8 GDN families."""

    model: str
    candidate: str
    shapes: dict
    variant_providers: dict
    variants: dict
    baseline_slug: dict
    default_hq: int
    default_hv: int
    default_width: int
    state_prefill_mae: float = 5e-4
    use_protocol_min_for_na: bool = False
    include_prefill_tails_and_small_grads: bool = False
    decode_tails_key: str = "tails"
    set_decode_cache_policy: bool = False
    set_template_meas_and_fidelity: bool = False
    cache_all_prefill_do: bool = False
    input_cache_stem_prefix: str = "gdn_inputs_v1"
    shape_error_msg: str = ""
    candidate_label: str = ""

    @property
    def runnable_instances(self) -> tuple[str, ...]:
        return tuple(k for k, v in self.shapes.items() if v.get("runnable"))

    @property
    def provider_variant(self) -> dict[str, str]:
        return {v: k for k, v in self.variant_providers.items()}

    def instance_dims(self, instance: str | None) -> tuple[int, int, int]:
        shape = self.shapes.get(instance) if instance is not None else None
        if shape is None:
            return (self.default_hq, self.default_hv, self.default_width)
        return (
            int(shape.get("hq", self.default_hq)),
            int(shape.get("hv", self.default_hv)),
            int(shape.get("width", self.default_width)),
        )

    def fidelity(self, mode, phase, tokens, provider=None):
        prov = (provider or self.candidate).removesuffix("_twice")
        scale = 3.0 if prov.endswith("_eagerbwd") else 1.0
        if mode == "F_inference" and phase == "decode":
            return {
                "mae": 5e-5,
                "cosine": 0.9999,
                "output_mae": {"y": 5e-5},
            }
        fid = {"mae": 1e-4, "cosine": 0.9999}
        if mode == "F_inference":
            fid["output_mae"] = {"y": 1e-4, "state": self.state_prefill_mae}
            fid["output_cosine"] = {"state": 0.9999}
        if mode in ("B", "F+B"):
            sqrt_t = math.sqrt(tokens)
            fid["output_mae"] = {
                "y": 1e-4,
                "dq": 5e-4 * scale,
                "dk": 5e-4 * scale,
                "dv": 3e-4 * scale,
                "da": 1e-3 * scale,
                "db": 2e-3 * scale,
                "dalog": 4e-3 * sqrt_t * scale,
                "ddtbias": 4e-3 * sqrt_t * scale,
            }
            fid["output_cosine"] = {n: 0.999 for n in GDN_BWD_NAMES}
            if mode == "B":
                fid["output_mae"].pop("y")
                fid["mae"] = 5e-4 * scale
        return fid

    def cell_id(self, cell):
        axis = "all" if cell.get("scope") == "all" else (cell["length"] if cell["phase"] == "prefill" else cell["concurrency"])
        head = f"{self.model}-gdn-{cell['instance']}-{_MODE_SLUG[cell['mode']]}-{cell['phase']}-{axis}"
        if cell.get("support") == "not_applicable":
            return f"{head}-na"
        variant, parts = cell.get("variant", "default"), [head]
        if variant == "pool":
            parts.append(variant)
        if cell["mode"] in ("B", "F+B"):
            parts.append("eagerbwd" if variant == "eagerbwd" else "flabwd")
        parts.append(self.baseline_slug[cell["baseline"]])
        return "-".join(parts)

    def cells(self, *, phase, mode=None, lengths=None, concurrencies=CONCURRENCIES,
              instances=None, baselines=None, variants=None):
        if mode is not None and mode not in MODES:
            raise ValueError("unknown mode")
        if phase == "decode" and mode in TRAINING_MODES:
            raise ValueError(f"{mode} is a training mode: no decode phase")
        if instances is not None and set(instances) - set(self.shapes):
            raise ValueError(f"unknown {self.model} GDN instance")
        if baselines is not None and set(baselines) - set(GDN_BASELINES):
            raise ValueError("unknown GDN baseline")
        if variants is not None and set(variants) - set(self.variant_providers):
            raise ValueError("unknown GDN variant")
        lengths = PREFILL_LENGTHS if lengths is None else lengths
        modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
        points = [(n, 1) for n in lengths] if phase == "prefill" else [(1, b) for b in concurrencies]
        for md in modes:
            for name, shape in self.shapes.items():
                if instances is not None and name not in instances:
                    continue
                if shape.get("cells") and (md, phase) not in shape["cells"]:
                    continue
                width = int(shape.get("width", self.default_width))
                base = {
                    "family": "gdn", "model": self.model, "phase": phase, "mode": md, "instance": name,
                    "width": width, "kv_length": None, "window": None, "priority": "P0",
                    "candidate": self.candidate, "resource_review": False, "variant": "default", "routing": None,
                }
                if not shape["runnable"] or ("modes" in shape and md not in shape["modes"]):
                    kind, reason = shape["declaration"] if not shape["runnable"] else shape["na"][md]
                    if self.use_protocol_min_for_na:
                        n, b = (PREFILL_LENGTHS[0], 1) if phase == "prefill" else (1, CONCURRENCIES[0])
                    else:
                        n, b = points[0]
                    cell = {
                        **base, "length": n, "concurrency": b, "rows": n * b, "rounds": rounds_for(n * b),
                        "baseline": None, "support": "not_applicable", "scope": "all", "na_kind": kind,
                        "reason": f"all {'lengths' if phase == 'prefill' else 'concurrencies'}: {reason}",
                    }
                    cell["cell_id"] = self.cell_id(cell)
                    yield cell
                    continue
                for variant in self.variants[md]:
                    if variants is not None and variant not in variants:
                        continue
                    for baseline in gdn_baselines_for(md, phase):
                        if baselines is not None and baseline not in baselines:
                            continue
                        for n, b in points:
                            positive(n, "length")
                            positive(b, "concurrency")
                            cell = {
                                **base, "length": n, "concurrency": b, "rows": n * b, "rounds": rounds_for(n * b),
                                "candidate": self.variant_providers[variant], "variant": variant,
                                "baseline": baseline, "support": "runtime_probe_required",
                            }
                            cell["cell_id"] = self.cell_id(cell)
                            cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > (150 << 30)
                            yield cell

    def validate_case(self, c, m=None):
        del m
        inst = c.get("instance")
        shape = self.shapes.get(inst)
        expected_w = int(shape.get("width", self.default_width)) if shape is not None else None
        if inst not in self.runnable_instances or c["width"] != expected_w or "rows_per_token" in c or "routing" in c:
            raise ValueError(self.shape_error_msg or f"{self.model} GDN instance/width mismatch")
        if "modes" in shape and c["mode"] not in shape["modes"]:
            raise ValueError(f"{self.model} GDN/{inst}: mode {c['mode']} is not_applicable")
        if c["mode"] in TRAINING_MODES and c["phase"] != "prefill":
            raise ValueError(f"{c['mode']} is a training mode: no decode phase")

    def validate_candidate(self, provider, c):
        variant = self.provider_variant.get(provider)
        if variant is None or variant not in self.variants[c["mode"]]:
            label = self.candidate_label or f"{self.model} GDN"
            raise ValueError(f"candidate provider {provider!r} is not valid for {label} in mode {c['mode']}")

    def validate_baseline(self, provider, c):
        if provider not in gdn_baselines_for(c["mode"], c["phase"]):
            raise ValueError(f"baseline provider {provider!r} is not valid for GDN {c['mode']} {c['phase']}")

    def candidate_of(self, c, m):
        candidate = m["arms"]["candidate"]["provider"]
        self.validate_candidate(candidate, c)
        if m.get("control", "none") == "none":
            self.validate_baseline(m["arms"]["baseline"]["provider"], c)
        return candidate

    def resource_parts(self, cell, dims=None):
        del dims
        inst = cell.get("instance")
        if inst not in self.runnable_instances:
            return {}
        hq, hv, conv_d = self.instance_dims(inst)
        state_bytes = hv * GDN_HD * GDN_HD * 4
        t, mode, phase = cell["length"] * cell["concurrency"], cell.get("mode", "F_inference"), cell["phase"]
        if phase == "decode":
            return {
                "y_ab": t * (conv_d + 2 * hv) * 2,
                "state_inputs_and_work": 2 * t * state_bytes,
                "state_out": t * state_bytes,
                "qkv_compact": t * conv_d * 2,
                "o": t * hv * GDN_HD * 2,
                self.decode_tails_key: t * GDN_CHUNK * (2 * hq * GDN_HD + hv * GDN_HD + 2 * hv) * 2,
            }
        chunks = -(-t // GDN_CHUNK)
        parts = {
            "y_a_b": t * (conv_d + 2 * hv) * 2,
            "qkv_compact": t * conv_d * 2,
            "o": t * hv * GDN_HD * 2,
            "h_bf16": chunks * hv * GDN_HD * GDN_HD * 2,
            "wy_a_w_u": t * hv * (GDN_CHUNK + 2 * GDN_HD) * 2,
        }
        if mode == "F_inference":
            parts.update(fp32_pool=chunks * state_bytes, state=state_bytes)
            if self.include_prefill_tails_and_small_grads:
                parts["tails"] = GDN_CHUNK * (2 * hq * GDN_HD + hv * GDN_HD + 2 * hv) * 2
        else:
            parts["expanded_qk_baseline"] = 2 * t * hv * GDN_HD * 2
        if mode in ("B", "F+B"):
            parts.update(
                do=t * hv * GDN_HD * 2,
                dq_dk_expanded=2 * t * hv * GDN_HD * 2,
                dv=t * hv * GDN_HD * 2,
                dh_fp32=chunks * state_bytes,
            )
            if self.include_prefill_tails_and_small_grads:
                parts["grads_small"] = 2 * t * hv * 2
        return parts

    def output_names(self, case):
        mode = case.get("mode", "F_inference")
        if mode == "F_inference" and case.get("phase") == "decode":
            return ("y",)
        return GDN_OUTPUT_NAMES[mode]

    def expected_outputs(self, case, provider=None):
        hq, hv, _ = self.instance_dims(case["instance"])
        t, n, mode = case["length"], case["concurrency"], case["mode"]
        bf, f32 = "torch.bfloat16", "torch.float32"
        da_dtype = f32 if provider == "fla_gdn" else bf
        if case["phase"] == "decode":
            shapes = {"y": ([n, hv, GDN_HD], bf), "state": ([n, hv, GDN_HD, GDN_HD], f32)}
        else:
            shapes = {
                "y": ([t, hv, GDN_HD] if mode == "F_inference" else [1, t, hv, GDN_HD], bf),
                "state": ([1, hv, GDN_HD, GDN_HD], f32),
                "dq": ([1, t, hq, GDN_HD], bf),
                "dk": ([1, t, hq, GDN_HD], bf),
                "dv": ([1, t, hv, GDN_HD], bf),
                "da": ([t, hv], da_dtype),
                "db": ([t, hv], bf),
                "dalog": ([hv], f32),
                "ddtbias": ([hv], f32),
            }
        return [{"shape": shapes[x][0], "dtype": shapes[x][1]} for x in self.output_names(case)]

    def extra_copy_bytes(self, case):
        if case["phase"] != "decode":
            return 0
        hq, hv, _ = self.instance_dims(case["instance"])
        state_bytes = hv * GDN_HD * GDN_HD * 4
        n = case["concurrency"]
        return n * state_bytes + (n + 1) * state_bytes + (n + 1) * GDN_CHUNK * (2 * hq * GDN_HD + hv * GDN_HD + 2 * hv) * 2

    def make_inputs(self, case, seed):
        import torch

        _, hv, conv_d = self.instance_dims(case.get("instance"))
        t = case["length"] * case["concurrency"]
        mode, phase = case["mode"], case["phase"]
        need_state = phase == "decode"
        need_do = mode in ("B", "F+B")

        def _build():
            g = torch.Generator(device="cpu").manual_seed(seed)
            bf = torch.bfloat16
            payload = {
                "y": gdn_randn((t, conv_d), 1.0, g, bf),
                "a": gdn_randn((t, hv), 1.0, g, bf),
                "b": gdn_randn((t, hv), 1.0, g, bf),
                "A_log": torch.log(torch.empty(hv).uniform_(1.0, 16.0, generator=g)),
            }
            dt = torch.exp(torch.empty(hv).uniform_(math.log(1e-3), math.log(1e-1), generator=g))
            payload["dt_bias_fp32"] = dt + torch.log(-torch.expm1(-dt))
            if need_state:
                payload["state"] = gdn_randn((t, hv, GDN_HD, GDN_HD), 0.1, g, torch.float32)
            elif self.cache_all_prefill_do or need_do:
                payload["do"] = gdn_randn((t, hv, GDN_HD), 1.0, g, bf)
            return payload

        if self.cache_all_prefill_do:
            stem = f"{self.input_cache_stem_prefix}_{case['instance']}_{phase}_T{t}_hv{hv}_cd{conv_d}_s{seed}"
            base = load_or_build_cached_dict(torch, stem, _build, mmap=True)
        else:
            stem = f"{self.input_cache_stem_prefix}_T{t}_s{seed}_st{int(need_state)}_do{int(need_do)}"
            req = {"y", "a", "b", "A_log", "dt_bias_fp32"}
            if need_state:
                req.add("state")
            if need_do:
                req.add("do")
            base = load_or_build_cached_dict(torch, stem, _build, required_keys=req, mmap=True)
        dt_bias = base["dt_bias_fp32"]
        inputs = {
            "y": base["y"],
            "a": base["a"],
            "b": base["b"],
            "A_log": base["A_log"],
            "dt_bias": dt_bias if mode in TRAINING_MODES else dt_bias.to(torch.bfloat16),
        }
        if need_state:
            inputs["state"] = base["state"]
        if need_do:
            inputs["do"] = base["do"]
        return inputs

    def template(self, *, model=None, mode="F_inference", instance=None):
        from .__main__ import skeleton

        if instance in self.runnable_instances:
            inst = instance
        else:
            inst = next(
                (k for k in self.runnable_instances if "modes" not in self.shapes[k] or mode in self.shapes[k]["modes"]),
                self.runnable_instances[0],
            )
        _, _, width = self.instance_dims(inst)
        m = skeleton(
            {"model": model or self.model, "family": "gdn", "phase": "prefill", "mode": mode, "length": 1024,
             "concurrency": 1, "width": width, "instance": inst, "priority": "P0"},
            (self.candidate, GDN_BASELINES[0]),
        )
        if self.set_template_meas_and_fidelity:
            m["measurement"].update(rotation_bytes=GDN_ROTATION_BYTES, timeout_s=3600 if mode in TRAINING_MODES else 1800)
            m["fidelity"] = self.fidelity(mode, "prefill", 1024)
        return m

    def measurement(self, cell, meas):
        timeout_modes = TRAINING_MODES if self.set_template_meas_and_fidelity else ("B", "F+B")
        meas.update(rotation_bytes=GDN_ROTATION_BYTES, timeout_s=3600 if cell["mode"] in timeout_modes else 1800)
        if cell["phase"] == "decode":
            if self.set_decode_cache_policy:
                meas.update(cache_policy=DECODE_CACHE_POLICY, input_copies=GDN_DECODE_INPUT_COPIES)
            else:
                meas["input_copies"] = GDN_DECODE_INPUT_COPIES

    def manifest_fidelity(self, cell, m):
        tokens = cell["rows"] if "rows" in cell else cell["length"] * cell["concurrency"]
        m["fidelity"] = self.fidelity(cell["mode"], cell["phase"], tokens, cell.get("candidate", self.candidate))
