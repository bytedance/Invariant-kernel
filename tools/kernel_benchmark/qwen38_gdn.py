# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.8-Flash-Next Gated Delta Net (GDN, linear attention) family (36 decoder layers).

Regime-accurate instances matching Qwen3.8's TP4 rollout and full-head FSDP training deployments:
* ``scan_rollout_tp4`` (``F_inference`` prefill + decode): TP4 rank-local ``Hq=Hk=4, Hv=12 (gqa=3), K=V=128, C=64,
  conv_d=2560`` with Qwen3.8's calibrated ``DECODE_BV=32, PREFILL_BV=128, PREFILL_THREADS=256`` schedule
  (``integrations/vllm/qwen3_8/gdn.py:34-55``) vs FLA ``chunk_gated_delta_rule`` / ``fused_recurrent_gated_delta_rule``
  and vendored vLLM Triton ``fused_sigmoid_gating_delta_rule_update``.
* ``scan_train`` (``F_training``, ``B``, ``F+B`` prefill): full-head ``Hq=Hk=16, Hv=48 (gqa=3), K=V=128, C=64,
  conv_d=10240`` through ``_GdnNativeChunkSyncedMixedAutograd`` + SM100 CuTe ``sm100_gdn_native_mixed_vjp`` (``default``,
  ``pool``, ``eagerbwd``) vs FLA ``ChunkGatedDeltaRuleFunction`` and FlashQLA.
* Explicit declarations: ``conv`` (``reuse``: stock vLLM ``causal_conv1d`` + FLA ``causal_conv1d_bwd``),
  ``gated_norm`` (``reuse``: stock FLA ``layernorm_gated.rmsnorm_fn(activation='sigmoid')`` + ``layer_norm_gated_bwd``),
  and ``resync`` (``no_baseline``: candidate-only 64-token CPR boundary closure).

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

from . import gdn as qwen35_gdn
from ._bases import (
    GDN_BASELINES,
    GDN_BWD_NAMES,
    GDN_CHUNK as CHUNK,
    GDN_CHUNK_ELEMS,
    GDN_DECODE_INPUT_COPIES,
    GDN_HD as HD,
    GDN_OUTPUT_NAMES,
    GDN_ROTATION_BYTES,
    GdnFamilyBase,
    Unsupported,
    gdn_baselines_for as baselines_for,
    gdn_randn as _randn,
    prepare_rotated_host_inputs,
)
from .contract import MODES, TRAINING_MODES

GDN_CANDIDATE = "qwen38_gdn"
GDN_VARIANT_PROVIDERS = {"default": GDN_CANDIDATE}
GDN_PROVIDER_VARIANT = {GDN_CANDIDATE: "default"}
GDN_BASELINE_SLUG = {"fla_gdn": "fla", "vllm_gdn": "vllm", "flash_qla_gdn": "flashqla", GDN_CANDIDATE: "self"}
GDN_VARIANTS = {m: ("default",) for m in MODES}

_G = "src/invariant_kernel/kernels/gdn"
_VG = "src/invariant_kernel/integrations/vllm/qwen3_8/gdn.py"
_HA = "src/invariant_kernel/integrations/transformers/qwen3_8/attention.py"
_HN = "src/invariant_kernel/integrations/transformers/qwen3_8/native_backward.py"

_NA_ROLLOUT_TRAIN = (
    "HF/FSDP training executes full-head Hk=16, Hv=48 GDN (`scan_train`); the TP4 rank-local "
    "Hk=4, Hv=12 geometry (`scan_rollout_tp4`) exists only in rollout (F_inference)"
)
_NA_TRAIN_INFER = (
    "rollout F_inference executes TP4 rank-local Hk=4, Hv=12 GDN (`scan_rollout_tp4`); "
    "full-head Hk=16, Hv=48 `scan_train` is the HF/FSDP training configuration"
)

QWEN38_GDN_SHAPES = {
    "scan_rollout_tp4": {
        "role": "TP4 rank-local GDN scan (Hk=4, Hv=12, K=V=128, C=64, DECODE_BV=32), 36 layers",
        "count": 36, "runnable": True, "hq": 4, "hv": 12, "hd": HD, "width": 2560,
        "modes": ("F_inference",),
        "na": {m: ("no_training_site", _NA_ROLLOUT_TRAIN) for m in TRAINING_MODES},
        "sources": [
            f"{_VG}:34-55 (TP4 Hk=4, Hv=12, DECODE_BV=32, PREFILL_BV=128, PREFILL_THREADS=256)",
            f"{_G}/chunk_synced_state.py:1127 (_prefill_native), :1670 (decode)",
            f"{_G}/cute_prefill.py:47, {_G}/cute_recurrent.py:199",
        ],
    },
    "scan_train": {
        "role": "full-head HF/FSDP GDN scan (Hk=16, Hv=48, gqa=3, K=V=128, C=64), 36 layers",
        "count": 36, "runnable": True, "hq": 16, "hv": 48, "hd": HD, "width": 10240,
        "modes": TRAINING_MODES,
        "na": {"F_inference": ("no_call_site", _NA_TRAIN_INFER)},
        "sources": [
            f"{_HA}:446-518 (Qwen3.8 HF GDN: Hk=16, Hv=48, K=V=128, gdn_native_chunk_synced)",
            f"{_G}/ops.py:787 (_GdnNativeCoreAutograd), :860 (_GdnNativeChunkSyncedAutograd)",
            f"{_G}/cute_prefill.py:47, {_G}/fla_backward.py:230",
        ],
    },
    "conv": {
        "role": "causal conv1d (kernel 4, 2560 TP4 / 10240 full channels, SiLU) + FLA conv backward",
        "count": 36, "runnable": False, "width": 10240,
        "declaration": (
            "reuse",
            "reuse: Qwen3.8 conv calls stock vLLM `causal_conv1d_fn`/`causal_conv1d_update` in forward "
            "(transformers/qwen3_8/attention.py:466) and stock FLA `causal_conv1d_bwd` in backward "
            "(transformers/qwen3_5/native_backward.py:21), identical to an OSS baseline; vLLM==0.32.0 is outside kbench envs",
        ),
        "sources": [f"{_HA}:466 (causal_conv1d)", "src/invariant_kernel/integrations/transformers/qwen3_5/native_backward.py:21 (native_conv_vjp -> FLA causal_conv1d_bwd)"],
    },
    "gated_norm": {
        "role": "GDN sigmoid-gated RMSNorm (width 128 x 48 value heads, 36 layers)",
        "count": 36, "runnable": False, "width": 6144,
        "declaration": (
            "reuse",
            "reuse: Qwen3.8 GDN output norm calls stock vendored FLA `layernorm_gated.rmsnorm_fn(activation='sigmoid')` "
            "in forward (transformers/qwen3_8/attention.py:422) and stock FLA `layer_norm_gated_fwd/bwd` in backward "
            "(transformers/qwen3_8/native_backward.py:16-23); no standalone non-FLA candidate kernel is wired yet",
        ),
        "sources": [f"{_HA}:412-433 (_gdn_sigmoid_rmsnorm)", f"{_HN}:7-25 (native_sigmoid_norm_vjp)"],
    },
    "resync": {
        "role": "64-token CPR boundary resync (layer_batched_resync across 36 layers)",
        "count": 36, "runnable": False, "width": 2560, "cells": (("F_inference", "decode"),),
        "declaration": qwen35_gdn.GDN_SHAPES["resync"]["declaration"],
        "sources": [f"{_VG}:120-165", f"{_G}/chunk_synced_state.py:408"],
    },
}
_BASE = GdnFamilyBase(
    model="qwen38",
    candidate=GDN_CANDIDATE,
    shapes=QWEN38_GDN_SHAPES,
    variant_providers=GDN_VARIANT_PROVIDERS,
    variants=GDN_VARIANTS,
    baseline_slug=GDN_BASELINE_SLUG,
    default_hq=16,
    default_hv=48,
    default_width=10240,
    state_prefill_mae=1e-3,
    use_protocol_min_for_na=True,
    include_prefill_tails_and_small_grads=False,
    decode_tails_key="tails",
    set_decode_cache_policy=False,
    set_template_meas_and_fidelity=True,
    cache_all_prefill_do=True,
    input_cache_stem_prefix="qwen38_gdn_inputs_v1",
    shape_error_msg="qwen38 GDN instance/width must match QWEN38_GDN_SHAPES",
    candidate_label="qwen38 GDN",
)
RUNNABLE_INSTANCES = _BASE.runnable_instances

gdn_fidelity = _BASE.fidelity
gdn_cell_id = _BASE.cell_id
qwen38_gdn_cells = _BASE.cells
validate_case = _BASE.validate_case
candidate_of = _BASE.candidate_of
resource_parts = _BASE.resource_parts
output_names_gdn = _BASE.output_names
expected_outputs_gdn = _BASE.expected_outputs
make_gdn_inputs = _BASE.make_inputs
extra_copy_bytes = _BASE.extra_copy_bytes
template = _BASE.template
measurement = _BASE.measurement
manifest_fidelity = _BASE.manifest_fidelity


def provider_modules(provider, case):
    base = provider.removesuffix("_twice")
    if base in GDN_PROVIDER_VARIANT:
        suffix = GDN_PROVIDER_VARIANT[base]
        mapped = qwen35_gdn.GDN_VARIANT_PROVIDERS[suffix]
    else:
        mapped = base
    return qwen35_gdn.provider_modules(mapped, case)


def bind_gdn(provider, case, modules, inputs, route):
    """Delegate to hardware-dispatched SM100 GDN under the instance's exact (HQ, HV, CONV_D) (zero env switches)."""
    shape = QWEN38_GDN_SHAPES.get(case.get("instance"))
    if shape is None or not shape["runnable"]:
        raise Unsupported("not_applicable GDN declaration: no runnable adapter")
    hq, hv, conv_d = shape["hq"], shape["hv"], shape["width"]
    if provider == GDN_CANDIDATE and case["mode"] in TRAINING_MODES:
        named = {m.__name__: m for m in modules}
        return qwen35_gdn._bind_candidate_training("default", case, named, inputs, route, hq=hq, hv=hv, model="qwen38")
    mapped = qwen35_gdn.GDN_CANDIDATE if provider in GDN_PROVIDER_VARIANT else provider
    run_inner = _bind_scoped(mapped, case, modules, inputs, route, hq, hv, conv_d)
    route.setdefault("configuration", {}).update(hq=hq, hv=hv, conv_d=conv_d, model="qwen38")
    return run_inner


def _bind_scoped(mapped_provider, case, modules, inputs, route, hq, hv, conv_d):
    """Run qwen35_gdn.bind_gdn with (HQ, HV, CONV_D, QKV_SPLIT, STATE_BYTES) active during both bind and call."""
    split = (hq * HD, hq * HD, hv * HD)
    sb = hv * HD * HD * 4

    def _with_geom(fn):
        saved = (qwen35_gdn.HQ, qwen35_gdn.HV, qwen35_gdn.CONV_D, qwen35_gdn.QKV_SPLIT, qwen35_gdn.STATE_BYTES)
        qwen35_gdn.HQ, qwen35_gdn.HV, qwen35_gdn.CONV_D, qwen35_gdn.QKV_SPLIT, qwen35_gdn.STATE_BYTES = hq, hv, conv_d, split, sb
        try:
            return fn()
        finally:
            qwen35_gdn.HQ, qwen35_gdn.HV, qwen35_gdn.CONV_D, qwen35_gdn.QKV_SPLIT, qwen35_gdn.STATE_BYTES = saved

    inner = _with_geom(lambda: qwen35_gdn.bind_gdn(mapped_provider, case, modules, inputs, route))

    def wrapped():
        return _with_geom(inner)

    if hasattr(inner, "reset"):
        wrapped.reset = inner.reset
    if hasattr(inner, "_saved_state"):
        wrapped._saved_state = inner._saved_state
    if hasattr(inner, "_workspaces"):
        wrapped._workspaces = inner._workspaces
    if hasattr(inner, "_prepared_buffers"):
        wrapped._prepared_buffers = inner._prepared_buffers
    return wrapped


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    base = provider.removesuffix("_twice")
    qwen35_gdn.ensure_paths(c, provider=base)
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=make_gdn_inputs,
        bind_fn=lambda _idx, d, route: bind_gdn(base, c, modules, d, route),
        mut_key_fn=lambda case, d: d[qwen35_gdn.mutable_key(case)],
        extra_copy_bytes_fn=extra_copy_bytes, tag="qwen38_gdn",
    )


GDN_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "instance": "scan_rollout_tp4", "n": 16384, "phase": "prefill"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "instance": "scan_rollout_tp4", "n": 16384, "phase": "prefill"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "instance": "scan_train", "n": 16384, "phase": "prefill"},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "instance": "scan_train", "n": 16384, "phase": "prefill"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "instance": "scan_rollout_tp4", "n": 1, "phase": "decode"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "instance": "scan_rollout_tp4", "n": 1, "phase": "decode"},
)


def report_describe(instance):
    return QWEN38_GDN_SHAPES[instance]["role"]


def report_info(*, fam, instance, mode, phase, baseline="", version="", runs=None, found=None, **_):
    del phase
    describe = report_describe(instance)
    if baseline == "flash_qla_gdn":
        blurb = qwen35_gdn.baseline_blurb(baseline, runs, found, fam)
    elif baseline == "vllm_gdn":
        blurb = "Baseline: vendored vLLM Triton `fused_sigmoid_gating_delta_rule_update` (decode)."
    else:
        blurb = f"Baseline: {fam['baseline_name']} {version} @ {qwen35_gdn.GDN_FLA_REVISION[:8]} (`chunk_gated_delta_rule` / `fused_recurrent_gated_delta_rule`)."
    reuse = qwen35_gdn.GDN_BWD_NOTE if (mode in ("B", "F+B") and baseline == "fla_gdn") else None
    return {"describe": describe, "blurb": blurb, "reuse": reuse, "title": f"baseline `{baseline}`" if baseline else None}
