# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.5 gated-delta-net (GDN, linear attention) family: the candidate's CPR program vs FLA / vLLM Triton.

Family boundary (one GDN layer, per phase). INCLUDED: the packed split of the post-conv row `y [T, 8192]` into q/k/v (+ the compact
raw `a`/`b` gating inputs), the L2-norm / sigmoid gating prep, the chunked or recurrent scan, and every state the real call writes.
EXCLUDED, each declared in the matrix: the in/out projections (linear family), the gated RMSNorm (leaf family `gdn_gated_norm`),
the causal conv1d (instance `conv`: stock vLLM `causal_conv1d_fn` / `causal_conv1d_update` and FLA `causal_conv1d_bwd` in the
candidate, i.e. the same OSS programs a baseline would call: `reuse` declaration), the 64-token boundary resync (instance
`resync`: candidate-only machinery with no OSS counterpart, so no ratio exists).

Candidate programs (the sources are cited per instance in GDN_SHAPES and in the runbook):
  * F_inference prefill  = a functional replica of ChunkSyncedGDN._prefill_native for ONE fresh sequence (conv excluded): fused split
    -> native_matched_prep -> 5 vendored FLA boundary kernels -> FP32 pool of BF16 snapshots -> CuTe visible scan (`gdn_cute_prefill`)
    -> running/entry state, open-tail and position write-back. Host-built index tensors are built once at bind (an H2D copy cannot be
    captured); production builds them per call on the host, the device kernels are identical.
  * F_inference decode   = `split_append` (compaction + open-chunk tail append) + `gdn_native_core_kernel` (CuTe T=1 recurrent step,
    state updated in place at `state_indices`).
  * F_training / F+B     = the HF training autograd Function `_GdnNativeChunkSyncedMixedAutograd` (forward `causal_wy_prefill_varlen(y=mixed)`,
    BF16-snapshot SM100 CuTe leaf by default, `pool` opt-in) and `_GdnNativeChunkSyncedMixedAutograd.backward` (SM100 CuTe+Triton `sm100_gdn_native_mixed_vjp`
    / `cute_bwd/` by default; eager FP32 composition `eagerbwd` opt-in).
Baselines (FLA flash-linear-attention pinned at git ebf3a0cf; vendored vLLM Triton kernel for the second decode baseline):
  * `fla_gdn`  : `chunk_gated_delta_rule` (prefill, training F and B through the autograd Function) and
                 `fused_recurrent_gated_delta_rule` (decode), always with the FLA-fused gate / beta-sigmoid / qk-L2norm.
  * `vllm_gdn` : `fused_sigmoid_gating_delta_rule_update` (the vLLM Triton decode kernel, vendored in the repo), decode only.

Importing this module is CPU-only and imports no torch; torch is imported inside functions.
"""
from __future__ import annotations

import os
from pathlib import Path
import sys

from ._bases import (
    AutogradCtx as _Ctx,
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
from .contract import DECODE_CACHE_POLICY

GDN_CANDIDATE = "qwen35_gdn"
GDN_VARIANT_PROVIDERS = {"default": GDN_CANDIDATE, "pool": GDN_CANDIDATE + "_pool",
                         "eagerbwd": GDN_CANDIDATE + "_eagerbwd"}
GDN_PROVIDER_VARIANT = {v: k for k, v in GDN_VARIANT_PROVIDERS.items()}
GDN_BASELINE_SLUG = {"fla_gdn": "fla", "vllm_gdn": "vllm", "flash_qla_gdn": "flashqla", GDN_CANDIDATE: "self"}      # self: harness controls
GDN_PROVIDERS = (*GDN_VARIANT_PROVIDERS.values(), *(p + "_twice" for p in GDN_VARIANT_PROVIDERS.values()), *GDN_BASELINES)
# Candidate variants per mode. F_inference runs the rollout program; pool only changes the training FORWARD (gdn.md "Shared
# Q35/Q38 training-forward selection"); eagerbwd only changes the BACKWARD (ctx.backward_mode="eager").
GDN_VARIANTS = {"F_inference": ("default",), "F_training": ("default", "pool"), "B": ("default", "eagerbwd"),
                "F+B": ("default", "pool", "eagerbwd")}

HQ, HV = 16, 32                         # key heads, value heads, K = V = head dim (modeling_qwen35.py:88-91, the HF _gdn_forward views)
CONV_D = 2048 + 2048 + 4096              # qkv conv channels = the width of the post-conv row y
QKV_SPLIT = (HQ * HD, HQ * HD, HV * HD)
STATE_BYTES = HV * HD * HD * 4           # one request's FP32 state page [HV, V, K] = 2 MiB
GDN_WIDTH = CONV_D
GDN_DECODE_CACHE_POLICY = DECODE_CACHE_POLICY      # "hot" per the harness convention; "cold_l2" is the documented alternative (see runbook)
GDN_OUTPUT_CAP_BYTES = 16 << 30
GDN_FLA_REVISION = "ebf3a0cff2be3e6f2b2f99820b8fe4e28855ced0"
GDN_FLASH_QLA_REVISION = "a14dbf3474514e1674526431e960325f72081e9f"
GDN_FLA_SOURCE_ENV = "KBENCH_FLA_SOURCE"
GDN_FLA_SOURCE_DEFAULT = str(Path("~/.cache/invariant_kernel/fla-source").expanduser())

_G = "src/invariant_kernel/kernels/gdn"
_I = "src/invariant_kernel/integrations"
_P = "invariant_kernel.kernels.gdn"

GDN_SHAPES = {
    "scan": {
        "role": "GDN recurrence (split + gating/L2norm prep + chunked/recurrent scan + state write-back), 30 layers", "count": 30,
        "runnable": True,
        "sources": [
            f"{_I}/vllm/qwen3_5/modeling.py:88-91 (Hq=Hk=16, Hv=32, K=V=128, conv kernel 4), :118-119,288-295 (conv BF16, running+entry pages FP32 [32,128,128])",
            f"{_G}/chunk_synced_state.py:1127 _prefill_native (rollout prefill; conv at :1177 excluded), :1670 decode (conv update at :1707 excluded)",
            f"{_G}/chunk_synced.py:342 native_matched_prep, :133 chunk_boundary_states (5 vendored FLA launches), :377 gdn_native_chunk_synced_fwd",
            f"{_G}/cute_prefill.py:47 _compile_and_run (rollout P / training F BF16-state leaf), "
            f"cute_recurrent.py:199,744 (decode leaf, maybe_cute_recurrent)",
            f"{_G}/fused_split.py:89 fused_split_qkvab, fused_split_append.py:52 split_append",
            f"{_G}/ops.py:682 gdn_native_core_kernel, :787 _GdnNativeCoreAutograd (backward :805), :860 _GdnNativeChunkSyncedAutograd, :763 _eager_native_composition",
            f"{_G}/fla_backward.py:230 fla_chunk_vjp (FLA ebf3a0cf chunk_gated_delta_rule_bwd), :78 get_fla_chunk_backward; "
            f"{_I}/verl/qwen3_5/patches/orchestrator.py:39 sets BATCH_INVARIANT_QWEN35_GDN_FLA_BACKWARD=1 (production default)",
            f"{_I}/transformers/qwen3_5/modeling.py:432-492 _gdn_forward (HF training: conv, split/contiguous, gdn_native_chunk_synced)"]},
    "conv": {
        "role": "causal conv1d (kernel 4, 8192 channels, SiLU) + the FLA conv backward", "count": 30, "runnable": False,
        "declaration": ("reuse",
                        "reuse: the candidate's conv is stock OSS in every path -- vLLM `causal_conv1d_fn` (prefill, HF training forward: "
                        "gdn_chunk_synced_state.py:1177, gdn_ops.py:1141 _GdnNativeConvAutograd.forward) and `causal_conv1d_update` (decode: "
                        "gdn_chunk_synced_state.py:1707), FLA `causal_conv1d_bwd` (B: transformers/qwen3_5/native_backward.py:18) -- and a vLLM/HF baseline "
                        "calls the same programs, so a ratio would be 1 by construction. vLLM is also not installed in any kbench interpreter "
                        "(`rollout` extra, vllm==0.28.0)"),
        "sources": [f"{_G}/chunk_synced_state.py:1177 (causal_conv1d_fn), :1707 (causal_conv1d_update)",
                    f"{_G}/ops.py:1141 _GdnNativeConvAutograd (HF training forward, vLLM kernel)",
                    f"{_I}/transformers/qwen3_5/native_backward.py:18 native_conv_vjp (FLA causal_conv1d_bwd), :41 gdn_native_conv_fla_backward"]},
    "resync": {
        "role": "64-token boundary resync (layer_batched_resync: 5 FLA launches + pack/prep/write, outside the CUDA graph)", "count": 30,
        "runnable": False, "cells": (("F_inference", "decode"),),
        "declaration": ("no_baseline",
                        "no OSS counterpart: the resync closes the CPR chunk (entry state E_i -> g_i -> BF16 snapshot -> running state) and runs "
                        "outside the decode CUDA graph once per request every 64 steps, batched over 30 layers and <= 32 requests "
                        "(qwen35_native_gdn.py:394-413 finish, gdn_chunk_synced_state.py:408 layer_batched_resync). FLA / vLLM carry no "
                        "entry/running split and no boundary closure, so a candidate/baseline ratio is undefined. It is candidate-only overhead; "
                        "amortised it is 1/64 of one resync call per decode step"),
        "sources": [f"{_I}/vllm/qwen3_5/native_gdn.py:394 NativeGDNWorkspace.finish", f"{_G}/chunk_synced_state.py:408 layer_batched_resync",
                    f"{_G}/resync_copy.py:1 (pack/write plan)"]},
}
_BASE = GdnFamilyBase(
    model="qwen35",
    candidate=GDN_CANDIDATE,
    shapes=GDN_SHAPES,
    variant_providers=GDN_VARIANT_PROVIDERS,
    variants=GDN_VARIANTS,
    baseline_slug=GDN_BASELINE_SLUG,
    default_hq=HQ,
    default_hv=HV,
    default_width=CONV_D,
    state_prefill_mae=1e-3,
    use_protocol_min_for_na=False,
    include_prefill_tails_and_small_grads=True,
    decode_tails_key="tails_k_v_a_b",
    set_decode_cache_policy=True,
    set_template_meas_and_fidelity=False,
    cache_all_prefill_do=False,
    input_cache_stem_prefix="gdn_inputs_v1",
    shape_error_msg="qwen35 GDN instance/width must match GDN_SHAPES (runnable instance `scan`, width = 8192 conv channels)",
    candidate_label="the GDN family",
)
RUNNABLE_INSTANCES = _BASE.runnable_instances

# Executed paths NOT given cells, with the reason (documentation + `describe`):
GDN_UNMEASURED_PATHS = {
    "CUTE_RECURRENT=0 (vendored Triton fused_sigmoid core for P/D/F)": "Gate 2/3 control only (gdn_ops.py:666); production never sets it",
    "prefix copy / COW (gdn_prefix_copy.py)": "engine state bookkeeping when prefix caching is on; no per-step math",
    "v1 gdn_chunk_synced_fwd / gdn_batch_invariant.py": "non-native, unwired (gdn.md: experimental)",
}

# --------------------------------------------------------------------------- contract, cells, resources & inputs
gdn_fidelity = _BASE.fidelity
gdn_cell_id = _BASE.cell_id
qwen35_gdn_cells = _BASE.cells
validate_case = _BASE.validate_case
validate_candidate = _BASE.validate_candidate
validate_baseline = _BASE.validate_baseline
candidate_of = _BASE.candidate_of
resource_parts = _BASE.resource_parts
output_names_gdn = _BASE.output_names
expected_outputs_gdn = _BASE.expected_outputs
extra_copy_bytes = _BASE.extra_copy_bytes
make_gdn_inputs = _BASE.make_inputs
template = _BASE.template
measurement = _BASE.measurement
manifest_fidelity = _BASE.manifest_fidelity


def mutable_key(case):
    """The input the changed-input Graph check perturbs: it must be read by the timed body (B reads the saved forward and `do`)."""
    return "do" if case["mode"] == "B" else "y"


# --------------------------------------------------------------------------- providers and pins
_FLA = "fla.ops.gated_delta_rule"
_FLA_FWD = (f"{_FLA}.chunk", f"{_FLA}.chunk_fwd", f"{_FLA}.gate", f"{_FLA}.wy_fast", "fla.ops.common.chunk_delta_h",
            "fla.ops.common.chunk_o", "fla.ops.common.gate", "fla.ops.utils.cumsum", "fla.modules.l2norm")
_FLA_DECODE = (f"{_FLA}.fused_recurrent",)
_CAND_SPLIT = (f"{_P}.fused_split", f"{_P}.fused_split_append")
_CAND_PREP = (f"{_P}.chunk_synced", f"{_P}.matched_prep_gate", f"{_P}.batch_invariant", f"{_P}.fla.cumsum",
              f"{_P}.fla.chunk_scaled_dot_kkt", f"{_P}.fla.solve_tril", f"{_P}.fla.wy_fast", f"{_P}.fla.chunk_delta_h")
_CAND_CORE = (f"{_P}.ops", f"{_P}.cute_recurrent", f"{_P}.cute_prefill")
_CAND_BWD = (f"{_P}.fla_backward", _FLA + ".chunk", f"{_FLA}.chunk_fwd")
_VLLM_DECODE = (f"{_P}.fla.fused_sigmoid_gating",)
_FLASH_QLA_FWD = (
    "flash_qla",
    "flash_qla.ops.gated_delta_rule.chunk",
    "flash_qla.ops.gated_delta_rule.chunk.blackwell.fused_fwd",
    "flash_qla.ops.gated_delta_rule.chunk.blackwell.kkt_solve",
    "flash_qla.ops.gated_delta_rule.chunk.blackwell.prepare_h",
    "flash_qla.utils.math",
    f"{_FLA}.gate",
    "fla.ops.common.gate",
    "tilelang",
)
_FLASH_QLA_BWD = (*_FLASH_QLA_FWD, "flash_qla.ops.gated_delta_rule.chunk.blackwell.fused_bwd")


_CAND_CWY_DECODE = (f"{_P}.causal_wy_common", f"{_P}.causal_wy_decode")
_CAND_CWY_PREFILL = (f"{_P}.causal_wy_common", f"{_P}.causal_wy_prefill", f"{_P}.causal_wy_decode")


def _cand_bwd_modules():
    sm100_bwd = Path(__file__).resolve().parents[2] / "src/invariant_kernel/kernels/gdn/sm100_backward.py"
    return (f"{_P}.sm100_backward", *_CAND_BWD) if sm100_bwd.is_file() else _CAND_BWD


def provider_modules(provider, case):
    """Modules whose files are pinned; the first is the reported provider_file. `phase` absent = union (campaign env check)."""
    mode, phase = case.get("mode", "F_inference"), case.get("phase")
    if provider == "vllm_gdn":
        return _VLLM_DECODE
    if provider == "flash_qla_gdn":
        if mode in ("B", "F+B") or phase is None:
            return _FLASH_QLA_BWD
        return _FLASH_QLA_FWD
    if provider == "fla_gdn":
        if mode == "F_inference" and phase == "decode":
            return _FLA_DECODE
        if mode == "F_inference" and phase is None:
            return (*_FLA_DECODE, *_FLA_FWD)
        return _FLA_FWD
    variant = GDN_PROVIDER_VARIANT[provider]
    if mode == "F_inference":
        decode = (f"{_P}.cute_recurrent", f"{_P}.cute_decode_fused", *_CAND_SPLIT, f"{_P}.ops", *_CAND_CWY_DECODE)
        prefill = (f"{_P}.chunk_synced", *_CAND_SPLIT[:1], *_CAND_PREP[1:], f"{_P}.native_prefill_glue",
                   f"{_P}.ops", f"{_P}.cute_recurrent", f"{_P}.cute_prefill", *_CAND_CWY_PREFILL)
        return decode if phase == "decode" else prefill if phase == "prefill" else tuple(dict.fromkeys((*decode, *prefill)))
    modules = (f"{_P}.ops", *_CAND_PREP, f"{_P}.cute_recurrent", f"{_P}.cute_prefill", *_CAND_CWY_PREFILL)
    if mode in ("B", "F+B") and variant != "eagerbwd":      # the eager composition never loads the FLA checkout
        modules = (*modules, *_cand_bwd_modules())
    return tuple(dict.fromkeys(modules))


def fla_source():
    return os.environ.get(GDN_FLA_SOURCE_ENV, GDN_FLA_SOURCE_DEFAULT)


def extra_roots(case):
    """Source roots pins() searches in addition to the checkout's src/: the pinned FLA checkout, for FLA-backed arms."""
    return [fla_source()] if case.get("family") == "gdn" else []


def ensure_paths(case, provider=None):
    """Make the pinned FLA checkout importable (the campaign also puts it on PYTHONPATH)."""
    if case.get("family") != "gdn":
        return
    source = fla_source()
    if source not in sys.path:
        sys.path.insert(0, source)
    if provider != "flash_qla_gdn":
        os.environ.setdefault("FLA_DISABLE_BACKEND_DISPATCH", "1")  # plain Triton FLA for fla_gdn; never block flash_qla_gdn


# --------------------------------------------------------------------------- arms
_CU = {}


def _cu_seqlens(tokens, device):
    """ONE int32 [0, T] tensor per (T, device), shared by every rotated copy: FLA's identity-keyed tensor_cache (4 entries) and the
    candidate's sequence-metadata memo only hit for the same object, and a miss would read the device back inside Graph capture."""
    import torch
    key = (tokens, str(device))
    if key not in _CU:
        _CU[key] = torch.tensor([0, tokens], dtype=torch.int32, device=device)
    return _CU[key]


def _views(y, tokens):
    """q, k, v as non-contiguous slices of the post-conv row (the vLLM rollout layout)."""
    q, k, v = y[:, :QKV_SPLIT[0]], y[:, QKV_SPLIT[0]:QKV_SPLIT[0] + QKV_SPLIT[1]], y[:, QKV_SPLIT[0] + QKV_SPLIT[1]:]
    return q.view(1, tokens, HQ, HD), k.view(1, tokens, HQ, HD), v.view(1, tokens, HV, HD)


def _contiguous_split(y, tokens):
    """The HF training layout (transformers/qwen3_5/modeling.py:458-470): torch.split + .contiguous().view."""
    import torch
    q, k, v = torch.split(y, QKV_SPLIT, dim=-1)
    return (q.contiguous().view(1, tokens, HQ, HD), k.contiguous().view(1, tokens, HQ, HD), v.contiguous().view(1, tokens, HV, HD))


def _fla_revision():
    import subprocess
    try:
        return subprocess.check_output(["git", "-C", fla_source(), "rev-parse", "HEAD"], text=True, timeout=30).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def _record_fla(route, named):
    fla = sys.modules.get("fla")
    route["fla_version"] = getattr(fla, "__version__", None)
    route["fla_source"] = fla_source()
    route["fla_revision"] = _fla_revision()
    route["fla_backend_dispatch_disabled"] = os.environ.get("FLA_DISABLE_BACKEND_DISPATCH")


# -- baseline: FLA
def _bind_fla(case, named, inputs, route):
    import torch
    mode, phase = case["mode"], case["phase"]
    y, a, b, a_log, dt_bias = inputs["y"], inputs["a"], inputs["b"], inputs["A_log"], inputs["dt_bias"]
    t = y.shape[0]
    _record_fla(route, named)
    scale = HD ** -0.5
    common = dict(use_gate_in_kernel=True, use_beta_sigmoid_in_kernel=True, use_qk_l2norm_in_kernel=True)
    if phase == "decode":
        fused = named[f"{_FLA}.fused_recurrent"].fused_recurrent_gated_delta_rule
        state, work = inputs["state"], torch.empty_like(inputs["state"])
        work.copy_(state)

        def run():
            q, k, v = (x.view(t, 1, *x.shape[2:]) for x in _views(y, t))     # [N, 1, H, K]: one token per request
            o, _final = fused(q, k, v, g=a.view(t, 1, HV), beta=b.view(t, 1, HV), A_log=a_log, dt_bias=dt_bias, scale=scale,
                              initial_state=work, output_final_state=True, state_v_first=True, **common)
            return (o[:, 0],)
        reset = lambda: work.copy_(state)
        reset._reset_state = (work,)
        run.reset = reset
        route.update(call="fused_recurrent_gated_delta_rule", workspace_bytes=None, configuration={
            "gate": "FLA in-kernel -exp(A_log) softplus(a + dt_bias)", "beta": "in-kernel sigmoid", "qk_l2norm": "in-kernel",
            "state": "FP32 [N, 32, 128(V), 128(K)] (state_v_first), final state in a fresh buffer", "glue": "FLA input_guard makes q/k/v contiguous",
            "batch": "B=N, T=1, no cu_seqlens"})
        return run
    # Dense single-sequence B=1 prefill passes cu_seqlens=None: stock FLA's IS_VARLEN=True path triggers non-deterministic
    # chunk_fwd_o corruption on SM100 while cu_seqlens=None runs the untouched single-sequence FLA kernels at matching speed.
    cu = None
    fn = named[f"{_FLA}.chunk"]
    if mode == "F_inference":
        def run():
            q, k, v = _views(y, t)
            o, final = fn.chunk_gated_delta_rule(q, k, v, g=a.view(1, t, HV), beta=b.view(1, t, HV), A_log=a_log, dt_bias=dt_bias,
                                                 scale=scale, output_final_state=True, state_v_first=True, cu_seqlens=cu, **common)
            return o[0], final
        route.update(call="chunk_gated_delta_rule", workspace_bytes=None, configuration={
            "gate": "FLA in-kernel gate + chunk cumsum", "beta": "in-kernel sigmoid", "qk_l2norm": "in-kernel", "gva": "native (HV > H)",
            "state": "FP32 final state [1, 32, 128(V), 128(K)] (state_v_first)", "cu_seqlens": "None (dense single sequence, B=1)",
            "glue": "FLA input_guard makes the q/k/v slices contiguous"})
        return run
    function = fn.ChunkGatedDeltaRuleFunction

    def forward(ctx):
        q, k, v = _contiguous_split(y, t)
        qe, ke = q.repeat_interleave(HV // HQ, dim=2), k.repeat_interleave(HV // HQ, dim=2)   # HF Qwen3.5: expand before the FLA kernel (its VJP needs it)
        return function.forward(ctx, qe, ke, v, a.view(1, t, HV), b.view(1, t, HV), scale, None, False, False, cu, None, True, True,
                                a_log, dt_bias, True, False, None, CHUNK)[0]

    def backward(ctx):
        grads = function.backward(ctx, do.view(1, t, HV, HD) if mode != "F_training" else None, None)
        dqe, dke, dv, dg, db = grads[:5]
        dq = dqe.unflatten(2, (HQ, HV // HQ)).sum(3)                # the repeat_interleave VJP
        dk = dke.unflatten(2, (HQ, HV // HQ)).sum(3)
        return dq, dk, dv, dg.view(t, HV), db.view(t, HV), grads[13], grads[14]

    do = inputs.get("do")
    route.update(call="ChunkGatedDeltaRuleFunction.forward/backward", workspace_bytes=None, configuration={
        "gate": "FLA in-kernel", "beta": "in-kernel sigmoid", "qk_l2norm": "in-kernel", "gva": "HF-style repeat_interleave of q/k before the kernel",
        "backward": "FLA chunk_gated_delta_rule_bwd incl. gate / l2norm / beta VJPs (no separate prep VJP)", "master_params": "A_log, dt_bias FP32",
        "glue": "torch.split + .contiguous (HF layout)"})
    if mode == "F_training":
        return lambda: (forward(_Ctx()),)
    if mode == "B":
        ctx0 = _Ctx()
        forward(ctx0)                       # this arm's own forward products, built outside the timed body

        def run():
            with torch.inference_mode(False):
                return backward(ctx0)
        run._saved_state = ctx0.saved_tensors
        return run

    def run():
        ctx = _Ctx()
        o = forward(ctx)
        with torch.inference_mode(False):
            return (o, *backward(ctx))
    return run


# -- baseline: QwenLM/FlashQLA (SM100 TileLang fused chunked prefill + auto_cp + FLA Triton gate/beta)
def _bind_flash_qla(case, named, inputs, route):
    import importlib.metadata
    import torch
    mode, phase = case["mode"], case["phase"]
    if phase == "decode":
        raise Unsupported("flash_qla covers chunked prefill F/B only")
    y, a, b, a_log, dt_bias = inputs["y"], inputs["a"], inputs["b"], inputs["A_log"], inputs["dt_bias"]
    t = y.shape[0]
    _record_fla(route, named)
    qla_pkg = named["flash_qla"]
    qla_chunk = named["flash_qla.ops.gated_delta_rule.chunk"]
    gate_mod = named[f"{_FLA}.gate"]
    beta_mod = named["fla.ops.common.gate"]
    try:
        tl_ver = importlib.metadata.version("tilelang")
    except importlib.metadata.PackageNotFoundError:
        tl_ver = None
    route.update(
        flash_qla_version=getattr(qla_pkg, "__version__", None),
        flash_qla_revision=GDN_FLASH_QLA_REVISION,
        tilelang_version=tl_ver,
    )
    scale = HD ** -0.5
    if mode == "F_inference":
        def run():
            with torch.inference_mode(False), torch.no_grad():
                q, k, v = _views(y, t)
                g = gate_mod.gdn_gate_fwd(a.view(1, t, HV), A_log=a_log, dt_bias=dt_bias, output_dtype=torch.float32)
                beta = beta_mod.fused_beta_sigmoid_fwd(b.view(1, t, HV))
                o, final = qla_chunk.chunk_gated_delta_rule(
                    q, k, v, g=g, beta=beta, scale=scale, output_final_state=True,
                    use_qk_l2norm_in_kernel=True, state_v_first=True, cu_seqlens=None, auto_cp=True,
                )
                return o[0], final
        route.update(call="gdn_gate_fwd + fused_beta_sigmoid_fwd + flash_qla.chunk_gated_delta_rule", workspace_bytes=None, configuration={
            "gate": "FLA gdn_gate_fwd (-exp(A_log) * softplus(a + dt_bias), FP32) + FlashQLA chunk_local_cumsum",
            "beta": "FLA fused_beta_sigmoid_fwd (FP32)", "qk_l2norm": "FlashQLA in-kernel l2norm_fwd",
            "gva": f"FlashQLA native GVA (HQ={HQ}, HV={HV})", "auto_cp": True,
            "state": f"FP32 final state [1, {HV}, 128(V), 128(K)] (state_v_first)",
            "cu_seqlens": "None (dense single sequence, B=1; auto_cp synthesizes cached cu_seqlens)",
            "glue": "FlashQLA input_guard makes the q/k/v slices contiguous"})
        return run

    function = qla_chunk.ChunkGatedDeltaRuleFunction
    do = inputs.get("do")

    def forward(ctx):
        q, k, v = _contiguous_split(y, t)
        a3 = a.view(1, t, HV)
        b3 = b.view(1, t, HV)
        g = gate_mod.gdn_gate_fwd(a3, A_log=a_log, dt_bias=dt_bias, output_dtype=torch.float32)
        beta = beta_mod.fused_beta_sigmoid_fwd(b3)
        ctx._gate_inputs = (a3, b3, a_log, dt_bias)
        return function.forward(
            ctx, q, k, v, g, beta, scale, None, False, None, True, False, True, True, None, False, True,
        )[0]

    def backward(ctx):
        dq, dk, dv, dg_qla, db_qla = function.backward(ctx, do.view(1, t, HV, HD), None)[:5]
        a3, b3, al, dtb = ctx._gate_inputs
        da, dalog, ddtbias = gate_mod.gdn_gate_bwd(g=a3, A_log=al, dt_bias=dtb, dyg=dg_qla)
        db = beta_mod.fused_beta_sigmoid_bwd(b3, db_qla)
        return dq, dk, dv, da.view(t, HV), db.view(t, HV), dalog, ddtbias

    route.update(call="gdn_gate_fwd/bwd + fused_beta_sigmoid_fwd/bwd + flash_qla.ChunkGatedDeltaRuleFunction.forward/backward",
                 workspace_bytes=None, configuration={
                     "gate": "FLA gdn_gate_fwd / gdn_gate_bwd (Triton)",
                     "beta": "FLA fused_beta_sigmoid_fwd / fused_beta_sigmoid_bwd (Triton)",
                     "qk_l2norm": "FlashQLA in-kernel l2norm_fwd / l2norm_bwd",
                     "gva": f"FlashQLA native GVA (HQ={HQ}, HV={HV}, group_reduce_vector in backward, zero repeat_interleave)",
                     "auto_cp": True, "enable_fwd_cp_cache": True, "is_train": True,
                     "master_params": "A_log, dt_bias FP32", "glue": "torch.split + .contiguous (HF layout)"})
    if mode == "F_training":
        def run():
            with torch.inference_mode(False), torch.no_grad():
                return (forward(_Ctx()),)
        return run
    if mode == "B":
        ctx0 = _Ctx()
        with torch.inference_mode(False), torch.no_grad():
            forward(ctx0)

        def run():
            with torch.inference_mode(False), torch.no_grad():
                return backward(ctx0)
        run._saved_state = (ctx0.saved_tensors, getattr(ctx0, "cp_cache", None), getattr(ctx0, "_gate_inputs", None))
        return run

    def run():
        with torch.inference_mode(False), torch.no_grad():
            ctx = _Ctx()
            o = forward(ctx)
            return (o, *backward(ctx))
    return run


# -- baseline: vLLM Triton decode kernel (vendored)
def _bind_vllm(case, named, inputs, route):
    import torch
    mod = named[f"{_P}.fla.fused_sigmoid_gating"]
    y, a, b, a_log, dt_bias, state = (inputs[k] for k in ("y", "a", "b", "A_log", "dt_bias", "state"))
    n = y.shape[0]
    pool = torch.zeros((n + 1, HV, HD, HD), dtype=torch.float32, device=y.device)
    pool[1:].copy_(state)
    indices = torch.arange(1, n + 1, dtype=torch.int32, device=y.device)
    cu = torch.arange(0, n + 1, dtype=torch.int32, device=y.device)

    def run():
        q, k, v = (x.view(1, n, *x.shape[2:]) for x in _views(y, n))     # the varlen layout: n tokens, n sequences of length 1
        o, _final = mod.fused_sigmoid_gating_delta_rule_update(
            A_log=a_log, a=a, b=b, dt_bias=dt_bias, q=q, k=k, v=v, initial_state=pool, inplace_final_state=False, cu_seqlens=cu,
            ssm_state_indices=indices, use_qk_l2norm_in_kernel=True)
        return (o.reshape(n, HV, HD),)
    reset = lambda: pool[1:].copy_(state)
    reset._reset_state = (pool, indices, cu)
    run.reset = reset
    route.update(call="fused_sigmoid_gating_delta_rule_update", workspace_bytes=None, configuration={
        "origin": "vLLM Triton kernel, vendored in the repo (kernels/gdn/fla/fused_sigmoid_gating.py)", "gate": "in-kernel",
        "state": "FP32 pool [N+1, 32, 128, 128] read at ssm_state_indices, final state to a fresh [N, ...] buffer (inplace_final_state=False)",
        "glue": "the wrapper makes q/k/v/a/b contiguous"})
    return run


# -- candidate
def _prefill_plan(length, device):
    """Host-built, bind-time index tensors of one fresh-sequence prefill (the engine builds the same ones per call on the host)."""
    import numpy as np
    import torch
    dev = lambda x, dtype: torch.from_numpy(np.asarray(x, dtype=dtype)).to(device)
    seq_m = length // CHUNK
    snap_base, final_base = 2, 2 + seq_m
    seg_cu, seg_rows, t = [0], [], 0
    while t < length:
        seg = min(CHUNK, length - t)
        seg_rows.append(1 if t == 0 else (final_base if t // CHUNK == seq_m else snap_base + t // CHUNK))
        seg_cu.append(seg_cu[-1] + seg)
        t += seg
    seg_lens = np.diff(np.asarray(seg_cu, dtype=np.int64))
    tmax = int(seg_lens.max())
    pad = max(64, 1 << (tmax - 1).bit_length())
    idx = np.zeros((len(seg_rows), pad), dtype=np.int32)
    rows = np.asarray(seg_rows, dtype=np.int32)
    idx[:, 0] = rows
    idx[np.arange(len(seg_rows)), seg_lens - 1] = rows
    tail = length % CHUNK
    cu_closed = list(range(0, seq_m * CHUNK + 1, CHUNK)) if seq_m else [0]
    tail_pad = max(64, 1 << (max(tail, 1) - 1).bit_length())
    tail_idx_np = np.zeros((1, tail_pad), dtype=np.int32)
    if tail:
        tail_idx_np[0, 0] = 1
        tail_idx_np[0, tail - 1] = 1
    return {"seq_m": seq_m, "span": seq_m * CHUNK, "tmax": tmax, "cu_seg": dev(seg_cu, np.int32), "idx": dev(idx, np.int32)[:, :tmax],
            "cu_closed": dev(cu_closed, np.int32), "cu_tail": dev([0, tail], np.int32) if tail else None,
            "tail_idx": dev(tail_idx_np, np.int32)[:, :max(tail, 1)] if tail else None,
            "seg_last": dev([seg_rows[-1]], np.int64), "row": dev([1], np.int64), "boundary": bool(seq_m and tail == 0),
            "tail_rows": dev([1] * tail, np.int64), "tail_cols": dev(list(range(tail)), np.int64),
            "tail_src": dev(list(range(length - tail, length)), np.int64), "pos": dev([length], np.int64),
            "cup": dev([0, seq_m * CHUNK], np.int32), "first": dev([0], np.int64)}


def _bind_candidate_prefill(variant, case, named, inputs, route):
    from types import SimpleNamespace
    import torch
    y, a, b, a_log, dt_bias = inputs["y"], inputs["a"], inputs["b"], inputs["A_log"], inputs["dt_bias"]
    length, dev = y.shape[0], y.device
    cwy_prefill = named.get(f"{_P}.causal_wy_prefill")
    cwy_decode = named.get(f"{_P}.causal_wy_decode")
    if (
        y.is_cuda
        and cwy_prefill is not None
        and cwy_decode is not None
        and cwy_prefill.causal_wy_prefill_eligible(
            device=dev, dtype=y.dtype, Hk=HQ, Hv=HV, K=HD, V=HD, chunk_size=CHUNK
        )
    ):
        e_pool = torch.zeros((2, HV, HD, HD), dtype=torch.float32, device=dev)
        cwy_state = cwy_decode.CausalWyDecodeState.allocate(
            2, Hk=HQ, Hv=HV, device=dev, e_pool=e_pool
        )
        cu = _cu_seqlens(length, dev)
        row = torch.tensor([1], dtype=torch.int64, device=dev)
        pos_new = torch.tensor([length], dtype=torch.int64, device=dev)
        hq_bind, hv_bind = HQ, HV

        def run():
            e_pool[1:2].zero_()
            cwy_state.H_pool[1:2].zero_()
            cwy_state.pos[1:2].zero_()
            o, _ = cwy_prefill.causal_wy_prefill_varlen(
                a=a, b=b, A_log=a_log, dt_bias=dt_bias,
                cu_seqlens=cu, Hk=hq_bind, Hv=hv_bind,
                y=y, lens_host=[length],
                initial_E=None, out_E=e_pool, state_rows=row,
                tail_rows=row, tail_state=cwy_state,
            )
            cwy_state.pos[1:2].copy_(pos_new)
            return o, e_pool[1:2]

        run._prepared_buffers = (e_pool, cwy_state, cu, row, pos_new)
        route.update(
            call="causal_wy_prefill_varlen (SM100 Causal-WY C=64 prefill v2 tcgen05, conv excluded)",
            workspace_bytes=None,
            configuration={
                "chain": "CausalWyStage1Sm100 (fused split + L2norm + WY + compact tail) -> "
                         "CausalWyStage2Sm100 (tcgen05 FP32/BF16 recurrence + E_pool/H_pool/d_buf) -> "
                         "CausalWyStage3Sm100 (persistent 3-CTA/SM tcgen05 Q-norm + M_hat + O)",
                "state_output": "FP32 entry_state E [1, Hv, 128, 128] (exact 0-ULP C=64 boundary state)",
                "slab_L": 32768,
            },
        )
        return run

    plan = _prefill_plan(length, dev)
    sync, split, ops = named[f"{_P}.chunk_synced"], named[f"{_P}.fused_split"], named[f"{_P}.ops"]
    glue = named.get(f"{_P}.native_prefill_glue")
    gate_mod = named.get(f"{_P}.matched_prep_gate")
    ssm_pool = torch.zeros((2, HV, HD, HD), dtype=torch.float32, device=dev)       # row 0 = null, row 1 = this request
    entry_pool = torch.zeros_like(ssm_pool)
    zero_page = torch.zeros((1, HV, HD, HD), dtype=torch.float32, device=dev)
    k_buf = torch.zeros((2, CHUNK, HQ, HD), dtype=torch.bfloat16, device=dev)
    v_buf = torch.zeros((2, CHUNK, HV, HD), dtype=torch.bfloat16, device=dev)
    g_buf = torch.zeros((2, CHUNK, HV), dtype=torch.bfloat16, device=dev)
    b_buf = torch.zeros_like(g_buf)
    pos = torch.zeros(2, dtype=torch.int64, device=dev)
    zero_pos = torch.zeros(1, dtype=torch.int64, device=dev)
    row = plan["row"]
    state_obj = SimpleNamespace(ssm_state=ssm_pool, entry_state=entry_pool, k_buf=k_buf, v_buf=v_buf, g_buf=g_buf, b_buf=b_buf, pos=pos)
    pass_of = torch.tensor([0 if plan["seq_m"] else -1], dtype=torch.int32, device=dev)
    bnd = torch.tensor([plan["boundary"]], dtype=torch.bool, device=dev)
    tail_pool = torch.zeros((2, HV, HD, HD), dtype=torch.float32, device=dev) if plan["cu_tail"] is not None else None

    def _matched_prep(kp, ap, bp):
        if glue is not None:
            kn = glue.l2_normalize(kp)
            fused = gate_mod.maybe_matched_prep_fused_gate(ap, bp, a_log, dt_bias) if gate_mod is not None else None
            if fused is not None:
                return kn, fused[0], fused[1].to(kp.dtype)
            x = ap.float() + dt_bias.float()
            softplus = torch.where(x <= 20.0, torch.log(1.0 + torch.exp(x)), x)
            return kn, -torch.exp(a_log.float()) * softplus, torch.sigmoid(bp.float()).to(kp.dtype)
        return sync.native_matched_prep(kp, ap, bp, a_log, dt_bias)

    def run():
        # fresh row: running + entry state and position are zeroed (NativePagedGDN._prefill_planned / ChunkSyncedGDN._prefill_native)
        if glue is not None:
            glue.zero_rows(state_obj, row)
        else:
            ssm_pool[row] = zero_page
            entry_pool[row] = zero_page
            pos[row] = zero_pos
        qf, kf, vf, ac, bc = split.fused_split_qkvab(y, QKV_SPLIT[0], QKV_SPLIT[2], a, b)
        if qf is None:
            raise Unsupported("fused_split_qkvab declined the post-conv row")
        q, k, v = qf.view(length, HQ, HD), kf.view(length, HQ, HD), vf.view(length, HV, HD)
        h = final = None
        if plan["seq_m"]:
            span = plan["span"]
            kp = k[:span].unsqueeze(0) if k[:span].is_contiguous() else k[:span].contiguous().unsqueeze(0)
            vp = v[:span].unsqueeze(0) if v[:span].is_contiguous() else v[:span].contiguous().unsqueeze(0)
            kn, g_, beta_ = _matched_prep(kp, ac[:span], bc[:span])
            init = entry_pool[row]
            h, final, _ = sync.chunk_boundary_states(None, kn, vp, g_.reshape(1, span, -1), beta_.reshape(1, span, -1), plan["cup"], CHUNK,
                                                     initial_state=init, output_final_state=True, lens=[span],
                                                     cu_fla=plan["cup"] if glue is not None else None)
            final = final.to(torch.float32)
        o = None
        if y.is_cuda and glue is not None and hasattr(glue, "prefill_bf16_single_seq"):
            q4, k4, v4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            o = glue.prefill_bf16_single_seq(
                q4, k4, v4, ac, bc, a_log, dt_bias, state_obj, row, h, final,
                seq_m=plan["seq_m"], span=plan["span"], cu_closed=plan["cu_closed"],
                pos_new=plan["pos"], cu_tail=plan["cu_tail"], tail_idx=plan["tail_idx"],
                tail_pool=tail_pool,
            )
        if o is None and glue is not None and (h is None or (h.is_contiguous() and h.dtype == torch.bfloat16 and final.is_contiguous())):
            pool = glue.build_pool(state_obj, row, h, final, 1, plan["seq_m"], 1 if plan["seq_m"] else 0)
            q4, k4, v4 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0)
            o = glue.cute_prefill_direct(q4, k4, v4, ac, bc, a_log, dt_bias, pool, plan["idx"], plan["cu_seg"])
            if o is None:
                o = ops.gdn_native_core_kernel(q4, k4, v4, ac, bc, a_log, dt_bias, ssm_state=pool,
                                               state_indices=plan["idx"], cu_seqlens=plan["cu_seg"])
            glue.handoff(state_obj, pool, final, row, plan["seg_last"], pass_of, bnd, 1, pos=pos, rows=row, pos_new=plan["pos"])
        elif o is None:
            parts = [zero_page.new_zeros((1, HV, HD, HD)), ssm_pool[row]]
            finals_t = None
            if final is not None:
                finals_t = torch.stack([final[0]], dim=0)
                parts += [h[0, :plan["seq_m"]].to(torch.float32), finals_t.to(torch.bfloat16).to(torch.float32)]
            pool = torch.cat(parts, dim=0)
            o = ops.gdn_native_core_kernel(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), ac, bc, a_log, dt_bias, ssm_state=pool,
                                           state_indices=plan["idx"], cu_seqlens=plan["cu_seg"])
            exits = pool[plan["seg_last"]]
            if finals_t is not None:
                entry_pool[row] = finals_t
                if plan["boundary"]:
                    exits = exits.clone()
                    exits[plan["first"]] = finals_t.to(torch.bfloat16).to(torch.float32)
            ssm_pool[row] = exits
            pos[row] = plan["pos"]
        if plan["tail_rows"].numel():
            k_buf[plan["tail_rows"], plan["tail_cols"]] = k[plan["tail_src"]]
            v_buf[plan["tail_rows"], plan["tail_cols"]] = v[plan["tail_src"]]
            g_buf[plan["tail_rows"], plan["tail_cols"]] = ac[plan["tail_src"]].to(g_buf.dtype)
            b_buf[plan["tail_rows"], plan["tail_cols"]] = bc[plan["tail_src"]].to(b_buf.dtype)
        return o[0], ssm_pool[1:2]
    run._prepared_buffers = (
        ssm_pool, entry_pool, zero_page, k_buf, v_buf, g_buf, b_buf, pos, zero_pos, pass_of, bnd, tail_pool, plan,
    )
    route.update(call="rollout prefill replica (NativePagedGDN._prefill_planned, one fresh sequence, conv excluded)", workspace_bytes=None,
                 configuration={
                     "chain": "fused_split_qkvab -> native_matched_prep -> chunk_boundary_states (5 vendored FLA launches) -> "
                              "gdn_native_prefill_glue/build_pool -> cute_prefill_direct (CuTe gdn_cute_prefill, segments <= 64) -> "
                              "handoff/tail write-back",
                     "state_output": "running state page (what decode continues from); the FP32 entry chain is also written",
                     "host_metadata": "segment grid and index tensors built once at bind (H2D cannot be captured)",
                     "cute_recurrent": "BATCH_INVARIANT_QWEN35_GDN_CUTE_RECURRENT default (on)"})
    return run


def _bind_candidate_decode(case, named, inputs, route):
    import torch
    y, a, b, a_log, dt_bias, state = (inputs[k] for k in ("y", "a", "b", "A_log", "dt_bias", "state"))
    n, dev = y.shape[0], y.device
    cwy_decode = named.get(f"{_P}.causal_wy_decode")
    if cwy_decode is None and y.is_cuda:
        import importlib
        try:
            cwy_decode = importlib.import_module(f"{_P}.causal_wy_decode")
        except ImportError:
            cwy_decode = None
    if (
        y.is_cuda
        and cwy_decode is not None
        and cwy_decode.causal_wy_decode_eligible(
            y, a, b, a_log, dt_bias, e_pool=state, Hk=HQ, Hv=HV
        )
    ):
        e_pool = torch.zeros((n + 1, HV, HD, HD), dtype=torch.float32, device=dev)
        e_pool[1:].copy_(state)
        h0 = state.to(torch.bfloat16).contiguous()
        cwy_state = cwy_decode.CausalWyDecodeState.allocate(
            n + 1, Hk=HQ, Hv=HV, device=dev, e_pool=e_pool
        )
        cwy_state.H_pool[1:].copy_(h0)
        # Staggered chunk positions j = 0..63 exercise real steady-state 1/64 inline j==63
        # commits inside the CUDA Graph while zeroed prefix slots keep O bit-identical to j=0.
        pos_init = torch.zeros(n + 1, dtype=torch.int64, device=dev)
        pos_init[1:] = torch.arange(n, dtype=torch.int64, device=dev) % CHUNK
        cwy_state.pos.copy_(pos_init)
        rows = torch.arange(1, n + 1, dtype=torch.int64, device=dev)
        rows32 = rows.to(torch.int32)

        def run():
            out = cwy_decode.causal_wy_decode_step(
                y, a, b, a_log, dt_bias,
                state=cwy_state, e_pool=e_pool,
                tail_rows=rows, state_rows=rows32,
                pos_table=cwy_state.pos,
                advance_pos=True,
            )
            return (out,)

        def reset():
            e_pool[1:].copy_(state)
            cwy_state.H_pool[1:].copy_(h0)
            cwy_state.pos.copy_(pos_init)
            cwy_state.k_buf.zero_()
            cwy_state.vb_buf.zero_()
            cwy_state.d_buf.zero_()
            cwy_state.T_diag.zero_()
            cwy_state.T_top32.zero_()
            cwy_state.nL_bot.zero_()
            cwy_state.sch16.zero_()
            cwy_state.g_buf.zero_()
            cwy_state.b_buf.zero_()

        reset._reset_state = (e_pool, h0, pos_init, cwy_state, rows, rows32)
        run.reset = reset
        route.update(
            call="causal_wy_decode_step (SM100 Causal-WY C=64 Decode v3.5s + inline j==63 commit, T=1)",
            workspace_bytes=0,
            configuration={
                "chain": "CausalWyDecodeV35Sm100 (Zero-TMEM Warp-MMA + staggered 1/64 inline j==63 commit) "
                         "+ _CausalWyAdvancePosSm100",
                "excluded": "causal_conv1d_update (conv instance), cs_resolve_rows (engine bookkeeping); "
                            "outside-graph resync eliminated (committed inline at j==63)",
                "state": f"FP32 E_pool + BF16 H_pool + compact C=64 Schur state [N+1, {HV}, ...], staggered j=i%64",
                "reset": "restore E_pool[1:], H_pool[1:], pos before each body (cancels in control graph)",
            },
        )
        return run

    split, ops = named[f"{_P}.fused_split_append"], named[f"{_P}.ops"]
    fused_dec = named.get(f"{_P}.cute_decode_fused")
    if fused_dec is None and y.is_cuda:
        import importlib
        try:
            fused_dec = importlib.import_module(f"{_P}.cute_decode_fused")
        except ImportError:
            fused_dec = None
    pool = torch.zeros((n + 1, HV, HD, HD), dtype=torch.float32, device=dev)
    pool[1:].copy_(state)
    rows = torch.arange(1, n + 1, dtype=torch.int64, device=dev)
    rows32 = rows.to(torch.int32)
    pos = torch.zeros(n + 1, dtype=torch.int64, device=dev)
    k_buf = torch.zeros((n + 1, CHUNK, HQ, HD), dtype=torch.bfloat16, device=dev)
    v_buf = torch.zeros((n + 1, CHUNK, HV, HD), dtype=torch.bfloat16, device=dev)
    g_buf = torch.zeros((n + 1, CHUNK, HV), dtype=torch.bfloat16, device=dev)
    b_buf = torch.zeros_like(g_buf)

    def run():
        if y.is_cuda and fused_dec is not None and hasattr(fused_dec, "maybe_cute_decode_fused"):
            out = fused_dec.maybe_cute_decode_fused(
                y, a, b, a_log, dt_bias,
                ssm_state=pool, state_indices=rows32, rows=rows, pos=pos,
                k_buf=k_buf, v_buf=v_buf, g_buf=g_buf, b_buf=b_buf,
            )
            if out is not None:
                return (out,)
        q, k, v, ao, bo = split.split_append(y, a, b, rows, pos, k_buf, v_buf, g_buf, b_buf)
        o = ops.gdn_native_core_kernel(q.unsqueeze(1), k.unsqueeze(1), v.unsqueeze(1), ao, bo, a_log, dt_bias, ssm_state=pool,
                                       state_indices=rows32, cu_seqlens=None)
        return (o[:, 0],)
    reset = lambda: pool[1:].copy_(state)     # restores the in-place state; cancels in the graph difference (reset is in both graphs)
    reset._reset_state = (pool, rows, rows32, pos, k_buf, v_buf, g_buf, b_buf)
    run.reset = reset
    route.update(call="split_append + gdn_native_core_kernel (decode, T=1)", workspace_bytes=0, configuration={
        "chain": "maybe_cute_decode_fused (1-launch SM100 CuTe recurrent + CPR tail append, BV=32/64, 0-ULP)",
        "excluded": "causal_conv1d_update (conv instance), cs_resolve_rows (engine bookkeeping), the 64-token resync (resync instance)",
        "state": "FP32 pool [N+1, 32, 128, 128], rows 1..N; output is the zero-copy view pool[1:]",
        "reset": "pool[1:].copy_(pristine) before each body, inside both graphs of the process (cancels in the difference)"})
    return run


def _bind_candidate_training(variant, case, named, inputs, route, *, hq=HQ, hv=HV, model="qwen35"):
    import torch
    mode = case["mode"]
    y, a, b, a_log, dt_bias = inputs["y"], inputs["a"], inputs["b"], inputs["A_log"], inputs["dt_bias"]
    t, do = y.shape[0], inputs.get("do")
    ops = named[f"{_P}.ops"]
    cu = _cu_seqlens(t, y.device)
    state_mode = "pool" if variant == "pool" else "bf16"
    bwd_mode = "eager" if variant == "eagerbwd" else "fla"
    function = ops._GdnNativeChunkSyncedMixedAutograd
    kd = hq * HD

    def _mixed_views(dmixed):
        return (
            dmixed[:, :kd].view(1, t, hq, HD),
            dmixed[:, kd : 2 * kd].view(1, t, hq, HD),
            dmixed[:, 2 * kd :].view(1, t, hv, HD),
        )

    def _make_ctx():
        ctx = _Ctx()
        ctx.state_mode = state_mode
        ctx.backward_mode = bwd_mode
        return ctx

    def forward(ctx):
        return function.forward(ctx, y, a, b, a_log, dt_bias, hq, hv, cu, CHUNK)

    def backward(ctx):
        with torch.inference_mode(False):
            dmixed, da, db, dal, ddtb = function.backward(ctx, do.view(1, t, hv, HD))[:5]
            dq, dk, dv = _mixed_views(dmixed)
            return dq, dk, dv, da, db, dal, ddtb

    route.update(call="_GdnNativeChunkSyncedMixedAutograd.forward/backward", workspace_bytes=None, configuration={
        "forward": {"default": "causal_wy_prefill_varlen(y=mixed), BF16-snapshot CuTe leaf (state_mode=bf16)",
                    "pool": "FP32 pool leaf (state_mode=pool)",
                    "eagerbwd": "BF16-snapshot leaf"}[variant],
        "backward": ("eager FP32 composition (_eager_native_composition autograd)" if variant == "eagerbwd"
                     else "SM100 CuTe+Triton sm100_gdn_native_mixed_vjp (or FLA fused VJP off-SM100)") if mode in ("B", "F+B") else None,
        "master_params": "A_log, dt_bias FP32", "glue": "zero-copy mixed y (no split)",
        "hq": hq, "hv": hv, "chunk": CHUNK, "model": model})
    if mode == "F_training":
        def run():
            with torch.inference_mode(False):
                return (forward(_make_ctx()),)
        return run
    if mode == "B":
        ctx0 = _make_ctx()
        with torch.inference_mode(False):
            forward(ctx0)                   # saved y, a, b, A_log, dt_bias: shares storage with inputs["y"]

        def run():
            return backward(ctx0)
        run._saved_state = ctx0.saved_tensors
        return run

    def run():
        with torch.inference_mode(False):
            ctx = _make_ctx()
            o = forward(ctx)
            return (o, *backward(ctx))
    return run


def bind_gdn(provider, case, modules, inputs, route):
    """One bound call per (arm, phase, mode). Bodies allocate fresh outputs; the only mutated state is restored by `run.reset`."""
    if case["instance"] not in (*RUNNABLE_INSTANCES, "scan_rollout_tp4", "scan_train"):
        raise Unsupported(f"{case['instance']} is a declaration (reuse / no baseline): no adapter exists")
    named = {m.__name__: m for m in modules}
    base = provider.removesuffix("_twice")
    if base == "fla_gdn":
        return _bind_fla(case, named, inputs, route)
    if base == "vllm_gdn":
        return _bind_vllm(case, named, inputs, route)
    if base == "flash_qla_gdn":
        return _bind_flash_qla(case, named, inputs, route)
    variant = GDN_PROVIDER_VARIANT[base]
    if case["mode"] == "F_inference":
        return (_bind_candidate_decode(case, named, inputs, route) if case["phase"] == "decode"
                else _bind_candidate_prefill(variant, case, named, inputs, route))
    return _bind_candidate_training(variant, case, named, inputs, route)


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    base = provider.removesuffix("_twice")
    ensure_paths(c, provider=base)
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=make_gdn_inputs,
        bind_fn=lambda _idx, d, route: bind_gdn(base, c, modules, d, route),
        mut_key_fn=lambda case, d: d[mutable_key(case)],
        extra_copy_bytes_fn=extra_copy_bytes,
        tag="qwen35_gdn",
        warmup_inference_mode=True,
    )


# --------------------------------------------------------------------------- manifests
# Mid shape, candidate vs itself, the `default` variant. Decode (M = 1) gates the decode cells.
GDN_CONTROLS = tuple(
    {"tag": tag, "control": control, "mode": mode, "instance": instance, "n": n, "phase": phase,
     "cell": {"variant": "default"}}
    for tag, control, mode, instance, n, phase in (
        ("aa", "aa", "F_inference", "scan", 16384, "prefill"), ("aa", "aa", "F+B", "scan", 16384, "prefill"),
        ("2x", "known_2x", "F_inference", "scan", 16384, "prefill"), ("2x", "known_2x", "F+B", "scan", 16384, "prefill"),
        ("aa", "aa", "F_inference", "scan", 1, "decode"), ("2x", "known_2x", "F_inference", "scan", 1, "decode")))


# --------------------------------------------------------------------------- campaign helpers
GDN_BWD_NOTE = ("B / F+B: on SM100 (B200), the candidate routes through `gdn_native_chunk_synced_mixed` + "
                "`sm100_gdn_native_mixed_vjp` (native `cute_bwd/` `tcgen05` + deterministic Triton prep/epilogue VJP) in default mode, "
                "or FLA `chunk_gated_delta_rule_bwd` (off-SM100) / eager FP32 composition (`eagerbwd`). "
                "The baseline is FLA / FlashQLA behind an HF-style adapter.")


def report_describe(instance):
    shape = GDN_SHAPES[instance]
    return f"Hq=Hk=16, Hv=32, K=V=128, C=64; {shape['role']}"


def baseline_blurb(baseline, runs, found, fam):
    """Report sentence naming the baseline program and its version evidence (from the first completed cell's baseline receipt)."""
    import json
    version = "version unknown"
    tl_version = None
    for r in (found or {}).values():
        if r["state"] == "done":
            try:
                rec = json.loads((Path(r["run"]) / "round-000-baseline.json").read_text())
            except (OSError, ValueError):
                continue
            route = rec.get("route", {})
            if baseline == "fla_gdn" and route.get("fla_revision"):
                version = f"{route.get('fla_version')} (git {route['fla_revision'][:8]})"
                break
            if baseline == "flash_qla_gdn" and (route.get("flash_qla_version") or route.get("flash_qla_revision")):
                qrev = (route.get("flash_qla_revision") or GDN_FLASH_QLA_REVISION)[:8]
                version = f"{route.get('flash_qla_version') or '0.1.3'} (git {qrev})"
                tl_version = route.get("tilelang_version")
                break
    if baseline == "fla_gdn":
        return (f"Baseline: {fam['baseline_name']} flash-linear-attention {version} (`fla_gdn`: chunk_gated_delta_rule for prefill / training, "
                "fused_recurrent_gated_delta_rule for decode, FLA-fused gate + beta sigmoid + qk L2norm).")
    if baseline == "flash_qla_gdn":
        tl_note = f", tilelang {tl_version}" if tl_version else ""
        return (f"Baseline: QwenLM/FlashQLA {version}{tl_note} (`flash_qla_gdn`: SM100 TileLang fused chunk_gated_delta_rule "
                "with native GVA + auto_cp + FLA Triton gate/beta fwd/bwd).")
    return ("Baseline: vLLM Triton `fused_sigmoid_gating_delta_rule_update` (`vllm_gdn`; vendored in the repo under "
            "kernels/gdn/fla/fused_sigmoid_gating.py, vLLM 0.28.0 Triton decode path), out-of-place final state.")
