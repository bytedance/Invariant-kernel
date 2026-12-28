# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.5 full-attention family (the 10 gated full-attention layers): FA4-derived phase kernels vs stock FA4 / FlashInfer.

Distinct from the Gemma 4 ``gemma4_attention`` (D=512) and ``gemma4_sliding_attention`` (D=256) families:
Qwen3.5 differs in head_dim 256, BF16 output gate, paged page-64 rollout cache, separate HF ragged training frontend,
FA4-backward reuse, and two decode baselines, so it gets its own family, instances, providers and ids.

Family boundary (what is inside the timed body)
-----------------------------------------------
Inside: the attention core and its output gate, ``BF16(attn * BF16(sigmoid(gate)))``, for BOTH arms. RoPE, q/k RMSNorm and the
q/k/v/o projections are OUTSIDE (separate families; ``modeling_qwen35.py:403-413`` runs norm + RoPE + the packed-stride split
before the core, ``o_proj`` after it). KV-cache updates (``reshape_and_cache_flash``), scheduler metadata (``plan()``), FlashInfer
``plan()`` and FA4 scheduler setup are outside, built in ``prepare``.

* ``rollout`` instance (F_inference). Prefill: ``Qwen35FA4PagedAttention.run`` (``integrations/vllm/backends/qwen35_fa4.py:104-134``)
  for a multi-token request is ONE virtual-split producer launch over the request's full query range (paged KV, page 64,
  ``seqused_k``, bottom-right causal, logical KV origin 0) plus the elementwise ``output_gate`` launch
  (``kernels/qwen35/fa4/runtime.py:317-327``). The benchmark prefill is a *fresh prompt*: query length = KV length = L, the
  current chunk's K/V already in the cache (the frontend contract, ``qwen35_fa4.py:9-13``). A chunk that attends to an existing
  prefix is the same route with used_K > used_Q; it is a P2 extension in the plan (chunked prefill) and is NOT measured here.
  Decode: one batched split producer (``decode.cu`` via ``WarpDecode``) + ordered merge that also applies the gate
  (``runtime.py:329-331``), paged KV, workspace for the per-region partials.
* ``train`` instance (F_training / B / F+B). HF ragged frontend (``integrations/transformers/qwen3_5/attention_fa4.py:29-77``): a virtual-split
  producer launch per sequence on contiguous K/V, the ``output_gate`` epilogue, and a copy of the LSE into ``[T,16]``; the primal
  before the gate is also kept (``return_aux``) for the backward. Backward (``attention_backward.py:21-45``): gate VJP in torch +
  stock FA4 ``_flash_attn_bwd`` (hd256 2CTA SM100, scale 1/16, varlen ``cu_seqlens``, ``deterministic=False``).

The frontends themselves are not driven: ``Qwen35FA4RaggedAttention.run`` raises under CUDA-Graph capture by design
(``attention_fa4.py:33-34``: plan creation, ``indptr.cpu()``), and the vLLM class cannot be imported without vLLM (``backends/
__init__`` imports it; it is not in the benchmark environments). The adapter builds the same ``runtime.Attention`` plans the
frontends build (same arguments, same tensors/strides), outside the timed body, and times the kernel sequence the frontends
launch (plan.run() [+ LSE copy] [+ the same ``gated_attention_vjp``]). The host-only logic (plan cache lookup, bind/release,
metadata extraction) launches nothing and is therefore not part of the GPU time. The route record stores the SHA256 of the mirrored
vLLM frontend source so a change to it is visible.

Baselines (stock, native dispatch, gate applied the way a user of the library would: ``attn * torch.sigmoid(gate)`` inside the
timed body, two elementwise kernels)
* prefill and training forward: ``flash_attn.cute.interface._flash_attn_fwd`` (flash-attn-4 4.0.0b39, hd256 2CTA SM100), varlen
  ``cu_seqlens`` on the flat token stream, scale 1/16, causal. Paged FA4 is not applicable to the rollout prefill: the hd256 kernel
  needs ``page_size == 128`` and no ``seqused_k`` (``interface.py:893-909``), the Qwen cache has 64-token pages.
* decode, primary: FlashInfer ``BatchDecodeWithPagedKVCacheWrapper`` (pinned ``uv.lock`` / ``vllm==0.35.0``, ``flashinfer-python==0.7.6.post1``), NHD page-64
  tuple cache, tensor-core path (GQA 8 > 4), ``plan()`` outside, ``run()`` inside.
* decode, second (informational): FA4 ``_flash_attn_fwd`` with ``page_table`` (page 128, hd256 2CTA paged, no split-KV, one query
  row per head => B x 16 CTA pairs). Possible only because the benchmark requests are equal-length and multiples of 128.
* B is a ``reuse`` declaration: both arms call the same ``gated_attention_vjp`` -> ``_flash_attn_bwd`` program on the same shapes,
  so a ratio would be 1 by construction. F+B measures the forward delta diluted by the shared backward.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

import hashlib
import json
import math

from ._bases import AttentionFamilyBase, Unsupported
from ._input_cache import load_or_build_cell_inputs, resolve_cell_input_cache_dir
from .contract import (CONCURRENCIES, DECODE_CACHE_POLICY, KV_LENGTHS, MODES, PREFILL_LENGTHS, TRAINING_MODES, _MODE_SLUG,
                       positive, resource_estimate, rounds_for)

FAMILY = "attention"
CANDIDATE = "qwen35_attention"
FA4_GATED = "fa4_gated_attention"            # prefill / training forward baseline: stock FA4 + torch gate
FLASHINFER = "flashinfer_decode_gated"       # decode baseline (primary): FlashInfer paged decode + torch gate
FA4_DECODE = "fa4_decode_gated"              # decode baseline (informational): FA4 hd256 paged + torch gate
BASELINES = (FA4_GATED, FLASHINFER, FA4_DECODE)
PROVIDERS = (CANDIDATE, CANDIDATE + "_twice", *BASELINES)
DECODE_BASELINES = (FLASHINFER, FA4_DECODE)
BASELINE_SLUG = {FA4_GATED: "fa4", FLASHINFER: "fi", FA4_DECODE: "fa4pg", CANDIDATE: "self"}
BASELINE_NAME = {FA4_GATED: "stock FA4 (flash-attn-4 4.0.0b39) + torch sigmoid gate",
                 FLASHINFER: "FlashInfer BatchDecodeWithPagedKVCacheWrapper + torch sigmoid gate",
                 FA4_DECODE: "stock FA4 paged hd256 (page 128) + torch sigmoid gate"}

# --------------------------------------------------------------------------- shape constants (sourced in ATTENTION_SHAPES)
Q_HEADS, KV_HEADS, HEAD_DIM = 16, 2, 256
GQA = Q_HEADS // KV_HEADS
SCALE = 1 / 16                       # runtime.py:219,300 and attention_backward.py:41; = 256 ** -0.5 (modeling_qwen35.py:378)
PAGE_SIZE = 64                       # qwen35_fa4.py:24; Qwen35AttentionBackend.get_supported_kernel_block_sizes -> [64]
FA4_PAGE_SIZE = 128                  # sm100_hd256_2cta_fmha_forward.py:66-67 / interface.py:893-909
LAYERS = 10                          # full-attention layers of 40
KV_BYTES_PER_TOKEN_LAYER = 2 * KV_HEADS * HEAD_DIM * 2          # K and V, BF16: 2048 B
KV_BYTES_PER_TOKEN = KV_BYTES_PER_TOKEN_LAYER * LAYERS          # 20 KiB over the 10 layers
# Decode feasibility (plan 2026-11-05, "resource forecast"): one B200 holds ~65-70 GB of weights and 120 MiB of GDN state per
# request; the plan states "only about 40 requests at 128K" fit, i.e. a ~100 GiB KV budget (40 x 2.5 GiB). A decode cell whose
# KV (all 10 layers) + GDN state exceeds it cannot occur in the engine and is a declared not_applicable, not a run.
GDN_STATE_BYTES_PER_REQUEST = 120 << 20
KV_POOL_BUDGET_BYTES = 100 << 30
# Decode cache policy is hot L2 (contract.DECODE_CACHE_POLICY), but the KV of a real decode step is streamed once from HBM per
# layer per step: another layer's 128 MB-class working set always evicts it. A hot replay over ONE small KV copy would instead
# read it from L2 (B=1, 512 tokens = 1 MiB) and measure an engine that does not exist. The cell therefore rotates separately
# allocated, byte-identical KV copies so that the bytes touched between two uses of the same copy are >= 4x the L2
# (reuse distance); one copy suffices once a single copy exceeds that target. L2 is 126 MB on B200 (the measurement records the
# detected size per record); 128 MiB is the planning reference.
L2_REFERENCE_BYTES = 128 << 20
DECODE_ROTATION_FACTOR = 4
DECODE_ROTATION_TARGET_BYTES = DECODE_ROTATION_FACTOR * L2_REFERENCE_BYTES
DECODE_COPY_CAP = 512
DECODE_ROTATION_BYTES = 2 * DECODE_ROTATION_TARGET_BYTES + (64 << 20)    # prepare() budget: copies x KV < 2 x target, + q/gate/out/tables
GEN_CHUNK_TOKENS = 8192              # fixed: part of the definition of the generated byte stream (multiple of 128)
GEN_CHUNK_ELEMENTS = 1 << 24         # fp32 temporary bound of the generator
DIGEST_SAMPLE_BYTES = 2 << 30        # K/V bytes hashed in full below this; above, every stride-th generated chunk (label records it)
FLASHINFER_WORKSPACE_BYTES = 512 << 20
DECODE_WORKSPACE_LIMIT = 3 << 30     # qwen35_attention.QWEN35_ATTENTION_WORKSPACE_BYTES (the production decode workspace)

_V = "src/invariant_kernel/integrations/vllm"
_H = "src/invariant_kernel/integrations/transformers/qwen3_5"
_K = "src/invariant_kernel/kernels"

# Modules pinned per arm (first = reported provider_file). The vLLM frontend is not importable (needs vllm) -> mirrored, hashed in the route.
_RUNTIME = "invariant_kernel.kernels.qwen35.fa4.runtime"
_PHASE = ("invariant_kernel.kernels.qwen35.fa4.gate", "invariant_kernel.kernels.qwen35.fa4.decode",
          "invariant_kernel.kernels.qwen35.fa4.decode_sm100",
          "invariant_kernel.kernels.qwen35.fa4.producer", "invariant_kernel.kernels.common.fa4.block_info",
          "invariant_kernel.kernels.common.fa4.role_barrier", "invariant_kernel.kernels.common.fa4.merge",
          "invariant_kernel.kernels.common.fa4.source_contract")
_CONFIG = "invariant_kernel.kernels.qwen35.attention_config"
_RAGGED = "invariant_kernel.integrations.transformers.qwen3_5.attention_fa4"
_BACKWARD = "invariant_kernel.integrations.transformers.qwen3_5.attention_backward"
_FA4 = "flash_attn.cute.interface"
_FLASHINFER = "flashinfer.decode"
MIRRORED_SOURCES = ("invariant_kernel/integrations/vllm/backends/qwen35_fa4.py",)

_NA_ROLLOUT_TRAIN = ("training modes run the HF ragged frontend on contiguous K/V (instance `train`); the paged page-64 rollout "
                     "route only exists in the vLLM engine, which runs F_inference")
_NA_TRAIN_INFER = ("the HF ragged frontend has no F_inference call site: rollout (F_inference) runs the paged vLLM route "
                   "(instance `rollout`)")
ATTENTION_SHAPES = {
    "rollout": {
        "width": HEAD_DIM, "count": LAYERS, "modes": ("F_inference",),
        "na": {m: _NA_ROLLOUT_TRAIN for m in TRAINING_MODES},
        "sources": [
            f"{_V}/qwen3_5/modeling.py:376-379 (Attention num_heads=16, head_size=256, scale=256**-0.5, num_kv_heads=2)",
            f"{_V}/qwen3_5/modeling.py:403-413 (qkv.split((8192,512,512)); q_gate.view(T,16,512).chunk(2,-1); norm + cached RoPE "
            "OUTSIDE the family; qwen35_gated_attention_core(q, k, v, gate))",
            f"{_V}/backends/qwen35_fa4.py:24,104-134 (page 64; multi-token request = one virtual-split launch over the full query range; "
            "decode = one batched launch)",
            f"{_V}/backends/_triton_base.py:55-60 (split_nhd_kv_cache: kv_cache.transpose(1,2).split(256) = [blocks,64,2,256] K/V views of [blocks,2,64,512])",
            f"{_K}/qwen35/fa4/runtime.py:317-331 (virtual: producer + output_gate; decode: producer + ordered merge incl. gate)",
            f"{_K}/qwen35/fa4/gate.py:35-38 (out = BF16(x * BF16(sigmoid(gate))))",
            f"{_K}/qwen35/attention.py:12-13,25-37 (decode workspace 3 GiB; partials only for the split decode)"]},
    "train": {
        "width": HEAD_DIM, "count": LAYERS, "modes": ("F_training", "B", "F+B"),
        "na": {"F_inference": _NA_TRAIN_INFER},
        "sources": [
            f"{_H}/modeling.py:586-620 (_attention_forward: packed q/k/v, q_norm/k_norm, _TextRope, _RaggedGatedAttention, o_proj)",
            f"{_H}/modeling.py:491-519 (_RaggedGatedAttention: forward saves q,k,v,gate,indptr,ungated,lse; backward = gated_attention_vjp)",
            f"{_H}/attention_fa4.py:29-77 (per-sequence virtual-split Attention on contiguous K/V; ungated primal + lse for the backward)",
            f"{_H}/attention_backward.py:21-45 (gate VJP in torch + native _flash_attn_bwd, softmax_scale 1/16, varlen, deterministic=False)"]},
}
# The cross-regime declarations above also cover the decode phase of `train` (no decode there).


# --------------------------------------------------------------------------- decode matrix helpers
_BASE = AttentionFamilyBase(
    model="qwen35",
    family=FAMILY,
    slug="attn",
    candidate=CANDIDATE,
    shapes=ATTENTION_SHAPES,
    baselines=BASELINES,
    baseline_slug=BASELINE_SLUG,
    head_dim=HEAD_DIM,
    page_size=FA4_PAGE_SIZE,
    kv_bytes_per_token_layer=KV_BYTES_PER_TOKEN_LAYER,
    kv_bytes_per_token_model=KV_BYTES_PER_TOKEN,
    kv_pool_budget_bytes=KV_POOL_BUDGET_BYTES,
    decode_rotation_target_bytes=DECODE_ROTATION_TARGET_BYTES,
    decode_copy_cap=DECODE_COPY_CAP,
    shape_label="attention.ATTENTION_SHAPES (width = head_dim 256)",
    gdn_state_bytes_per_req=GDN_STATE_BYTES_PER_REQUEST,
    prefill_length_divisor=FA4_PAGE_SIZE,
    allow_twice_candidate=True,
)
kv_cache_bytes = _BASE.kv_cache_bytes
engine_kv_bytes = _BASE.engine_kv_bytes
decode_fits = _BASE.fits_kv_budget
decode_copies = _BASE.decode_copies


def decode_infeasible_reason(concurrency, kv_length):
    return (f"{concurrency} requests x {kv_length} KV tokens need {engine_kv_bytes(concurrency, kv_length) / 2**30:.1f} GiB "
            f"(KV 20 KiB/token over {LAYERS} layers + {GDN_STATE_BYTES_PER_REQUEST >> 20} MiB GDN state/request) > the "
            f"{KV_POOL_BUDGET_BYTES >> 30} GiB KV budget of one B200 beside ~65-70 GB of weights (plan 2026-11-05 resource "
            "forecast: ~40 requests at 128K); such a batch cannot exist in the engine")


def output_names_of(phase, mode):
    if phase == "decode" or mode == "F_inference":
        return ("o",)
    return {"F_training": ("o", "lse"), "B": ("dq", "dk", "dv", "dgate"), "F+B": ("o", "dq", "dk", "dv", "dgate")}[mode]


def output_names(case):
    return output_names_of(case["phase"], case.get("mode", "F_inference"))


def allowed_baselines(phase):
    return DECODE_BASELINES if phase == "decode" else (FA4_GATED,)


REUSE_REASON = ("reuse: backward is the gate VJP in torch + stock FA4 `_flash_attn_bwd` (hd256 2CTA, scale 1/16, varlen, "
                "deterministic=False) in BOTH arms (integrations/transformers/qwen3_5/attention_backward.py:21-45 gated_attention_vjp); "
                "the programs are identical, so a ratio would be 1 by construction. Covered by declaration; F+B measures the "
                "forward delta (virtual-split producer + gate vs FA4 + torch gate) diluted by the shared backward")


attention_cell_id = _BASE.cell_id


def _rounds(rows):
    return rounds_for(rows)


def attention_cells(*, phase, mode=None, lengths=None, concurrencies=None, kv_lengths=None, instances=None, baselines=None):
    """Required cells of the attention family.

    F_inference (instance `rollout`): prefill (B=1, L tokens, 10 lengths, baseline stock FA4) and decode (concurrency x KV length,
    two baselines). Training modes (instance `train`): prefill only; B is one `reuse` declaration. An (instance, mode, phase)
    that cannot exist is ONE declaration (scope=all). A decode batch that cannot exist in the engine is one declaration per
    (concurrency, KV length) point (baseline None). Declarations are never dropped silently and never get a manifest.
    """
    if phase not in ("prefill", "decode"):
        raise ValueError("unknown phase")
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    if instances is not None and set(instances) - set(ATTENTION_SHAPES):
        raise ValueError("unknown attention instance")
    if baselines is not None and set(baselines) - set(BASELINES):
        raise ValueError("unknown attention baseline")
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    concurrencies = CONCURRENCIES if concurrencies is None else concurrencies
    kv_lengths = KV_LENGTHS if kv_lengths is None else kv_lengths
    modes = [mode] if mode else [x for x in MODES if phase == "prefill" or x not in TRAINING_MODES]
    for md in modes:
        for name, shape in ATTENTION_SHAPES.items():
            if instances is not None and name not in instances:
                continue
            base = {"family": FAMILY, "model": "qwen35", "phase": phase, "mode": md, "instance": name, "width": shape["width"],
                    "window": None, "priority": "P0", "candidate": CANDIDATE, "resource_review": False}
            first = (lengths[0], 1, None) if phase == "prefill" else (1, concurrencies[0], kv_lengths[0])
            if md not in shape["modes"] or md == "B":
                n, b, kv = first
                reason = shape["na"][md] if md not in shape["modes"] else REUSE_REASON
                cell = {**base, "length": n, "concurrency": b, "kv_length": kv, "rows": b if phase == "decode" else n,
                        "rounds": _rounds(b if phase == "decode" else n), "baseline": None, "support": "not_applicable",
                        "scope": "all", "axis": "all", "na_kind": "no_call_site" if md not in shape["modes"] else "reuse",
                        "reason": f"all {'lengths' if phase == 'prefill' else 'concurrencies x KV lengths'}: {reason}"}
                cell["cell_id"] = attention_cell_id(cell)
                yield cell
                continue
            if phase == "prefill":
                for n in lengths:
                    positive(n, "length")
                    if baselines is not None and FA4_GATED not in baselines:
                        continue
                    cell = {**base, "length": n, "concurrency": 1, "kv_length": None, "rows": n, "rounds": _rounds(n),
                            "baseline": FA4_GATED, "support": "runtime_probe_required"}
                    cell["cell_id"] = attention_cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > (150 << 30)
                    yield cell
                continue
            for b in concurrencies:
                for kv in kv_lengths:
                    positive(b, "concurrency"); positive(kv, "kv_length")
                    point = {**base, "length": 1, "concurrency": b, "kv_length": kv, "rows": b, "rounds": _rounds(b)}
                    if not decode_fits(b, kv):
                        cell = {**point, "baseline": None, "support": "not_applicable", "na_kind": "kv_budget",
                                "reason": decode_infeasible_reason(b, kv)}
                        cell["cell_id"] = attention_cell_id(cell)
                        yield cell
                        continue
                    for baseline in DECODE_BASELINES:
                        if baselines is not None and baseline not in baselines:
                            continue
                        cell = {**point, "baseline": baseline, "support": "runtime_probe_required"}
                        cell["cell_id"] = attention_cell_id(cell)
                        cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > (150 << 30)
                        yield cell


# --------------------------------------------------------------------------- manifest-level checks
def validate_case(c, m):
    """Case-level checks of an attention manifest (called from contract.validate_manifest)."""
    if c.get("mode") == "B":
        raise ValueError("attention B is a reuse declaration: no manifest exists")
    if c["phase"] != "decode" and "kv_length" in c:
        raise ValueError("prefill/training cases have no kv_length (query length = KV length)")
    if c["phase"] == "decode":
        kv = c.get("kv_length")
        if type(kv) is not int or kv < FA4_PAGE_SIZE or kv % FA4_PAGE_SIZE:
            raise ValueError(f"decode needs kv_length, a positive multiple of {FA4_PAGE_SIZE}")
    _BASE.validate_case(c, m, budget_label="KV budget (declared not_applicable in the matrix; no manifest exists)")
    if m["arms"]["candidate"]["provider"] not in (CANDIDATE, CANDIDATE + "_twice"):
        raise ValueError(f"candidate provider {m['arms']['candidate']['provider']!r} is not valid for the attention family")
    if m.get("control", "none") == "none":
        provider = m["arms"]["baseline"]["provider"]
        if provider not in allowed_baselines(c["phase"]):
            raise ValueError(f"baseline {provider!r} is not valid for attention {c['phase']}")


def default_baseline(m):
    """Baseline expected by the generic contract check: the manifest's own, validated in validate_case."""
    return m["arms"]["baseline"]["provider"]


def graph_exact_required(case):
    """Whether every output of the candidate must be Graph/eager byte exact.

    Forward modes (``F_inference``, ``F_training``) remain strictly 0-ULP byte-exact.
    Backward modes (``B``, ``F+B``) call stock FA4 ``_flash_attn_bwd(..., deterministic=False)``:
    since ``flash-attn-4==4.0.0b39`` unified HD256 backward into single-kernel
    ``FlashAttentionBackwardSm100``, ``dQ`` (and GQA ``dK``/``dV``) accumulate via
    non-deterministic FP32 TMA ``reduce_add`` atomics, so full-output Graph/eager exactness
    does not hold across backward outputs. Forward output 0 (``o``) in ``F+B`` remains strictly
    enforced as Graph/eager byte-exact by ``runner.validate_pair`` and ``campaign._measure_fast_arm``.
    """
    return case.get("mode") not in ("B", "F+B")


# --------------------------------------------------------------------------- fidelity (PROPOSAL, calibrate on the pilot)
def output_scale(case):
    """Expected mean |gated output| for q, k, v ~ N(0,1), gate ~ N(0,1), scale 1/16.

    Scores s = q.k/16 ~ N(0,1) iid, so a query attending to n keys has sum w^2 ~ e/n and o ~ N(0, e/n) elementwise (|o| = 0.8 x
    1.65/sqrt(n) on average). Causal prefill/training averages 1/sqrt(i) over i = 1..L to 2/sqrt(L); decode attends to all `kv`.
    The gate multiplies by E sigmoid(g) = 0.5.
    """
    n = case["kv_length"] if case["phase"] == "decode" else case["length"]
    return 0.5 * 0.8 * 1.65 * (1.0 if case["phase"] == "decode" else 2.0) / math.sqrt(n)


def attention_fidelity(case):
    """Declared tolerances. o: MAE <= 8e-3 x mean|o| (a full BF16 ulp, 2^-8 .. 2^-7 relative, on EVERY element; expected flips are
    far rarer, so the limit still catches any real error, which is O(mean|o|)), cosine >= 0.99999. LSE (natural log, FP32;
    values ~ ln(i) + 0.5): MAE <= 1e-4 absolute (exp2 polynomial vs hardware ex2 and different merge order give ~1e-6), cosine
    0.999999. Gradients come through the same FA4 backward from slightly different (O, LSE): MAE <= 2e-2 x the analytic mean|grad|
    (two BF16 roundings), cosine >= 0.9999. Analytic scales for L = causal length (derivation: dq_i ~ 0.9/sqrt(i), dk_j and
    dv_j ~ 2.6/sqrt(j) summed over 8 GQA heads and later queries, dgate ~ 0.2 x |dO.o|): dq 1.5/sqrt(L), dk = dv 4.2/sqrt(L),
    dgate 0.42/sqrt(L) (mean over positions of the 1/sqrt(i) form). Starting limits, calibrated on the first GPU pilot.
    """
    mode, phase = case.get("mode", "F_inference"), case["phase"]
    scale = output_scale(case)
    fidelity = {"mae": 8e-3 * scale, "cosine": 0.99999}
    if phase == "decode" or mode == "F_inference":
        return fidelity
    length = case["length"]
    fidelity["output_mae"], fidelity["output_cosine"] = {}, {}
    if mode == "F_training":
        fidelity["output_mae"] = {"o": 8e-3 * scale, "lse": 1e-4}
        fidelity["output_cosine"] = {"lse": 0.999999}
    if mode in ("B", "F+B"):
        root = math.sqrt(length)
        fidelity["output_mae"].update(dq=2e-2 * 1.5 / root, dk=2e-2 * 4.2 / root, dv=2e-2 * 4.2 / root, dgate=2e-2 * 0.42 / root)
        fidelity["output_cosine"].update(dq=0.9999, dk=0.9999, dv=0.9999, dgate=0.9999)
    return fidelity


# --------------------------------------------------------------------------- output ABI and resources
def expected_outputs(case, provider=None):
    t = case["concurrency"] if case["phase"] == "decode" else case["length"]
    shapes = {"o": [t, Q_HEADS, HEAD_DIM], "lse": [t, Q_HEADS], "dq": [t, Q_HEADS, HEAD_DIM], "dk": [t, KV_HEADS, HEAD_DIM],
              "dv": [t, KV_HEADS, HEAD_DIM], "dgate": [t, Q_HEADS, HEAD_DIM]}
    return [{"shape": shapes[n], "dtype": "torch.float32" if n == "lse" else "torch.bfloat16"} for n in output_names(case)]


def resource_parts(cell, dims=None):
    """Single invocation lower bound (no workspace claim beyond the declared decode partials)."""
    mode = cell.get("mode", "F_inference")
    if cell["phase"] == "decode":
        b, kv = cell["concurrency"], cell["kv_length"]
        regions = -(-kv // 512)
        return {"kv_cache": kv_cache_bytes(b, kv), "page_table": b * (kv // PAGE_SIZE) * 4,
                "q_gate_out": 3 * b * Q_HEADS * HEAD_DIM * 2, "split_partials": regions * b * Q_HEADS * 257 * 4}
    t = cell["length"]
    act = t * Q_HEADS * HEAD_DIM * 2
    parts = {"q_gate_out": 3 * act, "k_v": 2 * t * KV_HEADS * HEAD_DIM * 2, "lse": t * Q_HEADS * 4}
    if mode != "F_inference":
        parts["ungated_primal"] = act
    if mode == "F+B":
        parts.update(d_out=act, dq=act, dgate=act, dk_dv=2 * t * KV_HEADS * HEAD_DIM * 2,
                     fp32_vjp_temporaries=8 * act)      # sigmoid, grad_output, ungated upcasts and the products
    return parts


def decode_extra(cell):
    return decode_copies(cell["concurrency"], cell["kv_length"]) if cell["phase"] == "decode" else 1


# --------------------------------------------------------------------------- provider modules
def provider_modules(provider, case):
    """Modules whose files must all be pinned; the first is the reported provider_file. Missing phase/mode/instance = union."""
    mode = case.get("mode", "F_inference")
    phase = case.get("phase")
    provider = provider.removesuffix("_twice")
    if provider == CANDIDATE:
        modules = [_RUNTIME, *_PHASE, _CONFIG]
        if mode != "F_inference" or case.get("instance") == "train":
            modules.append(_RAGGED)                     # the HF frontend whose plan construction the adapter mirrors
        if mode in ("B", "F+B"):
            modules.append(_BACKWARD)
        return tuple(modules)
    if provider == FA4_GATED:
        return (_FA4, _BACKWARD) if mode in ("B", "F+B") else (_FA4,)
    if provider == FLASHINFER:
        return (_FLASHINFER,)
    if provider == FA4_DECODE:
        return (_FA4,)
    raise KeyError(provider)


# --------------------------------------------------------------------------- deterministic inputs (device generation)
def _generator(torch, device, seed):
    return torch.Generator(device=device).manual_seed(seed)


def randn_bf16(torch, shape, generator, device):
    """N(0,1) BF16 tensor, filled in fixed row chunks (GEN_CHUNK_ELEMENTS) from an FP32 draw: bounds the temporary and fixes the stream."""
    out = torch.empty(shape, dtype=torch.bfloat16, device=device)
    flat = out.view(shape[0], -1)
    rows = max(1, GEN_CHUNK_ELEMENTS // flat.shape[1])
    for start in range(0, shape[0], rows):
        stop = min(start + rows, shape[0])
        flat[start:stop] = torch.randn((stop - start, flat.shape[1]), generator=generator, device=device,
                                       dtype=torch.float32).to(torch.bfloat16)
    return out


def kv_chunks(torch, tokens, seed, device):
    """Yield (token start, K [n,2,256], V [n,2,256]) in GEN_CHUNK_TOKENS chunks; K then V drawn per chunk from one stream."""
    generator = _generator(torch, device, seed + 1)
    for start in range(0, tokens, GEN_CHUNK_TOKENS):
        n = min(GEN_CHUNK_TOKENS, tokens - start)
        yield start, randn_bf16(torch, (n, KV_HEADS, HEAD_DIM), generator, device), randn_bf16(torch, (n, KV_HEADS, HEAD_DIM), generator, device)


def _hash_tensor(torch, h, tensor):
    flat = tensor.detach().contiguous().view(torch.uint8).reshape(-1)
    for offset in range(0, flat.numel(), 1 << 22):
        h.update(flat[offset:offset + (1 << 22)].cpu().numpy().tobytes())


def case_tokens(case):
    """(query tokens, KV tokens in total across requests)."""
    if case["phase"] == "decode":
        return case["concurrency"], case["concurrency"] * case["kv_length"]
    return case["length"], case["length"]


def logical_inputs(torch, case, seed, device):
    """Arm-independent logical tensors: q, gate, (dO) and the generator of K/V chunks, plus the stream digest function.

    Returns (tensors, fill, digest): `fill(sink)` feeds each K/V chunk to `sink(start, k, v)` in generation order and returns the
    SHA256 label of what both arms consumed (q, gate, dO fully; K/V fully below DIGEST_SAMPLE_BYTES, else every stride-th chunk).
    """
    queries, kv_tokens = case_tokens(case)
    generator = _generator(torch, device, seed)
    tensors = {"q": randn_bf16(torch, (queries, Q_HEADS, HEAD_DIM), generator, device),
               "gate": randn_bf16(torch, (queries, Q_HEADS, HEAD_DIM), generator, device)}
    if case.get("mode") in ("B", "F+B"):
        tensors["do"] = randn_bf16(torch, (queries, Q_HEADS, HEAD_DIM), generator, device)
    total = kv_tokens * KV_BYTES_PER_TOKEN_LAYER
    stride = max(1, -(-total // DIGEST_SAMPLE_BYTES))

    def fill(sink):
        h = hashlib.sha256()
        h.update(json.dumps({"case": [case["phase"], case.get("mode"), case["length"], case["concurrency"], case.get("kv_length")],
                             "seed": seed, "chunk_tokens": GEN_CHUNK_TOKENS, "kv_hash_stride": stride,
                             "shapes": {k: list(v.shape) for k, v in tensors.items()}}, sort_keys=True).encode())
        for name in sorted(tensors):
            _hash_tensor(torch, h, tensors[name])
        for index, (start, k, v) in enumerate(kv_chunks(torch, kv_tokens, seed, device)):
            sink(start, k, v)
            if index % stride == 0:
                _hash_tensor(torch, h, k)
                _hash_tensor(torch, h, v)
        return h.hexdigest()

    return tensors, fill


def page_table(batch, kv_length, page):
    """Identity page table: request r owns physical pages [r * n, (r + 1) * n) (a freshly populated engine)."""
    import torch
    n = kv_length // page
    return torch.arange(batch * n, dtype=torch.int32).view(batch, n)


_MAX_ATTN_CACHE_BYTES = 8 << 30


def _logical_host_digest(torch, case, seed, host):
    """Exact SHA-256 matching `logical_inputs` over arm-independent host tensors `{q, gate, (do), k, v}`."""
    queries, kv_tokens = case_tokens(case)
    del queries
    total = kv_tokens * KV_BYTES_PER_TOKEN_LAYER
    stride = max(1, -(-total // DIGEST_SAMPLE_BYTES))
    tensor_keys = sorted(k for k in host if k not in ("k", "v"))
    h = hashlib.sha256()
    h.update(json.dumps({"case": [case["phase"], case.get("mode"), case["length"], case["concurrency"], case.get("kv_length")],
                         "seed": seed, "chunk_tokens": GEN_CHUNK_TOKENS, "kv_hash_stride": stride,
                         "shapes": {k: list(host[k].shape) for k in tensor_keys}}, sort_keys=True).encode())
    for name in tensor_keys:
        _hash_tensor(torch, h, host[name])
    k_all, v_all = host["k"], host["v"]
    for index, start in enumerate(range(0, kv_tokens, GEN_CHUNK_TOKENS)):
        if index % stride == 0:
            n = min(GEN_CHUNK_TOKENS, kv_tokens - start)
            _hash_tensor(torch, h, k_all[start:start + n])
            _hash_tensor(torch, h, v_all[start:start + n])
    return h.hexdigest()


def _build_logical_host(torch, case, seed):
    """Arm-independent logical host tensors `{q, gate, (do), k, v}` matching `logical_inputs(..., 'cpu')` bit-for-bit."""
    queries, kv_tokens = case_tokens(case)
    generator = _generator(torch, "cpu", seed)
    host = {
        "q": randn_bf16(torch, (queries, Q_HEADS, HEAD_DIM), generator, "cpu"),
        "gate": randn_bf16(torch, (queries, Q_HEADS, HEAD_DIM), generator, "cpu"),
    }
    if case.get("mode") in ("B", "F+B"):
        host["do"] = randn_bf16(torch, (queries, Q_HEADS, HEAD_DIM), generator, "cpu")
    k = torch.empty((kv_tokens, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16)
    v = torch.empty_like(k)
    for start, kc, vc in kv_chunks(torch, kv_tokens, seed, "cpu"):
        k[start:start + kc.shape[0]] = kc
        v[start:start + vc.shape[0]] = vc
    host["k"], host["v"] = k, v
    return host


def _fill_from_cached_host(torch, case, provider, host, device):
    """Stream cached host `{q, gate, (do), k, v}` into the arm's native physical layout on `device`."""
    queries, kv_tokens = case_tokens(case)
    decode = case["phase"] == "decode"
    inputs = {k: v.to(device) for k, v in host.items() if k not in ("k", "v")}
    k_host, v_host = host["k"], host["v"]
    if provider == CANDIDATE and (decode or case["instance"] == "rollout"):
        pages = kv_tokens // PAGE_SIZE
        cache = torch.empty((pages, KV_HEADS, PAGE_SIZE, 2 * HEAD_DIM), dtype=torch.bfloat16, device=device)
        for start in range(0, kv_tokens, GEN_CHUNK_TOKENS):
            n_tok = min(GEN_CHUNK_TOKENS, kv_tokens - start)
            p0, n = start // PAGE_SIZE, n_tok // PAGE_SIZE
            kc = k_host[start:start + n_tok].to(device)
            vc = v_host[start:start + n_tok].to(device)
            cache[p0:p0 + n, :, :, :HEAD_DIM] = kc.view(n, PAGE_SIZE, KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
            cache[p0:p0 + n, :, :, HEAD_DIM:] = vc.view(n, PAGE_SIZE, KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        inputs.update(cache=cache, table=page_table(case["concurrency"], case["kv_length"] if decode else case["length"],
                                                    PAGE_SIZE).to(device),
                      used=torch.full((case["concurrency"],), case["kv_length"] if decode else case["length"], dtype=torch.int32,
                                      device=device))
    elif decode:
        page = PAGE_SIZE if provider == FLASHINFER else FA4_PAGE_SIZE
        pages = kv_tokens // page
        k_cache = torch.empty((pages, page, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        v_cache = torch.empty_like(k_cache)
        for start in range(0, kv_tokens, GEN_CHUNK_TOKENS):
            n_tok = min(GEN_CHUNK_TOKENS, kv_tokens - start)
            p0, n = start // page, n_tok // page
            k_cache[p0:p0 + n] = k_host[start:start + n_tok].to(device).view(n, page, KV_HEADS, HEAD_DIM)
            v_cache[p0:p0 + n] = v_host[start:start + n_tok].to(device).view(n, page, KV_HEADS, HEAD_DIM)
        inputs.update(k_cache=k_cache, v_cache=v_cache,
                      table=page_table(case["concurrency"], case["kv_length"], page).to(device))
    else:
        inputs.update(k=k_host.to(device), v=v_host.to(device),
                      indptr=torch.tensor([0, queries], dtype=torch.int32, device=device))
    return inputs


# --------------------------------------------------------------------------- arm layouts
def build_arm_inputs(torch, case, provider, seed, device):
    """Device tensors in the arm's native layout, from the arm-independent stream. Returns (inputs, input_digest)."""
    provider = provider.removesuffix("_twice")
    queries, kv_tokens = case_tokens(case)
    decode = case["phase"] == "decode"
    q_mult = 3 if case.get("mode") in ("B", "F+B") else 2
    total_logical_bytes = q_mult * queries * Q_HEADS * HEAD_DIM * 2 + kv_tokens * KV_BYTES_PER_TOKEN_LAYER
    if resolve_cell_input_cache_dir() is not None and total_logical_bytes <= _MAX_ATTN_CACHE_BYTES:
        cache_case = {
            "phase": case["phase"],
            "mode": case.get("mode", "F_inference"),
            "length": case["length"],
            "concurrency": case["concurrency"],
            "kv_length": case.get("kv_length"),
        }
        host, digest = load_or_build_cell_inputs(
            cache_case,
            seed,
            lambda: _build_logical_host(torch, case, seed),
            tag=("qwen35_attn", GEN_CHUNK_TOKENS, DIGEST_SAMPLE_BYTES),
            max_bytes=_MAX_ATTN_CACHE_BYTES,
            digest_fn=lambda h: _logical_host_digest(torch, case, seed, h),
        )
        return _fill_from_cached_host(torch, case, provider, host, device), digest
    tensors, fill = logical_inputs(torch, case, seed, device)
    inputs = dict(tensors)
    if provider == CANDIDATE and (decode or case["instance"] == "rollout"):
        pages = kv_tokens // PAGE_SIZE
        cache = torch.empty((pages, KV_HEADS, PAGE_SIZE, 2 * HEAD_DIM), dtype=torch.bfloat16, device=device)   # [blocks, 2, 64, K|V]

        def sink(start, k, v):
            p0, n = start // PAGE_SIZE, k.shape[0] // PAGE_SIZE
            cache[p0:p0 + n, :, :, :HEAD_DIM] = k.view(n, PAGE_SIZE, KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
            cache[p0:p0 + n, :, :, HEAD_DIM:] = v.view(n, PAGE_SIZE, KV_HEADS, HEAD_DIM).permute(0, 2, 1, 3)
        digest = fill(sink)
        inputs.update(cache=cache, table=page_table(case["concurrency"], case["kv_length"] if decode else case["length"],
                                                    PAGE_SIZE).to(device),
                      used=torch.full((case["concurrency"],), case["kv_length"] if decode else case["length"], dtype=torch.int32,
                                      device=device))
    elif decode:
        page = PAGE_SIZE if provider == FLASHINFER else FA4_PAGE_SIZE
        pages = kv_tokens // page
        k_cache = torch.empty((pages, page, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        v_cache = torch.empty_like(k_cache)

        def sink(start, k, v):
            p0, n = start // page, k.shape[0] // page
            k_cache[p0:p0 + n] = k.view(n, page, KV_HEADS, HEAD_DIM)
            v_cache[p0:p0 + n] = v.view(n, page, KV_HEADS, HEAD_DIM)
        digest = fill(sink)
        inputs.update(k_cache=k_cache, v_cache=v_cache,
                      table=page_table(case["concurrency"], case["kv_length"], page).to(device))
    else:
        k = torch.empty((kv_tokens, KV_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=device)
        v = torch.empty_like(k)

        def sink(start, kc, vc):
            k[start:start + kc.shape[0]] = kc
            v[start:start + vc.shape[0]] = vc
        digest = fill(sink)
        inputs.update(k=k, v=v, indptr=torch.tensor([0, queries], dtype=torch.int32, device=device))
    return inputs, digest


def clone_inputs(inputs):
    return {name: tensor.clone() for name, tensor in inputs.items()}


def input_bytes(inputs):
    return sum(t.numel() * t.element_size() for t in inputs.values())


# --------------------------------------------------------------------------- adapters
def _named(modules):
    return {getattr(m, "__name__", f"module{i}"): m for i, m in enumerate(modules)}


def _mirrored_hashes(runtime_module):
    """SHA256 of the mirrored (not importable) vLLM frontend source, found next to the runtime package."""
    from pathlib import Path
    from .contract import sha256
    if getattr(runtime_module, "__file__", None) is None:
        return {}
    root = Path(runtime_module.__file__).resolve().parents[2]
    out = {}
    for rel in MIRRORED_SOURCES:
        path = root / "integrations" / "vllm" / "backends" / Path(rel).name
        out[str(rel)] = sha256(path) if path.is_file() else None
    return out


def _check_abi(function, required, label):
    import inspect
    missing = set(required) - set(inspect.signature(function).parameters)
    if missing:
        raise Unsupported(f"{label} ABI differs from the pinned adapter (missing {sorted(missing)})")


def bind_candidate(case, named, inputs, route, shared):
    """Candidate: the runtime.Attention plans the frontends build, run in the order the frontends launch."""
    import torch
    rt, config_module = named[_RUNTIME], named[_CONFIG]
    config = rt.Config(region_size=config_module.QWEN35_ATTENTION_REGION)
    q, gate = inputs["q"], inputs["gate"]
    mode, phase = case.get("mode", "F_inference"), case["phase"]
    if phase == "decode" or case["instance"] == "rollout":
        b, tokens = (case["concurrency"], case["kv_length"]) if phase == "decode" else (1, case["length"])
        key_cache, value_cache = inputs["cache"].transpose(1, 2).split(HEAD_DIM, dim=-1)     # backends/qwen35.py:253-293
        out = torch.empty_like(q)
        if phase == "decode":
            needed = rt.workspace_size_bytes(b, 1, tokens, config.region_size)
            if shared.get("workspace") is None or shared["workspace"].numel() < needed:
                shared["workspace"] = torch.empty(needed, dtype=torch.uint8, device=q.device)
            workspace = shared["workspace"]
            plan = rt.Attention(q.view(b, 1, Q_HEADS, HEAD_DIM), key_cache, value_cache, gate=gate.view(b, 1, Q_HEADS, HEAD_DIM),
                                output=out.view(b, 1, Q_HEADS, HEAD_DIM), config=config, page_table=inputs["table"],
                                seqused_k=inputs["used"], kv_capacity=tokens, workspace=workspace,
                                workspace_limit_bytes=workspace.numel())
            route.update(call="Attention.run (split producer decode.cu + ordered merge incl. gate)", workspace_bytes=plan.workspace_bytes)
        else:
            plan = rt.Attention(q.unsqueeze(0), key_cache, value_cache, gate=gate.unsqueeze(0), output=out.unsqueeze(0),
                                config=config, page_table=inputs["table"], seqused_k=inputs["used"], kv_capacity=tokens,
                                workspace=None, workspace_limit_bytes=1 << 20)
            route.update(call="Attention.run (virtual-split producer + output_gate epilogue)", workspace_bytes=plan.workspace_bytes)

        def run():
            plan.run()
            return (out,)
        run._prepared_buffers = (out,)
        route["configuration"] = {
            "route": plan.route, "region_size": config.region_size, "tile_m": config.tile_m, "tile_n": config.tile_n,
            "page_size": PAGE_SIZE, "kv_capacity": tokens, "batch": b, "gate": "fused (merge/epilogue), BF16(attn * BF16(sigmoid(gate)))",
            "kv_layout": "[blocks, 2, 64, K256|V256] cache, K/V = cache.transpose(1,2).split(256) views",
            "page_table": "identity (request r owns pages [r*n, (r+1)*n))",
            "lse": "stored by the kernel (lse_rows); not an output",
            "capacity_note": "graph capacity = the cell's KV length; the engine's graph uses max_model_len (4K-24K in the launch script)",
            "mirrored_sources": _mirrored_hashes(rt)}
        return run
    # train instance (HF ragged frontend, contiguous K/V)
    k, v, l = inputs["k"], inputs["v"], case["length"]
    out, ungated = torch.empty_like(q), torch.empty_like(q)
    plan = rt.Attention(q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), gate=gate.unsqueeze(0), output=out.unsqueeze(0),
                        ungated=ungated.unsqueeze(0), config=config, route="virtual")
    vjp = named[_BACKWARD].gated_attention_vjp if mode in ("B", "F+B") else None
    if mode == "B":
        _, state0 = plan.run()
        lse0 = state0[0].mT
        run = lambda: vjp(q, k, v, gate, inputs["indptr"], ungated, lse0, inputs["do"], max_seqlen=l,
                          needs=(True, True, True, True))
        run._saved_state = (ungated, lse0)
    else:
        def run():
            _, state = plan.run()
            lse_t = state[0].mT
            if mode == "F_training":
                return out, lse_t
            dq, dk, dv, dgate = vjp(q, k, v, gate, inputs["indptr"], ungated, lse_t, inputs["do"], max_seqlen=l,
                                    needs=(True, True, True, True))
            return out, dq, dk, dv, dgate
        run._prepared_buffers = (out, ungated)
    route.update(call=("gated_attention_vjp" if mode == "B"
                       else "Attention.run (virtual-split producer + output_gate)" + (" + gated_attention_vjp" if vjp else "")),
                 workspace_bytes=plan.workspace_bytes)
    route["configuration"] = {
        "route": plan.route, "region_size": config.region_size, "frontend": "Qwen35FA4RaggedAttention.run body (plan built outside the timed body)",
        "return_aux": "ungated primal written by the producer, gate epilogue reads it", "lse": "natural log FP32 [T,16] (direct view of plan.lse_rows)",
        "backward": ("gated_attention_vjp: fused Triton gate VJP + _flash_attn_bwd (softmax_scale 1/16, varlen, deterministic=False)"
                     if vjp else None), "mirrored_from": _RAGGED}
    return run


def _gate(output, gate):
    import torch
    return output * torch.sigmoid(gate)       # what a library user writes: two elementwise kernels, BF16 in / BF16 out


def bind_fa4(case, named, inputs, route, shared):
    """Stock FA4: prefill / training forward (varlen cu_seqlens, flat tokens) and the paged hd256 decode (informational baseline)."""
    import torch
    fa = named[_FA4]
    _check_abi(fa._flash_attn_fwd, {"q", "k", "v", "cu_seqlens_q", "cu_seqlens_k", "max_seqlen_q", "max_seqlen_k", "page_table",
                                    "softmax_scale", "causal", "return_lse"}, "FA4 _flash_attn_fwd")
    q, gate = inputs["q"], inputs["gate"]
    mode, phase = case.get("mode", "F_inference"), case["phase"]
    route.update(workspace_bytes=None)
    if phase == "decode":
        b, tokens = case["concurrency"], case["kv_length"]
        k_cache, v_cache, table = inputs["k_cache"], inputs["v_cache"], inputs["table"]
        query = q.view(b, 1, Q_HEADS, HEAD_DIM)

        def run():
            out, *_ = fa._flash_attn_fwd(query, k_cache, v_cache, page_table=table, softmax_scale=SCALE, causal=True,
                                         max_seqlen_k=tokens, return_lse=False)
            return (_gate(out.view(b, Q_HEADS, HEAD_DIM), gate),)
        route.update(call="_flash_attn_fwd(page_table, page 128) + torch sigmoid * mul",
                     configuration={"page_size": FA4_PAGE_SIZE, "max_seqlen_k": tokens, "num_splits": 1, "pack_gqa": "off (hd256)",
                                    "gate": "torch.sigmoid(gate) then mul, inside the timed body",
                                    "limits": "hd256 paged: page 128, no seqused_k, no split-KV (interface.py:893-909)"})
        return run
    k, v, l, cu = inputs["k"], inputs["v"], case["length"], inputs["indptr"]
    want_lse = mode != "F_inference"
    vjp = named[_BACKWARD].gated_attention_vjp if mode in ("B", "F+B") else None

    def forward():
        return fa._flash_attn_fwd(q, k, v, cu_seqlens_q=cu, cu_seqlens_k=cu, max_seqlen_q=l, max_seqlen_k=l, softmax_scale=SCALE,
                                  causal=True, return_lse=want_lse)

    if mode == "B":
        ungated0, lse0, *_ = forward()
        lse_t0 = lse0.transpose(0, 1)
        run = lambda: vjp(q, k, v, gate, cu, ungated0, lse_t0, inputs["do"], max_seqlen=l, needs=(True, True, True, True))
        run._saved_state = (ungated0, lse_t0)
    else:
        def run():
            ungated, lse, *_ = forward()
            gated = _gate(ungated, gate)
            if mode == "F_inference":
                return (gated,)
            lse_t = lse.transpose(0, 1)                                         # FA4 lse is [H, T]; the family ABI is [T, H]
            if mode == "F_training":
                return gated, lse_t
            dq, dk, dv, dgate = vjp(q, k, v, gate, cu, ungated, lse_t, inputs["do"], max_seqlen=l, needs=(True, True, True, True))
            return gated, dq, dk, dv, dgate
    route.update(call=("gated_attention_vjp" if mode == "B"
                       else "_flash_attn_fwd(varlen cu_seqlens) + torch sigmoid * mul" + (" + gated_attention_vjp" if vjp else "")),
                 configuration={"varlen": "flat [T,16,256] with cu_seqlens [0, L]", "return_lse": want_lse, "pack_gqa": "off (hd256)",
                                "gate": "torch.sigmoid(gate) then mul, inside the timed body",
                                "backward": "the same gated_attention_vjp as the candidate arm" if vjp else None})
    return run


def bind_flashinfer(case, named, inputs, route, shared):
    """FlashInfer paged decode: one wrapper planned outside the timed body (the page table is identical for every KV copy)."""
    import torch
    module = named[_FLASHINFER]
    b, kv = case["concurrency"], case["kv_length"]
    q, gate = inputs["q"], inputs["gate"]
    k_cache, v_cache = inputs["k_cache"], inputs["v_cache"]
    wrapper = shared.get("wrapper")
    if wrapper is None:
        workspace = torch.empty(FLASHINFER_WORKSPACE_BYTES, dtype=torch.uint8, device=q.device)
        # vLLM's FlashInfer backend enables tensor cores when the GQA group exceeds 4 (here 8).
        wrapper = module.BatchDecodeWithPagedKVCacheWrapper(workspace, kv_layout="NHD", use_tensor_cores=GQA > 4)
        pages = kv // PAGE_SIZE
        wrapper.plan(torch.arange(b + 1, dtype=torch.int32) * pages, torch.arange(b * pages, dtype=torch.int32),
                     torch.full((b,), PAGE_SIZE, dtype=torch.int32), Q_HEADS, KV_HEADS, HEAD_DIM, PAGE_SIZE,
                     pos_encoding_mode="NONE", q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
                     o_data_type=torch.bfloat16, sm_scale=SCALE)
        shared["wrapper"] = wrapper
        route.update(call="BatchDecodeWithPagedKVCacheWrapper.run + torch sigmoid * mul", workspace_bytes=FLASHINFER_WORKSPACE_BYTES)
        route["configuration"] = {
            "flashinfer": getattr(getattr(module, "__spec__", None), "name", None), "kv_layout": "NHD", "page_size": PAGE_SIZE,
            "use_tensor_cores": GQA > 4, "backend": getattr(wrapper, "_backend", None), "split_kv": "native dynamic (no fixed_split_size)",
            "plan": "outside the timed body; run() inside", "gate": "torch.sigmoid(gate) then mul, inside the timed body",
            "kv_cache": "separate contiguous K and V tuples [pages,64,2,256]"}

    def run():
        out = wrapper.run(q, (k_cache, v_cache))
        return (_gate(out, gate),)
    return run


def bind(provider, case, named, inputs, route, shared):
    provider = provider.removesuffix("_twice")
    if provider == CANDIDATE:
        return bind_candidate(case, named, inputs, route, shared)
    if provider == FA4_GATED or provider == FA4_DECODE:
        return bind_fa4(case, named, inputs, route, shared)
    if provider == FLASHINFER:
        return bind_flashinfer(case, named, inputs, route, shared)
    raise KeyError(provider)


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared, device="cuda"):
    """Build the arm's inputs, rotated copies and bound calls (called from adapters.prepare, after the pin check)."""
    import torch
    case, seed = manifest["case"], manifest["seed"]
    named = _named(modules)
    route = {"provider": provider, "call": None, "configuration": {}, "workspace_bytes": None}
    inputs0, input_digest = build_arm_inputs(torch, case, provider, seed, device)
    copy_bytes = input_bytes(inputs0)
    copies = max(1, min(copies, rotation_bytes // max(copy_bytes, 1)))
    devices, bound, shared = [inputs0], [], {}
    for index in range(copies):
        inputs = inputs0 if index == 0 else clone_inputs(inputs0)
        if index:
            devices.append(inputs)
        bound.append(bind(provider, case, named, inputs, route, shared))
    route["input_copies"] = copies
    route["copy_bytes"] = copy_bytes
    if case["phase"] == "decode":
        route["kv_rotation"] = {"kv_bytes_per_copy": kv_cache_bytes(case["concurrency"], case["kv_length"]), "copies": copies,
                                "reuse_distance_bytes_min": (copies - 1) * kv_cache_bytes(case["concurrency"], case["kv_length"]),
                                "target_bytes": DECODE_ROTATION_TARGET_BYTES, "cache_policy": DECODE_CACHE_POLICY}
    # Touch every copy eagerly so no compile / JIT / autotune can happen inside Graph capture.
    with torch.inference_mode():
        for run in bound:
            run()
    if str(device).startswith("cuda"):
        torch.cuda.synchronize()
    if repeat > 1:
        route.update(provider=manifest["arms"][arm]["provider"], control_repeat=repeat)
    saved_states = [getattr(run, "_saved_state", None) for run in bound]
    prep_buffers = [getattr(run, "_prepared_buffers", None) for run in bound]
    workspaces = list(shared.values()) or None
    return Prepared(
        bound[0], devices[0], devices[0]["q"], route, source, input_digest,
        runs=bound, mutable_inputs=[d["q"] for d in devices], repeat=repeat,
        all_inputs=devices,
        saved_state=saved_states[0] if any(s is not None for s in saved_states) else None,
        saved_states=saved_states if any(s is not None for s in saved_states) else None,
        workspaces=workspaces,
        prepared_buffers=prep_buffers if any(b is not None for b in prep_buffers) else None,
    )


# --------------------------------------------------------------------------- manifests, controls
# Decode controls are B = 1 at one KV length, hot L2 + rotated KV.
CONTROLS = tuple(
    {"tag": tag, "control": control, "mode": mode, "instance": instance, "n": n, "phase": phase,
     "cell": {"kv_length": kv}}
    for tag, control, mode, instance, n, phase, kv in (
        ("aa", "aa", "F_inference", "rollout", 16384, "prefill", None), ("aa", "aa", "F+B", "train", 16384, "prefill", None),
        ("2x", "known_2x", "F_inference", "rollout", 16384, "prefill", None), ("2x", "known_2x", "F+B", "train", 16384, "prefill", None),
        ("aa", "aa", "F_inference", "rollout", 1, "decode", 8192), ("2x", "known_2x", "F_inference", "rollout", 1, "decode", 8192)))


def timeout_s(cell):
    if cell["phase"] == "prefill" and cell["length"] >= 131072 and cell["mode"] in ("B", "F+B"):
        return 3600
    return 1800 if cell["phase"] == "prefill" and cell["length"] >= 65536 else 600


def template(*, mode=None, instance=None, baseline=None, model="qwen35"):
    from .__main__ import skeleton
    instance = instance or ("train" if mode in TRAINING_MODES else "rollout")
    shape = ATTENTION_SHAPES[instance]
    mode = mode or shape["modes"][0]
    m = skeleton({"model": model, "family": FAMILY, "phase": "prefill", "mode": mode, "length": 1024, "concurrency": 1,
                  "width": shape["width"], "instance": instance, "priority": "P0"},
                 (CANDIDATE, baseline or FA4_GATED))
    m["fidelity"] = attention_fidelity(m["case"])
    return m


def measurement(cell, measurement):
    """Long prefills get the longer limit; decode rotates the KV over copies >= 4x L2 apart."""
    measurement["timeout_s"] = timeout_s(cell)
    if cell["phase"] == "decode":
        measurement.update(input_copies=decode_copies(cell["concurrency"], cell["kv_length"]),
                           rotation_bytes=DECODE_ROTATION_BYTES)


def manifest_fidelity(cell, m):
    m["fidelity"] = attention_fidelity(m["case"])


# --------------------------------------------------------------------------- campaign helpers
def na_label(cell):
    """The same instance carries different declarations per mode here, so a count needs both."""
    return cell["instance"] + "/" + cell["mode"]


FB_NOTE = ("F+B: both arms run the same `gated_attention_vjp` (torch gate VJP + stock FA4 `_flash_attn_bwd`), so the ratio is the "
           "forward delta (virtual-split producer + gate epilogue + LSE copy vs FA4 forward + torch gate) diluted by the shared "
           "backward; B is a reuse declaration.")


def report_info(instance, mode, phase, baseline):
    """(shape description, baseline blurb, reuse note or None) for the campaign report headers."""
    shape = ATTENTION_SHAPES[instance]
    describe = f"{Q_HEADS} Q heads, {KV_HEADS} KV heads, head_dim {HEAD_DIM}, {shape['count']} layers, output gate, causal"
    blurb = f"Baseline: {BASELINE_NAME.get(baseline, baseline)} (`{baseline}`)."
    if phase == "decode":
        blurb += (" Hot L2 with the KV rotated over separately allocated copies (>= 4x L2 between uses of one copy); one decode step "
                  "per cell; the column `length` is the KV length, `rows` the concurrency.")
    return describe, blurb, (FB_NOTE if mode == "F+B" else None)
