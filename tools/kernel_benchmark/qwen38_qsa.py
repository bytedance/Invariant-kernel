# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Qwen3.8-Flash-Next Qwen Sparse Attention (QSA) family: 12 layers, top_k=2048 (width=2051), D=256, scale=1/16.

Regime-accurate frontends matching Qwen3.8's TP4 paged rollout and full-head contiguous training kernels:
* ``rollout`` instance (``F_inference``): TP4 rank-local ``Hq=6, Hkv=1, D=256, page_size=64``, sigmoid output gate.
  - Prefill runs ``qwen38_qsa.qwen38_qsa_fixed_sparse_paged_attention`` + ``out * sigmoid(gate)`` vs compiled
    PyTorch ``flex_attention`` (``flex_qsa``) over the identical 2048-token sink(128)+window(1920) block-sparse mask.
  - Decode runs ``qwen38_qsa.qwen38_qsa_fixed_sparse_paged_attention`` + ``out * sigmoid(gate)`` vs FlashInfer
    ``BatchDecodeWithPagedKVCacheWrapper`` (``flashinfer_qsa_decode``, ``page_size=64`` over the exact selected
    ``<= 32`` 64-token pages per request), rotating KV copies to exceed 4x L2 when small.
* ``train`` instance (``F_training``, ``B``, ``F+B``): full-head contiguous ``Hq=24, Hkv=2, D=256``, sigmoid gate.
  - Forward runs ``qwen38_qsa_contiguous.qwen38_qsa_fixed_sparse_contiguous_attention`` (``GROUP_SIZE=12``,
    SM100 CuTe ``D=256`` sparse forward + ``rows <= 128`` split-8 fallback).
  - Backward (full ``1K..262K`` envelope) runs fused ``_qwen38_qsa_gate_vjp`` + ``qwen38_qsa_backward.qsa_backward``
    (zero-carrier SM100 CuTe ``D=256`` backward ``QsaBackwardSm100D256``).
  - Baseline (``flex_qsa``): ``torch.compile(flex_attention)`` (``enable_gqa=True``) + ``out * sigmoid(gate)``.
* ``pre_indexer`` instance: declared ``not_applicable`` (``qsa_pre_indexer`` and ``torch.ops._C.persistent_topk``
  require ``vllm==0.32.0`` custom C++ ops outside kbench environments).

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

import hashlib
import math
import os

from ._bases import AttentionFamilyBase, stream_kv_to_copies
from ._input_cache import load_or_build_cell_inputs
from .contract import (
    CONCURRENCIES,
    DECODE_CACHE_POLICY,
    KV_LENGTHS,
    MODES,
    PREFILL_LENGTHS,
    TRAINING_MODES,
    positive,
    resource_estimate,
    rounds_for,
)

CANDIDATE = "qwen38_qsa"
FLEX_BASELINE = "flex_qsa"
DECODE_BASELINE = "flashinfer_qsa_decode"
BASELINES = (FLEX_BASELINE, DECODE_BASELINE)
BASELINE_SLUG = {FLEX_BASELINE: "flex", DECODE_BASELINE: "fi", CANDIDATE: "self"}

ROLLOUT_HQ, ROLLOUT_HKV = 6, 1
TRAIN_HQ, TRAIN_HKV = 24, 2
HEAD_DIM = 256
SCALE = 1.0 / 16.0
PAGE_SIZE = 64
COMPRESS_RATIO = 4
BLOCK_TOPK = 512
TOKEN_TOPK = 2048
OUTPUT_WIDTH = 2051
SINK_TOKENS = 128
WINDOW_TOKENS = 1920  # 128 + 1920 = 2048 = 512 QSA 4-tok blocks = 32 64-tok pages = 16 flex 128-tok blocks
HIST_SUPERBLOCKS = 28  # per-128q-tile historical 128-tok KV superblocks (896 candidate 4-tok blocks -> ~50% per-query selection)

QSA_LAYERS = 12
GDN_LAYERS = 36
# TP4 rank-local KV bytes/token across 12 QSA layers (1 KV head x K+V x 256 x BF16 = 1024 B/tok/layer) + 54 MiB/req GDN state.
KV_BYTES_PER_TOKEN_LAYER_TP4 = 2 * ROLLOUT_HKV * HEAD_DIM * 2
KV_BYTES_PER_TOKEN_MODEL_TP4 = QSA_LAYERS * KV_BYTES_PER_TOKEN_LAYER_TP4
GDN_STATE_BYTES_PER_REQ_TP4 = GDN_LAYERS * 2 * (12 * 128 * 128 * 4)
KV_POOL_BUDGET_BYTES = 100 << 30

L2_REFERENCE_BYTES = 128 << 20
DECODE_ROTATION_FACTOR = 4
DECODE_ROTATION_TARGET_BYTES = DECODE_ROTATION_FACTOR * L2_REFERENCE_BYTES
DECODE_COPY_CAP = 512
DECODE_ROTATION_BYTES = 2 * DECODE_ROTATION_TARGET_BYTES + (64 << 20)
FLASHINFER_WORKSPACE_BYTES = 256 << 20

_MOD_PAGED = "invariant_kernel.kernels.qwen38.qsa.qsa"
_MOD_CONTIG = "invariant_kernel.kernels.qwen38.qsa.contiguous"
_MOD_CUTE_FWD = "invariant_kernel.kernels.qwen38.qsa.cute_fwd"
_MOD_TOPK = "invariant_kernel.kernels.qwen38.qsa.topk"
_MOD_BWD = (
    "invariant_kernel.kernels.qwen38.qsa.backward",
    "invariant_kernel.kernels.qwen38.qsa.backward._bridge",
    "invariant_kernel.kernels.qwen38.qsa.backward._qsa_d256",
    "invariant_kernel.kernels.qwen38.qsa.backward._forward_lse",
    "invariant_kernel.integrations.transformers.qwen3_8.qsa_backward",
    "invariant_kernel.integrations.transformers.qwen3_8.qsa_checkpoint",
)

_NA_ROLLOUT_TRAIN = (
    "HF/FSDP training executes full-head 24Q/2KV contiguous QSA (`train`); TP4 paged 6Q/1KV QSA "
    "(`rollout`) exists only in rollout (F_inference)"
)
_NA_TRAIN_INFER = (
    "rollout F_inference executes TP4 paged 6Q/1KV QSA (`rollout`); full-head 24Q/2KV contiguous QSA "
    "(`train`) is the HF/FSDP training path"
)
_NA_PRE_INDEXER = (
    "vllm_coupled: QSA pre-indexer compression and initial block top-k call `vllm.models.qwen4_exp.nvidia.ops.qsa_pre_indexer` "
    "and `torch.ops._C.persistent_topk` (`vllm==0.32.0`, kernels/qwen38/qsa/contiguous.py:866,957), which are not installed "
    "in standalone kbench interpreters"
)

QSA_SHAPES = {
    "rollout": {
        "width": HEAD_DIM, "hq": ROLLOUT_HQ, "hkv": ROLLOUT_HKV, "count": QSA_LAYERS,
        "runnable": True, "modes": ("F_inference",),
        "na": {m: _NA_ROLLOUT_TRAIN for m in TRAINING_MODES},
        "sources": [
            "src/invariant_kernel/kernels/qwen38/qsa/qsa.py:825 (qwen38_qsa_fixed_sparse_paged_attention)",
            "src/invariant_kernel/integrations/vllm/qwen3_8/qsa.py:93 (install_qwen38_qsa_candidate)",
            "src/invariant_kernel/integrations/vllm/qwen3_8/qsa_output_gate.py:28 (_output_gate)",
        ],
    },
    "train": {
        "width": HEAD_DIM, "hq": TRAIN_HQ, "hkv": TRAIN_HKV, "count": QSA_LAYERS,
        "runnable": True, "modes": TRAINING_MODES,
        "na": {"F_inference": _NA_TRAIN_INFER},
        "sources": [
            "src/invariant_kernel/kernels/qwen38/qsa/contiguous.py:1221 (qwen38_qsa_fixed_sparse_contiguous_attention)",
            "src/invariant_kernel/kernels/qwen38/qsa/backward/__init__.py:14 (qsa_backward)",
            "src/invariant_kernel/integrations/transformers/qwen3_8/qsa_backward.py:19 (_QsaCuteAttention)",
        ],
    },
    "pre_indexer": {
        "width": 128, "hq": 4, "hkv": 1, "count": QSA_LAYERS,
        "runnable": False, "modes": (),
        "na": {m: _NA_PRE_INDEXER for m in MODES},
        "sources": [
            "src/invariant_kernel/kernels/qwen38/qsa/contiguous.py:866 (qsa_pre_indexer)",
            "src/invariant_kernel/kernels/qwen38/qsa/contiguous.py:957 (persistent_topk / cooperative_topk)",
            "src/invariant_kernel/kernels/qwen38/qsa/topk.py:72 (qwen38_qsa_resolve_cutoff_ties)",
        ],
    },
}


_BASE = AttentionFamilyBase(
    model="qwen38",
    family="qsa",
    slug="qsa",
    candidate=CANDIDATE,
    shapes=QSA_SHAPES,
    baselines=BASELINES,
    baseline_slug=BASELINE_SLUG,
    head_dim=HEAD_DIM,
    page_size=PAGE_SIZE,
    kv_bytes_per_token_layer=KV_BYTES_PER_TOKEN_LAYER_TP4,
    kv_bytes_per_token_model=KV_BYTES_PER_TOKEN_MODEL_TP4,
    kv_pool_budget_bytes=KV_POOL_BUDGET_BYTES,
    decode_rotation_target_bytes=DECODE_ROTATION_TARGET_BYTES,
    decode_copy_cap=DECODE_COPY_CAP,
    shape_label="runnable QSA_SHAPES (width = 256)",
    gdn_state_bytes_per_req=GDN_STATE_BYTES_PER_REQ_TP4,
    prefill_length_divisor=128,
)

kv_cache_bytes = _BASE.kv_cache_bytes
engine_kv_bytes = _BASE.engine_kv_bytes
fits_kv_budget = _BASE.fits_kv_budget
decode_copies = _BASE.decode_copies
qsa_cell_id = _BASE.cell_id


def kv_budget_reason(concurrency, kv_length):
    gib = engine_kv_bytes(concurrency, kv_length) / (1 << 30)
    return (
        f"b={concurrency} x kv={kv_length} TP4 rank state+KV is {gib:.1f} GiB (12 KiB/tok QSA KV + "
        f"54 MiB/req GDN state), exceeding the {KV_POOL_BUDGET_BYTES >> 30} GiB B200 KV budget"
    )


def allowed_baseline(phase, mode):
    del mode
    return DECODE_BASELINE if phase == "decode" else FLEX_BASELINE


def qsa_cells(*, phase, mode=None, lengths=None, concurrencies=None, kv_lengths=None,
              instances=None, baselines=None):
    if phase not in ("prefill", "decode"):
        raise ValueError("unknown phase")
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    if instances is not None and set(instances) - set(QSA_SHAPES):
        raise ValueError("unknown qwen38 qsa instance")
    if baselines is not None and set(baselines) - set(BASELINES):
        raise ValueError(f"unknown qwen38 qsa baseline {baselines!r}")
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    concurrencies = CONCURRENCIES if concurrencies is None else concurrencies
    kv_list = KV_LENGTHS if kv_lengths is None else kv_lengths
    modes = [mode] if mode else (MODES if phase == "prefill" else ("F_inference",))
    insts = tuple(QSA_SHAPES) if instances is None else instances
    for inst in insts:
        shape = QSA_SHAPES[inst]
        for md in modes:
            if not shape["runnable"] or md not in shape["modes"]:
                length = PREFILL_LENGTHS[0] if phase == "prefill" else 1
                cell = {
                    "family": "qsa", "model": "qwen38", "phase": phase, "mode": md,
                    "instance": inst, "width": shape["width"], "length": length, "concurrency": 1,
                    "kv_length": kv_list[0] if phase == "decode" else None,
                    "window": None, "priority": "P0", "candidate": CANDIDATE, "baseline": None,
                    "rows": length, "rounds": rounds_for(length), "support": "not_applicable",
                    "scope": "all", "axis": "all",
                    "na_kind": "vllm_coupled" if not shape["runnable"] else "no_call_site",
                    "reason": shape["na"][md], "resource_review": False,
                }
                cell["cell_id"] = qsa_cell_id(cell)
                yield cell
                continue
            baseline = allowed_baseline(phase, md)
            if baselines is not None and baseline not in baselines:
                continue
            if phase == "prefill":
                for n in lengths:
                    positive(n, "length")
                    point = {
                        "family": "qsa", "model": "qwen38", "phase": "prefill", "mode": md,
                        "instance": inst, "width": HEAD_DIM, "length": n, "concurrency": 1,
                        "kv_length": None, "window": None, "priority": "P0",
                        "candidate": CANDIDATE, "rows": n, "rounds": rounds_for(n),
                    }
                    cell = {**point, "baseline": baseline, "support": "runtime_probe_required"}
                    cell["cell_id"] = qsa_cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > (150 << 30)
                    yield cell
            else:
                for b in concurrencies:
                    positive(b, "concurrency")
                    for kv in kv_list:
                        positive(kv, "kv_length")
                        point = {
                            "family": "qsa", "model": "qwen38", "phase": "decode", "mode": md,
                            "instance": inst, "width": HEAD_DIM, "length": 1, "concurrency": b,
                            "kv_length": kv, "window": None, "priority": "P0",
                            "candidate": CANDIDATE, "rows": b, "rounds": rounds_for(b),
                        }
                        if not fits_kv_budget(b, kv):
                            cell = {
                                **point, "baseline": None, "support": "not_applicable",
                                "na_kind": "kv_budget", "reason": kv_budget_reason(b, kv), "resource_review": False,
                            }
                        else:
                            cell = {**point, "baseline": baseline, "support": "runtime_probe_required"}
                        cell["cell_id"] = qsa_cell_id(cell)
                        cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > (150 << 30)
                        yield cell


def validate_case(c, m=None):
    _BASE.validate_case(c, m, budget_label="100 GiB TP4 KV+GDN budget")


candidate_of = _BASE.candidate_of


def baseline_of(c, m):
    provider = m["arms"]["baseline"]["provider"]
    return provider if provider == allowed_baseline(c["phase"], c["mode"]) else None


def output_names(case):
    mode = case.get("mode", "F_inference")
    if case.get("instance") == "rollout" or mode == "F_inference":
        return ("o",)
    return {"F_training": ("o", "lse"), "B": ("dq", "dk", "dv", "dgate"), "F+B": ("o", "dq", "dk", "dv", "dgate")}[mode]


def expected_outputs(case, provider=None):
    del provider
    phase, mode = case["phase"], case.get("mode", "F_inference")
    if phase == "decode" or mode == "F_inference":
        tokens = case["concurrency"] if phase == "decode" else case["length"]
        return [{"shape": [tokens, ROLLOUT_HQ, HEAD_DIM], "dtype": "torch.bfloat16"}]
    length = case["length"]
    shapes = {
        "o": ([length, TRAIN_HQ, HEAD_DIM], "torch.bfloat16"),
        "lse": ([length, TRAIN_HQ], "torch.float32"),
        "dq": ([length, TRAIN_HQ, HEAD_DIM], "torch.bfloat16"),
        "dk": ([length, TRAIN_HKV, HEAD_DIM], "torch.bfloat16"),
        "dv": ([length, TRAIN_HKV, HEAD_DIM], "torch.bfloat16"),
        "dgate": ([length, TRAIN_HQ, HEAD_DIM], "torch.bfloat16"),
    }
    return [{"shape": shapes[n][0], "dtype": shapes[n][1]} for n in output_names(case)]


def resource_parts(cell, dims=None):
    del dims
    inst = cell.get("instance")
    if not QSA_SHAPES.get(inst, {}).get("runnable"):
        return {}
    phase, mode = cell["phase"], cell.get("mode", "F_inference")
    if phase == "decode":
        b, kv = cell["concurrency"], cell["kv_length"]
        return {
            "kv_cache": kv_cache_bytes(b, kv),
            "page_table_and_routes": b * (kv // PAGE_SIZE + OUTPUT_WIDTH) * 4,
            "q_gate_out": 3 * b * ROLLOUT_HQ * HEAD_DIM * 2,
        }
    t = cell["length"]
    hq, hkv = (ROLLOUT_HQ, ROLLOUT_HKV) if inst == "rollout" else (TRAIN_HQ, TRAIN_HKV)
    q_bytes = t * hq * HEAD_DIM * 2
    kv_bytes = 2 * t * hkv * HEAD_DIM * 2
    parts = {"q_gate_out": 3 * q_bytes, "kv": kv_bytes, "routes": t * OUTPUT_WIDTH * 4}
    if mode != "F_inference":
        parts.update(ungated=q_bytes, lse=t * hq * 4)
    if mode in ("B", "F+B"):
        # Includes zero-carrier QsaBackwardSm100D256 LSE/OdO + FP32 dKV workspace (2,176 B/tok).
        parts.update(do_dq_dgate=3 * q_bytes, dk_dv=kv_bytes, qsa_d256_workspace=2176 * t)
    return parts


def graph_exact_required(case):
    # QsaBackwardPruned accumulates dK/dV across sparse query tiles via FP32 atomicAdd into ws_kv.
    # Forward output 0 in F+B remains strictly enforced as Graph/eager byte-exact by runner.validate_pair.
    return case.get("mode") not in ("B", "F+B")


def qsa_fidelity(case):
    mode, phase = case.get("mode", "F_inference"), case["phase"]
    eff_kv = min(case["kv_length"] if phase == "decode" else case["length"], TOKEN_TOPK)
    scale = 0.66 / math.sqrt(eff_kv)
    mae_o = max(1e-3, 8e-3 * scale)
    if phase == "decode" or mode == "F_inference":
        return {"mae": mae_o, "cosine": 0.9999}
    if mode == "F_training":
        return {
            "mae": mae_o, "cosine": 0.9999,
            "output_mae": {"o": mae_o, "lse": 2e-3},
            "output_cosine": {"o": 0.9999, "lse": 0.99999},
        }
    out_mae = {"dq": 5e-3, "dk": 1e-2, "dv": 1e-2, "dgate": 5e-3}
    out_cos = {"dq": 0.999, "dk": 0.999, "dv": 0.999, "dgate": 0.999}
    if mode == "F+B":
        out_mae["o"] = mae_o
        out_cos["o"] = 0.9999
    return {"mae": 5e-3, "cosine": 0.999, "output_mae": out_mae, "output_cosine": out_cos}


def manifest_fidelity(cell, m):
    m["fidelity"] = qsa_fidelity(m["case"])


def measurement(cell, meas):
    if cell["phase"] == "decode":
        meas.update(
            input_copies=decode_copies(cell["concurrency"], cell["kv_length"]),
            rotation_bytes=DECODE_ROTATION_BYTES,
        )
        return
    if cell["length"] >= 65536 or cell.get("mode") in ("B", "F+B"):
        meas["timeout_s"] = 3600


def template(*, model="qwen38", mode="F_inference", instance=None):
    from .__main__ import skeleton
    inst = instance if instance in ("rollout", "train") else ("rollout" if mode == "F_inference" else "train")
    baseline = allowed_baseline("prefill", mode)
    m = skeleton(
        {"model": model, "family": "qsa", "phase": "prefill", "mode": mode, "length": 1024,
         "concurrency": 1, "width": HEAD_DIM, "instance": inst, "priority": "P0"},
        (CANDIDATE, baseline),
    )
    manifest_fidelity({"mode": mode}, m)
    return m


def provider_modules(provider, case):
    base = provider.removesuffix("_twice")
    if base == CANDIDATE:
        mode = case.get("mode", "F_inference")
        if mode == "F_inference":
            return (_MOD_PAGED, _MOD_TOPK, _MOD_CUTE_FWD)
        if mode == "F_training":
            return (_MOD_CONTIG, _MOD_PAGED, _MOD_TOPK, _MOD_CUTE_FWD)
        return (_MOD_CONTIG, _MOD_PAGED, _MOD_TOPK, _MOD_CUTE_FWD, *_MOD_BWD)
    if base == DECODE_BASELINE:
        return ("flashinfer.decode",)
    if base == FLEX_BASELINE:
        return ("torch.nn.attention.flex_attention",)
    raise ValueError(f"unknown qwen38 qsa provider {provider!r}")


def _build_sink_window_routes(torch, length, device):
    """Vectorized 2048-token sparse selection (128 sink + 1920 local window, 128-token block aligned).

    For q < 2048, every causal token 0..q is selected. For q >= 2048, tokens [0, 128) and
    [q_blk128 - 1920, q] (aligned to 128-token blocks so flex_attention BlockMask and QSA 4-token blocks
    select the exact same causal keys; for q >= 2048 with 128-aligned window start `max(128, ((q // 128) - 14) * 128)`,
    selected count is 128 + 14*128 + (q % 128 + 1) <= 1920 + 128 = 2048 <= 2051).
    """
    routes = torch.full((length, OUTPUT_WIDTH), -1, dtype=torch.int32)
    counts = torch.empty((length,), dtype=torch.int32)
    n_dense = min(length, TOKEN_TOPK)
    if n_dense > 0:
        q_dense = torch.arange(n_dense, dtype=torch.int32).unsqueeze(1)
        cols = torch.arange(OUTPUT_WIDTH, dtype=torch.int32).unsqueeze(0)
        routes[:n_dense] = torch.where(cols <= q_dense, cols, -1)
        counts[:n_dense] = torch.arange(1, n_dense + 1, dtype=torch.int32)
    if length > TOKEN_TOPK:
        sink_row = torch.arange(SINK_TOKENS, dtype=torch.int32)
        rem_cols = torch.arange(OUTPUT_WIDTH - SINK_TOKENS, dtype=torch.int32).unsqueeze(0)
        chunk = 65536
        for start in range(TOKEN_TOPK, length, chunk):
            stop = min(start + chunk, length)
            q_sp = torch.arange(start, stop, dtype=torch.int32)
            win_start = ((q_sp // 128) - 14) * 128
            win_len = q_sp - win_start + 1
            counts[start:stop] = SINK_TOKENS + win_len
            routes[start:stop, :SINK_TOKENS] = sink_row
            vals = win_start.unsqueeze(1) + rem_cols
            routes[start:stop, SINK_TOKENS:] = torch.where(rem_cols < win_len.unsqueeze(1), vals, -1)
    return routes.to(device), counts.to(device)


def _build_heterogeneous_routes(torch, length, device):
    """Vectorized realistic per-query heterogeneous 4-token-block sparse routes (<= 2048 tokens).

    Matches real QSA indexer behavior for ``q >= 2048`` so consecutive queries in an ``r_q=8``
    tile select distinct 4-token sparse blocks (avoiding the unrealistically favorable
    all-identical sink+window TMA fast path), while keeping the exact same closed-form
    predicate as ``_qsa_flex_mask_mod`` (bounded ``<= 31`` 128-tok KV superblocks per
    128-query tile so ``flex_attention`` stays ``O(L)`` sparse up to 524K).
    """
    routes = torch.full((length, OUTPUT_WIDTH), -1, dtype=torch.int32, device=device)
    counts = torch.empty((length,), dtype=torch.int32, device=device)
    n_dense = min(length, TOKEN_TOPK)
    if n_dense > 0:
        q_dense = torch.arange(n_dense, dtype=torch.int32, device=device).unsqueeze(1)
        cols = torch.arange(OUTPUT_WIDTH, dtype=torch.int32, device=device).unsqueeze(0)
        routes[:n_dense] = torch.where(cols <= q_dense, cols, -1)
        counts[:n_dense] = torch.arange(1, n_dense + 1, dtype=torch.int32, device=device)
    if length > TOKEN_TOPK:
        sink_row = torch.arange(SINK_TOKENS, dtype=torch.int32, device=device)
        slots = torch.arange(HIST_SUPERBLOCKS, dtype=torch.int32, device=device).unsqueeze(0)
        b4 = torch.arange(32, dtype=torch.int32, device=device).view(1, 1, 32)
        offs4 = torch.arange(COMPRESS_RATIO, dtype=torch.int32, device=device).view(1, 1, COMPRESS_RATIO)
        rem_width = TOKEN_TOPK - SINK_TOKENS  # 1920
        rem_cols = torch.arange(rem_width, dtype=torch.int32, device=device).unsqueeze(0)
        chunk = 4096
        for start in range(TOKEN_TOPK, length, chunk):
            stop = min(start + chunk, length)
            m = stop - start
            q_sp = torch.arange(start, stop, dtype=torch.int32, device=device)
            q_tile = torch.div(q_sp, 128, rounding_mode="floor")
            n_avail = q_tile - 2
            n_slots = n_avail.clamp(max=HIST_SUPERBLOCKS)
            stride = torch.div(n_avail, HIST_SUPERBLOCKS, rounding_mode="floor").clamp(min=1)
            valid_slot = slots < n_slots.unsqueeze(1)
            stride_col = stride.unsqueeze(1)
            sb = 1 + slots * stride_col + torch.remainder(q_tile.unsqueeze(1) * 7 + slots * 13, stride_col)

            need = 447 - torch.div(torch.remainder(q_sp, 128), COMPRESS_RATIO, rounding_mode="floor")
            base_q = torch.div(need, n_slots, rounding_mode="floor")
            rem_q = torch.remainder(need, n_slots)
            quota = base_q.unsqueeze(1) + (slots < rem_q.unsqueeze(1)).to(torch.int32)

            perm = (b4 * 17 + q_sp[:, None, None] * 13 + slots.unsqueeze(2) * 7) & 31
            sel_mask = valid_slot.unsqueeze(2) & (perm < quota.unsqueeze(2))
            blk4_cand = (sb.unsqueeze(2) * 32 + b4).reshape(m, HIST_SUPERBLOCKS * 32)
            sel_flat = sel_mask.reshape(m, HIST_SUPERBLOCKS * 32)
            pos = sel_flat.to(torch.int32).cumsum(dim=-1) - 1
            row_idx, col_idx = sel_flat.nonzero(as_tuple=True)
            hist_blks = torch.zeros((m, 447), dtype=torch.int32, device=device)
            hist_blks[row_idx, pos[row_idx, col_idx]] = blk4_cand[row_idx, col_idx]
            hist_toks = (hist_blks.unsqueeze(-1) * COMPRESS_RATIO + offs4).reshape(m, 447 * COMPRESS_RATIO)
            hist_padded = torch.nn.functional.pad(hist_toks, (0, rem_width - 447 * COMPRESS_RATIO), value=-1)

            hist_len = (need * COMPRESS_RATIO).unsqueeze(1)
            local_start = ((q_tile - 1) * 128).unsqueeze(1)
            local_len = (128 + torch.remainder(q_sp, 128) + 1).unsqueeze(1)
            total_rem = hist_len + local_len
            local_vals = local_start + (rem_cols - hist_len)
            rem_vals = torch.where(
                rem_cols < hist_len,
                hist_padded,
                torch.where(rem_cols < total_rem, local_vals, -1),
            )
            routes[start:stop, :SINK_TOKENS] = sink_row
            routes[start:stop, SINK_TOKENS:TOKEN_TOPK] = rem_vals
            counts[start:stop] = SINK_TOKENS + total_rem.squeeze(1)
    return routes, counts


def _qsa_flex_mask_mod(b, h, q_idx, kv_idx):
    import torch

    del b, h
    in_dense = q_idx < TOKEN_TOPK
    q_tile = q_idx // 128
    kv_sb = kv_idx // 128
    in_sink = kv_sb == 0
    in_local = kv_sb >= (q_tile - 1)

    n_avail_raw = q_tile - 2
    n_avail = torch.where(n_avail_raw < 1, 1, n_avail_raw)
    n_slots = torch.where(n_avail > HIST_SUPERBLOCKS, HIST_SUPERBLOCKS, n_avail)
    stride_raw = n_avail // HIST_SUPERBLOCKS
    stride = torch.where(stride_raw < 1, 1, stride_raw)
    slot = (kv_sb - 1) // stride
    expected_sb = 1 + slot * stride + ((q_tile * 7 + slot * 13) % stride)
    sb_match = (kv_sb >= 1) & (kv_sb < (q_tile - 1)) & (slot < n_slots) & (kv_sb == expected_sb)

    need = 447 - ((q_idx % 128) // COMPRESS_RATIO)
    base_q = need // n_slots
    rem_q = need % n_slots
    quota = base_q + torch.where(slot < rem_q, 1, 0)
    b4 = (kv_idx // COMPRESS_RATIO) & 31
    perm = (b4 * 17 + q_idx * 13 + slot * 7) & 31
    in_hist = sb_match & (perm < quota)

    return (q_idx >= kv_idx) & (in_dense | in_sink | in_local | in_hist)


def _qsa_flex_block_mask(torch, length, device):
    from torch.nn.attention.flex_attention import create_block_mask

    with torch.inference_mode(False):
        return torch.compile(create_block_mask)(
            _qsa_flex_mask_mod, B=None, H=None, Q_LEN=length, KV_LEN=length, device=device
        )


def _decode_routes_and_pages(torch, concurrency, kv_length, device):
    """Decode query at position `kv_length - 1`: exact 2048 selected tokens = <= 32 pages of 64."""
    if kv_length <= TOKEN_TOPK:
        tok = torch.arange(kv_length, dtype=torch.int32)
        pages_1d = torch.arange(kv_length // PAGE_SIZE, dtype=torch.int32)
    else:
        win_start = kv_length - WINDOW_TOKENS  # exact multiple of 64 since kv_length >= 8192 and 1920 = 30 * 64
        tok = torch.cat([
            torch.arange(SINK_TOKENS, dtype=torch.int32),
            torch.arange(win_start, kv_length, dtype=torch.int32),
        ])
        pages_1d = torch.cat([
            torch.arange(SINK_TOKENS // PAGE_SIZE, dtype=torch.int32),
            torch.arange(win_start // PAGE_SIZE, kv_length // PAGE_SIZE, dtype=torch.int32),
        ])
    row = torch.full((OUTPUT_WIDTH,), -1, dtype=torch.int32)
    row[:tok.numel()] = tok
    routes = row.unsqueeze(0).expand(concurrency, -1).contiguous().to(device)
    total_pages_per_req = kv_length // PAGE_SIZE
    sel_per_req = pages_1d.numel()
    req_offsets = (torch.arange(concurrency, dtype=torch.int32) * total_pages_per_req).unsqueeze(1)
    kv_indices = (req_offsets + pages_1d.unsqueeze(0)).reshape(-1)
    kv_indptr = torch.arange(0, (concurrency + 1) * sel_per_req, sel_per_req, dtype=torch.int32)
    return routes, kv_indptr, kv_indices


def _randn_bf16(torch, shape, g, scale=1.0, chunk_rows=8192):
    out = torch.empty(shape, dtype=torch.bfloat16)
    cols = math.prod(shape[1:])
    flat = out.view(shape[0], cols)
    for start in range(0, shape[0], chunk_rows):
        stop = min(start + chunk_rows, shape[0])
        blk = torch.randn((stop - start, cols), generator=g, dtype=torch.float32)
        if scale != 1.0:
            blk = blk * scale
        flat[start:stop] = blk.to(torch.bfloat16)
    return out


def _stream_kv_to_copies(torch, kv_tokens, seed, copies, device, *, chunk=8192):
    return stream_kv_to_copies(
        torch, kv_tokens, seed, copies, device,
        page_size=PAGE_SIZE, kv_heads=ROLLOUT_HKV, head_dim=HEAD_DIM, chunk=chunk, tag="qwen38_qsa_kv",
    )


def _bind_rollout_decode(torch, base, named, d, shared, route, *, concurrency, kv_length):
    pages_per_req = kv_length // PAGE_SIZE
    total_pages = concurrency * pages_per_req
    q, gate, kc, vc = d["q"], d["gate"], d["k_cache"], d["v_cache"]
    if "decode_meta" not in shared:
        shared["decode_meta"] = _decode_routes_and_pages(torch, concurrency, kv_length, q.device)
    routes, kv_indptr, kv_indices = shared["decode_meta"]

    if base == CANDIDATE:
        qsa_mod = named["qsa"]
        bt = shared.setdefault(
            "bt", torch.arange(total_pages, dtype=torch.int32, device=q.device).view(concurrency, pages_per_req)
        )
        t2r = shared.setdefault("t2r", torch.arange(concurrency, dtype=torch.int32, device=q.device))

        def run():
            ungated = qsa_mod.qwen38_qsa_fixed_sparse_paged_attention(q, kc, vc, routes, bt, t2r)
            return (ungated * torch.sigmoid(gate),)

        route.update(
            call="qwen38_qsa_fixed_sparse_paged_attention + sigmoid gate",
            workspace_bytes=(8 * concurrency * ROLLOUT_HQ * (HEAD_DIM + 1) * 4) if concurrency < 32 else 0,
            configuration={
                "layout": "NHD paged [blocks,64,1,256]", "page_size": PAGE_SIZE,
                "selected_tokens": min(kv_length, TOKEN_TOPK), "scale": SCALE,
            },
        )
        return run

    fi = named["decode"]
    wrapper = shared.get("wrapper")
    if wrapper is None:
        ws = torch.empty(FLASHINFER_WORKSPACE_BYTES, dtype=torch.uint8, device=q.device)
        wrapper = fi.BatchDecodeWithPagedKVCacheWrapper(ws, kv_layout="NHD", use_tensor_cores=True)
        last_len = torch.full((concurrency,), PAGE_SIZE, dtype=torch.int32)
        wrapper.plan(
            kv_indptr, kv_indices, last_len,
            ROLLOUT_HQ, ROLLOUT_HKV, HEAD_DIM, PAGE_SIZE,
            sm_scale=SCALE, q_data_type=torch.bfloat16, kv_data_type=torch.bfloat16,
        )
        shared["wrapper"] = wrapper
    route.update(
        call="BatchDecodeWithPagedKVCacheWrapper.run + sigmoid gate",
        workspace_bytes=FLASHINFER_WORKSPACE_BYTES,
        configuration={
            "kv_layout": "NHD", "page_size": PAGE_SIZE, "selected_pages": int(kv_indices.numel() // concurrency),
            "sm_scale": SCALE, "use_tensor_cores": True,
        },
    )
    return lambda: (wrapper.run(q, (kc, vc)) * torch.sigmoid(gate),)


def _bind_rollout_prefill(torch, base, named, d, shared, route):
    q, gate, kc, vc = d["q"], d["gate"], d["k_cache"], d["v_cache"]
    length = q.shape[0]
    pages = kc.shape[0]
    if base == CANDIDATE:
        qsa_mod = named["qsa"]
        routes, _ = shared.setdefault("routes", _build_heterogeneous_routes(torch, length, q.device))
        bt = shared.setdefault("bt", torch.arange(pages, dtype=torch.int32, device=q.device).unsqueeze(0))
        t2r = shared.setdefault("t2r", torch.zeros(length, dtype=torch.int32, device=q.device))

        def run():
            ungated = qsa_mod.qwen38_qsa_fixed_sparse_paged_attention(q, kc, vc, routes, bt, t2r)
            return (ungated * torch.sigmoid(gate),)

        route.update(
            call="qwen38_qsa_fixed_sparse_paged_attention + sigmoid gate",
            workspace_bytes=0 if length > 2048 else 8 * length * ROLLOUT_HQ * 257 * 4,
            configuration={"layout": "NHD paged [blocks,64,1,256]", "selected_width": OUTPUT_WIDTH, "scale": SCALE},
        )
        return run

    fa_mod = named["flex_attention"]
    bm = shared.setdefault("bm", _qsa_flex_block_mask(torch, length, q.device))
    compiled = shared.get("compiled_flex")
    if compiled is None:
        with torch.inference_mode(False):
            compiled = torch.compile(fa_mod.flex_attention)
        shared["compiled_flex"] = compiled
    k_flat = kc.view(1, length, ROLLOUT_HKV, HEAD_DIM).transpose(1, 2).contiguous()
    v_flat = vc.view(1, length, ROLLOUT_HKV, HEAD_DIM).transpose(1, 2).contiguous()

    def run():
        qh = q.unsqueeze(0).transpose(1, 2)
        with torch.inference_mode(False):
            out = compiled(qh, k_flat, v_flat, block_mask=bm, scale=SCALE, enable_gqa=True)
        return (out.transpose(1, 2).squeeze(0) * torch.sigmoid(gate),)

    route.update(
        call="torch.compile(flex_attention) + sigmoid gate",
        workspace_bytes=0,
        configuration={"block_mask": "heterogeneous per-query 4-tok sparse <= 2048 tokens", "scale": SCALE, "enable_gqa": True},
    )
    return run


def _bind_train(torch, base, mode, named, d, shared, route):
    q, k, v, gate, do = d["q"], d["k"], d["v"], d["gate"], d.get("do")
    if base == CANDIDATE:
        length = q.shape[0]
        contig_mod = named["contiguous"]
        routes, counts = shared.setdefault("routes", _build_heterogeneous_routes(torch, length, q.device))
        fwd_fn = contig_mod.qwen38_qsa_fixed_sparse_contiguous_attention
        if mode == "F_training":
            def run():
                gated, _, lse = fwd_fn(q, k, v, routes, gate=gate, scale=SCALE, return_aux=True)
                return gated, lse
            bwd_name = "none"
        else:
            bwd_fn = named["backward"].qsa_backward
            gate_vjp_fn = named["qsa_backward"]._qwen38_qsa_gate_vjp
            r4, c2 = routes.unsqueeze(0), counts.unsqueeze(0)
            if mode == "B":
                _, ung0, lse0 = fwd_fn(q, k, v, routes, gate=gate, scale=SCALE, return_aux=True)
                q4, k4, v4, u4, lse3 = q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0), ung0.unsqueeze(0), lse0.unsqueeze(0)

                def run():
                    du, dgate = gate_vjp_fn(do, ung0, gate)
                    dq4, dk4, dv4 = bwd_fn(q4, k4, v4, u4, du.unsqueeze(0), lse3, r4, c2)
                    return dq4[0], dk4[0], dv4[0], dgate

                run._saved_state = (ung0, lse0)
            else:
                def run():
                    gated, ung, lse = fwd_fn(q, k, v, routes, gate=gate, scale=SCALE, return_aux=True)
                    du, dgate = gate_vjp_fn(do, ung, gate)
                    dq4, dk4, dv4 = bwd_fn(
                        q.unsqueeze(0), k.unsqueeze(0), v.unsqueeze(0),
                        ung.unsqueeze(0), du.unsqueeze(0), lse.unsqueeze(0), r4, c2,
                    )
                    return gated, dq4[0], dk4[0], dv4[0], dgate
            bwd_name = "qsa_backward (QsaBackwardSm100D256)"
        aligned_len = ((length + 7) // 8) * 8
        route.update(
            call="qwen38_qsa_fixed_sparse_contiguous_attention" + ("" if mode == "F_training" else f"/{bwd_name}"),
            workspace_bytes=0 if mode == "F_training" else 2176 * aligned_len,
            configuration={"hq": TRAIN_HQ, "hkv": TRAIN_HKV, "selected_width": OUTPUT_WIDTH, "backward": bwd_name},
        )
        return run

    fa_mod = named["flex_attention"]
    if mode in ("B", "F+B"):
        # Upstream PyTorch `flex_backwards.py.jinja` (`bwd_dkdv_block_mn`) loads
        # `q_start` from `*i32` `Q_IDX`/`FULL_Q_IDX`, leaving `offs_m1` in `tl.int32`
        # even when `INDEX_DTYPE = tl.int64`. With non-contiguous BSHD views
        # (`stride_qm = stride_dom = 24 * 256 = 6144`), `offs_m1 * 6144` overflows
        # signed int32 at `S >= 349,526` (`393216`/`524288` -> `-4 GiB` wrap:
        # silent garbage or `cudaErrorIllegalAddress`). Keep `flex_attention` in
        # its native contiguous BHSD `[1, H, L, 256]` layout (`stride_m = 256`)
        # and return zero-copy `.transpose(1, 2).squeeze(0)` views (`[L, H, 256]`).
        for key in ("q", "k", "v", "gate", "do"):
            if key in d and d[key] is not None and d[key].ndim == 3:
                d[key] = d[key].unsqueeze(0).transpose(1, 2).contiguous()
        q, k, v, gate, do = d["q"], d["k"], d["v"], d["gate"], d.get("do")
        length = q.shape[2]
    else:
        length = q.shape[0]
    bm = shared.setdefault("bm", _qsa_flex_block_mask(torch, length, q.device))
    compiled = shared.get("compiled_flex")
    if compiled is None:
        if mode == "B":
            import torch._functorch.config as _ft_config

            _ft_config.donated_buffer = False
        with torch.inference_mode(False):
            compiled = torch.compile(fa_mod.flex_attention)
        shared["compiled_flex"] = compiled

    if mode == "F_training":
        def run():
            qh = q.unsqueeze(0).transpose(1, 2)
            kh = k.unsqueeze(0).transpose(1, 2)
            vh = v.unsqueeze(0).transpose(1, 2)
            with torch.inference_mode(False):
                ung, aux = compiled(qh, kh, vh, block_mask=bm, scale=SCALE, enable_gqa=True, return_aux=fa_mod.AuxRequest(lse=True))
            gated = ung.transpose(1, 2).squeeze(0) * torch.sigmoid(gate)
            lse = aux.lse.squeeze(0).transpose(0, 1).contiguous()
            return gated, lse
    elif mode == "B":
        with torch.inference_mode(False), torch.enable_grad():
            qg = q.detach().requires_grad_(True)
            kg = k.detach().requires_grad_(True)
            vg = v.detach().requires_grad_(True)
            gg = gate.detach().requires_grad_(True)
            ung0 = compiled(qg, kg, vg, block_mask=bm, scale=SCALE, enable_gqa=True)
            out0 = ung0 * torch.sigmoid(gg)
        torch.autograd.graph.set_override_stale_capture_stream(True)

        def run():
            with torch.inference_mode(False), torch.enable_grad():
                dq_h, dk_h, dv_h, dg_h = torch.autograd.grad(
                    out0, (qg, kg, vg, gg), do, retain_graph=True
                )
            return (
                dq_h.transpose(1, 2).squeeze(0),
                dk_h.transpose(1, 2).squeeze(0),
                dv_h.transpose(1, 2).squeeze(0),
                dg_h.transpose(1, 2).squeeze(0),
            )
        run._saved_state = out0
    else:
        with torch.inference_mode(False):
            qg = q.detach().requires_grad_(True)
            kg = k.detach().requires_grad_(True)
            vg = v.detach().requires_grad_(True)
            gg = gate.detach().requires_grad_(True)
        torch.autograd.graph.set_override_stale_capture_stream(True)

        def run():
            with torch.inference_mode(False), torch.enable_grad():
                ung = compiled(qg, kg, vg, block_mask=bm, scale=SCALE, enable_gqa=True)
                out = ung * torch.sigmoid(gg)
                dq_h, dk_h, dv_h, dg_h = torch.autograd.grad(out, (qg, kg, vg, gg), do)
            return (
                out.detach().transpose(1, 2).squeeze(0),
                dq_h.transpose(1, 2).squeeze(0),
                dk_h.transpose(1, 2).squeeze(0),
                dv_h.transpose(1, 2).squeeze(0),
                dg_h.transpose(1, 2).squeeze(0),
            )

    route.update(
        call="torch.compile(flex_attention)+sigmoid_gate" + ("/autograd.grad" if mode in ("B", "F+B") else ""),
        workspace_bytes=0,
        configuration={
            "block_mask": "heterogeneous per-query 4-tok sparse <= 2048 tokens",
            "enable_gqa": True, "scale": SCALE,
            "layout": "BHSD [1,H,L,256]" if mode in ("B", "F+B") else "BSHD view",
            "inductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            "override_stale_capture_stream": mode in ("B", "F+B"),
        },
    )
    return run


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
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
        g = torch.Generator(device="cpu").manual_seed(seed)
        q_host = _randn_bf16(torch, (b, ROLLOUT_HQ, HEAD_DIM), g)
        gate_host = _randn_bf16(torch, (b, ROLLOUT_HQ, HEAD_DIM), g)
        h.update(q_host.view(torch.uint8).numpy().tobytes())
        h.update(gate_host.view(torch.uint8).numpy().tobytes())
        copy_bytes = 2 * b * ROLLOUT_HQ * HEAD_DIM * 2 + kv_cache_bytes(b, kv)
        copies = max(1, min(copies, max(rotation_bytes, copy_bytes) // max(copy_bytes, 1)))
        k_caches, v_caches, kv_digest = _stream_kv_to_copies(torch, b * kv, seed + 1, copies, device)
        h.update(kv_digest)
        input_digest = h.hexdigest()
        for kc, vc in zip(k_caches, v_caches):
            d = {"q": q_host.to(device), "gate": gate_host.to(device), "k_cache": kc, "v_cache": vc}
            devices.append(d)
            bound.append(_bind_rollout_decode(torch, base, named, d, shared, route, concurrency=b, kv_length=kv))
        route["kv_rotation"] = {
            "kv_bytes_per_copy": kv_cache_bytes(b, kv),
            "copies": copies,
            "target_bytes": DECODE_ROTATION_TARGET_BYTES,
            "cache_policy": DECODE_CACHE_POLICY,
        }
    elif c["instance"] == "rollout":
        length = c["length"]
        g = torch.Generator(device="cpu").manual_seed(seed)
        q_host = _randn_bf16(torch, (length, ROLLOUT_HQ, HEAD_DIM), g)
        gate_host = _randn_bf16(torch, (length, ROLLOUT_HQ, HEAD_DIM), g)
        h.update(q_host.view(torch.uint8).numpy().tobytes())
        h.update(gate_host.view(torch.uint8).numpy().tobytes())
        copy_bytes = 2 * length * ROLLOUT_HQ * HEAD_DIM * 2 + length * KV_BYTES_PER_TOKEN_LAYER_TP4
        copies = max(1, min(copies, rotation_bytes // max(copy_bytes, 1)))
        k_caches, v_caches, kv_digest = _stream_kv_to_copies(torch, length, seed + 1, copies, device)
        h.update(kv_digest)
        input_digest = h.hexdigest()
        for kc, vc in zip(k_caches, v_caches):
            d = {"q": q_host.to(device), "gate": gate_host.to(device), "k_cache": kc, "v_cache": vc}
            devices.append(d)
            bound.append(_bind_rollout_prefill(torch, base, named, d, shared, route))
    else:
        length = c["length"]

        def _build_train_host():
            g = torch.Generator(device="cpu").manual_seed(seed)
            built = {
                "q": _randn_bf16(torch, (length, TRAIN_HQ, HEAD_DIM), g),
                "k": _randn_bf16(torch, (length, TRAIN_HKV, HEAD_DIM), g),
                "v": _randn_bf16(torch, (length, TRAIN_HKV, HEAD_DIM), g),
                "gate": _randn_bf16(torch, (length, TRAIN_HQ, HEAD_DIM), g),
            }
            if mode in ("B", "F+B"):
                built["do"] = _randn_bf16(torch, (length, TRAIN_HQ, HEAD_DIM), g)
            return built

        host, input_digest = load_or_build_cell_inputs(c, seed, _build_train_host, tag="qwen38_qsa_train")
        copy_bytes = sum(t.numel() * t.element_size() for t in host.values())
        copies = max(1, min(copies, rotation_bytes // max(copy_bytes, 1)))
        for _ in range(copies):
            if base == FLEX_BASELINE and mode in ("B", "F+B"):
                d = {
                    name: tensor.to(device).unsqueeze(0).transpose(1, 2).contiguous()
                    for name, tensor in host.items()
                }
            else:
                d = {name: tensor.to(device) for name, tensor in host.items()}
            devices.append(d)
            bound.append(_bind_train(torch, base, mode, named, d, shared, route))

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


QSA_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 16384, "phase": "prefill",
     "instance": "rollout", "cell": {"candidate": CANDIDATE}},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16384, "phase": "prefill",
     "instance": "rollout", "cell": {"candidate": CANDIDATE}},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 16, "phase": "decode",
     "instance": "rollout", "cell": {"kv_length": 8192, "candidate": CANDIDATE}},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 16, "phase": "decode",
     "instance": "rollout", "cell": {"kv_length": 8192, "candidate": CANDIDATE}},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 8192, "phase": "prefill",
     "instance": "train", "cell": {"candidate": CANDIDATE}},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 8192, "phase": "prefill",
     "instance": "train", "cell": {"candidate": CANDIDATE}},
)


def describe_not_applicable(fam, na):
    lines = []
    for kind in ("no_call_site", "vllm_coupled", "carrier_cap", "kv_budget"):
        subset = [c for c in na if c.get("na_kind") == kind]
        if subset:
            lines.append(f"[{fam['name']}] not_applicable {kind}: {len(subset)} cells ({subset[0]['reason'][:140]})")
    return lines


def report_describe(instance):
    shape = QSA_SHAPES[instance]
    if instance == "rollout":
        return f"TP4 6Q/1KV, D={HEAD_DIM}, paged page-64, top-{TOKEN_TOPK} sparse + sigmoid gate, {shape['count']} layers"
    if instance == "train":
        return f"24Q/2KV, D={HEAD_DIM}, contiguous top-{TOKEN_TOPK} sparse + CuTe DSA carrier backward, {shape['count']} layers"
    return f"QSA pre-indexer compression & top-k ({shape['count']} layers)"


def report_info(*, fam, instance, mode, phase, baseline="", version="", **_):
    del fam, mode, phase
    describe = report_describe(instance)
    if baseline == DECODE_BASELINE:
        blurb = (
            f"Baseline: FlashInfer {version} `BatchDecodeWithPagedKVCacheWrapper` (page_size={PAGE_SIZE}, "
            "selected <=32 sparse pages/request + `torch.sigmoid` gate, hot L2 with KV rotation >= 4x L2)."
        )
    else:
        blurb = (
            f"Baseline: PyTorch `torch.compile(flex_attention)` (`enable_gqa=True`, heterogeneous per-query "
            "4-token sparse <=2048-token BlockMask + `torch.sigmoid` output gate)."
        )
    return {"describe": describe, "blurb": blurb, "reuse": None, "title": f"baseline `{baseline}`" if baseline else None}
