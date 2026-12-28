# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""DeepSeek-V4.1-Flash ``sparse_mqa`` (CSA2/SWA) and ``indexer`` (Two-Level L1/L2) benchmark adapters.

* ``sparse_mqa``:
  - ``csa2_k640``: Full CSA2 Sparse MQA (``H=64, H_kv=1, D=512, K_sel=640``, layers 2..39) prefill
    ``F_inference``, ``F_training``, ``B``, ``F+B`` vs VeOmni TileLang ``sparse_attn_tilelang``.
  - ``swa_k128``: Sliding-Window MQA (``H=64, H_kv=1, D=512, K_sel=128``, layers 0..1) prefill
    ``F_inference``, ``F_training``, ``B``, ``F+B`` vs VeOmni TileLang ``sparse_attn_tilelang``.
  - ``decode_tp8``: Rollout TP=8 Paged Sparse MQA Decode (``H_local=8, D=512, K_sel=640, page_size=64``)
    ``F_inference`` vs VeOmni TileLang ``sparse_attn_tilelang``.
* ``indexer``:
  - ``l1_source``: Level-1 Candidate Source (Layer 20, ``H=32, D=128, top_k=512, block_size=8,
    topk_blocks=2048``) ``F_inference``, ``F_training`` vs VeOmni TileLang ``indexer.deepseek_v41.tilelang``.
  - ``l2_filtered``: Level-2 Candidate-Filtered (Layers 24/28/32/36, ``H=32, D=128, top_k=512,
    block_size=8``) ``F_inference``, ``F_training`` vs VeOmni TileLang ``indexer.deepseek_v41.tilelang``.
  - ``student``: Differentiable Indexer Student-Score Loss path (``H=32, D=128, top_k=512``)
    ``F_training``, ``B``, ``F+B`` vs VeOmni TileLang ``lighting_indexer_fwd`` / ``batched_indexer_bwd``.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

import math

from . import contract
from ._bases import Unsupported, prepare_rotated_host_inputs, randn_bf16
from ._input_cache import load_or_build_cached_dict
from .contract import (
    CONCURRENCIES,
    KV_LENGTHS,
    MODES,
    PREFILL_LENGTHS,
    TRAINING_MODES,
    _MODE_SLUG,
    no_training_decode,
    positive,
    resource_estimate,
    rounds_for,
)

# Frozen CSA2 Sparse MQA & Indexer geometry
MQA_H_FULL = 64
MQA_H_TP8 = 8
MQA_D = 512
MQA_SWA_K = 128
MQA_CSA2_K = 640
MQA_PAGE_SIZE = 64
MQA_KV_BUDGET_BYTES = 80 << 30
MQA_DECODE_COPY_CAP = 8
MQA_DECODE_ROTATION_BYTES = 4 << 30

IDX_H = 32
IDX_D = 128
IDX_TOPK = 512
IDX_BLOCK_SIZE = 8
IDX_TOPK_BLOCKS = 2048

MQA_CANDIDATE = "dsv41_sparse_mqa"
MQA_BASELINE = "veomni_tilelang_sparse_mqa"
IDX_CANDIDATE = "dsv41_indexer"
IDX_BASELINE = "veomni_tilelang_indexer"

_MOD_MQA = "invariant_kernel.kernels.deepseek_v41.sparse_mqa"
_MOD_TL_MQA = "veomni.ops.kernels.dsa.vendor.tilelang_sparse_mla"
_MOD_IDX = "invariant_kernel.kernels.deepseek_v41.indexer"
_MOD_TL_IDX = "veomni.ops.kernels.dsa.indexer.deepseek_v41.tilelang"
_MOD_TL_IDX_BWD = "veomni.ops.kernels.dsa.vendor.tilelang_indexer_bwd"

SPARSE_MQA_SHAPES = {
    "csa2_k640": {
        "width": MQA_D, "heads": MQA_H_FULL, "k_sel": MQA_CSA2_K, "count": 38,
        "phases": ("prefill",), "modes": MODES,
        "role": "CSA2 Sparse MQA prefill/train (H=64, 1 KV, D=512, K_sel=640 = 128 SWA + 512 top-k; 38 layers)",
        "na_decode": "decode runs TP=8 H_local=8 paged decode (instance `decode_tp8`)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/sparse_mqa.py (dsv41_sparse_mqa_forward_contiguous, dsv41_sparse_mqa_autograd)",
            "veomni/ops/kernels/dsa/vendor/tilelang_sparse_mla.py (sparse_attn_tilelang)",
        ],
    },
    "swa_k128": {
        "width": MQA_D, "heads": MQA_H_FULL, "k_sel": MQA_SWA_K, "count": 2,
        "phases": ("prefill",), "modes": MODES,
        "role": "SWA Sparse MQA prefill/train (H=64, 1 KV, D=512, K_sel=128 sliding window; layers 0..1)",
        "na_decode": "decode runs TP=8 H_local=8 paged decode (instance `decode_tp8`)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/sparse_mqa.py (dsv41_sparse_mqa_forward_contiguous, dsv41_sparse_mqa_autograd)",
            "veomni/ops/kernels/dsa/vendor/tilelang_sparse_mla.py (sparse_attn_tilelang)",
        ],
    },
    "decode_tp8": {
        "width": MQA_D, "heads": MQA_H_TP8, "k_sel": MQA_CSA2_K, "count": 38,
        "phases": ("decode",), "modes": ("F_inference",),
        "role": "CSA2 TP=8 Paged Sparse MQA decode (H_local=8, 1 KV, D=512, K_sel=640, page_size=64; 38 layers)",
        "na_prefill": "prefill/training runs full H=64 instances (`csa2_k640`, `swa_k128`)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/sparse_mqa.py (dsv41_sparse_mqa_forward_paged)",
            "veomni/ops/kernels/dsa/vendor/tilelang_sparse_mla.py (sparse_attn_tilelang)",
        ],
    },
}

INDEXER_SHAPES = {
    "l1_source": {
        "width": IDX_D, "heads": IDX_H, "top_k": IDX_TOPK, "count": 1,
        "phases": ("prefill",), "modes": ("F_inference", "F_training"),
        "role": "Two-Level Indexer Level-1 Candidate Source (Layer 20, H=32, D=128, top_k=512, topk_blocks=2048x8)",
        "na_bwd": "candidate selection & top-k are non-differentiable; indexer gradients run via instance `student`",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/indexer.py (dsv41_indexer_scores_and_topk_contiguous)",
            "veomni/ops/kernels/dsa/indexer/deepseek_v41/tilelang.py (wrapper)",
        ],
    },
    "l2_filtered": {
        "width": IDX_D, "heads": IDX_H, "top_k": IDX_TOPK, "count": 4,
        "phases": ("prefill",), "modes": ("F_inference", "F_training"),
        "role": "Two-Level Indexer Level-2 Candidate-Filtered (Layers 24/28/32/36, H=32, D=128, top_k=512, <=2048x8 blocks)",
        "na_bwd": "candidate selection & top-k are non-differentiable; indexer gradients run via instance `student`",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/indexer.py (dsv41_indexer_scores_and_topk_contiguous, candidate_blocks)",
            "veomni/ops/kernels/dsa/indexer/deepseek_v41/tilelang.py (wrapper, candidates)",
        ],
    },
    "student": {
        "width": IDX_D, "heads": IDX_H, "top_k": IDX_TOPK, "count": 8,
        "phases": ("prefill",), "modes": ("F_training", "B", "F+B"),
        "role": "Indexer Student-Score Loss Forward+Backward (8 source layers, H=32, D=128, top_k=512)",
        "na_inf": "student-score loss backward is training-only (F_inference uses `l1_source` / `l2_filtered`)",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/indexer.py (dsv41_indexer_student_scores)",
            "veomni/ops/kernels/dsa/vendor/tilelang_indexer_bwd.py (batched_indexer_bwd)",
        ],
    },
    "decode_paged": {
        "width": IDX_D, "heads": IDX_H, "top_k": IDX_TOPK, "count": 8,
        "phases": ("decode",), "modes": ("F_inference",),
        "role": "Indexer Paged Decode Top-512 (8 source layers, H=32, D=128, page_size=64, B x KV)",
        "na_prefill": "prefill/training uses contiguous `l1_source`, `l2_filtered`, and `student`",
        "sources": [
            "src/invariant_kernel/kernels/deepseek_v41/indexer.py (dsv41_indexer_topk_paged)",
            "veomni/ops/kernels/dsa/indexer/deepseek_v41/tilelang.py (wrapper)",
        ],
    },
}

SPARSE_MQA_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 4096, "phase": "prefill", "instance": "csa2_k640"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 4096, "phase": "prefill", "instance": "csa2_k640"},
    {"tag": "aa", "control": "aa", "mode": "F+B", "n": 4096, "phase": "prefill", "instance": "csa2_k640"},
    {"tag": "2x", "control": "known_2x", "mode": "F+B", "n": 4096, "phase": "prefill", "instance": "csa2_k640"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 8, "phase": "decode", "instance": "decode_tp8", "cell": {"kv_length": 4096}},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 8, "phase": "decode", "instance": "decode_tp8", "cell": {"kv_length": 4096}},
)

INDEXER_CONTROLS = (
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 4096, "phase": "prefill", "instance": "l1_source"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 4096, "phase": "prefill", "instance": "l1_source"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 4096, "phase": "prefill", "instance": "l2_filtered"},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 4096, "phase": "prefill", "instance": "l2_filtered"},
    {"tag": "aa", "control": "aa", "mode": "B", "n": 4096, "phase": "prefill", "instance": "student"},
    {"tag": "2x", "control": "known_2x", "mode": "B", "n": 4096, "phase": "prefill", "instance": "student"},
    {"tag": "aa", "control": "aa", "mode": "F_inference", "n": 8, "phase": "decode", "instance": "decode_paged", "cell": {"kv_length": 4096}},
    {"tag": "2x", "control": "known_2x", "mode": "F_inference", "n": 8, "phase": "decode", "instance": "decode_paged", "cell": {"kv_length": 4096}},
)


# --------------------------------------------------------------------------- sparse_mqa hooks
def mqa_cell_id(cell):
    inst, mode, phase = cell["instance"], _MODE_SLUG[cell["mode"]], cell["phase"]
    if cell.get("scope") == "all":
        head = f"deepseek_v41-mqa-{inst}-{mode}-{phase}-all"
    elif phase == "prefill":
        head = f"deepseek_v41-mqa-{inst}-{mode}-prefill-{cell['length']}"
    else:
        head = f"deepseek_v41-mqa-{inst}-{mode}-decode-b{cell['concurrency']}-kv{cell['kv_length']}"
    return head + "-na" if cell.get("support") == "not_applicable" else head


def mqa_cells(*, phase, mode=None, lengths=None, concurrencies=None, kv_lengths=None):
    if phase not in ("prefill", "decode"):
        raise ValueError("unknown phase")
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    concurrencies = CONCURRENCIES if concurrencies is None else concurrencies
    kv_list = KV_LENGTHS if kv_lengths is None else kv_lengths
    modes = [mode] if mode else (MODES if phase == "prefill" else ("F_inference",))
    for inst, shape in SPARSE_MQA_SHAPES.items():
        for md in modes:
            if phase not in shape["phases"] or md not in shape["modes"]:
                n = PREFILL_LENGTHS[0] if phase == "prefill" else 1
                kv = kv_list[0] if phase == "decode" else None
                reason = shape.get("na_decode" if phase == "decode" else "na_prefill", "no call site")
                cell = {
                    "family": "sparse_mqa", "model": "deepseek_v41", "phase": phase, "mode": md, "instance": inst,
                    "width": MQA_D, "length": n, "concurrency": 1, "kv_length": kv, "window": None,
                    "priority": "P0", "candidate": MQA_CANDIDATE, "baseline": None, "rows": n, "rounds": rounds_for(n),
                    "support": "not_applicable", "scope": "all", "axis": "all",
                    "na_kind": "no_call_site", "reason": reason, "resource_review": False,
                }
                cell["cell_id"] = mqa_cell_id(cell)
                yield cell
                continue
            if phase == "prefill":
                for n in lengths:
                    positive(n, "length")
                    cell = {
                        "family": "sparse_mqa", "model": "deepseek_v41", "phase": "prefill", "mode": md, "instance": inst,
                        "width": MQA_D, "length": n, "concurrency": 1, "kv_length": None, "window": None,
                        "priority": "P0", "candidate": MQA_CANDIDATE, "baseline": MQA_BASELINE,
                        "rows": n, "rounds": rounds_for(n), "support": "runtime_probe_required",
                    }
                    cell["cell_id"] = mqa_cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > contract.RESOURCE_REVIEW_BYTES
                    yield cell
            else:
                for b in concurrencies:
                    positive(b, "concurrency")
                    for kv in kv_list:
                        positive(kv, "kv_length")
                        kv_bytes = b * kv * MQA_D * 2
                        point = {
                            "family": "sparse_mqa", "model": "deepseek_v41", "phase": "decode", "mode": md, "instance": inst,
                            "width": MQA_D, "length": 1, "concurrency": b, "kv_length": kv, "window": None,
                            "priority": "P0", "candidate": MQA_CANDIDATE, "rows": b, "rounds": rounds_for(b),
                        }
                        if kv_bytes * 4 > MQA_KV_BUDGET_BYTES:
                            cell = {
                                **point, "baseline": None, "support": "not_applicable", "na_kind": "kv_budget",
                                "reason": f"b={b} x kv={kv} single-GPU KV pool exceeds budget", "resource_review": False,
                            }
                        else:
                            cell = {**point, "baseline": MQA_BASELINE, "support": "runtime_probe_required"}
                        cell["cell_id"] = mqa_cell_id(cell)
                        cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > contract.RESOURCE_REVIEW_BYTES
                        yield cell


def mqa_validate_case(c, m=None):
    del m
    shape = SPARSE_MQA_SHAPES.get(c.get("instance"))
    if shape is None or c["width"] != MQA_D or "rows_per_token" in c or "routing" in c:
        raise ValueError("deepseek_v41 sparse_mqa instance/width must match SPARSE_MQA_SHAPES")
    if c["phase"] not in shape["phases"] or c["mode"] not in shape["modes"]:
        raise ValueError(f"sparse_mqa/{c['instance']} does not run ({c['phase']}, {c['mode']})")
    no_training_decode(c)
    if c["phase"] == "decode" and not isinstance(c.get("kv_length"), int):
        raise ValueError("sparse_mqa decode requires integer kv_length")


def mqa_output_names(case):
    return {
        "F_inference": ("o",), "F_training": ("o",),
        "B": ("dq", "dkv", "d_sink"), "F+B": ("o", "dq", "dkv", "d_sink"),
    }[case.get("mode", "F_inference")]


def mqa_expected_outputs(case, provider=None):
    del provider
    shape = SPARSE_MQA_SHAPES[case["instance"]]
    h = shape["heads"]
    if case["phase"] == "decode":
        return [{"shape": [case["concurrency"], h, MQA_D], "dtype": "torch.bfloat16"}]
    t = case["length"]
    specs = {
        "o": ([t, h, MQA_D], "torch.bfloat16"),
        "dq": ([t, h, MQA_D], "torch.bfloat16"),
        "dkv": ([t, MQA_D], "torch.bfloat16"),
        "d_sink": ([h], "torch.float32"),
    }
    return [{"shape": specs[n][0], "dtype": specs[n][1]} for n in mqa_output_names(case)]


def mqa_resource_parts(cell, dims=None):
    del dims
    shape = SPARSE_MQA_SHAPES[cell["instance"]]
    h, k_sel = shape["heads"], shape["k_sel"]
    if cell["phase"] == "decode":
        b, kv = cell["concurrency"], cell["kv_length"]
        return {"kv_cache": b * kv * MQA_D * 2, "q_o": 2 * b * h * MQA_D * 2, "topk": b * k_sel * 4}
    t, mode = cell["length"], cell.get("mode", "F_inference")
    q_bytes = t * h * MQA_D * 2
    parts = {"q_o": 2 * q_bytes, "kv": t * MQA_D * 2, "topk": t * k_sel * 4}
    if mode in ("B", "F+B"):
        parts.update(do_dq=2 * q_bytes, dkv=t * MQA_D * 2)
    return parts


def mqa_fidelity(cell):
    mode = cell["mode"]
    fid = {"mae": 3e-3, "cosine": 0.9998}
    if mode in ("B", "F+B"):
        t = cell.get("length", 1024)
        names = mqa_output_names(cell)
        # Candidate uses SM100 CuTe Pure-FP8 E4M3 sparse backward vs BF16 TileLang backward.
        out_mae = {"o": 3e-3, "dq": 5e-2, "dkv": 0.25, "d_sink": max(0.1, 2e-2 * math.sqrt(t))}
        out_cos = {"o": 0.9998, "dq": 0.99, "dkv": 0.99, "d_sink": 0.99}
        fid["output_mae"] = {k: out_mae[k] for k in names}
        fid["output_cosine"] = {k: out_cos[k] for k in names}
    return fid


def mqa_manifest_fidelity(cell, m):
    m["fidelity"] = mqa_fidelity(cell)


def mqa_graph_exact_required(case):
    # SM100 CuTe Pure-FP8 sparse MQA backward accumulates dKV via atomicAdd across sparse query tiles.
    # Forward output 0 in F+B remains strictly enforced as Graph/eager byte-exact by campaign/runner.
    return case.get("mode") not in ("B", "F+B")


def mqa_measurement(cell, meas):
    if cell["phase"] == "decode":
        kv_bytes = cell["concurrency"] * cell["kv_length"] * MQA_D * 2
        copies = max(1, min(MQA_DECODE_COPY_CAP, MQA_DECODE_ROTATION_BYTES // max(kv_bytes, 1)))
        meas.update(input_copies=copies, rotation_bytes=MQA_DECODE_ROTATION_BYTES)
    elif cell["length"] >= 32768 or cell["mode"] in ("B", "F+B"):
        meas["timeout_s"] = 3600


def mqa_template(*, model="deepseek_v41", mode="F_inference", instance=None):
    from .__main__ import skeleton

    inst = instance if instance in SPARSE_MQA_SHAPES else ("csa2_k640" if mode != "F_inference" else "csa2_k640")
    phase = "decode" if inst == "decode_tp8" else "prefill"
    case = {
        "model": model, "family": "sparse_mqa", "phase": phase, "mode": mode,
        "length": 1 if phase == "decode" else 1024, "concurrency": 8 if phase == "decode" else 1,
        "width": MQA_D, "instance": inst, "priority": "P0",
    }
    if phase == "decode":
        case["kv_length"] = 4096
    m = skeleton(case, (MQA_CANDIDATE, MQA_BASELINE))
    m["fidelity"] = mqa_fidelity(case)
    return m


def mqa_provider_modules(provider, case):
    del case
    prov = provider.removesuffix("_twice")
    if prov == MQA_CANDIDATE:
        return (_MOD_MQA,)
    if prov == MQA_BASELINE:
        return (_MOD_TL_MQA,)
    raise ValueError(f"unknown deepseek_v41 sparse_mqa provider {provider!r}")


def _build_prefill_topk(torch, t, k_sel, seed):
    """Vectorized causal sparse topk_idxs [T, k_sel] int32 with left-aligned 128 window + 512 older keys."""
    pos = torch.arange(t, dtype=torch.int32)
    w_len = min(MQA_SWA_K, k_sel)
    w_start = (pos - (w_len - 1)).clamp_min(0)
    w_off = torch.arange(w_len, dtype=torch.int32).unsqueeze(0)
    win = w_start.unsqueeze(1) + w_off
    win = win.masked_fill(win > pos.unsqueeze(1), -1)
    if k_sel == w_len:
        return win.contiguous()
    extra = k_sel - w_len  # 512
    # Deterministic strided selection over [0, w_start[i]) without O(T) Python loops.
    # For rows with w_start > 0, sample `extra` strictly ascending distinct slots if w_start >= extra, else [0..w_start).
    idx_off = torch.arange(extra, dtype=torch.int32).unsqueeze(0)
    avail = w_start.unsqueeze(1)  # [T, 1]
    # Stride = max(1, avail // extra) gives well-spread distinct causal keys < w_start.
    stride = (avail // extra).clamp_min(1)
    comp = idx_off * stride + ((pos.unsqueeze(1) * 7 + seed) % stride)
    comp = comp.masked_fill(comp >= avail, -1)
    return torch.cat((win, comp), dim=1).contiguous()


def _build_decode_topk(torch, b, kv_len, k_sel, seed):
    """Vectorized decode topk_idxs [B, k_sel] int32 for B requests each at length kv_len."""
    w_len = min(MQA_SWA_K, k_sel)
    w_start = max(0, kv_len - w_len)
    win = torch.arange(w_start, w_start + w_len, dtype=torch.int32)
    win = win.masked_fill(win >= kv_len, -1).unsqueeze(0).expand(b, -1).contiguous()
    extra = k_sel - w_len
    if extra <= 0:
        return win
    if w_start <= 0:
        comp = torch.full((b, extra), -1, dtype=torch.int32)
    else:
        g = torch.Generator(device="cpu").manual_seed(seed + 17)
        stride = max(1, w_start // extra)
        base = torch.arange(extra, dtype=torch.int32).unsqueeze(0) * stride
        jitter = torch.randint(0, stride, (b, extra), generator=g, dtype=torch.int32)
        comp = base + jitter
        comp = comp.masked_fill(comp >= w_start, -1)
    return torch.cat((win, comp), dim=1).contiguous()


def _make_mqa_inputs(case, seed):
    import torch

    inst, phase, mode = case["instance"], case["phase"], case["mode"]
    shape = SPARSE_MQA_SHAPES[inst]
    h, k_sel = shape["heads"], shape["k_sel"]
    if phase == "decode":
        b, kv_len = case["concurrency"], case["kv_length"]

        def _gen_dec():
            g = torch.Generator(device="cpu").manual_seed(seed)
            return {
                "x": randn_bf16((b, h, MQA_D), 0.5, g),
                "kv": randn_bf16((b, kv_len, MQA_D), 0.5, g),
                "attn_sink": torch.randn((h,), generator=g, dtype=torch.float32) * 0.5,
                "topk_idxs": _build_decode_topk(torch, b, kv_len, k_sel, seed),
            }

        return dict(load_or_build_cached_dict(torch, f"dsv41_mqa_dec_v1_B{b}_KV{kv_len}_H{h}_K{k_sel}_s{seed}", _gen_dec, mmap=True))

    t = case["length"]

    def _gen_pref():
        g = torch.Generator(device="cpu").manual_seed(seed)
        return {
            "x": randn_bf16((t, h, MQA_D), 0.5, g),
            "kv": randn_bf16((t, MQA_D), 0.5, g),
            "attn_sink": torch.randn((h,), generator=g, dtype=torch.float32) * 0.5,
            "topk_idxs": _build_prefill_topk(torch, t, k_sel, seed),
            "do": randn_bf16((t, h, MQA_D), 0.5, g),
        }

    raw = load_or_build_cached_dict(torch, f"dsv41_mqa_pref_v1_T{t}_H{h}_K{k_sel}_s{seed}", _gen_pref, mmap=True)
    return dict(raw) if mode in ("B", "F+B") else {k: v for k, v in raw.items() if k != "do"}


def _bind_mqa(provider, case, modules, d, route):
    import torch

    phase, mode = case["phase"], case["mode"]
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
    q, kv, sink, topk = d["x"], d["kv"], d["attn_sink"], d["topk_idxs"]
    is_cand = provider == MQA_CANDIDATE

    if phase == "decode":
        b, kv_len = case["concurrency"], case["kv_length"]
        if is_cand:
            mqa_mod = named["sparse_mqa"]
            pages_per_req = (kv_len + MQA_PAGE_SIZE - 1) // MQA_PAGE_SIZE
            kv_cache = torch.zeros((b * pages_per_req, MQA_PAGE_SIZE, MQA_D), device=q.device, dtype=q.dtype)
            # Pack kv [B, kv_len, D] into [B*pages_per_req, 64, D]
            flat_cache = kv_cache.view(b, pages_per_req * MQA_PAGE_SIZE, MQA_D)
            flat_cache[:, :kv_len, :].copy_(kv)
            block_table = torch.arange(b * pages_per_req, device=q.device, dtype=torch.int32).view(b, pages_per_req).contiguous()
            seq_lens = torch.full((b,), kv_len, device=q.device, dtype=torch.int32)
            run = lambda: (mqa_mod.dsv41_sparse_mqa_forward_paged(q, kv_cache, block_table, seq_lens, sink, topk),)
            run._prepared_buffers = (kv_cache, block_table, seq_lens)
            route.update(call="dsv41_sparse_mqa_forward_paged", workspace_bytes=0,
                         configuration={"B": b, "KV": kv_len, "H": MQA_H_TP8, "D": MQA_D, "K_sel": MQA_CSA2_K, "page_size": MQA_PAGE_SIZE})
            return run
        tl_mod = named["tilelang_sparse_mla"]
        q4 = q.unsqueeze(1).contiguous()
        tk3 = topk.unsqueeze(1).contiguous()
        run = lambda: (tl_mod.sparse_attn_tilelang(q4, kv, sink, tk3).squeeze(1),)
        run._prepared_buffers = (q4, tk3)
        route.update(call="veomni.tilelang_sparse_mla.sparse_attn_tilelang(decode)", workspace_bytes=None,
                     configuration={"B": b, "KV": kv_len, "H": MQA_H_TP8, "D": MQA_D, "K_sel": MQA_CSA2_K})
        return run

    # Prefill / training
    do = d.get("do")
    if is_cand:
        mqa_mod = named["sparse_mqa"]
        if mode == "F_inference":
            route.update(call="dsv41_sparse_mqa_forward_contiguous", workspace_bytes=0,
                         configuration={"T": q.shape[0], "H": q.shape[1], "D": MQA_D, "K_sel": topk.shape[1]})
            return lambda: (mqa_mod.dsv41_sparse_mqa_forward_contiguous(q, kv, sink, topk),)
        fwd = lambda tq, tkv, ts: mqa_mod.dsv41_sparse_mqa_autograd(tq, tkv, ts, topk)
        call = "dsv41_sparse_mqa_autograd"
    else:
        tl_mod = named["tilelang_sparse_mla"]
        tk3 = topk.unsqueeze(0).contiguous()
        fwd = lambda tq, tkv, ts: tl_mod.sparse_attn_tilelang(tq.unsqueeze(0), tkv.unsqueeze(0), ts, tk3).squeeze(0)
        call = "veomni.tilelang_sparse_mla.sparse_attn_tilelang"

    route.update(call=call, workspace_bytes=None,
                 configuration={"T": q.shape[0], "H": q.shape[1], "D": MQA_D, "K_sel": topk.shape[1], "mode": mode})
    if mode in ("F_inference", "F_training"):
        return lambda: (fwd(q, kv, sink),)
    if mode == "B":
        with torch.inference_mode(False):
            qr = q.detach().requires_grad_(True)
            kvr = kv.detach().requires_grad_(True)
            sr = sink.detach().requires_grad_(True)
            with torch.enable_grad():
                y0 = fwd(qr, kvr, sr)
        torch.autograd.graph.set_override_stale_capture_stream(True)

        def run_b():
            with torch.inference_mode(False), torch.enable_grad():
                return torch.autograd.grad((y0,), (qr, kvr, sr), (do,), retain_graph=True)

        run_b._saved_state = y0
        return run_b

    def run_fb():
        with torch.inference_mode(False), torch.enable_grad():
            qr = q.detach().requires_grad_(True)
            kvr = kv.detach().requires_grad_(True)
            sr = sink.detach().requires_grad_(True)
            y = fwd(qr, kvr, sr)
            dq, dkv, ds = torch.autograd.grad((y,), (qr, kvr, sr), (do,))
        return y.detach(), dq.detach(), dkv.detach(), ds.detach()

    return run_fb


def mqa_prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    base = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=_make_mqa_inputs,
        bind_fn=lambda _idx, d, route: _bind_mqa(base, c, modules, d, route),
        mut_key_fn=lambda case, d: d["do"] if case["mode"] == "B" else d["x"],
        tag="dsv41_sparse_mqa",
        warmup_inference_mode=(c["mode"] == "F_inference"),
    )


def mqa_report_describe(instance):
    return SPARSE_MQA_SHAPES[instance]["role"]


def mqa_report_info(*, fam, instance, mode, phase, baseline="", version="", **_):
    del fam, mode, phase, baseline, version
    return {
        "describe": mqa_report_describe(instance),
        "blurb": "Baseline: VeOmni TileLang Sparse MQA (`veomni.ops.kernels.dsa.vendor.tilelang_sparse_mla.sparse_attn_tilelang`).",
        "reuse": None,
    }


# --------------------------------------------------------------------------- indexer hooks
def idx_cell_id(cell):
    inst, mode, phase = cell["instance"], _MODE_SLUG[cell["mode"]], cell["phase"]
    if cell.get("scope") == "all":
        head = f"deepseek_v41-idx-{inst}-{mode}-{phase}-all"
    elif phase == "prefill":
        head = f"deepseek_v41-idx-{inst}-{mode}-prefill-{cell['length']}"
    else:
        head = f"deepseek_v41-idx-{inst}-{mode}-decode-b{cell['concurrency']}-kv{cell['kv_length']}"
    return head + "-na" if cell.get("support") == "not_applicable" else head


def idx_cells(*, phase, mode=None, lengths=None, concurrencies=None, kv_lengths=None):
    if phase not in ("prefill", "decode"):
        raise ValueError("unknown phase")
    if mode is not None and mode not in MODES:
        raise ValueError("unknown mode")
    if phase == "decode" and mode in TRAINING_MODES:
        raise ValueError(f"{mode} is a training mode: no decode phase")
    lengths = PREFILL_LENGTHS if lengths is None else lengths
    concurrencies = CONCURRENCIES if concurrencies is None else concurrencies
    kv_list = KV_LENGTHS if kv_lengths is None else kv_lengths
    modes = [mode] if mode else (MODES if phase == "prefill" else ("F_inference",))
    for inst, shape in INDEXER_SHAPES.items():
        for md in modes:
            if phase not in shape["phases"] or md not in shape["modes"]:
                reason = shape.get(
                    "na_prefill" if phase == "prefill" else "na_decode",
                    shape.get("na_bwd", shape.get("na_inf", "no call site")),
                )
                n = PREFILL_LENGTHS[0] if phase == "prefill" else 1
                kv = kv_list[0] if phase == "decode" else None
                cell = {
                    "family": "indexer", "model": "deepseek_v41", "phase": phase, "mode": md, "instance": inst,
                    "width": IDX_D, "length": n, "concurrency": 1, "kv_length": kv, "window": None,
                    "priority": "P0", "candidate": IDX_CANDIDATE, "baseline": None, "rows": n, "rounds": rounds_for(n),
                    "support": "not_applicable", "scope": "all", "axis": "all",
                    "na_kind": "no_call_site", "reason": reason, "resource_review": False,
                }
                cell["cell_id"] = idx_cell_id(cell)
                yield cell
                continue
            if phase == "prefill":
                for n in lengths:
                    positive(n, "length")
                    cell = {
                        "family": "indexer", "model": "deepseek_v41", "phase": "prefill", "mode": md, "instance": inst,
                        "width": IDX_D, "length": n, "concurrency": 1, "kv_length": None, "window": None,
                        "priority": "P0", "candidate": IDX_CANDIDATE, "baseline": IDX_BASELINE,
                        "rows": n, "rounds": rounds_for(n), "support": "runtime_probe_required",
                    }
                    cell["cell_id"] = idx_cell_id(cell)
                    cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > contract.RESOURCE_REVIEW_BYTES
                    yield cell
            else:
                for b in concurrencies:
                    positive(b, "concurrency")
                    for kv in kv_list:
                        positive(kv, "kv_length")
                        point = {
                            "family": "indexer", "model": "deepseek_v41", "phase": "decode", "mode": md, "instance": inst,
                            "width": IDX_D, "length": 1, "concurrency": b, "kv_length": kv, "window": None,
                            "priority": "P0", "candidate": IDX_CANDIDATE, "rows": b, "rounds": rounds_for(b),
                        }
                        if b * kv * IDX_D * 2 > MQA_KV_BUDGET_BYTES:
                            cell = {
                                **point, "baseline": None, "support": "not_applicable", "na_kind": "kv_budget",
                                "reason": f"b={b} x kv={kv} single-GPU indexer K cache exceeds budget", "resource_review": False,
                            }
                        else:
                            cell = {**point, "baseline": IDX_BASELINE, "support": "runtime_probe_required"}
                        cell["cell_id"] = idx_cell_id(cell)
                        cell["resource_review"] = resource_estimate(cell)["lower_bound_bytes"] > contract.RESOURCE_REVIEW_BYTES
                        yield cell


def idx_validate_case(c, m=None):
    del m
    shape = INDEXER_SHAPES.get(c.get("instance"))
    if shape is None or c["width"] != IDX_D or c["phase"] not in shape["phases"] or c["mode"] not in shape["modes"]:
        raise ValueError("deepseek_v41 indexer case must match INDEXER_SHAPES")
    no_training_decode(c)
    if c["phase"] == "decode" and not isinstance(c.get("kv_length"), int):
        raise ValueError("indexer decode requires integer kv_length")


def idx_output_names(case):
    inst, mode = case["instance"], case.get("mode", "F_inference")
    if inst in ("l1_source", "l2_filtered", "decode_paged"):
        return ("topk_idxs",)
    return {
        "F_training": ("student",),
        "B": ("dq", "dk", "dw"),
        "F+B": ("student", "dq", "dk", "dw"),
    }[mode]


def idx_expected_outputs(case, provider=None):
    del provider
    t = case["concurrency"] if case["phase"] == "decode" else case["length"]
    specs = {
        "topk_idxs": ([t, IDX_TOPK], "torch.int32"),
        "student": ([t, IDX_TOPK], "torch.float32"),
        "dq": ([t, IDX_H, IDX_D], "torch.bfloat16"),
        "dk": ([t, IDX_D], "torch.bfloat16"),
        "dw": ([t, IDX_H], "torch.float32"),
    }
    return [{"shape": specs[n][0], "dtype": specs[n][1]} for n in idx_output_names(case)]


def idx_resource_parts(cell, dims=None):
    del dims
    if cell["phase"] == "decode":
        b, kv = cell["concurrency"], cell["kv_length"]
        return {"k_cache": b * kv * IDX_D * 2, "q": b * IDX_H * IDX_D * 2, "topk": b * IDX_TOPK * 4}
    t, mode = cell["length"], cell.get("mode", "F_inference")
    q_bytes = t * IDX_H * IDX_D * 2
    parts = {"q": q_bytes, "k": t * IDX_D * 2, "w": t * IDX_H * 4, "topk": t * IDX_TOPK * 4}
    if mode in ("B", "F+B"):
        parts.update(dq=q_bytes, dk=t * IDX_D * 2, dw=t * IDX_H * 4)
    return parts


def idx_fidelity(cell):
    inst, mode = cell["instance"], cell["mode"]
    if inst in ("l1_source", "l2_filtered", "decode_paged"):
        # Fast-math TileLang vs IEEE FP32 CuTe may rarely swap a single borderline tie at slot 512.
        return {"mae": 100.0, "cosine": 0.99}
    fid = {"mae": 1e-2, "cosine": 0.999}
    if mode in ("B", "F+B"):
        t = cell.get("length", 1024)
        names = idx_output_names(cell)
        out_mae = {"student": 1e-2, "dq": 2e-2, "dk": max(5e-2, 2e-3 * math.sqrt(t)), "dw": 5e-2}
        out_cos = {"student": 0.999, "dq": 0.999, "dk": 0.995, "dw": 0.999}
        fid["output_mae"] = {k: out_mae[k] for k in names}
        fid["output_cosine"] = {k: out_cos[k] for k in names}
    return fid


def idx_manifest_fidelity(cell, m):
    m["fidelity"] = idx_fidelity(cell)


def idx_graph_exact_required(case):
    # Indexer student backward accumulates dK via atomicAdd across sparse query tiles.
    # Forward output 0 in F+B remains strictly enforced as Graph/eager byte-exact by campaign/runner.
    return case.get("mode") not in ("B", "F+B")


def idx_measurement(cell, meas):
    if cell["phase"] == "decode":
        kv_bytes = cell["concurrency"] * cell["kv_length"] * IDX_D * 2
        copies = max(1, min(MQA_DECODE_COPY_CAP, MQA_DECODE_ROTATION_BYTES // max(kv_bytes, 1)))
        meas.update(input_copies=copies, rotation_bytes=MQA_DECODE_ROTATION_BYTES)
    elif cell["length"] >= 32768 or cell["mode"] in ("B", "F+B"):
        meas["timeout_s"] = 3600


def idx_template(*, model="deepseek_v41", mode="F_inference", instance=None):
    from .__main__ import skeleton

    if instance in INDEXER_SHAPES and mode in INDEXER_SHAPES[instance]["modes"]:
        inst = instance
    elif mode in ("B", "F+B"):
        inst = "student"
    else:
        inst = "l1_source"
    phase = "decode" if inst == "decode_paged" else "prefill"
    case = {
        "model": model, "family": "indexer", "phase": phase, "mode": mode,
        "length": 1 if phase == "decode" else 1024, "concurrency": 8 if phase == "decode" else 1,
        "width": IDX_D, "instance": inst, "priority": "P0",
    }
    if phase == "decode":
        case["kv_length"] = 4096
    m = skeleton(case, (IDX_CANDIDATE, IDX_BASELINE))
    m["fidelity"] = idx_fidelity(case)
    return m


def idx_provider_modules(provider, case):
    prov = provider.removesuffix("_twice")
    if prov == IDX_CANDIDATE:
        return (_MOD_IDX,)
    if prov == IDX_BASELINE:
        if case.get("mode") in ("B", "F+B"):
            return (_MOD_TL_IDX, _MOD_TL_IDX_BWD)
        return (_MOD_TL_IDX,)
    raise ValueError(f"unknown deepseek_v41 indexer provider {provider!r}")


def _make_idx_inputs(case, seed):
    import torch

    inst, phase, mode = case["instance"], case["phase"], case["mode"]
    if phase == "decode":
        b, kv_len = case["concurrency"], case["kv_length"]

        def _gen_dec():
            g = torch.Generator(device="cpu").manual_seed(seed)
            return {
                "x": randn_bf16((b, IDX_H, IDX_D), 0.5, g),
                "k": randn_bf16((b, kv_len, IDX_D), 0.5, g),
                "weights": torch.randn((b, IDX_H), generator=g, dtype=torch.float32) * (1.0 / 64.0),
            }

        return dict(load_or_build_cached_dict(torch, f"dsv41_idx_dec_v1_B{b}_KV{kv_len}_s{seed}", _gen_dec, mmap=True))

    t = case["length"]

    def _gen():
        g = torch.Generator(device="cpu").manual_seed(seed)
        q = randn_bf16((t, IDX_H, IDX_D), 0.5, g)
        k = randn_bf16((t, IDX_D), 0.5, g)
        w = (torch.randn((t, IDX_H), generator=g, dtype=torch.float32) * (1.0 / 64.0))
        payload = {"x": q, "k": k, "weights": w}
        if inst == "l2_filtered":
            num_blocks = (t + IDX_BLOCK_SIZE - 1) // IDX_BLOCK_SIZE
            # Deterministic ascending valid candidate blocks per query (up to 2048 blocks, -1 padded).
            q_blk = (torch.arange(t, dtype=torch.int32) // IDX_BLOCK_SIZE) + 1  # visible blocks [0..q_blk)
            k_blk = min(IDX_TOPK_BLOCKS, num_blocks)
            b_off = torch.arange(k_blk, dtype=torch.int32).unsqueeze(0)
            stride = (q_blk.unsqueeze(1) // k_blk).clamp_min(1)
            cands = b_off * stride
            cands = cands.masked_fill(cands >= q_blk.unsqueeze(1), -1)
            if k_blk < IDX_TOPK_BLOCKS:
                pad = torch.full((t, IDX_TOPK_BLOCKS - k_blk), -1, dtype=torch.int32)
                cands = torch.cat((cands, pad), dim=1)
            payload["candidate_blocks"] = cands.contiguous()
        if inst == "student":
            # Valid finite causal topk_idxs [T, 512] (avoid -inf slots so MAE is well-defined and finite).
            pos = torch.arange(t, dtype=torch.int32)
            avail = pos.unsqueeze(1) + 1
            off = torch.arange(IDX_TOPK, dtype=torch.int32).unsqueeze(0)
            stride = (avail // IDX_TOPK).clamp_min(1)
            tk = (off * stride) % avail
            payload["topk_idxs"] = tk.contiguous()
            payload["d_student"] = torch.randn((t, IDX_TOPK), generator=g, dtype=torch.float32)
        return payload

    raw = load_or_build_cached_dict(torch, f"dsv41_idx_{inst}_v2_T{t}_s{seed}", _gen, mmap=True)
    if inst == "student" and mode == "F_training":
        return {k: v for k, v in raw.items() if k != "d_student"}
    return dict(raw)


def _bind_idx(provider, case, modules, d, route):
    import torch

    inst, phase, mode = case["instance"], case["phase"], case["mode"]
    named = {m.__name__.rsplit(".", 1)[-1]: m for m in modules}
    q, k, w = d["x"], d["k"], d["weights"]
    is_cand = provider == IDX_CANDIDATE

    if phase == "decode":
        b, kv_len = case["concurrency"], case["kv_length"]
        if is_cand:
            idx_mod = named["indexer"]
            pages_per_req = (kv_len + MQA_PAGE_SIZE - 1) // MQA_PAGE_SIZE
            k_cache = torch.zeros((b * pages_per_req, MQA_PAGE_SIZE, IDX_D), device=q.device, dtype=q.dtype)
            k_cache.view(b, pages_per_req * MQA_PAGE_SIZE, IDX_D)[:, :kv_len, :].copy_(k)
            block_table = torch.arange(b * pages_per_req, device=q.device, dtype=torch.int32).view(b, pages_per_req).contiguous()
            seq_lens = torch.full((b,), kv_len, device=q.device, dtype=torch.int32)
            run = lambda: (idx_mod.dsv41_indexer_topk_paged(q, k_cache, w, block_table, seq_lens, top_k=IDX_TOPK)[0],)
            run._prepared_buffers = (k_cache, block_table, seq_lens)
            route.update(call="dsv41_indexer_topk_paged", workspace_bytes=None,
                         configuration={"B": b, "KV": kv_len, "H": IDX_H, "D": IDX_D, "top_k": IDX_TOPK, "page_size": MQA_PAGE_SIZE})
            return run
        tl_mod = named["tilelang"]
        q4 = q.unsqueeze(1).contiguous()
        w3 = w.unsqueeze(1).contiguous()
        rs = torch.zeros((1,), device=q.device, dtype=torch.int32)
        re = torch.full((1,), kv_len, device=q.device, dtype=torch.int32)
        run = lambda: (tl_mod.wrapper(q4, k, w3, rs, re, IDX_TOPK, return_scores=False)[0].squeeze(1),)
        run._prepared_buffers = (q4, w3, rs, re)
        route.update(call="veomni.indexer.deepseek_v41.tilelang.wrapper(decode)", workspace_bytes=None,
                     configuration={"B": b, "KV": kv_len, "H": IDX_H, "D": IDX_D, "top_k": IDX_TOPK})
        return run

    t = case["length"]

    if inst in ("l1_source", "l2_filtered"):
        is_l1 = inst == "l1_source"
        if is_cand:
            idx_mod = named["indexer"]
            cands = None if is_l1 else d["candidate_blocks"]
            run = lambda: (
                idx_mod.dsv41_indexer_scores_and_topk_contiguous(
                    q, k, w, top_k=IDX_TOPK,
                    is_candidate_source=is_l1,
                    candidate_topk_blocks=IDX_TOPK_BLOCKS,
                    candidate_block_size=IDX_BLOCK_SIZE,
                    candidate_blocks=cands,
                )[1],
            )
            route.update(call=f"dsv41_indexer_scores_and_topk_contiguous({inst})", workspace_bytes=None,
                         configuration={"T": t, "H": IDX_H, "D": IDX_D, "top_k": IDX_TOPK, "instance": inst})
            return run
        tl_mod = named["tilelang"]
        if t % 4 != 0:
            raise Unsupported("VeOmni TileLang indexer forward requires seq_len % 4 == 0")
        q4 = q.unsqueeze(0)
        k3 = k.unsqueeze(0)
        w3 = w.unsqueeze(0)
        rs = torch.zeros((t,), device=q.device, dtype=torch.int32)
        re = torch.arange(1, t + 1, device=q.device, dtype=torch.int32)
        if is_l1:
            cand_mask = None
        else:
            from invariant_kernel.kernels.deepseek_v41.indexer import dsv41_candidate_blocks_to_mask

            num_blocks = (t + IDX_BLOCK_SIZE - 1) // IDX_BLOCK_SIZE
            cand_mask = dsv41_candidate_blocks_to_mask(d["candidate_blocks"], num_blocks).unsqueeze(0).contiguous()
        run = lambda: (
            tl_mod.wrapper(
                q4, k3, w3, rs, re, IDX_TOPK,
                return_scores=False,
                candidate_block_size=IDX_BLOCK_SIZE,
                candidate_topk_blocks=IDX_TOPK_BLOCKS,
                is_candidate_source=is_l1,
                candidates=cand_mask,
            )[0].squeeze(0),
        )
        run._prepared_buffers = (rs, re, cand_mask) if cand_mask is not None else (rs, re)
        route.update(call=f"veomni.indexer.deepseek_v41.tilelang.wrapper({inst})", workspace_bytes=None,
                     configuration={"T": t, "H": IDX_H, "D": IDX_D, "top_k": IDX_TOPK, "instance": inst})
        return run

    # student instance: F_training / B / F+B
    topk = d["topk_idxs"]
    d_student = d.get("d_student")
    if is_cand:
        idx_mod = named["indexer"]
        fwd = lambda tq, tk, tw: idx_mod.dsv41_indexer_student_scores(tq, tk, tw, topk)
        route.update(call="dsv41_indexer_student_scores", workspace_bytes=None,
                     configuration={"T": t, "H": IDX_H, "D": IDX_D, "top_k": IDX_TOPK, "mode": mode})
        if mode == "F_training":
            return lambda: (fwd(q, k, w),)
        if mode == "B":
            with torch.inference_mode(False):
                qr = q.detach().requires_grad_(True)
                kr = k.detach().requires_grad_(True)
                wr = w.detach().requires_grad_(True)
                with torch.enable_grad():
                    s0 = fwd(qr, kr, wr)
            torch.autograd.graph.set_override_stale_capture_stream(True)

            def run_b():
                with torch.inference_mode(False), torch.enable_grad():
                    return torch.autograd.grad((s0,), (qr, kr, wr), (d_student,), retain_graph=True)

            run_b._saved_state = s0
            return run_b

        def run_fb():
            with torch.inference_mode(False), torch.enable_grad():
                qr = q.detach().requires_grad_(True)
                kr = k.detach().requires_grad_(True)
                wr = w.detach().requires_grad_(True)
                s = fwd(qr, kr, wr)
                dq, dk, dw = torch.autograd.grad((s,), (qr, kr, wr), (d_student,))
            return s.detach(), dq.detach(), dk.detach(), dw.detach()

        return run_fb

    # VeOmni TileLang baseline for student
    tl_mod = named["tilelang"]
    tl_bwd = named.get("tilelang_indexer_bwd")
    rs = torch.zeros((t,), device=q.device, dtype=torch.int32)
    re = torch.arange(1, t + 1, device=q.device, dtype=torch.int32)
    if mode == "B":
        q_sbhd = q.unsqueeze(1).contiguous()
        k_sbd = k.unsqueeze(1).contiguous()
        w_sbh = w.unsqueeze(1).contiguous()
        tk3 = topk.unsqueeze(0).contiguous()
        ds3 = d_student.unsqueeze(0).contiguous()
        route.update(call="veomni.tilelang_indexer_bwd.batched_indexer_bwd", workspace_bytes=None,
                     configuration={"T": t, "H": IDX_H, "D": IDX_D, "top_k": IDX_TOPK, "mode": "B"})

        def run_tl_b():
            dq_sb, dw_sb, dk_sb = tl_bwd.batched_indexer_bwd(
                q_sbhd, w_sbh, k_sbd, tk3, ds3, cu_seqlen_ks=rs, cu_seqlen_ke=re,
            )
            return dq_sb.squeeze(1).contiguous(), dk_sb.squeeze(1).to(q.dtype).contiguous(), dw_sb.squeeze(1).contiguous()

        run_tl_b._prepared_buffers = (q_sbhd, k_sbd, w_sbh, tk3, ds3, rs, re)
        return run_tl_b

    # F_training / F+B: gather scores over the same topk_idxs via PyTorch + TileLang backward
    # (VeOmni has no standalone gather-only forward kernel; its training student forward gathers from scores).
    def _tl_student_fwd(tq, tk, tw):
        # Gather K for topk [T, 512, D], compute ReLU(Q @ K^T) * W summed over H
        safe_tk = topk.clamp_min(0)
        valid = topk >= 0
        k_sel = tk.index_select(0, safe_tk.reshape(-1)).view(t, IDX_TOPK, IDX_D)
        dots = torch.einsum("thd,tkd->thk", tq.float(), k_sel.float())
        scores = (torch.relu(dots) * tw.float().unsqueeze(-1)).sum(dim=1)
        return scores.masked_fill(~valid, -float("inf"))

    if mode == "F_training":
        route.update(call="veomni_student_scores_fwd_ref", workspace_bytes=None,
                     configuration={"T": t, "H": IDX_H, "D": IDX_D, "top_k": IDX_TOPK})
        return lambda: (_tl_student_fwd(q, k, w),)

    tk3 = topk.unsqueeze(0).contiguous()
    route.update(call="veomni_student_scores_fwd + batched_indexer_bwd", workspace_bytes=None,
                 configuration={"T": t, "H": IDX_H, "D": IDX_D, "top_k": IDX_TOPK, "mode": "F+B"})

    def run_tl_fb():
        with torch.inference_mode(False), torch.enable_grad():
            qr = q.unsqueeze(0).detach().requires_grad_(True)
            kr = k.unsqueeze(0).detach().requires_grad_(True)
            wr = w.unsqueeze(0).detach().requires_grad_(True)
            s_raw = _tl_student_fwd(qr.squeeze(0), kr.squeeze(0), wr.squeeze(0)).unsqueeze(0)
            s = tl_mod._V41TileLangIndexerStudentFunction.apply(qr, kr, wr, tk3, rs, re, s_raw)
            dq, dk, dw = torch.autograd.grad((s,), (qr, kr, wr), (d_student.unsqueeze(0),))
        return s.squeeze(0).detach(), dq.squeeze(0).detach(), dk.squeeze(0).detach(), dw.squeeze(0).detach()

    run_tl_fb._prepared_buffers = (tk3, rs, re)
    return run_tl_fb


def idx_prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    c = manifest["case"]
    base = provider.removesuffix("_twice")
    return prepare_rotated_host_inputs(
        manifest, arm, provider=provider, repeat=repeat, source=source, copies=copies,
        rotation_bytes=rotation_bytes, Prepared=Prepared, build_inputs_fn=_make_idx_inputs,
        bind_fn=lambda _idx, d, route: _bind_idx(base, c, modules, d, route),
        mut_key_fn=lambda case, d: d["d_student"] if case["mode"] == "B" else d["x"],
        tag="dsv41_indexer",
        warmup_inference_mode=(c["mode"] == "F_inference"),
    )


def idx_report_describe(instance):
    return INDEXER_SHAPES[instance]["role"]


def idx_report_info(*, fam, instance, mode, phase, baseline="", version="", **_):
    del fam, mode, phase, baseline, version
    return {
        "describe": idx_report_describe(instance),
        "blurb": "Baseline: VeOmni TileLang Indexer (`veomni.ops.kernels.dsa.indexer.deepseek_v41.tilelang` / `tilelang_indexer_bwd`).",
        "reuse": None,
    }
