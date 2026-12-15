# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Gemma 4 26B-A4B sliding-window attention (SWA) family: 25 layers, Hq=16, Hkv=8, D=256, W=1024, scale=1.0.

Separate frontends by execution regime, matching the qualified model adapters:
* ``rollout`` instance (``F_inference``): paged page-16 KV layout (NHD [blocks, 16, 8, 256]). Prefill calls
  ``gemma4_swa_paged_fused_forward`` vs FlashInfer ``BatchPrefillWithPagedKVCacheWrapper(backend="trtllm-gen")``
  (``window_left=1023``). Decode calls ``gemma4_swa_paged_forward_vllm`` (preallocated workspace outside the
  timed body) vs FlashInfer ``BatchDecodeWithPagedKVCacheWrapper(backend="trtllm-gen")``, keeping the shared
  225,280 B/tok physical model KV pool <= 100 GiB and rotating KV copies to exceed 4x L2 when small.
* ``train`` instance (``F_training`` / ``B`` / ``F+B``): contiguous BNHD-transposed [1, H, L, 256] layout.
  Candidate forward is ``gemma4_swa_contiguous_fused_forward``; backward runs
  ``gemma4_swa_backward_cute`` (SM100 CuTe backward) against compiled PyTorch ``flex_attention``
  (``flex_swa``, block mask precomputed outside the timed body) or NVIDIA cuDNN Frontend
  ``cudnn.pygraph.sdpa`` / ``sdpa_backward`` (``cudnn_swa``, selectable training baseline,
  ``diagonal_alignment=TOP_LEFT``, ``diagonal_band_right_bound=0``, ``diagonal_band_left_bound=1024``).
Q inputs are pre-scaled by ``D ** -0.5 = 1/16`` so logits stay unit-variance under ``scale=1.0``.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

import os

from ._bases import (
    GEMMA4_DECODE_COPY_CAP as DECODE_COPY_CAP,
    GEMMA4_DECODE_ROTATION_BYTES as DECODE_ROTATION_BYTES,
    GEMMA4_DECODE_ROTATION_FACTOR as DECODE_ROTATION_FACTOR,
    GEMMA4_DECODE_ROTATION_TARGET_BYTES as DECODE_ROTATION_TARGET_BYTES,
    GEMMA4_FLASHINFER_WORKSPACE_BYTES as FLASHINFER_WORKSPACE_BYTES,
    GEMMA4_GLOBAL_LAYERS as GLOBAL_LAYERS,
    GEMMA4_KV_BYTES_PER_TOKEN_MODEL as KV_BYTES_PER_TOKEN_MODEL,
    GEMMA4_KV_POOL_BUDGET_BYTES as KV_POOL_BUDGET_BYTES,
    GEMMA4_L2_REFERENCE_BYTES as L2_REFERENCE_BYTES,
    GEMMA4_Q_HEADS as Q_HEADS,
    GEMMA4_SLIDING_LAYERS as SLIDING_LAYERS,
    GEMMA4_SM_SCALE as SM_SCALE,
    Gemma4AttentionFamilyBase,
    Unsupported,
)
from .contract import TRAINING_MODES

CANDIDATE = "gemma4_swa"
PREFILL_BASELINE = "flashinfer_swa_prefill"
DECODE_BASELINE = "flashinfer_swa_decode"
TRAIN_BASELINE = "flex_swa"
CUDNN_TRAIN_BASELINE = "cudnn_swa"
TRAIN_BASELINES = (TRAIN_BASELINE, CUDNN_TRAIN_BASELINE)
BASELINES = (PREFILL_BASELINE, DECODE_BASELINE, TRAIN_BASELINE, CUDNN_TRAIN_BASELINE)
BASELINE_SLUG = {
    PREFILL_BASELINE: "fi",
    DECODE_BASELINE: "fi",
    TRAIN_BASELINE: "flex",
    CUDNN_TRAIN_BASELINE: "cudnn",
}

KV_HEADS, HEAD_DIM = 8, 256
GQA = Q_HEADS // KV_HEADS
Q_PRE_SCALE = HEAD_DIM ** -0.5
SLIDING_WINDOW = 1024
WINDOW_LEFT = SLIDING_WINDOW - 1
PAGE_SIZE = 16
KV_BYTES_PER_TOKEN_LAYER = 2 * KV_HEADS * HEAD_DIM * 2

_PAGED_FUSED = "invariant_kernel.kernels.gemma4.swa.paged_fused"
_PAGED_VLLM = "invariant_kernel.kernels.gemma4.swa.triton"
_CONTIG_FUSED = "invariant_kernel.kernels.gemma4.swa.fused"
_CUTE_BWD = "invariant_kernel.kernels.gemma4.swa.backward_cute"
_SWA_FA4 = "invariant_kernel.kernels.gemma4.swa.fa4"

_NA_ROLLOUT_TRAIN = (
    "training modes run the HF contiguous BNSD frontend (instance `train`); the paged page-16 rollout "
    "kernels have no autograd backward (instance `rollout`)"
)
_NA_TRAIN_INFER = (
    "rollout F_inference uses the paged vLLM adapters (instance `rollout`); the contiguous training "
    "kernel has no F_inference call site and no decode phase"
)

SWA_SHAPES = {
    "rollout": {
        "width": HEAD_DIM,
        "count": SLIDING_LAYERS,
        "modes": ("F_inference",),
        "na": {m: _NA_ROLLOUT_TRAIN for m in TRAINING_MODES},
        "sources": [
            "src/invariant_kernel/kernels/gemma4/swa/paged_fused.py:120",
            "src/invariant_kernel/kernels/gemma4/swa/triton.py:1056",
            "src/invariant_kernel/integrations/vllm/backends/gemma4_swa_fused.py:22",
            "src/invariant_kernel/kernels/gemma4/swa/fa4.py:1724",
        ],
    },
    "train": {
        "width": HEAD_DIM,
        "count": SLIDING_LAYERS,
        "modes": TRAINING_MODES,
        "na": {"F_inference": _NA_TRAIN_INFER},
        "sources": [
            "src/invariant_kernel/kernels/gemma4/swa/fused.py:108",
            "src/invariant_kernel/kernels/gemma4/swa/backward_cute.py:78",
            "src/invariant_kernel/kernels/gemma4/swa/fa4.py:1704",
        ],
    },
}

_BASE = Gemma4AttentionFamilyBase(
    model="gemma4",
    family="sliding_attention",
    slug="swa",
    candidate=CANDIDATE,
    shapes=SWA_SHAPES,
    baselines=BASELINES,
    baseline_slug=BASELINE_SLUG,
    head_dim=HEAD_DIM,
    page_size=PAGE_SIZE,
    kv_bytes_per_token_layer=KV_BYTES_PER_TOKEN_LAYER,
    kv_bytes_per_token_model=KV_BYTES_PER_TOKEN_MODEL,
    kv_pool_budget_bytes=KV_POOL_BUDGET_BYTES,
    decode_rotation_target_bytes=DECODE_ROTATION_TARGET_BYTES,
    decode_copy_cap=DECODE_COPY_CAP,
    shape_label="gemma4_swa.SWA_SHAPES",
    q_heads=Q_HEADS,
    kv_heads=KV_HEADS,
    sm_scale=SM_SCALE,
    window=SLIDING_WINDOW,
    prefill_baseline=PREFILL_BASELINE,
    decode_baseline=DECODE_BASELINE,
    train_baseline=TRAIN_BASELINE,
    train_baselines=TRAIN_BASELINES,
    f_training_default_baseline=CUDNN_TRAIN_BASELINE,
    train_fwd_outputs=("o", "lse"),
    dq_bwd_mae=5e-3,
    kv_cache_tag="gemma4_swa_kv",
    train_cache_tag="gemma4_swa_train",
    err_label="sliding_attention",
)

# --------------------------------------------------------------------------- budget, copies, matrix
kv_cache_bytes = _BASE.kv_cache_bytes
engine_kv_bytes = _BASE.engine_kv_bytes
fits_kv_budget = _BASE.fits_kv_budget
decode_copies = _BASE.decode_copies
swa_cell_id = _BASE.cell_id
kv_budget_reason = _BASE.kv_budget_reason
allowed_baseline = _BASE.allowed_baseline
allowed_baselines = _BASE.allowed_baselines
validate_case = _BASE.validate_case
candidate_of = _BASE.candidate_of
baseline_of = _BASE.baseline_of
output_names = _BASE.output_names
expected_outputs = _BASE.expected_outputs
resource_parts = _BASE.resource_parts
manifest_fidelity = _BASE.manifest_fidelity
measurement = _BASE.measurement
describe_not_applicable = _BASE.describe_not_applicable
report_describe = _BASE.report_describe
SWA_CONTROLS = _BASE.make_controls()


def allowed_candidates(mode):
    del mode
    return (CANDIDATE,)


def swa_cells(*, phase, mode=None, lengths=None, concurrencies=None, kv_lengths=None,
              instances=None, baselines=None, window=SLIDING_WINDOW):
    return _BASE.cells(
        phase=phase, mode=mode, lengths=lengths, concurrencies=concurrencies,
        kv_lengths=kv_lengths, instances=instances, baselines=baselines, window=window,
    )


def template(*, model="gemma4", mode="F_inference", instance=None, baseline=None):
    return _BASE.template(model=model, mode=mode, instance=instance, baseline=baseline)


# --------------------------------------------------------------------------- deterministic inputs & bindings
def provider_modules(provider, case):
    base = provider.removesuffix("_twice")
    if base == CANDIDATE:
        mode = case.get("mode", "F_inference")
        if mode == "F_inference":
            return (_PAGED_VLLM,) if case.get("phase") == "decode" else (_PAGED_FUSED, _PAGED_VLLM, _CONTIG_FUSED, _SWA_FA4)
        if mode == "F_training":
            return (_CONTIG_FUSED, _PAGED_VLLM, _SWA_FA4)
        return (_CONTIG_FUSED, _PAGED_VLLM, _CUTE_BWD, _SWA_FA4)
    if base == PREFILL_BASELINE:
        return ("flashinfer.prefill",)
    if base == DECODE_BASELINE:
        return ("flashinfer.decode",)
    if base == TRAIN_BASELINE:
        return ("torch.nn.attention.flex_attention",)
    if base == CUDNN_TRAIN_BASELINE:
        return ("cudnn",)
    raise ValueError(f"unknown sliding_attention provider {provider!r}")


def _swa_mask_mod(b, h, q_idx, kv_idx):
    del b, h
    return (q_idx >= kv_idx) & ((q_idx - kv_idx) < SLIDING_WINDOW)


def _swa_block_mask(torch, length, device):
    from torch.nn.attention.flex_attention import create_block_mask

    with torch.inference_mode(False):
        return torch.compile(create_block_mask)(_swa_mask_mod, B=None, H=None, Q_LEN=length, KV_LEN=length, device=device)


def _bind_rollout_prefill(torch, base, named, d, shared, route):
    if base != CANDIDATE:
        return _BASE.bind_flashinfer_paged_prefill(torch, named, d, shared, route)
    q, kc, vc = d["q"], d["k_cache"], d["v_cache"]
    length = q.shape[0]
    pages = length // PAGE_SIZE
    fn = named["paged_fused"].gemma4_swa_paged_fused_forward
    qsl = shared.setdefault("qsl", torch.tensor([0, length], dtype=torch.int32, device=q.device))
    sl = shared.setdefault("sl", torch.tensor([length], dtype=torch.int32, device=q.device))
    bt = shared.setdefault("bt", torch.arange(pages, dtype=torch.int32, device=q.device).unsqueeze(0))

    def run():
        out, _, _ = fn(
            q, kc, vc,
            query_start_loc=qsl, seq_lens=sl, block_table=bt,
            max_query_len=length, max_seq_len=length, scale=SM_SCALE,
        )
        return (out,)

    route.update(
        call="gemma4_swa_paged_fused_forward",
        workspace_bytes=0,
        configuration={
            "layout": "NHD paged [blocks,16,8,256]", "window": SLIDING_WINDOW,
            "sm_scale": SM_SCALE, "q_pre_scale": Q_PRE_SCALE, "causal": True,
        },
    )
    return run


def _bind_rollout_decode(torch, base, named, d, shared, route, *, concurrency, kv_length):
    if base != CANDIDATE:
        return _BASE.bind_flashinfer_paged_decode(
            torch, named, d, shared, route, concurrency=concurrency, kv_length=kv_length,
        )
    pages_per_req = kv_length // PAGE_SIZE
    total_pages = concurrency * pages_per_req
    q, kc, vc = d["q"], d["k_cache"], d["v_cache"]
    mod = named["triton"]
    qsl = shared.setdefault("qsl", torch.arange(0, concurrency + 1, dtype=torch.int32, device=q.device))
    sl = shared.setdefault("sl", torch.full((concurrency,), kv_length, dtype=torch.int32, device=q.device))
    bt = shared.setdefault("bt", torch.arange(total_pages, dtype=torch.int32, device=q.device).view(concurrency, pages_per_req))
    ws = shared.get("workspace")
    if ws is None:
        ws = mod.allocate_gemma4_swa_workspace(
            num_query_tokens=concurrency, max_query_len=1, max_seq_len=kv_length, device=q.device,
        )
        shared["workspace"] = ws

    def run():
        out, _, _ = mod.gemma4_swa_paged_forward_vllm(
            q, kc, vc,
            query_start_loc=qsl, seq_lens=sl, block_table=bt,
            max_query_len=1, max_seq_len=kv_length, scale=SM_SCALE, workspace=ws,
        )
        return (out,)

    ws_bytes = sum(t.numel() * t.element_size() for t in ws.__dict__.values() if hasattr(t, "numel"))
    route.update(
        call="gemma4_swa_paged_forward_vllm",
        workspace_bytes=ws_bytes,
        configuration={
            "layout": "NHD paged [blocks,16,8,256]", "window": SLIDING_WINDOW,
            "sm_scale": SM_SCALE, "q_pre_scale": Q_PRE_SCALE, "workspace": "preallocated outside timed body",
        },
    )
    return run


def _cudnn_plan_name(graph):
    try:
        if hasattr(graph, "get_execution_plan_count") and graph.get_execution_plan_count() > 0:
            return str(graph.get_plan_name_at_index(0))
    except Exception:
        pass
    eng = getattr(graph, "selected_engine", None)
    return str(eng) if eng is not None else None


def _finalize_cudnn_graph(cudnn_mod, graph, *, direction: str, length: int, backend_ver=None):
    unsupported_exc = getattr(cudnn_mod, "cudnnGraphNotSupportedError", RuntimeError)
    try:
        graph.validate()
        graph.build_operation_graph()
        graph.create_execution_plans([cudnn_mod.heur_mode.A, cudnn_mod.heur_mode.FALLBACK])
        graph.check_support()
        graph.build_plans()
        return int(graph.get_workspace_size()), _cudnn_plan_name(graph)
    except (unsupported_exc, RuntimeError) as exc:
        raise Unsupported(
            f"cudnn_swa {direction} unsupported (backend={backend_ver}, L={length}, D={HEAD_DIM}, W={SLIDING_WINDOW}): {exc}"
        ) from exc


def _build_cudnn_swa_fwd_graph(cudnn_mod, handle, q, k, v, *, backend_ver=None):
    length = int(q.shape[2])
    g = cudnn_mod.pygraph(
        io_data_type=cudnn_mod.data_type.BFLOAT16,
        intermediate_data_type=cudnn_mod.data_type.FLOAT,
        compute_data_type=cudnn_mod.data_type.FLOAT,
        handle=handle,
    )
    qt, kt, vt = g.tensor_like(q), g.tensor_like(k), g.tensor_like(v)
    ot, stt = g.sdpa(
        q=qt, k=kt, v=vt, attn_scale=SM_SCALE,
        diagonal_alignment=cudnn_mod.diagonal_alignment.TOP_LEFT,
        diagonal_band_right_bound=0, diagonal_band_left_bound=SLIDING_WINDOW, generate_stats=True,
    )
    ot.set_output(True).set_dim(list(q.shape)).set_stride(list(q.stride()))
    stt.set_output(True).set_dim([1, Q_HEADS, length, 1]).set_stride([Q_HEADS * length, length, 1, 1]).set_data_type(
        cudnn_mod.data_type.FLOAT
    )
    ws_bytes, plan_name = _finalize_cudnn_graph(cudnn_mod, g, direction="forward", length=length, backend_ver=backend_ver)
    return g, (qt, kt, vt, ot, stt), ws_bytes, plan_name


def _build_cudnn_swa_bwd_graph(cudnn_mod, handle, q, k, v, o_sample, do, stats_sample, *, backend_ver=None):
    length = int(q.shape[2])
    gb = cudnn_mod.pygraph(
        io_data_type=cudnn_mod.data_type.BFLOAT16,
        intermediate_data_type=cudnn_mod.data_type.FLOAT,
        compute_data_type=cudnn_mod.data_type.FLOAT,
        handle=handle,
    )
    qtb, ktb, vtb = gb.tensor_like(q), gb.tensor_like(k), gb.tensor_like(v)
    otb, dotb, sttb = gb.tensor_like(o_sample), gb.tensor_like(do), gb.tensor_like(stats_sample)
    dqtb, dktb, dvtb = gb.sdpa_backward(
        q=qtb, k=ktb, v=vtb, o=otb, dO=dotb, stats=sttb, attn_scale=SM_SCALE,
        diagonal_alignment=cudnn_mod.diagonal_alignment.TOP_LEFT,
        diagonal_band_right_bound=0, diagonal_band_left_bound=SLIDING_WINDOW,
    )
    for out_t, ref in ((dqtb, q), (dktb, k), (dvtb, v)):
        out_t.set_output(True).set_dim(list(ref.shape)).set_stride(list(ref.stride()))
    ws_bytes, plan_name = _finalize_cudnn_graph(cudnn_mod, gb, direction="backward", length=length, backend_ver=backend_ver)
    return gb, (qtb, ktb, vtb, otb, dotb, sttb, dqtb, dktb, dvtb), ws_bytes, plan_name


def _bind_cudnn_train(torch, mode, cudnn_mod, d, shared, route, *, cudnn_state=None):
    q, k, v, do = d["q"], d["k"], d["v"], d.get("do")
    length = int(q.shape[2])
    state = shared if cudnn_state is None else cudnn_state
    backend_ver = cudnn_mod.backend_version_string() if hasattr(cudnn_mod, "backend_version_string") else None

    handle = state.get("cudnn_handle")
    if handle is None:
        handle = cudnn_mod.create_handle()
        state["cudnn_handle"] = handle
    fwd_entry = state.get("cudnn_fwd")
    if fwd_entry is None:
        fwd_entry = _build_cudnn_swa_fwd_graph(cudnn_mod, handle, q, k, v, backend_ver=backend_ver)
        state["cudnn_fwd"] = fwd_entry
    fwd_graph, (qt, kt, vt, ot, stt), fwd_ws_bytes, fwd_plan_name = fwd_entry

    bwd_ws_bytes, bwd_plan_name = 0, None
    if mode in ("B", "F+B"):
        bwd_entry = state.get("cudnn_bwd")
        if bwd_entry is None:
            o_sample = torch.empty_like(q)
            stats_sample = torch.empty((1, Q_HEADS, length, 1), dtype=torch.float32, device=q.device)
            bwd_entry = _build_cudnn_swa_bwd_graph(
                cudnn_mod, handle, q, k, v, o_sample, do, stats_sample, backend_ver=backend_ver
            )
            state["cudnn_bwd"] = bwd_entry
        bwd_graph, (qtb, ktb, vtb, otb, dotb, sttb, dqtb, dktb, dvtb), bwd_ws_bytes, bwd_plan_name = bwd_entry

    ws_bytes = max(fwd_ws_bytes, bwd_ws_bytes)
    ws = shared.get("cudnn_workspace")
    if ws is None or ws.numel() < ws_bytes:
        ws = torch.empty(ws_bytes, dtype=torch.uint8, device=q.device)
        shared["cudnn_workspace"] = ws

    def _set_active_stream():
        stream_ptr = torch.cuda.current_stream().cuda_stream if q.is_cuda else 0
        cudnn_mod.set_stream(handle=handle, stream=stream_ptr)

    if mode == "F_training":
        def run():
            o = torch.empty_like(q)
            stats = torch.empty((1, Q_HEADS, length, 1), dtype=torch.float32, device=q.device)
            _set_active_stream()
            fwd_graph.execute({qt: q, kt: k, vt: v, ot: o, stt: stats}, ws, handle=handle)
            return (o, stats.squeeze(-1))
    elif mode == "B":
        o0 = torch.empty_like(q)
        stats0 = torch.empty((1, Q_HEADS, length, 1), dtype=torch.float32, device=q.device)
        _set_active_stream()
        fwd_graph.execute({qt: q, kt: k, vt: v, ot: o0, stt: stats0}, ws, handle=handle)

        def run():
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            _set_active_stream()
            bwd_graph.execute(
                {qtb: q, ktb: k, vtb: v, otb: o0, dotb: do, sttb: stats0, dqtb: dq, dktb: dk, dvtb: dv},
                ws, handle=handle,
            )
            return (dq, dk, dv)

        run._saved_state = (o0, stats0)
    else:
        def run():
            o = torch.empty_like(q)
            stats = torch.empty((1, Q_HEADS, length, 1), dtype=torch.float32, device=q.device)
            dq, dk, dv = torch.empty_like(q), torch.empty_like(k), torch.empty_like(v)
            _set_active_stream()
            fwd_graph.execute({qt: q, kt: k, vt: v, ot: o, stt: stats}, ws, handle=handle)
            bwd_graph.execute(
                {qtb: q, ktb: k, vtb: v, otb: o, dotb: do, sttb: stats, dqtb: dq, dktb: dk, dvtb: dv},
                ws, handle=handle,
            )
            return (o, dq, dk, dv)

    route.update(
        call="cudnn.pygraph.sdpa" + ("/sdpa_backward" if mode in ("B", "F+B") else ""),
        workspace_bytes=ws_bytes,
        configuration={
            "layout": "BNSD [1,H,L,256]", "window": SLIDING_WINDOW,
            "diagonal_alignment": "TOP_LEFT", "diagonal_band_left_bound": SLIDING_WINDOW,
            "diagonal_band_right_bound": 0, "sm_scale": SM_SCALE, "generate_stats": True,
            "cudnn_backend_version": backend_ver, "fwd_plan": fwd_plan_name, "bwd_plan": bwd_plan_name,
            "graph_build": "outside timed body",
        },
    )
    return run


def _bind_train(torch, base, mode, named, d, shared, route, *, cudnn_state=None):
    q, k, v, do = d["q"], d["k"], d["v"], d.get("do")
    length = q.shape[2]
    if base == CANDIDATE:
        fwd_fn = named["fused"].gemma4_swa_contiguous_fused_forward
        if mode == "F_training":
            run = lambda: fwd_fn(q, k, v, scale=SM_SCALE)[:2]
        else:
            bwd_fn = named["backward_cute"].gemma4_swa_backward_cute
            if mode == "B":
                o0, lse0, _ = fwd_fn(q, k, v, scale=SM_SCALE)
                run = lambda: bwd_fn(q, k, v, o0, lse0, do)
                run._saved_state = (o0, lse0)
            else:
                def run():
                    o, lse, _ = fwd_fn(q, k, v, scale=SM_SCALE)
                    return (o, *bwd_fn(q, k, v, o, lse, do))
        bwd_name = "none" if mode == "F_training" else "gemma4_swa_backward_cute"
        route.update(
            call="gemma4_swa_contiguous_fused_forward" + ("" if mode == "F_training" else f"/{bwd_name}"),
            workspace_bytes=0,
            configuration={
                "layout": "BNSD [1,H,L,256]", "window": SLIDING_WINDOW, "sm_scale": SM_SCALE,
                "q_pre_scale": Q_PRE_SCALE, "backward_path": bwd_name,
            },
        )
        return run

    if base == CUDNN_TRAIN_BASELINE:
        return _bind_cudnn_train(torch, mode, named["cudnn"], d, shared, route, cudnn_state=cudnn_state)

    fa_mod = named["flex_attention"]
    bm = shared.get("block_mask")
    if bm is None:
        bm = _swa_block_mask(torch, length, q.device)
        shared["block_mask"] = bm
    compiled = shared.get("compiled_flex")
    if compiled is None:
        if mode == "B":
            torch._functorch.config.donated_buffer = False
        with torch.inference_mode(False):
            compiled = torch.compile(fa_mod.flex_attention)
        shared["compiled_flex"] = compiled

    if mode == "F_training":
        def run():
            with torch.inference_mode(False):
                out, aux = compiled(
                    q, k, v, block_mask=bm, scale=SM_SCALE, enable_gqa=True,
                    return_aux=fa_mod.AuxRequest(lse=True),
                )
            return (out, aux.lse)
    elif mode == "B":
        with torch.inference_mode(False), torch.enable_grad():
            qg, kg, vg = (t.detach().requires_grad_(True) for t in (q, k, v))
            out0 = compiled(qg, kg, vg, block_mask=bm, scale=SM_SCALE, enable_gqa=True)
        torch.autograd.graph.set_override_stale_capture_stream(True)

        def run():
            with torch.inference_mode(False), torch.enable_grad():
                return torch.autograd.grad(out0, (qg, kg, vg), do, retain_graph=True)
        run._saved_state = out0
    else:
        with torch.inference_mode(False):
            qg, kg, vg = (t.detach().requires_grad_(True) for t in (q, k, v))

        def run():
            with torch.inference_mode(False), torch.enable_grad():
                out = compiled(qg, kg, vg, block_mask=bm, scale=SM_SCALE, enable_gqa=True)
                dq, dk, dv = torch.autograd.grad(out, (qg, kg, vg), do)
            return (out.detach(), dq, dk, dv)

    route.update(
        call="torch.compile(flex_attention)" + ("/autograd.grad" if mode in ("B", "F+B") else ""),
        workspace_bytes=0,
        configuration={
            "layout": "BNSD [1,H,L,256]", "window": SLIDING_WINDOW, "sm_scale": SM_SCALE,
            "enable_gqa": True, "block_mask": "compiled outside timed body",
            "inductor_cache_dir": os.environ.get("TORCHINDUCTOR_CACHE_DIR"),
            "override_stale_capture_stream": mode == "B",
        },
    )
    return run


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    return _BASE.prepare(
        manifest, arm,
        provider=provider, repeat=repeat, modules=modules, source=source,
        copies=copies, rotation_bytes=rotation_bytes, Prepared=Prepared,
        bind_decode_fn=_bind_rollout_decode,
        bind_prefill_fn=_bind_rollout_prefill,
        bind_train_fn=lambda torch, base, mode, named, d, shared, route, state: _bind_train(
            torch, base, mode, named, d, shared, route, cudnn_state=state
        ),
    )


def report_info(*, fam, instance, mode, phase, baseline="", version="", **_):
    del fam, mode, phase
    describe = report_describe(instance)
    if baseline == PREFILL_BASELINE:
        blurb = (f"Baseline: FlashInfer {version} BatchPrefillWithPagedKVCacheWrapper (backend=trtllm-gen, "
                 f"kv_layout=NHD, window_left={WINDOW_LEFT}, plan outside timed body).")
    elif baseline == DECODE_BASELINE:
        blurb = (f"Baseline: FlashInfer {version} BatchDecodeWithPagedKVCacheWrapper (backend=trtllm-gen, "
                 f"kv_layout=NHD, window_left={WINDOW_LEFT}, logits_soft_cap=0.0, hot L2 with KV rotation >= 4x L2).")
    elif baseline == CUDNN_TRAIN_BASELINE:
        blurb = (f"Baseline: NVIDIA cuDNN {version} `cudnn.pygraph.sdpa` / `sdpa_backward` "
                 f"(diagonal_alignment=TOP_LEFT, diagonal_band_left_bound={SLIDING_WINDOW}, "
                 f"diagonal_band_right_bound=0, graph built outside timed body).")
    else:
        blurb = (f"Baseline: PyTorch {version} compiled flex_attention (`create_block_mask` precomputed outside "
                 f"timed body; window_left={WINDOW_LEFT}, enable_gqa=True).")
    return {"describe": describe, "blurb": blurb, "reuse": None}
