# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT
"""Gemma 4 26B-A4B global full-attention family: 5 layers, Hq=16, Hkv=2, D=512, page=32, scale=1.0.

Separate frontends by execution regime, matching the qualified model adapters:
* ``rollout`` instance (``F_inference``): paged page-32 KV layout (NHD [blocks, 32, 2, 512]).
  - Prefill calls ``gemma4_fa4_phase.runtime.Attention(..., route="virtual", workspace=None)`` against
    FlashInfer ``BatchPrefillWithPagedKVCacheWrapper(backend="trtllm-gen")``.
  - Decode calls ``gemma4_fa4_phase.runtime.Attention`` (with preallocated ``workspace_size_bytes(B, 1, kv, 512)``
    outside the timed body) against FlashInfer ``BatchDecodeWithPagedKVCacheWrapper(backend="trtllm-gen")``
    (``logits_soft_cap=0.0``), keeping the shared 225,280 B/tok physical model KV pool <= 100 GiB and rotating
    KV copies to exceed 4x L2 when small.
* ``train`` instance (``F_training`` / ``B`` / ``F+B``): contiguous BNSD [1, H, L, 512] layout (matching
  ``Gemma4FA4ContiguousAttention`` and ``invariant_attention.py``). Candidate runs pre-planned virtual-split
  ``Attention(..., route="virtual", workspace=None)`` forward + Triton ``FlashAttnGQAFunction.backward``
  (``softmax_exp2=True, output_layout_bnhd=False``) against PyTorch ``F.scaled_dot_product_attention``
  with zero-copy GQA-expanded K/V (dispatched to ``SDPBackend.EFFICIENT_ATTENTION`` in O(L) memory).
Q inputs are pre-scaled by ``D ** -0.5`` so logits stay unit-variance under ``scale=1.0``.

Importing this module is CPU-only and imports no torch (torch is imported inside functions).
"""
from __future__ import annotations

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
)
from .contract import TRAINING_MODES

CANDIDATE = "gemma4_attention"
PREFILL_BASELINE = "flashinfer_gemma4_prefill"
DECODE_BASELINE = "flashinfer_gemma4_decode"
TRAIN_BASELINE = "sdpa_gemma4_attn"
BASELINES = (PREFILL_BASELINE, DECODE_BASELINE, TRAIN_BASELINE)
BASELINE_SLUG = {PREFILL_BASELINE: "fi", DECODE_BASELINE: "fi", TRAIN_BASELINE: "sdpa"}

KV_HEADS, HEAD_DIM = 2, 512
GQA = Q_HEADS // KV_HEADS
Q_PRE_SCALE = HEAD_DIM ** -0.5
PAGE_SIZE = 32
REGION_SIZE = 512
TILE_N = 32
KV_BYTES_PER_TOKEN_LAYER = 2 * KV_HEADS * HEAD_DIM * 2

_RUNTIME = "invariant_kernel.kernels.gemma4.attention.fa4.runtime"
_DECODE = "invariant_kernel.kernels.gemma4.attention.fa4.decode"
_DECODE_SM100 = "invariant_kernel.kernels.gemma4.attention.fa4.decode_sm100"
_PRODUCER = "invariant_kernel.kernels.gemma4.attention.fa4.producer"
_MERGE = "invariant_kernel.kernels.common.fa4.merge"
_HF_FRONTEND = "invariant_kernel.integrations.transformers.gemma4.attention_fa4"
_TRAIN_ATTN = "invariant_kernel.kernels.gemma4.attention.training_attention"
_BWD_SM100 = "invariant_kernel.kernels.gemma4.attention.bwd_sm100"

_NA_ROLLOUT_TRAIN = (
    "training modes run the HF contiguous BNSD frontend (instance `train`); the paged page-32 rollout "
    "kernels have no autograd backward (instance `rollout`)"
)
_NA_TRAIN_INFER = (
    "rollout F_inference uses the paged vLLM adapter (instance `rollout`); the contiguous training "
    "kernel has no F_inference call site and no decode phase"
)

ATTN_SHAPES = {
    "rollout": {
        "width": HEAD_DIM,
        "count": GLOBAL_LAYERS,
        "modes": ("F_inference",),
        "na": {m: _NA_ROLLOUT_TRAIN for m in TRAINING_MODES},
        "sources": [
            "src/invariant_kernel/kernels/gemma4/attention/fa4/runtime.py",
            "src/invariant_kernel/kernels/gemma4/attention/fa4/decode.py",
            "src/invariant_kernel/kernels/gemma4/attention/fa4/decode_sm100.py",
            "src/invariant_kernel/integrations/vllm/backends/gemma4_fa4.py",
        ],
    },
    "train": {
        "width": HEAD_DIM,
        "count": GLOBAL_LAYERS,
        "modes": TRAINING_MODES,
        "na": {"F_inference": _NA_TRAIN_INFER},
        "sources": [
            "src/invariant_kernel/kernels/gemma4/attention/fa4/runtime.py",
            "src/invariant_kernel/kernels/gemma4/attention/training_attention.py",
            "src/invariant_kernel/integrations/transformers/gemma4/attention_fa4.py",
            "src/invariant_kernel/integrations/transformers/gemma4/invariant_attention.py",
            "src/invariant_kernel/kernels/gemma4/attention/bwd_sm100.py",
        ],
    },
}

_BASE = Gemma4AttentionFamilyBase(
    model="gemma4",
    family="attention",
    slug="attn",
    candidate=CANDIDATE,
    shapes=ATTN_SHAPES,
    baselines=BASELINES,
    baseline_slug=BASELINE_SLUG,
    head_dim=HEAD_DIM,
    page_size=PAGE_SIZE,
    kv_bytes_per_token_layer=KV_BYTES_PER_TOKEN_LAYER,
    kv_bytes_per_token_model=KV_BYTES_PER_TOKEN_MODEL,
    kv_pool_budget_bytes=KV_POOL_BUDGET_BYTES,
    decode_rotation_target_bytes=DECODE_ROTATION_TARGET_BYTES,
    decode_copy_cap=DECODE_COPY_CAP,
    shape_label="gemma4_attention.ATTN_SHAPES",
    allow_twice_candidate=True,
    q_heads=Q_HEADS,
    kv_heads=KV_HEADS,
    sm_scale=SM_SCALE,
    window=None,
    prefill_baseline=PREFILL_BASELINE,
    decode_baseline=DECODE_BASELINE,
    train_baseline=TRAIN_BASELINE,
    train_baselines=(TRAIN_BASELINE,),
    train_fwd_outputs=("o",),
    dq_bwd_mae=1e-2,
    kv_cache_tag="gemma4_attn_kv",
    train_cache_tag="gemma4_attn_train",
    err_label="gemma4 attention",
    long_prefill_overrides=True,
)

# --------------------------------------------------------------------------- matrix & contract
kv_cache_bytes = _BASE.kv_cache_bytes
engine_kv_bytes = _BASE.engine_kv_bytes
fits_kv_budget = _BASE.fits_kv_budget
decode_copies = _BASE.decode_copies
attn_cell_id = _BASE.cell_id
kv_budget_reason = _BASE.kv_budget_reason
allowed_baseline = _BASE.allowed_baseline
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
ATTN_CONTROLS = _BASE.make_controls()


def attn_cells(*, phase, mode=None, lengths=None, concurrencies=None, kv_lengths=None,
               instances=None, baselines=None):
    return _BASE.cells(
        phase=phase, mode=mode, lengths=lengths, concurrencies=concurrencies,
        kv_lengths=kv_lengths, instances=instances, baselines=baselines,
    )


def template(*, model="gemma4", mode="F_inference", instance=None):
    return _BASE.template(model=model, mode=mode, instance=instance)


def graph_exact_required(case):
    """Whether the candidate must be Graph/eager byte-exact across all outputs.

    Backward on Gemma 4 global D=512 (KV_HEADS=2, TILE_N=32) enables Q_SPLITS_DKV > 1
    BF16 atomic accumulation when raw_grid_dkv = cdiv(L, 32) * 2 < 256 (L < 4096 at B=1).
    Forward outputs remain strictly Graph/eager deterministic across all lengths.
    """
    if case.get("mode") in ("B", "F+B"):
        raw_grid_dkv = ((int(case["length"]) + TILE_N - 1) // TILE_N) * KV_HEADS
        return raw_grid_dkv >= 256
    return True


# --------------------------------------------------------------------------- deterministic inputs & bindings
def provider_modules(provider, case):
    base = provider.removesuffix("_twice")
    if base == CANDIDATE:
        mode = case.get("mode", "F_inference")
        if mode == "F_inference":
            return (_RUNTIME, _PRODUCER, _MERGE, _DECODE, _DECODE_SM100)
        if mode == "F_training":
            return (_RUNTIME, _PRODUCER, _MERGE, _HF_FRONTEND)
        return (_RUNTIME, _PRODUCER, _MERGE, _HF_FRONTEND, _TRAIN_ATTN, _BWD_SM100)
    if base == PREFILL_BASELINE:
        return ("flashinfer.prefill",)
    if base == DECODE_BASELINE:
        return ("flashinfer.decode",)
    if base == TRAIN_BASELINE:
        return ("torch.nn.functional", "torch.nn.attention")
    raise ValueError(f"unknown gemma4 attention provider {provider!r}")


def _bind_rollout_prefill(torch, base, named, d, shared, route):
    if base != CANDIDATE:
        return _BASE.bind_flashinfer_paged_prefill(torch, named, d, shared, route)
    q, kc, vc = d["q"], d["k_cache"], d["v_cache"]
    length, pages = q.shape[0], kc.shape[0]
    rt = named["runtime"]
    bt = shared.setdefault("bt", torch.arange(pages, dtype=torch.int32, device=q.device).unsqueeze(0))
    uk = shared.setdefault("uk", torch.tensor([length], dtype=torch.int32, device=q.device))
    out_buf = torch.empty((1, length, Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=q.device)
    plan = rt.Attention(
        q.unsqueeze(0), kc, vc,
        output=out_buf,
        config=rt.Config(region_size=REGION_SIZE, tile_n=TILE_N),
        page_table=bt,
        seqused_k=uk,
        kv_capacity=length,
        route="virtual",
        workspace=None,
        validate_metadata=False,
    )

    def run():
        plan.run()
        return (out_buf[0],)

    route.update(
        call="gemma4_fa4_phase.runtime.Attention(route='virtual').run",
        workspace_bytes=0,
        configuration={
            "layout": "NHD paged [blocks,32,2,512]", "page_size": PAGE_SIZE,
            "region_size": REGION_SIZE, "tile_n": TILE_N, "route": "virtual",
            "sm_scale": SM_SCALE, "q_pre_scale": Q_PRE_SCALE, "causal": True,
            "plan": "outside timed body",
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
    rt = named["runtime"]
    ws_bytes = rt.workspace_size_bytes(concurrency, 1, kv_length, REGION_SIZE)
    ws = shared.get("workspace")
    if ws is None:
        ws = torch.empty(ws_bytes, dtype=torch.uint8, device=q.device)
        shared["workspace"] = ws
    bt = shared.setdefault("bt", torch.arange(total_pages, dtype=torch.int32, device=q.device).view(concurrency, pages_per_req))
    uq = shared.setdefault("uq", torch.ones(concurrency, dtype=torch.int32, device=q.device))
    uk = shared.setdefault("uk", torch.full((concurrency,), kv_length, dtype=torch.int32, device=q.device))
    out_buf = torch.empty((concurrency, 1, Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=q.device)
    plan = rt.Attention(
        q.view(concurrency, 1, Q_HEADS, HEAD_DIM), kc, vc,
        output=out_buf,
        config=rt.Config(region_size=REGION_SIZE, tile_n=TILE_N),
        page_table=bt,
        seqused_q=uq,
        seqused_k=uk,
        kv_capacity=kv_length,
        workspace=ws,
        workspace_limit_bytes=ws_bytes,
        validate_metadata=False,
    )

    def run():
        plan.run()
        return (out_buf[:, 0],)

    route.update(
        call="gemma4_fa4_phase.runtime.Attention(decode).run",
        workspace_bytes=ws_bytes,
        configuration={
            "layout": "NHD paged [blocks,32,2,512]", "page_size": PAGE_SIZE,
            "region_size": REGION_SIZE, "tile_n": TILE_N,
            "sm_scale": SM_SCALE, "q_pre_scale": Q_PRE_SCALE,
            "workspace": "preallocated outside timed body", "plan": "outside timed body",
        },
    )
    return run


class _Ctx:
    def __init__(self, saved_tensors):
        self.saved_tensors = saved_tensors
        self.causal = True
        self.slide_size = 0
        self.scale = SM_SCALE
        self.softmax_exp2 = True
        self.output_layout_bnhd = False


_INT32_MAX = (1 << 31) - 1


def _sdpa_needs_head_to_batch_fold(mode: str, length: int) -> bool:
    """True when PyTorch EFFICIENT_ATTENTION backward `head_id * strideH` overflows signed int32."""
    return mode in ("B", "F+B") and (Q_HEADS - 1) * int(length) * HEAD_DIM > _INT32_MAX


def _bind_train(torch, base, mode, named, d, shared, route):
    del shared
    q, k, v, do = d["q"], d["k"], d["v"], d.get("do")
    length = q.shape[2]
    if base == CANDIDATE:
        rt = named["runtime"]
        qq_buf = torch.empty((1, length, Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=q.device)
        out_bnhd = torch.empty((1, length, Q_HEADS, HEAD_DIM), dtype=torch.bfloat16, device=q.device)
        out_bhnd = out_bnhd.permute(0, 2, 1, 3)
        plan = rt.Attention(
            qq_buf, k.transpose(1, 2), v.transpose(1, 2),
            output=out_bnhd,
            config=rt.Config(region_size=REGION_SIZE, tile_n=TILE_N),
            route="virtual",
            workspace=None,
        )
        if mode == "F_training":
            def run():
                qq_buf.copy_(q.transpose(1, 2))
                plan.run()
                return (out_bhnd,)
            run._prepared_buffers = (qq_buf, out_bnhd)
        else:
            triton_bwd = named["training_attention"].FlashAttnGQAFunction.backward
            if mode == "B":
                qq_buf.copy_(q.transpose(1, 2))
                _, lse0 = plan.run()
                ctx0 = _Ctx((q, k, v, out_bhnd, lse0))
                run = lambda: triton_bwd(ctx0, do)[:3]
                run._saved_state = ctx0
                run._prepared_buffers = (qq_buf,)
            else:
                def run():
                    qq_buf.copy_(q.transpose(1, 2))
                    _, lse = plan.run()
                    ctx = _Ctx((q, k, v, out_bhnd, lse))
                    return (out_bhnd, *triton_bwd(ctx, do)[:3])
                run._prepared_buffers = (qq_buf, out_bnhd)
        bwd_name = "none" if mode == "F_training" else "FlashAttnGQAFunction.backward"
        route.update(
            call="gemma4_fa4_phase.runtime.Attention(route='virtual').run" + ("" if mode == "F_training" else f"/{bwd_name}"),
            workspace_bytes=0,
            configuration={
                "layout": "BNSD [1,H,L,512]", "region_size": REGION_SIZE, "tile_n": TILE_N,
                "sm_scale": SM_SCALE, "q_pre_scale": Q_PRE_SCALE, "causal": True,
                "backward_path": bwd_name, "plan": "outside timed body",
            },
        )
        return run

    F = named["functional"]
    attn_mod = named["attention"]
    sdpa_kernel, efficient = attn_mod.sdpa_kernel, attn_mod.SDPBackend.EFFICIENT_ATTENTION
    fold_heads = _sdpa_needs_head_to_batch_fold(mode, length)

    def expand_kv(x):
        target = (Q_HEADS, 1, length, HEAD_DIM) if fold_heads else (1, Q_HEADS, length, HEAD_DIM)
        return x.unsqueeze(2).expand(-1, -1, GQA, -1, -1).reshape(target)

    def sdpa_fwd(q_in, k_in, v_in):
        if fold_heads:
            # PyTorch EFFICIENT_ATTENTION backward (fmha_cutlassB) computes head_id * strideH
            # in signed int32 while batch_id * strideB is int64. Zero-copy viewing [1, Hq, L, D]
            # as [Hq, 1, L, D] preserves layout, memory, and CUTLASS kernel without int32 overflow.
            return F.scaled_dot_product_attention(
                q_in.view(Q_HEADS, 1, length, HEAD_DIM),
                expand_kv(k_in), expand_kv(v_in), is_causal=True, scale=SM_SCALE,
            ).view(1, Q_HEADS, length, HEAD_DIM)
        return F.scaled_dot_product_attention(
            q_in, expand_kv(k_in), expand_kv(v_in), is_causal=True, scale=SM_SCALE
        )

    if mode == "F_training":
        def run():
            with torch.inference_mode(False), sdpa_kernel(efficient):
                return (sdpa_fwd(q, k, v),)
    elif mode == "B":
        with torch.inference_mode(False), torch.enable_grad(), sdpa_kernel(efficient):
            qg, kg, vg = (t.detach().requires_grad_(True) for t in (q, k, v))
            out0 = sdpa_fwd(qg, kg, vg)
        torch.autograd.graph.set_override_stale_capture_stream(True)

        def run():
            with torch.inference_mode(False), torch.enable_grad(), sdpa_kernel(efficient):
                return torch.autograd.grad(out0, (qg, kg, vg), do, retain_graph=True)
        run._saved_state = out0
    else:
        with torch.inference_mode(False):
            qg, kg, vg = (t.detach().requires_grad_(True) for t in (q, k, v))

        def run():
            with torch.inference_mode(False), torch.enable_grad(), sdpa_kernel(efficient):
                out = sdpa_fwd(qg, kg, vg)
                dq, dk, dv = torch.autograd.grad(out, (qg, kg, vg), do)
            return (out.detach(), dq, dk, dv)

    cfg = {
        "layout": "BNSD [1,H,L,512]", "sdpa_backend": "EFFICIENT_ATTENTION",
        "gqa_expansion": "zero-copy expand/reshape [1,2,L,512]->[1,16,L,512]",
        "sm_scale": SM_SCALE, "causal": True,
        "override_stale_capture_stream": mode == "B",
    }
    if fold_heads:
        cfg["head_to_batch_view"] = True
    route.update(
        call="F.scaled_dot_product_attention(EFFICIENT_ATTENTION)" + ("/autograd.grad" if mode in ("B", "F+B") else ""),
        workspace_bytes=0,
        configuration=cfg,
    )
    return run


def prepare(manifest, arm, *, provider, repeat, modules, source, copies, rotation_bytes, Prepared):
    return _BASE.prepare(
        manifest, arm,
        provider=provider, repeat=repeat, modules=modules, source=source,
        copies=copies, rotation_bytes=rotation_bytes, Prepared=Prepared,
        bind_decode_fn=_bind_rollout_decode,
        bind_prefill_fn=_bind_rollout_prefill,
        bind_train_fn=lambda torch, base, mode, named, d, shared, route, _state: _bind_train(
            torch, base, mode, named, d, shared, route
        ),
    )


def report_info(*, fam, instance, mode, phase, baseline="", version="", **_):
    del fam, mode, phase
    describe = report_describe(instance)
    if baseline == PREFILL_BASELINE:
        blurb = (f"Baseline: FlashInfer {version} BatchPrefillWithPagedKVCacheWrapper (backend=trtllm-gen, "
                 f"kv_layout=NHD, page_size={PAGE_SIZE}, causal=True, plan outside timed body).")
    elif baseline == DECODE_BASELINE:
        blurb = (f"Baseline: FlashInfer {version} BatchDecodeWithPagedKVCacheWrapper (backend=trtllm-gen, "
                 f"kv_layout=NHD, page_size={PAGE_SIZE}, logits_soft_cap=0.0, hot L2 with KV rotation >= 4x L2).")
    else:
        blurb = (f"Baseline: PyTorch {version} `F.scaled_dot_product_attention` (`SDPBackend.EFFICIENT_ATTENTION`, "
                 f"zero-copy GQA K/V expand [1,2,L,512]->[1,16,L,512], is_causal=True).")
    return {"describe": describe, "blurb": blurb, "reuse": None, "title": f"baseline `{baseline}`" if baseline else None}
