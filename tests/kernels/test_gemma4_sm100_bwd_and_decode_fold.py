# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 Gemma 4 D=512 backward Gate 2 fidelity and decode/prefill Gate 1 parity."""

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
    pytest.skip("Gemma FA4 SM100 tests require SM100", allow_module_level=True)

from invariant_kernel.integrations.transformers.gemma4.invariant_attention import (  # noqa: E402
    _InvariantFrontierAttention,
)
from invariant_kernel.kernels.gemma4.attention.bwd_sm100 import (  # noqa: E402
    is_sm100_d512_bwd_eligible,
)
from invariant_kernel.kernels.gemma4.attention.fa4 import runtime as rt  # noqa: E402
from invariant_kernel.kernels.gemma4.attention.fa4.decode import library as decode_library  # noqa: E402
from invariant_kernel.kernels.gemma4.attention.fa4.decode_sm100 import (  # noqa: E402
    Sm100Decode,
    _compile_kernel,
    _get_dummies,
    select_sm100_decode_fold_k0,
    select_sm100_decode_q128_d_splits,
)
from invariant_kernel.kernels.gemma4.attention.training_attention import FlashAttnGQAFunction  # noqa: E402

DEVICE = torch.device("cuda")


from _shared.numerics import diff_bits as _bit_diff_count

def _make_paged_decode_inputs(b: int, cap: int, *, seed: int, uk_vals=None, nan_tail: bool = True):
    g = torch.Generator(device="cpu").manual_seed(seed)
    tile_n = 32
    n_pages = cap // tile_n
    total_pages = b * n_pages + 4
    q = torch.randn((b, 1, 16, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    k = torch.randn((total_pages, tile_n, 2, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    v = torch.randn((total_pages, tile_n, 2, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    pt = torch.randperm(b * n_pages, generator=g, dtype=torch.int32).view(b, n_pages).to(DEVICE)
    if uk_vals is None:
        uk = torch.full((b,), cap, device=DEVICE, dtype=torch.int32)
    else:
        uk = torch.tensor(uk_vals, device=DEVICE, dtype=torch.int32)
    if nan_tail:
        for bi in range(b):
            valid = int(uk[bi].item())
            if valid < cap:
                for p in range(valid // tile_n, n_pages):
                    pid = int(pt[bi, p].item())
                    tok0 = max(0, valid - p * tile_n)
                    k[pid, tok0:].fill_(float("nan"))
                    v[pid, tok0:].fill_(1234.5)
    return q, k, v, pt, uk


class _BwdCtx:
    def __init__(self, saved_tensors, *, scale=1.0, output_layout_bnhd=False):
        self.saved_tensors = saved_tensors
        self.causal = True
        self.slide_size = 0
        self.scale = scale
        self.softmax_exp2 = True
        self.output_layout_bnhd = output_layout_bnhd


@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_d512_bwd_eligibility_contract():
    q = torch.empty((1, 16, 256, 512), dtype=torch.bfloat16, device=DEVICE)
    k = torch.empty((1, 2, 256, 512), dtype=torch.bfloat16, device=DEVICE)
    v = torch.empty_like(k)
    o = torch.empty_like(q)
    do = torch.empty_like(q)
    lse = torch.empty((1, 16, 256), dtype=torch.float32, device=DEVICE)
    base = dict(causal=True, slide_size=0, softmax_exp2=True)
    assert is_sm100_d512_bwd_eligible(q, k, v, o, lse, do, **base)
    assert is_sm100_d512_bwd_eligible(
        q[:, :, :128], k[:, :, :128], v[:, :, :128], o[:, :, :128], lse[:, :, :128], do[:, :, :128], **base
    )
    assert not is_sm100_d512_bwd_eligible(
        q[:, :, :0], k[:, :, :0], v[:, :, :0], o[:, :, :0], lse[:, :, :0], do[:, :, :0], **base
    )
    assert not is_sm100_d512_bwd_eligible(q, k, v, o, lse, do, **{**base, "causal": False})
    assert not is_sm100_d512_bwd_eligible(q, k, v, o, lse, do, **{**base, "slide_size": 128})
    assert not is_sm100_d512_bwd_eligible(q, k, v, o, lse, do, **{**base, "softmax_exp2": False})
    q300 = torch.empty((1, 16, 300, 512), dtype=torch.bfloat16, device=DEVICE)
    k300 = torch.empty((1, 2, 300, 512), dtype=torch.bfloat16, device=DEVICE)
    assert is_sm100_d512_bwd_eligible(
        q300, k300, torch.empty_like(k300), torch.empty_like(q300),
        torch.empty((1, 16, 300), dtype=torch.float32, device=DEVICE), torch.empty_like(q300), **base
    )


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
@pytest.mark.parametrize("b,seq_len,scale,use_autograd", [
    (1, 256, 1.0, False),
    (1, 384, 1.0, False),
    (2, 256, 1.0, False),
    (1, 512, 0.25, False),
    (1, 1024, 1.0, True),
    # Zero-padded SM100 backward (small & non-multiple of 128)
    (1, 128, 1.0, False),
    (1, 300, 1.0, False),
])
def test_sm100_d512_bwd_gate2_fidelity(b, seq_len, scale, use_autograd):
    g = torch.Generator(device="cpu").manual_seed(1000 + b * 31 + seq_len)
    q = (torch.randn((b, 16, seq_len, 512), generator=g, dtype=torch.float32) * (512 ** -0.5)).to(torch.bfloat16).to(DEVICE)
    k = torch.randn((b, 2, seq_len, 512), generator=g, dtype=torch.float32).to(torch.bfloat16).to(DEVICE)
    v = torch.randn((b, 2, seq_len, 512), generator=g, dtype=torch.float32).to(torch.bfloat16).to(DEVICE)
    do = torch.randn((b, 16, seq_len, 512), generator=g, dtype=torch.float32).to(torch.bfloat16).to(DEVICE)

    qr, kr, vr = [x.detach().clone().requires_grad_(True) for x in (q, k, v)]
    with torch.nn.attention.sdpa_kernel(torch.nn.attention.SDPBackend.EFFICIENT_ATTENTION):
        o_ref = torch.nn.functional.scaled_dot_product_attention(
            qr, kr.repeat_interleave(8, dim=1), vr.repeat_interleave(8, dim=1),
            is_causal=True, scale=scale,
        )
    dq_ref, dk_ref, dv_ref = torch.autograd.grad(o_ref, (qr, kr, vr), do)

    if use_autograd:
        qc, kc, vc = [x.detach().clone().requires_grad_(True) for x in (q, k, v)]
        out_bnhd = _InvariantFrontierAttention.apply(qc, kc, vc, 0, scale)
        dq, dk, dv = torch.autograd.grad(out_bnhd, (qc, kc, vc), do.permute(0, 2, 1, 3).contiguous())
    elif scale == 1.0:
        out_bnhd = torch.empty((b, seq_len, 16, 512), dtype=torch.bfloat16, device=DEVICE)
        out_bhnd = out_bnhd.permute(0, 2, 1, 3)
        plan = rt.Attention(
            q.transpose(1, 2).contiguous(), k.transpose(1, 2), v.transpose(1, 2),
            output=out_bnhd, config=rt.Config(region_size=512, tile_n=32),
            route="virtual", workspace=None,
        )
        _, lse = plan.run()
        ctx = _BwdCtx((q, k, v, out_bhnd, lse), scale=scale)
        dq, dk, dv = FlashAttnGQAFunction.backward(ctx, do)[:3]
    else:
        scores = torch.matmul(q.float(), k.repeat_interleave(8, dim=1).float().transpose(-2, -1)) * scale
        mask = torch.triu(torch.ones((seq_len, seq_len), device=DEVICE, dtype=torch.bool), diagonal=1)
        scores = scores.masked_fill(mask, float("-inf"))
        lse = torch.logsumexp(scores, dim=-1)
        probs = torch.exp(scores - lse.unsqueeze(-1)).to(torch.bfloat16)
        out_bhnd = torch.matmul(probs.float(), v.repeat_interleave(8, dim=1).float()).to(torch.bfloat16)
        ctx = _BwdCtx((q, k, v, out_bhnd, lse), scale=scale)
        dq, dk, dv = FlashAttnGQAFunction.backward(ctx, do)[:3]

    torch.cuda.synchronize()
    for name, cand, ref, max_mae in (("dq", dq, dq_ref, 1e-2), ("dk", dk, dk_ref, 5e-3), ("dv", dv, dv_ref, 5e-3)):
        cf = cand.float().flatten()
        rf = ref.float().flatten()
        assert torch.isfinite(cf).all(), f"{name} non-finite"
        mae = (cf - rf).abs().mean().item()
        cos = torch.nn.functional.cosine_similarity(cf, rf, dim=0).item()
        assert mae <= max_mae and cos >= 0.999, f"{name}: mae={mae}, cos={cos}"


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
@pytest.mark.parametrize("mode", ["B", "F+B"])
def test_sm100_d512_bwd_cuda_graph_changed_input(mode):
    seq_len = 512
    g = torch.Generator(device="cpu").manual_seed(777)
    q = (torch.randn((1, 16, seq_len, 512), generator=g, dtype=torch.float32) * (512 ** -0.5)).to(torch.bfloat16).to(DEVICE)
    k = torch.randn((1, 2, seq_len, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    v = torch.randn((1, 2, seq_len, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    do = torch.randn((1, 16, seq_len, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    cfg = rt.Config(region_size=512, tile_n=32)

    if mode == "B":
        out_bnhd = torch.empty((1, seq_len, 16, 512), dtype=torch.bfloat16, device=DEVICE)
        out_bhnd = out_bnhd.permute(0, 2, 1, 3)
        plan = rt.Attention(
            q.transpose(1, 2).contiguous(), k.transpose(1, 2), v.transpose(1, 2),
            output=out_bnhd, config=cfg, route="virtual", workspace=None,
        )
        _, lse0 = plan.run()
        ctx0 = _BwdCtx((q, k, v, out_bhnd, lse0))
        run = lambda: FlashAttnGQAFunction.backward(ctx0, do)[:3]
        mut = do
    else:
        qq_buf = torch.empty((1, seq_len, 16, 512), dtype=torch.bfloat16, device=DEVICE)
        out_bnhd = torch.empty((1, seq_len, 16, 512), dtype=torch.bfloat16, device=DEVICE)
        out_bhnd = out_bnhd.permute(0, 2, 1, 3)
        plan = rt.Attention(
            qq_buf, k.transpose(1, 2), v.transpose(1, 2),
            output=out_bnhd, config=cfg, route="virtual", workspace=None,
        )

        def run():
            qq_buf.copy_(q.transpose(1, 2))
            _, lse = plan.run()
            ctx = _BwdCtx((q, k, v, out_bhnd, lse))
            return (out_bhnd, *FlashAttnGQAFunction.backward(ctx, do)[:3])

        mut = q

    torch.autograd.graph.set_override_stale_capture_stream(True)
    for _ in range(2):
        run()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        out_g = run()
    mut.view(-1)[0].add_(1)
    graph.replay()
    torch.cuda.synchronize()
    graph_snap = tuple(t.clone() for t in out_g)
    eager = run()
    torch.cuda.synchronize()
    for a, b in zip(graph_snap, eager):
        assert _bit_diff_count(a, b) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate2
def test_sm100_d512_bwd_327680_int64_indexing():
    """Verify 64-bit stride/pointer indexing across int32-overflowing heads at L=327680."""
    seq_len = 327680
    g = torch.Generator(device=DEVICE).manual_seed(3511)
    q = (torch.randn((1, 16, seq_len, 512), generator=g, dtype=torch.bfloat16, device=DEVICE) * (512 ** -0.5)).to(torch.bfloat16)
    k = torch.randn((1, 2, seq_len, 512), generator=g, dtype=torch.bfloat16, device=DEVICE)
    v = torch.randn((1, 2, seq_len, 512), generator=g, dtype=torch.bfloat16, device=DEVICE)
    do = torch.randn((1, 16, seq_len, 512), generator=g, dtype=torch.bfloat16, device=DEVICE)
    assert q.stride(0) > (1 << 31) - 1
    assert 15 * q.stride(1) > (1 << 31) - 1

    qq_buf = torch.empty((1, seq_len, 16, 512), dtype=torch.bfloat16, device=DEVICE)
    out_bnhd = torch.empty((1, seq_len, 16, 512), dtype=torch.bfloat16, device=DEVICE)
    out_bhnd = out_bnhd.permute(0, 2, 1, 3)
    plan = rt.Attention(
        qq_buf, k.transpose(1, 2), v.transpose(1, 2),
        output=out_bnhd, config=rt.Config(region_size=512, tile_n=32),
        route="virtual", workspace=None,
    )
    qq_buf.copy_(q.transpose(1, 2))
    _, lse = plan.run()
    assert is_sm100_d512_bwd_eligible(q, k, v, out_bhnd, lse, do, causal=True, slide_size=0, softmax_exp2=True)
    ctx = _BwdCtx((q, k, v, out_bhnd, lse), scale=1.0)
    dq, dk, dv = FlashAttnGQAFunction.backward(ctx, do)[:3]
    torch.cuda.synchronize()
    assert torch.isfinite(dq).all() and torch.isfinite(dk).all() and torch.isfinite(dv).all()

    pos = seq_len - 1
    for hq in (0, 12, 13, 14, 15):
        hkv = hq // 8
        qi, ki, vi, doi = q[0, hq, pos].float(), k[0, hkv, :pos + 1].float(), v[0, hkv, :pos + 1].float(), do[0, hq, pos].float()
        p = torch.softmax(ki @ qi, dim=0)
        ds = p * ((vi @ doi) - (doi * (p @ vi)).sum())
        dq_ref = ds @ ki
        dq_cand = dq[0, hq, pos].float()
        mae = (dq_cand - dq_ref).abs().mean().item()
        cos = torch.nn.functional.cosine_similarity(dq_cand, dq_ref, dim=0).item()
        assert mae <= 1e-2 and cos >= 0.9995, f"hq={hq} pos={pos}: mae={mae}, cos={cos}"

    for hkv in (0, 1):
        kj, vj = k[0, hkv, pos].float(), v[0, hkv, pos].float()
        dk_ref = torch.zeros(512, device=DEVICE, dtype=torch.float32)
        dv_ref = torch.zeros(512, device=DEVICE, dtype=torch.float32)
        for hq in range(hkv * 8, (hkv + 1) * 8):
            qs = q[0, hq, pos:].float()
            dos = do[0, hq, pos:].float()
            os_ = out_bhnd[0, hq, pos:].float()
            lses = lse[0, hq, pos:].float()
            pj = torch.exp((qs @ kj) - lses)
            dsj = pj * ((dos @ vj) - (dos * os_).sum(dim=-1))
            dv_ref += pj @ dos
            dk_ref += dsj @ qs
        dk_cos = torch.nn.functional.cosine_similarity(dk[0, hkv, pos].float(), dk_ref, dim=0).item()
        dv_cos = torch.nn.functional.cosine_similarity(dv[0, hkv, pos].float(), dv_ref, dim=0).item()
        assert dk_cos >= 0.9995 and dv_cos >= 0.9995, f"hkv={hkv}: dk_cos={dk_cos}, dv_cos={dv_cos}"

    stream = torch.cuda.Stream()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        dq_g, dk_g, dv_g = FlashAttnGQAFunction.backward(ctx, do)[:3]
    graph.replay()
    torch.cuda.synchronize()
    assert _bit_diff_count(dq_g, dq) == 0
    assert _bit_diff_count(dk_g, dk) == 0
    assert _bit_diff_count(dv_g, dv) == 0
    del q, k, v, do, qq_buf, out_bnhd, out_bhnd, lse, dq, dk, dv, dq_g, dk_g, dv_g, graph, plan, ctx
    torch.cuda.empty_cache()


@pytest.mark.gpu
@pytest.mark.sm100
def test_sm100_decode_fold_validation():
    assert select_sm100_decode_fold_k0(2, 2048, 4, 2, 3) == 0
    with pytest.raises(ValueError, match="Invalid fold_k0"):
        Sm100Decode(1, 512, 512, True, False, DEVICE, fold_k0=2)
    with pytest.raises(ValueError, match="Invalid fold_k0"):
        Sm100Decode(2, 2048, 512, True, False, DEVICE, fold_k0=1)
    with pytest.raises(ValueError, match="Invalid fold_k0"):
        Sm100Decode(2, 2048, 512, True, False, DEVICE, fold_k0=4)


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("b,cap,nc,fk0,mm,m6,uks", [
    (2, 2048, 2, 2, 10, False, [2048, 123]),
    (2, 2048, 2, 2, 0, False, [0, 777]),
    (2, 2048, 2, 2, 0, True, [2048, 600]),
    (2, 8192, 4, 4, 11, False, [8192, 700]),
    (2, 8192, 3, 6, 12, False, [8192, 777]),
    (2, 16384, 4, 4, 14, False, [16384, 2500]),
    (2, 16384, 4, 4, 15, False, [16384, 0]),
    (2, 32768, 8, 8, 37, False, [32768, 700]),
    (2, 32768, 8, 8, 38, False, [32768, 1500]),
    (2, 65536, 4, 32, 38, False, [65536, 0]),
])
def test_sm100_decode_fold_prefix_zero_ulp_vs_virtual(b, cap, nc, fk0, mm, m6, uks):
    cfg = rt.Config(region_size=512, tile_n=32)
    splits = (cap + 511) // 512
    q, k, v, pt, uk = _make_paged_decode_inputs(b, cap, seed=500 + mm + fk0, uk_vals=uks, nan_tail=True)
    ov_buf = torch.empty_like(q)
    ov, lv = rt.Attention(q, k, v, output=ov_buf, config=cfg, page_table=pt, seqused_k=uk, route="virtual").run()

    od = torch.empty_like(q)
    lse_buf = torch.empty((b, 1, 16), device=DEVICE, dtype=torch.float32)
    p0 = torch.empty((b * 16, splits, 512), device=DEVICE, dtype=torch.float32)
    l0 = torch.empty((b * 16, splits), device=DEVICE, dtype=torch.float32)
    fn = _compile_kernel(3, 2, 2, 8, 2, 24, True, True, True, False, False, True, DEVICE.index or 0)
    dummies = _get_dummies(DEVICE)
    qv = q[:, 0, :, :].view(b, 2, 8, 512).permute(2, 3, 1, 0)
    kv = k.permute(1, 3, 2, 0)
    vv = v.permute(3, 1, 2, 0)
    ov_v = od.view(b, 16, 512)
    lv_v = lse_buf.view(b, 16)
    fn(qv, kv, vv, ov_v, lv_v, p0, l0, pt, uk, dummies["idx"], b, nc, splits, fk0, cap)
    lib = decode_library()
    stream = torch.cuda.current_stream(DEVICE).cuda_stream
    st = lib.launch_phase_merge_fast(mm, int(m6), 1, p0.data_ptr(), l0.data_ptr(), ov_v.data_ptr(), lv_v.data_ptr(), splits, b * 16, fk0, stream)
    assert st == 0
    ld = lse_buf.permute(0, 2, 1)
    torch.cuda.synchronize()
    assert _bit_diff_count(od, ov) == 0
    assert _bit_diff_count(ld, lv) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("b,cap", [
    (1, 512), (1, 2048), (2, 2048), (48, 2048), (64, 2048), (128, 2048),
    (16, 8192), (24, 8192), (32, 8192), (8, 16384), (2, 131072),
])
def test_sm100_decode_bind_and_cuda_graph_changed_input(b, cap):
    cfg = rt.Config(region_size=512, tile_n=32)
    q1, k1, v1, pt1, uk1 = _make_paged_decode_inputs(
        b, cap, seed=901, uk_vals=[cap if i % 2 == 0 else max(0, cap - 700) for i in range(b)], nan_tail=True,
    )
    q2, k2, v2, pt2, uk2 = _make_paged_decode_inputs(
        b, cap, seed=902, uk_vals=[min(cap, max(0, 100 * i)) for i in range(b)], nan_tail=True,
    )
    q_s, k_s, v_s, pt_s, uk_s = q1.clone(), k1.clone(), v1.clone(), pt1.clone(), uk1.clone()
    att = rt.Attention(q_s, k_s, v_s, output=torch.empty_like(q_s), config=cfg, page_table=pt_s, seqused_k=uk_s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        og, lg = att.run()
    graph.replay()
    og1, lg1 = og.clone(), lg.clone()
    ov1, lv1 = rt.Attention(q1, k1, v1, output=torch.empty_like(q1), config=cfg, page_table=pt1, seqused_k=uk1, route="virtual").run()
    torch.cuda.synchronize()
    assert _bit_diff_count(og1, ov1) == 0 and _bit_diff_count(lg1, lv1) == 0

    q_s.copy_(q2); k_s.copy_(k2); v_s.copy_(v2); pt_s.copy_(pt2); uk_s.copy_(uk2)
    graph.replay()
    og2, lg2 = og.clone(), lg.clone()
    ov2, lv2 = rt.Attention(q2, k2, v2, output=torch.empty_like(q2), config=cfg, page_table=pt2, seqused_k=uk2, route="virtual").run()
    torch.cuda.synchronize()
    assert _bit_diff_count(og2, ov2) == 0 and _bit_diff_count(lg2, lv2) == 0

    out2 = torch.empty_like(q2)
    att.release_bindings()
    att.bind(q2, k2, v2, out2, page_table=pt2, seqused_k=uk2)
    ob2, lb2 = att.run()
    torch.cuda.synchronize()
    assert _bit_diff_count(ob2, ov2) == 0 and _bit_diff_count(lb2, lv2) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("seq_len", [1024, 16384, 32768])
def test_prefill_tuned_evict_bind_and_graph_zero_ulp(seq_len):
    cfg = rt.Config(region_size=512, tile_n=32)
    g = torch.Generator(device="cpu").manual_seed(42 + seq_len)
    pages = seq_len // 32
    q1 = torch.randn((1, seq_len, 16, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    k1 = torch.randn((pages, 32, 2, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    v1 = torch.randn((pages, 32, 2, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    pt1 = torch.randperm(pages, generator=g, dtype=torch.int32).view(1, pages).to(DEVICE)
    uk1 = torch.tensor([seq_len - 37], dtype=torch.int32, device=DEVICE)
    for tok in range(seq_len - 37, seq_len):
        pid = int(pt1[0, tok // 32].item())
        k1[pid, tok % 32].fill_(float("nan"))
        v1[pid, tok % 32].fill_(1234.5)

    out_v = torch.empty_like(q1)
    plan = rt.Attention(
        q1, k1, v1, output=out_v, config=cfg, page_table=pt1, seqused_k=uk1,
        kv_capacity=seq_len, route="virtual", validate_metadata=False,
    )
    ov, lv = plan.run()
    ws_b = rt.workspace_size_bytes(1, seq_len, seq_len, 512)
    ws = torch.empty(ws_b, dtype=torch.uint8, device=DEVICE)
    od, ld = rt.Attention(
        q1, k1, v1, output=torch.empty_like(q1), config=cfg, page_table=pt1, seqused_k=uk1,
        kv_capacity=seq_len, route="decode", workspace=ws, workspace_limit_bytes=ws_b, validate_metadata=False,
    ).run()
    torch.cuda.synchronize()
    assert _bit_diff_count(ov, od) == 0 and _bit_diff_count(lv, ld) == 0

    gq, gk, gv, gbt, guk, gout = q1.clone(), k1.clone(), v1.clone(), pt1.clone(), uk1.clone(), torch.empty_like(q1)
    plan.release_bindings()
    plan.bind(gq, gk, gv, gout, page_table=gbt, seqused_k=guk)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        _, glse = plan.run()
    gq.neg_()
    guk.fill_(seq_len - 129)
    for tok in range(seq_len - 129, seq_len):
        pid = int(gbt[0, tok // 32].item())
        gk[pid, tok % 32].fill_(float("nan"))
        gv[pid, tok % 32].fill_(99.0)
    graph.replay()
    ro, rl = rt.Attention(
        gq, gk, gv, output=torch.empty_like(gq), config=cfg, page_table=gbt, seqused_k=guk,
        kv_capacity=seq_len, route="virtual", validate_metadata=False,
    ).run()
    torch.cuda.synchronize()
    assert _bit_diff_count(gout, ro) == 0 and _bit_diff_count(glse, rl) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_contiguous_ftrain_unified_schedule_pdf_zero_ulp():
    seq_len = 32768
    cfg = rt.Config(region_size=512, tile_n=32)
    g = torch.Generator(device="cpu").manual_seed(2026)
    q = torch.randn((1, seq_len, 16, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    k = torch.randn((1, seq_len, 2, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    v = torch.randn((1, seq_len, 2, 512), generator=g, dtype=torch.bfloat16).to(DEVICE)
    f_plan = rt.Attention(q, k, v, output=torch.empty_like(q), config=cfg, route="virtual")
    assert f_plan._virtual_dual
    of, lf = f_plan.run()

    pages = seq_len // 32
    pt = torch.arange(pages, dtype=torch.int32, device=DEVICE).view(1, pages)
    kp = k.view(pages, 32, 2, 512).contiguous()
    vp = v.view(pages, 32, 2, 512).contiguous()
    op, lp = rt.Attention(
        q, kp, vp, output=torch.empty_like(q), config=cfg, page_table=pt,
        kv_capacity=seq_len, route="virtual", validate_metadata=False,
    ).run()
    torch.cuda.synchronize()
    assert _bit_diff_count(of, op) == 0 and _bit_diff_count(lf, lp) == 0

    for pos in (0, 511, 512, 16384, seq_len - 1):
        qd = q[:, pos : pos + 1].contiguous()
        ukd = torch.tensor([pos + 1], dtype=torch.int32, device=DEVICE)
        ws_b = rt.workspace_size_bytes(1, 1, seq_len, 512)
        ws = torch.empty(ws_b, dtype=torch.uint8, device=DEVICE)
        od, ld = rt.Attention(
            qd, kp, vp, output=torch.empty_like(qd), config=cfg, page_table=pt,
            seqused_k=ukd, kv_capacity=seq_len, workspace=ws, workspace_limit_bytes=ws_b,
            validate_metadata=False,
        ).run()
        torch.cuda.synchronize()
        assert _bit_diff_count(of[:, pos : pos + 1], od) == 0
        assert _bit_diff_count(lf[:, :, pos : pos + 1], ld) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("b,cap,uk_vals,uq_vals", [
    (1, 32, [1], None),
    (1, 96, [95], None),
    (1, 512, [0], None),
    (1, 512, [129], [0]),
    (8, 512, [512, 511, 129, 128, 96, 64, 33, 0], None),
    (16, 512, [512 if i % 2 == 0 else max(1, i * 31) for i in range(16)], None),
    (1, 608, [607], None),
    (1, 4096, [4096], None),
    (1, 4096, [4095], None),
    (1, 8192, [8192], None),
    (1, 8192, [4097], None),
])
def test_sm100_decode_q128_edge_cases_zero_ulp(b, cap, uk_vals, uq_vals):
    splits = (cap + 511) // 512
    variant = 0 if splits == 1 else 3
    nc = 1 if splits == 1 else splits
    assert select_sm100_decode_q128_d_splits(b, splits, nc, variant, False) in (2, 4)

    cfg = rt.Config(region_size=512, tile_n=32)
    q, k, v, pt, uk = _make_paged_decode_inputs(b, cap, seed=1200 + b * 17 + cap, uk_vals=uk_vals, nan_tail=True)
    uq = torch.tensor(uq_vals, device=DEVICE, dtype=torch.int32) if uq_vals is not None else None
    att = rt.Attention(
        q, k, v, output=torch.empty_like(q), config=cfg,
        page_table=pt, seqused_k=uk, seqused_q=uq, kv_capacity=cap,
    )
    assert att._sm100_decode is True
    od, ld = att.run()
    ov, lv = rt.Attention(
        q, k, v, output=torch.empty_like(q), config=cfg,
        page_table=pt, seqused_k=uk, seqused_q=uq, kv_capacity=cap, route="virtual",
    ).run()
    torch.cuda.synchronize()
    if uq is not None:
        valid = uq > 0
        if valid.any():
            assert _bit_diff_count(od[valid], ov[valid]) == 0
            assert _bit_diff_count(ld[valid], lv[valid]) == 0
    else:
        assert _bit_diff_count(od, ov) == 0
        assert _bit_diff_count(ld, lv) == 0
