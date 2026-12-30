# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""SM100 Qwen3.5 D=256 paged decode Gate 1 parity, page relocation, and Graph replay."""
from __future__ import annotations

import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
    pytest.skip("Qwen3.5 SM100 decode requires SM100", allow_module_level=True)

from invariant_kernel.kernels.qwen35.fa4.decode_sm100 import (  # noqa: E402
    Sm100Decode,
    select_sm100_decode_plan,
)
from invariant_kernel.kernels.qwen35.fa4.runtime import Attention, Config  # noqa: E402

DEVICE = torch.device("cuda")


from _shared.numerics import diff_bits as _bit_diff_count

def _make_paged_decode_inputs(
    batch: int,
    capacity: int,
    *,
    page_size: int = 64,
    interleaved: bool = True,
    uk_vals: list[int] | None = None,
    uq_vals: list[int] | None = None,
    has_gate: bool = True,
    all_gate_bits: bool = False,
    rescale: bool = False,
    nan_tail: bool = False,
    seed: int = 0,
):
    gen = torch.Generator(device="cpu").manual_seed(seed)
    q = (torch.randn((batch, 1, 16, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(DEVICE)
    pages_per_req = (capacity + page_size - 1) // page_size
    spare_pages = 4
    total_pages = batch * pages_per_req + spare_pages
    perm = torch.randperm(total_pages, generator=gen, dtype=torch.int32)
    table = perm[: batch * pages_per_req].view(batch, pages_per_req).contiguous().to(DEVICE)
    spare_ids = perm[batch * pages_per_req :].tolist()

    if interleaved:
        buf = (torch.randn((total_pages, 2, page_size, 512), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(DEVICE)
        k, v = buf.transpose(1, 2).split(256, dim=-1)
    else:
        k = (torch.randn((total_pages, page_size, 2, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(DEVICE)
        v = torch.randn((total_pages, page_size, 2, 256), generator=gen, dtype=torch.float32).bfloat16().to(DEVICE)

    if rescale:
        q[..., 0] = 1.0
        scale_ramp = ((capacity - torch.arange(capacity, device=DEVICE, dtype=torch.float32)) * 0.05).bfloat16()
        for b in range(batch):
            for p in range(pages_per_req):
                n = min(page_size, capacity - p * page_size)
                pid = int(table[b, p].item())
                k[pid, :n, :, 0] = scale_ramp[p * page_size : p * page_size + n].unsqueeze(-1)

    if nan_tail:
        for pid in spare_ids:
            k[pid].fill_(float("nan"))
            v[pid].fill_(float("nan"))
        if uk_vals is not None:
            for b, u in enumerate(uk_vals):
                if u < capacity:
                    p_first = u // page_size
                    off = u % page_size
                    if off != 0:
                        pid = int(table[b, p_first].item())
                        k[pid, off:].fill_(float("nan"))
                    for p in range(p_first + (1 if off != 0 else 0), pages_per_req):
                        pid = int(table[b, p].item())
                        k[pid].fill_(float("nan"))
                        v[pid].fill_(float("nan"))

    if has_gate:
        gate = torch.randn((batch, 1, 16, 256), generator=gen, dtype=torch.float32).bfloat16().to(DEVICE)
        if all_gate_bits:
            bits = torch.arange(1 << 16, dtype=torch.int32, device=DEVICE).to(torch.int16).view(torch.bfloat16)
            n = gate.numel()
            gate = bits.repeat((n + (1 << 16) - 1) >> 16)[:n].view_as(gate).contiguous()
    else:
        gate = None

    uk = torch.tensor(uk_vals, dtype=torch.int32, device=DEVICE) if uk_vals is not None else None
    uq = torch.tensor(uq_vals, dtype=torch.int32, device=DEVICE) if uq_vals is not None else None
    return q, k, v, gate, table, uk, uq


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize(
    "batch,cap,region,page_size,interleaved,has_gate,uk_kind",
    [
        (1, 64, 512, 64, True, True, "full"),
        (1, 512, 512, 64, True, True, "all_gate_rescale"),
        (1, 513, 512, 64, True, True, "exact_cap"),
        (1, 8192, 512, 64, True, True, "tail"),
        (1, 131072, 512, 64, True, True, "tail"),
        (8, 512, 512, 64, True, True, "mixed"),
        (8, 513, 512, 64, True, False, "mixed"),
        (8, 8192, 512, 64, True, True, "mixed"),
        (8, 131072, 512, 64, True, True, "tail"),
        (128, 512, 512, 64, False, True, "mixed"),
        (128, 513, 512, 64, True, True, "mixed"),
        (128, 8192, 512, 64, True, True, "mixed"),
        (2, 2048, 256, 64, True, True, "mixed"),
        (2, 4096, 1024, 128, True, True, "mixed"),
    ],
)
def test_sm100_decode_zero_ulp_vs_virtual_and_legacy(
    batch, cap, region, page_size, interleaved, has_gate, uk_kind,
):
    pages_per_req = (cap + page_size - 1) // page_size
    phys_cap = pages_per_req * page_size
    uk_vals = None
    uq_vals = None
    all_gate = False
    rescale = False
    nan_tail = False
    if uk_kind == "exact_cap":
        uk_vals = [cap] * batch
        nan_tail = True
    elif uk_kind == "tail":
        uk_vals = [cap - min(137, cap - 1) if i % 2 else cap for i in range(batch)]
        nan_tail = True
    elif uk_kind == "mixed":
        uk_vals = []
        uq_vals = []
        for i in range(batch):
            if i % 7 == 6:
                uk_vals.append(0)
                uq_vals.append(0)
            else:
                uk_vals.append(max(1, min(cap, ((i * 313 + 73) % max(1, cap)))))
                uq_vals.append(1)
        uk_vals[0] = cap
        uq_vals[0] = 1
        nan_tail = True
    elif uk_kind == "all_gate_rescale":
        uk_vals = [cap] * batch
        all_gate = True
        rescale = True

    q, k, v, gate, pt, uk, uq = _make_paged_decode_inputs(
        batch, phys_cap, page_size=page_size, interleaved=interleaved,
        uk_vals=uk_vals, uq_vals=uq_vals, has_gate=has_gate,
        all_gate_bits=all_gate, rescale=rescale, nan_tail=nan_tail,
        seed=batch * 31 + cap + region + page_size,
    )
    cfg = Config(region_size=region)
    dec_plan = Attention(
        q, k, v, gate=gate, config=cfg, page_table=pt,
        seqused_q=uq, seqused_k=uk, kv_capacity=cap, route="decode",
    )
    assert dec_plan._sm100_decode is True
    od, ld = dec_plan.run()

    ov, lv = Attention(
        q, k, v, gate=gate, config=cfg, page_table=pt,
        seqused_q=uq, seqused_k=uk, kv_capacity=cap, route="virtual",
    ).run()
    torch.cuda.synchronize()
    if uq is not None:
        valid = uq > 0
        assert _bit_diff_count(od[valid], ov[valid]) == 0
        assert _bit_diff_count(ld[valid], lv[valid]) == 0
    else:
        assert _bit_diff_count(od, ov) == 0
        assert _bit_diff_count(ld, lv) == 0

    if cap <= 8192:
        ol, ll = Attention(
            q, k, v, gate=gate, config=Config(region_size=region, warp_merge=False),
            page_table=pt, seqused_q=uq, seqused_k=uk, kv_capacity=cap, route="decode",
        ).run()
        torch.cuda.synchronize()
        assert _bit_diff_count(od, ol) == 0
        assert _bit_diff_count(ld, ll) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_sm100_decode_page_relocation_zero_ulp():
    batch, cap, page_size = 4, 4096, 64
    q, k1, v1, gate, pt1, uk, _ = _make_paged_decode_inputs(
        batch, cap, page_size=page_size, interleaved=True,
        uk_vals=[4096, 513, 1999, 64], nan_tail=True, seed=77,
    )
    total_pages = k1.shape[0]
    pages_per_req = pt1.shape[1]
    rev_perm = torch.randperm(total_pages, device=DEVICE, dtype=torch.int32)
    pt2 = rev_perm[: batch * pages_per_req].view(batch, pages_per_req).contiguous()
    k2 = torch.full_like(k1, float("nan"))
    v2 = torch.full_like(v1, float("nan"))
    for b in range(batch):
        for p in range(pages_per_req):
            k2[pt2[b, p]] = k1[pt1[b, p]]
            v2[pt2[b, p]] = v1[pt1[b, p]]

    cfg = Config(region_size=512)
    o1, l1 = Attention(q, k1, v1, gate=gate, config=cfg, page_table=pt1, seqused_k=uk, kv_capacity=cap).run()
    o2, l2 = Attention(q, k2, v2, gate=gate, config=cfg, page_table=pt2, seqused_k=uk, kv_capacity=cap).run()
    torch.cuda.synchronize()
    assert _bit_diff_count(o1, o2) == 0
    assert _bit_diff_count(l1, l2) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
@pytest.mark.parametrize("batch,cap", [(1, 512), (8, 8192), (128, 8192)])
def test_sm100_decode_bind_and_cuda_graph_changed_input(batch, cap):
    cfg = Config(region_size=512)
    uk1_vals = [cap if i % 2 == 0 else max(1, cap - 700) for i in range(batch)]
    uk2_vals = [min(cap, max(1, 97 * i + 3)) for i in range(batch)]
    q1, k1, v1, g1, pt1, uk1, _ = _make_paged_decode_inputs(batch, cap, uk_vals=uk1_vals, nan_tail=True, seed=901 + batch)
    q2, k2, v2, g2, pt2, uk2, _ = _make_paged_decode_inputs(batch, cap, uk_vals=uk2_vals, nan_tail=True, seed=902 + batch)

    q_s = q1.clone()
    g_s = g1.clone()
    pt_s = pt1.clone()
    uk_s = uk1.clone()
    cache_s = torch.empty((k1.shape[0], 2, 64, 512), dtype=torch.bfloat16, device=DEVICE)
    kc_s, vc_s = cache_s.transpose(1, 2).split(256, dim=-1)
    kc_s.copy_(k1)
    vc_s.copy_(v1)
    plan = Attention(
        q_s, kc_s, vc_s, gate=g_s, output=torch.empty_like(q_s),
        config=cfg, page_table=pt_s, seqused_k=uk_s, kv_capacity=cap,
    )
    assert plan._sm100_decode is True

    stream = torch.cuda.Stream()
    with torch.cuda.stream(stream):
        plan.run()
    torch.cuda.synchronize()
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph, stream=stream):
        og, lg = plan.run()

    graph.replay()
    og1, lg1 = og.clone(), lg.clone()
    ov1, lv1 = Attention(q1, k1, v1, gate=g1, config=cfg, page_table=pt1, seqused_k=uk1, route="virtual").run()
    torch.cuda.synchronize()
    assert _bit_diff_count(og1, ov1) == 0 and _bit_diff_count(lg1, lv1) == 0

    q_s.copy_(q2); kc_s.copy_(k2); vc_s.copy_(v2); g_s.copy_(g2); pt_s.copy_(pt2); uk_s.copy_(uk2)
    graph.replay()
    og2, lg2 = og.clone(), lg.clone()
    ov2, lv2 = Attention(q2, k2, v2, gate=g2, config=cfg, page_table=pt2, seqused_k=uk2, route="virtual").run()
    torch.cuda.synchronize()
    assert _bit_diff_count(og2, ov2) == 0 and _bit_diff_count(lg2, lv2) == 0

    # Exercise release_bindings + vLLM-style producer_args[9..10] mutation + bind.
    out2 = torch.empty_like(q2)
    plan.release_bindings()
    assert plan.inputs == (None, None, None) and plan.output is None
    args = list(plan.producer_args)
    args[9], args[10] = uk2, pt2
    plan.producer_args = tuple(args)
    plan.bind(q2, k2, v2, g2, out2)
    ob2, lb2 = plan.run()
    torch.cuda.synchronize()
    assert _bit_diff_count(ob2, ov2) == 0 and _bit_diff_count(lb2, lv2) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_sm100_decode_fold_prefix_override_and_eligibility():
    batch, cap = 2, 8192
    q, k, v, gate, pt, uk, _ = _make_paged_decode_inputs(
        batch, cap, uk_vals=[8192, 513], nan_tail=True, seed=313,
    )
    ov, lv = Attention(q, k, v, gate=gate, config=Config(region_size=512), page_table=pt, seqused_k=uk, route="virtual").run()
    out = torch.empty_like(q)
    lse = torch.empty((batch, 1, 16), dtype=torch.float32, device=DEVICE)
    splits = cap // 512
    p0 = torch.empty((batch * 16, splits, 256), dtype=torch.float32, device=DEVICE)
    l0 = torch.empty((batch * 16, splits), dtype=torch.float32, device=DEVICE)
    sm = Sm100Decode(
        batch, cap, 512, 64, True, False, True, DEVICE,
        plan_override={"variant": 3, "nc": 4, "merge_mode": 35, "fold_k0": 4, "pdl": True},
    )
    sm.bind(q, k, v, gate, out, lse, pt, None, uk, p0=p0, l0=l0)
    sm.run()
    torch.cuda.synchronize()
    assert _bit_diff_count(out, ov) == 0
    assert _bit_diff_count(lse.permute(0, 2, 1), lv) == 0


@pytest.mark.gpu
@pytest.mark.sm100
@pytest.mark.gate1
def test_sm100_decode_nc1_online_reduction_zero_ulp():
    plan = select_sm100_decode_plan(128, 32768, 64, sm_count=148)
    assert plan[0] == 4 and plan[6] == 1
    batch, cap = 128, 32768
    uk_vals = [cap if i % 4 == 0 else max(1, (i * 251 + 19) % cap) for i in range(batch)]
    q, k, v, gate, pt, uk, _ = _make_paged_decode_inputs(
        batch, cap, page_size=64, interleaved=True, uk_vals=uk_vals, nan_tail=True, seed=409,
    )
    cfg = Config(region_size=512)
    dec_plan = Attention(q, k, v, gate=gate, config=cfg, page_table=pt, seqused_k=uk, kv_capacity=cap, route="decode")
    assert dec_plan._sm100_decode is True and dec_plan.workspace_bytes == 0
    od, ld = dec_plan.run()
    ov, lv = Attention(q, k, v, gate=gate, config=cfg, page_table=pt, seqused_k=uk, kv_capacity=cap, route="virtual").run()
    torch.cuda.synchronize()
    assert _bit_diff_count(od, ov) == 0
    assert _bit_diff_count(ld, lv) == 0

    dbg = Attention(q, k, v, gate=gate, page_table=pt, seqused_k=uk, debug=True, route="decode")
    assert dbg._sm100_decode is False
