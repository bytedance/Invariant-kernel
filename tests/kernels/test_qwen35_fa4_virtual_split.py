# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""The virtual split must reproduce the split decode + ordered merge bitwise.

Compared per case: every visited region's normalized partial and partial LSE,
every merge prefix G[r] (running max/denominator included), the final gated
BF16 output and LSE, and the ungated output that HF backward consumes. The
split warp decode (forced at any query capacity) is the reference realization.
"""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
    pytest.skip("Qwen3.5 FA4 virtual split requires SM100", allow_module_level=True)

from invariant_kernel.kernels.qwen35.fa4.runtime import Attention, Config  # noqa: E402

DEVICE = torch.device("cuda")


from _shared.numerics import diff_bits as _differing

def _paged(k, v):
    batch, keys = k.shape[:2]
    pages = (keys + 63) // 64
    table = torch.randperm(batch * pages, device=DEVICE).view(batch, pages).int().contiguous()
    kp = torch.zeros(batch * pages, 64, 2, 256, device=DEVICE, dtype=torch.bfloat16)
    vp = torch.zeros_like(kp)
    for b in range(batch):
        for p in range(pages):
            n = min(64, keys - p * 64)
            kp[table[b, p], :n] = k[b, p * 64:p * 64 + n]
            vp[table[b, p], :n] = v[b, p * 64:p * 64 + n]
    used = torch.full((batch,), keys, dtype=torch.int32, device=DEVICE)
    return kp, vp, dict(page_table=table, seqused_k=used, kv_capacity=pages * 64)


def _inputs(batch, queries, keys, *, rescale=False, all_gate_bits=False, seed=0):
    torch.manual_seed(seed)
    q = (torch.randn(batch, queries, 16, 256, device=DEVICE) * 0.5).bfloat16()
    k = (torch.randn(batch, keys, 2, 256, device=DEVICE) * 0.5).bfloat16()
    v = torch.randn(batch, keys, 2, 256, device=DEVICE).bfloat16()
    g = torch.randn(batch, queries, 16, 256, device=DEVICE).bfloat16()
    if rescale:
        # Scores grow toward lower key positions: under descending KV traversal
        # every tile raises the row max past the rescale threshold.
        q[..., 0] = 1.0
        k[..., 0] = ((keys - torch.arange(keys, device=DEVICE)) * 1.5).bfloat16()[None, :, None]
    if all_gate_bits:
        bits = torch.arange(1 << 16, dtype=torch.int32, device=DEVICE).to(torch.int16).view(torch.bfloat16)
        count = g.numel()
        g = bits.repeat((count + (1 << 16) - 1) >> 16)[:count].view_as(g).contiguous()
    return q, k, v, g


CASES = {
    "unaligned": dict(batch=1, queries=1000, keys=1000),
    "prefix": dict(batch=2, queries=300, keys=1500),
    "paged": dict(batch=2, queries=700, keys=2100, paged=True),
    "region256": dict(batch=1, queries=777, keys=1800, region=256),
    "rescale": dict(batch=1, queries=1500, keys=2048, rescale=True),
    "rescale_paged": dict(batch=2, queries=640, keys=3000, rescale=True, paged=True),
    "single_query": dict(batch=1, queries=1, keys=70),
    "tile_tails": dict(batch=3, queries=64, keys=65),
    "all_gate_bits": dict(batch=1, queries=16, keys=600, all_gate_bits=True),
    "no_gate": dict(batch=1, queries=513, keys=513, gate=False),
}


@pytest.mark.parametrize("name", list(CASES))
def test_virtual_intermediates_match_split_decode(name):
    case = dict(CASES[name])
    paged = case.pop("paged", False)
    gate = case.pop("gate", True)
    region = case.pop("region", 512)
    q, k, v, g = _inputs(case["batch"], case["queries"], case["keys"],
                         rescale=case.get("rescale", False),
                         all_gate_bits=case.get("all_gate_bits", False))
    g = g if gate else None
    kw = {}
    if paged:
        k, v, kw = _paged(k, v)
    config = Config(region_size=region)
    oracle = Attention(q, k, v, gate=g, config=config, debug=True, route="decode", **kw)
    virtual = Attention(q, k, v, gate=g, config=config, debug=True, route="virtual", **kw)
    out_e, lse_e = oracle.run()
    out_v, lse_v = virtual.run()
    torch.cuda.synchronize()
    assert _differing(out_e, out_v) == 0
    assert _differing(lse_e, lse_v) == 0
    assert _differing(oracle.partial, virtual.partial) == 0
    assert _differing(oracle.partial_lse, virtual.partial_lse) == 0
    # Every region's merge prefix, including the unchanged ones after a tile's
    # last region, which the virtual debug finalize writes as the merge does.
    assert _differing(oracle.prefixes, virtual.prefixes) == 0


def test_virtual_ungated_output_is_the_merge_primal():
    q, k, v, g = _inputs(1, 1300, 1300, seed=3)
    oracle = Attention(q, k, v, gate=None, config=Config(), route="decode")
    ungated = torch.empty_like(q)
    virtual = Attention(q, k, v, gate=g, config=Config(), route="virtual", ungated=ungated)
    gated_e, _ = Attention(q, k, v, gate=g, config=Config(), route="decode").run()
    primal_e, lse_e = oracle.run()
    gated_v, lse_v = virtual.run()
    torch.cuda.synchronize()
    assert _differing(primal_e, ungated) == 0
    assert _differing(gated_e, gated_v) == 0
    assert _differing(lse_e, lse_v) == 0


def test_virtual_repeats_and_rebinding_are_stable():
    q, k, v, g = _inputs(2, 2048, 2048, rescale=True, seed=5)
    plan = Attention(q, k, v, gate=g, config=Config(), route="virtual")
    first_o, first_l = (t.clone() for t in plan.run())
    for _ in range(10):
        o, l = plan.run()
        assert _differing(first_o, o) == 0 and _differing(first_l, l) == 0
    # Same layouts, new storage: bind, run, release, then bind back.
    q2, k2, v2, g2, out2 = (t.clone() for t in (q, k, v, g, plan.output))
    plan.bind(q2, k2, v2, g2, out2)
    o2, l2 = plan.run()
    assert _differing(first_o, o2) == 0 and _differing(first_l, l2) == 0
    plan.release_bindings()
    assert plan.inputs == (None, None, None) and plan.output is None


def test_virtual_route_needs_no_partial_workspace():
    q, k, v, g = _inputs(1, 4096, 4096, seed=7)
    plan = Attention(q, k, v, gate=g, config=Config(), workspace_limit_bytes=1 << 20)
    assert plan.route == "virtual" and plan.workspace_bytes == 0
    with pytest.raises(ValueError, match="exceeds limit"):
        Attention(q, k, v, gate=g, config=Config(), route="decode", workspace_limit_bytes=1 << 20)


def test_virtual_dual_correction_schedule_plus1_and_graph_replay():
    """Lock the SM100 dual-correction 2-CTA schedule, +1 parity, and Graph replay."""
    for length in (193, 513, 1025):
        q, k, v, g = _inputs(1, length, length, rescale=True, seed=11 + length)
        oracle = Attention(q, k, v, gate=g, config=Config(region_size=512), route="decode")
        plan = Attention(q, k, v, gate=g, config=Config(region_size=512), route="virtual")
        p = plan.producer_object
        assert p.dual_correction is True
        assert p.sm_stats_ping_pong is True
        assert p.sm_stats_stages == 2
        assert p.split_P_arrive == 0
        assert p.virtual_g_tmem_cols == 0 and p.virtual_g_smem_cols == 0
        assert (p.num_regs_softmax, p.num_regs_correction, p.num_regs_other) == (120, 184, 24)
        assert p._compute_separate_kv_stages(64 * 1024, 0, 32 * 1024, 16 * 1024) == (3, 4, 3)

        out_e, lse_e = oracle.run()
        out_v, lse_v = plan.run()
        torch.cuda.synchronize()
        assert _differing(out_e, out_v) == 0
        assert _differing(lse_e, lse_v) == 0

    # CUDA Graph capture + changed-input replay on +1 multi-region length (1025).
    q, k, v, g = _inputs(1, 1025, 1025, rescale=True, seed=29)
    plan = Attention(q, k, v, gate=g, config=Config(region_size=512), route="virtual")
    plan.run()
    torch.cuda.synchronize()
    stream = torch.cuda.Stream(device=DEVICE)
    stream.wait_stream(torch.cuda.current_stream(DEVICE))
    with torch.cuda.stream(stream):
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph, stream=stream):
            g_out, g_lse = plan.run()
    torch.cuda.synchronize()
    q.view(-1)[0].add_(1)
    with torch.cuda.stream(stream):
        graph.replay()
    torch.cuda.synchronize()
    got_o, got_l = g_out.clone(), g_lse.clone()
    ref_o, ref_l = Attention(q, k, v, gate=g, config=Config(region_size=512), route="decode").run()
    torch.cuda.synchronize()
    assert _differing(got_o, ref_o) == 0
    assert _differing(got_l, ref_l) == 0


def test_output_gate_ptx_and_pdl_all_65536_bf16_bits():
    """Exhaustive 65,536-pattern BF16 0-ULP verification for CuTe gate and CUDA PDL gate."""
    import cutlass.cute as cute
    from flash_attn.cute.cute_dsl_utils import to_cute_tensor
    from invariant_kernel.kernels.qwen35.fa4.decode import launch_phase_output_gate_pdl
    from invariant_kernel.kernels.qwen35.fa4.gate import output_gate

    torch.manual_seed(42)
    n_all = 1 << 16
    g_all = torch.arange(n_all, dtype=torch.int32, device=DEVICE).to(torch.int16).view(torch.bfloat16)
    x_all = (torch.randn(n_all, device=DEVICE) * 2.0).bfloat16()
    # Include edge-case x values (zeros, subnormals, inf, nan) across the sweep.
    x_all[:8] = torch.tensor(
        [0.0, -0.0, 1e-38, -1e-38, 1.0, -1.0, float("inf"), float("nan")],
        dtype=torch.bfloat16,
        device=DEVICE,
    )
    # Reference: BF16(x * BF16(1 / (1 + exp(-g)))) in FP32, matching ordered_merge.
    sig_ref = (1.0 / (1.0 + torch.exp(-g_all.float()))).to(torch.bfloat16)
    ref_all = (x_all.float() * sig_ref.float()).to(torch.bfloat16)

    # 1. CuTe output_gate (16 BF16/thread + odd-8 tail check).
    stream = cute.runtime.make_fake_stream(use_tvm_ffi_env_stream=True)
    for n_test in (n_all, n_all - 8):
        x_s, g_s = x_all[:n_test].contiguous(), g_all[:n_test].contiguous()
        out_c = torch.empty_like(x_s)
        fn = cute.compile(
            output_gate, to_cute_tensor(x_s), to_cute_tensor(g_s), to_cute_tensor(out_c),
            stream, options="--enable-tvm-ffi",
        )
        fn(x_s, g_s, out_c)
        torch.cuda.synchronize()
        assert _differing(out_c, ref_all[:n_test]) == 0

    # 2. CUDA phase_output_gate_pdl (in-place & out-of-place, pdl=0/1, non-8-aligned tail).
    cu_stream = torch.cuda.current_stream(DEVICE).cuda_stream
    for n_test in (n_all, n_all - 3):
        for pdl in (False, True):
            x_s, g_s = x_all[:n_test].contiguous(), g_all[:n_test].contiguous()
            out_p = x_s.clone()
            launch_phase_output_gate_pdl(out_p, g_s, out_p, pdl=pdl, stream=cu_stream)
            torch.cuda.synchronize()
            assert _differing(out_p, ref_all[:n_test]) == 0


@pytest.mark.parametrize("page_size", [64, 128])
@pytest.mark.parametrize("debug", [False, True])
def test_virtual_static_page_tiles_zero_ulp(page_size: int, debug: bool):
    """Zero-div static_page_tiles (page64/128) + _VIRTUAL_CHUNK=32 matches decode oracle 0-ULP."""
    batch, queries, keys = 2, 640, 1793
    q, k, v, g = _inputs(batch, queries, keys, rescale=True, seed=100 + page_size + int(debug))
    pages = (keys + page_size - 1) // page_size
    table = torch.randperm(batch * pages, device=DEVICE).view(batch, pages).int().contiguous()
    kp = torch.zeros(batch * pages, page_size, 2, 256, device=DEVICE, dtype=torch.bfloat16)
    vp = torch.zeros_like(kp)
    for b in range(batch):
        for p in range(pages):
            n = min(page_size, keys - p * page_size)
            kp[table[b, p], :n] = k[b, p * page_size : p * page_size + n]
            vp[table[b, p], :n] = v[b, p * page_size : p * page_size + n]
    used = torch.full((batch,), keys, dtype=torch.int32, device=DEVICE)
    kw = dict(page_table=table, seqused_k=used, kv_capacity=pages * page_size)

    cfg = Config(region_size=512)
    oracle = Attention(q, kp, vp, gate=g, config=cfg, debug=debug, route="decode", **kw)
    virtual = Attention(q, kp, vp, gate=g, config=cfg, debug=debug, route="virtual", **kw)
    assert virtual.producer_object._VIRTUAL_CHUNK == 32
    assert virtual.producer_object._static_page_tiles == page_size // 64
    out_e, lse_e = oracle.run()
    out_v, lse_v = virtual.run()
    torch.cuda.synchronize()
    assert _differing(out_e, out_v) == 0
    assert _differing(lse_e, lse_v) == 0
    if debug:
        assert _differing(oracle.partial, virtual.partial) == 0
        assert _differing(oracle.partial_lse, virtual.partial_lse) == 0
        assert _differing(oracle.prefixes, virtual.prefixes) == 0


@pytest.mark.parametrize(
    "batch,cap",
    [
        (1, 512),
        (128, 512),
        (256, 4096),
        (256, 8192),
        (128, 16384),
        (32, 32768),
        (8, 262144),
    ],
)
def test_sm100_decode_pdl_gate_fold_and_high_nc_zero_ulp(batch: int, cap: int):
    """Verify PDL gate epilogue (variant 0/4), k_stages=3, fold_k0, and 3-wave nc match virtual 0-ULP."""
    from invariant_kernel.kernels.qwen35.fa4.decode_sm100 import run_sm100_decode

    gen = torch.Generator(device="cpu").manual_seed(700 + batch * 17 + cap)
    pages_per_req = cap // 64
    # Reuse a bounded pool of physical pages for large (B, cap) so memory stays small while
    # exercising full logical capacity, eviction policy, wave count, and prefix folding.
    pool_pages = min(batch * pages_per_req, 4096)
    kv_buf = (torch.randn((pool_pages, 2, 64, 512), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(DEVICE)
    kc, vc = kv_buf.transpose(1, 2).split(256, dim=-1)
    pt = torch.randint(0, pool_pages, (batch, pages_per_req), generator=gen, dtype=torch.int32).to(DEVICE)
    q = (torch.randn((batch, 1, 16, 256), generator=gen, dtype=torch.float32) * 0.5).bfloat16().to(DEVICE)
    gate = torch.randn((batch, 1, 16, 256), generator=gen, dtype=torch.float32).bfloat16().to(DEVICE)
    uk = torch.tensor(
        [cap if i % 4 == 0 else max(1, (i * 521 + 137) % cap) for i in range(batch)],
        dtype=torch.int32,
        device=DEVICE,
    )

    cfg = Config(region_size=512)
    dec_plan = Attention(
        q, kc, vc, gate=gate, config=cfg, page_table=pt, seqused_k=uk, kv_capacity=cap, route="decode",
    )
    assert dec_plan._sm100_decode is True
    if dec_plan.decode.variant in (0, 4):
        assert dec_plan.workspace_bytes == 0
        assert dec_plan.decode._needs_gate_epilogue is True
    od, ld = dec_plan.run()

    out_s = torch.empty_like(q)
    lse_s = torch.empty((batch, 1, 16), dtype=torch.float32, device=DEVICE)
    run_sm100_decode(q, kc, vc, gate, out_s, lse_s, pt, uk, capacity=cap, region=512)

    ov, lv = Attention(
        q, kc, vc, gate=gate, config=cfg, page_table=pt, seqused_k=uk, kv_capacity=cap, route="virtual",
    ).run()
    torch.cuda.synchronize()
    assert _differing(od, ov) == 0
    assert _differing(ld, lv) == 0
    assert _differing(out_s, ov) == 0
    assert _differing(lse_s.permute(0, 2, 1), lv) == 0


@pytest.mark.full
@pytest.mark.parametrize("length", [393216, 524288])
def test_long_context_fb_graph_replay_forward_0ulp_and_bwd_determinism(length: int):
    """Anti-regression at 384K/512K: forward (o, lse) and dgate are 0-ULP across
    changed-input CUDA Graph replay; default gated_attention_vjp (deterministic=False)
    stays finite with bounded 1-ULP atomic variance; and FA4 deterministic=True
    achieves 0-ULP bitwise dQ/dK/dV Graph replay with no int32/semaphore overflow.
    """
    from flash_attn.cute.interface import _flash_attn_bwd
    from invariant_kernel.integrations.transformers.qwen3_5.attention_backward import (
        _fused_gate_bwd_prep,
        _lse_heads_first,
        gated_attention_vjp,
    )

    gen = torch.Generator(device=DEVICE).manual_seed(17 + length)
    q = torch.randn((length, 16, 256), dtype=torch.bfloat16, device=DEVICE, generator=gen)
    k = torch.randn((length, 2, 256), dtype=torch.bfloat16, device=DEVICE, generator=gen)
    v = torch.randn((length, 2, 256), dtype=torch.bfloat16, device=DEVICE, generator=gen)
    gate = torch.randn((length, 16, 256), dtype=torch.bfloat16, device=DEVICE, generator=gen)
    do = torch.randn((length, 16, 256), dtype=torch.bfloat16, device=DEVICE, generator=gen)
    indptr = torch.tensor([0, length], dtype=torch.int32, device=DEVICE)
    out = torch.empty_like(q)
    ungated = torch.empty_like(q)

    plan = Attention(
        q.unsqueeze(0),
        k.unsqueeze(0),
        v.unsqueeze(0),
        gate=gate.unsqueeze(0),
        output=out.unsqueeze(0),
        ungated=ungated.unsqueeze(0),
        config=Config(region_size=512),
        route="virtual",
    )

    def run_fb():
        _, state = plan.run()
        lse_t = state[0].mT
        dq, dk, dv, dgate = gated_attention_vjp(
            q, k, v, gate, indptr, ungated, lse_t, do,
            max_seqlen=length, needs=(True, True, True, True),
        )
        return out, lse_t, dq, dk, dv, dgate

    with torch.inference_mode():
        # Warm outside capture so compile/JIT never occurs during CUDA Graph capture.
        run_fb()
        torch.cuda.synchronize()

        stream = torch.cuda.Stream(device=DEVICE)
        stream.wait_stream(torch.cuda.current_stream(DEVICE))
        with torch.cuda.stream(stream):
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph, stream=stream):
                g_out, g_lse, g_dq, g_dk, g_dv, g_dgate = run_fb()
        torch.cuda.synchronize()

        q.view(-1)[0].add_(1)
        with torch.cuda.stream(stream):
            graph.replay()
        torch.cuda.synchronize()
        got = (g_out.clone(), g_lse.clone(), g_dq.clone(), g_dk.clone(), g_dv.clone(), g_dgate.clone())
        e_out, e_lse, e_dq, e_dk, e_dv, e_dgate = run_fb()
        torch.cuda.synchronize()

        # Forward outputs (o, lse) and gate VJP (dgate) MUST remain 0-ULP bitwise exact.
        assert _differing(got[0], e_out) == 0
        assert _differing(got[1], e_lse) == 0
        assert _differing(got[5], e_dgate) == 0
        # Default FA4 bwd (deterministic=False) stays finite with bounded 1-ULP atomic variance.
        for g_t, e_t in zip(got[2:5], (e_dq, e_dk, e_dv)):
            assert bool(g_t.isfinite().all()) and bool(e_t.isfinite().all())
            assert float((g_t.float() - e_t.float()).abs().max().item()) <= 1e-2

        # Verify FA4 deterministic=True achieves exact 0-ULP dQ/dK/dV Graph replay at 384K/512K.
        grad_attn, _ = _fused_gate_bwd_prep(gate, ungated, do, need_attn=True, need_gate=False)
        lse_ht = _lse_heads_first(e_lse)
        del got, e_out, e_lse, e_dq, e_dk, e_dv, e_dgate, g_out, g_lse, g_dq, g_dk, g_dv, g_dgate, graph
        torch.cuda.empty_cache()

        _flash_attn_bwd(
            q, k, v, ungated, grad_attn, lse_ht,
            softmax_scale=1 / 16, causal=True, softcap=0.0,
            cu_seqlens_q=indptr, cu_seqlens_k=indptr,
            max_seqlen_q=length, max_seqlen_k=length, deterministic=True,
        )
        torch.cuda.synchronize()
        with torch.cuda.stream(stream):
            det_graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(det_graph, stream=stream):
                gdq, gdk, gdv = _flash_attn_bwd(
                    q, k, v, ungated, grad_attn, lse_ht,
                    softmax_scale=1 / 16, causal=True, softcap=0.0,
                    cu_seqlens_q=indptr, cu_seqlens_k=indptr,
                    max_seqlen_q=length, max_seqlen_k=length, deterministic=True,
                )
        torch.cuda.synchronize()
        q.view(-1)[0].add_(1)
        with torch.cuda.stream(stream):
            det_graph.replay()
        torch.cuda.synchronize()
        edq, edk, edv = _flash_attn_bwd(
            q, k, v, ungated, grad_attn, lse_ht,
            softmax_scale=1 / 16, causal=True, softcap=0.0,
            cu_seqlens_q=indptr, cu_seqlens_k=indptr,
            max_seqlen_q=length, max_seqlen_k=length, deterministic=True,
        )
        torch.cuda.synchronize()
        assert _differing(gdq, edq) == 0
        assert _differing(gdk, edk) == 0
        assert _differing(gdv, edv) == 0
