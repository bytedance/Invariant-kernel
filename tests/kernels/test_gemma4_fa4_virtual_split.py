# Copyright (c) 2026 ByteDance Ltd. and/or its affiliates
# SPDX-License-Identifier: MIT

"""Gemma global attention: the virtual split reproduces the split decode bitwise.

For both PV256 slices: every region's partial, partial LSE and merge prefix,
plus the final output and LSE across causal contiguous, prefix, paged, R256,
single-query, tile-tail, rescale, and variable-query-length cases. The split
warp decode + ordered merge (forced at any query capacity) is the reference
realization.
"""
import pytest

torch = pytest.importorskip("torch")
if not torch.cuda.is_available() or torch.cuda.get_device_capability() not in ((10, 0), (10, 3)):
    pytest.skip("Gemma FA4 virtual split requires SM100", allow_module_level=True)

from invariant_kernel.kernels.gemma4.attention.fa4.runtime import Attention, Config  # noqa: E402

DEVICE = torch.device("cuda")


from _shared.numerics import diff_bits as _differing

def _paged(k, v, page):
    b, n = k.shape[:2]
    pages = (n + page - 1) // page
    pk = torch.zeros((b * pages, page, 2, 512), device=DEVICE, dtype=k.dtype)
    pv = torch.zeros_like(pk)
    for i in range(b):
        pk[i * pages:(i + 1) * pages].view(-1, 2, 512)[:n].copy_(k[i])
        pv[i * pages:(i + 1) * pages].view(-1, 2, 512)[:n].copy_(v[i])
    perm = torch.randperm(b * pages, device=DEVICE)
    table = torch.argsort(perm).view(b, pages).to(torch.int32)
    used = torch.full((b,), n, device=DEVICE, dtype=torch.int32)
    return pk[perm].contiguous(), pv[perm].contiguous(), dict(page_table=table, seqused_k=used)


CASES = {
    "causal": dict(b=1, nq=1000, nk=1000),
    "causal_prefix": dict(b=2, nq=300, nk=1500),
    "causal_paged32": dict(b=2, nq=700, nk=2100, page=32),
    "causal_paged64": dict(b=2, nq=700, nk=2100, page=64),
    "causal_paged128": dict(b=1, nq=600, nk=1500, page=128),
    "causal_r256": dict(b=1, nq=513, nk=513, region=256),
    "single_query": dict(b=1, nq=1, nk=70),
    "tile_tails": dict(b=3, nq=17, nk=65),
    "rescale": dict(b=1, nq=1500, nk=1500, rescale=True),
    "varlen_q": dict(b=3, nq=400, nk=900, used_q=[400, 17, 1]),
}


@pytest.mark.parametrize("name", list(CASES))
def test_virtual_intermediates_match_split_decode(name):
    case = CASES[name]
    b, nq, nk = case["b"], case["nq"], case["nk"]
    torch.manual_seed(0)
    q = (torch.randn(b, nq, 16, 512, device=DEVICE) / 512 ** .5).bfloat16()
    k = torch.randn(b, nk, 2, 512, device=DEVICE).bfloat16()
    v = torch.randn_like(k)
    if case.get("rescale"):
        # Scores grow toward lower keys: descending KV32 traversal raises the
        # row max past the rescale threshold on every tile.
        q[..., 0] = 1.0
        k[..., 0] = ((nk - torch.arange(nk, device=DEVICE)) * 0.4).bfloat16()[None, :, None]
    kw = {}
    if "page" in case:
        k, v, paged = _paged(k, v, case["page"])
        kw.update(paged)
    used_q = case.get("used_q")
    if used_q is not None:
        kw["seqused_q"] = torch.tensor(used_q, device=DEVICE, dtype=torch.int32)
    config = Config(region_size=case.get("region", 512))
    oracle = Attention(q, k, v, config=config, debug=True, route="decode", **kw)
    virtual = Attention(q, k, v, config=config, debug=True, route="virtual", **kw)
    out_e, lse_e = oracle.run()
    out_v, lse_v = virtual.run()
    torch.cuda.synchronize()
    valid = used_q or [nq] * b
    for i, u in enumerate(valid):
        assert _differing(out_e[i, :u], out_v[i, :u]) == 0
        assert _differing(lse_e[i, :, :u], lse_v[i, :, :u]) == 0
    for chunk in range(2):
        partial_e, plse_e, prefix_e = oracle.debug_state(chunk)
        partial_v, plse_v, prefix_v = virtual.debug_state(chunk)
        assert _differing(partial_e, partial_v) == 0
        assert _differing(plse_e, plse_v) == 0
        rows_e = prefix_e.view(prefix_e.shape[0], b, nq, 16, 258)
        rows_v = prefix_v.view_as(rows_e)
        for i, u in enumerate(valid):
            assert _differing(rows_e[:, i, :u], rows_v[:, i, :u]) == 0


def test_virtual_route_needs_no_partial_workspace():
    q = (torch.randn(1, 4096, 16, 512, device=DEVICE) / 512 ** .5).bfloat16()
    k = torch.randn(1, 4096, 2, 512, device=DEVICE).bfloat16()
    v = torch.randn_like(k)
    plan = Attention(q, k, v, config=Config(region_size=512), workspace_limit_bytes=1 << 20)
    assert plan.route == "virtual" and plan.workspace_bytes == 0
    with pytest.raises(ValueError, match="exceeds limit"):
        Attention(q, k, v, config=Config(region_size=512), route="decode", workspace_limit_bytes=1 << 20)


def test_virtual_parallel_cuda_graph_capture_and_replay_0ulp():
    """Verify _virtual_parallel falls back safely during CUDA Graph capture with 0-ULP parity."""
    torch.manual_seed(7)
    b, nq, nk = 1, 1025, 1025
    q = (torch.randn(b, nq, 16, 512, device=DEVICE) / 512 ** 0.5).bfloat16()
    k = torch.randn(b, nk, 2, 512, device=DEVICE).bfloat16()
    v = torch.randn_like(k)
    pk, pv, paged = _paged(k, v, 64)
    uq = torch.tensor([nq], device=DEVICE, dtype=torch.int32)
    out = torch.empty_like(q)
    plan = Attention(
        q, pk, pv, output=out, config=Config(region_size=512),
        seqused_q=uq, route="virtual", **paged,
    )
    assert plan._virtual_parallel is True
    o_eager, lse_eager = plan.run()
    o_eager, lse_eager = o_eager.clone(), lse_eager.clone()
    out.zero_()

    s = torch.cuda.Stream(device=DEVICE)
    s.wait_stream(torch.cuda.current_stream(DEVICE))
    with torch.cuda.stream(s):
        plan.run()
    torch.cuda.current_stream(DEVICE).wait_stream(s)

    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        o_graph, lse_graph = plan.run()
    out.zero_()
    graph.replay()
    torch.cuda.synchronize()
    assert _differing(o_eager, o_graph) == 0
    assert _differing(lse_eager, lse_graph) == 0
